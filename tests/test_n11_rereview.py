"""N1.1 re-review of 9d829d6 (READY, with changes asked for before the tag), in the code the notebook runs.

1. The fp16 guard covers every eval turn: log-probabilities are asked for on every call (greedy output is unchanged),
   and a degenerate answer or a bad log-probability fails the step, like an LLM error. Numerics failures are never
   published as a prereg FAIL.
11. Turns stream to disk as they complete, so a budget kill keeps the answers already given.
12. A truncated smoke answer fails the smoke.
The GPU stack is stood in for by tests/n11_fakes.py; nothing here is a result.
"""
import json
from pathlib import Path

from n11_fakes import LLMServer, fake_gpu_stack

from vrag import evaluate, llm, smoke
from vrag.ingest import chunk_corpus
from vrag.llm import OpenAICompatClient
from vrag.rag import TextRAG
from vrag.retrieve import HashingEmbedder, InMemoryStore, OverlapReranker, Retriever

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).parent / "fixtures"
CONFIG = {"config_id": "c", "label": llm.OPEN_WEIGHTS_LABEL, "simulated": False}
ANSWER = "The fixture default restart policy is Always [P1]."


def _local(tmp_path, url, *extra, out=None):
    out = out or tmp_path / "out" / "run"
    with fake_gpu_stack():
        code = evaluate.main(["run", "--backend", "local", "--docs", str(FIXTURES / "k8s_docs"), "--questions",
                              str(FIXTURES / "questions.jsonl"), "--out", str(out), "--root", str(tmp_path),
                              "--llm-model", "m", "--llm-base-url", url, *extra])
    return code, out


def _turns(out):
    return [json.loads(x) for x in (out / "turns.jsonl").read_text().splitlines()]


def _rag(model):
    retriever = Retriever(chunk_corpus(FIXTURES / "k8s_docs"), HashingEmbedder(), InMemoryStore(), OverlapReranker(),
                          k_search=8, k_final=4)
    retriever.index()
    return TextRAG(retriever, model)


# ---------- 1: the numerics guard on every eval turn ----------


def test_every_eval_request_asks_for_logprobs_and_the_greedy_settings_stay(tmp_path):
    with LLMServer() as srv:
        code, out = _local(tmp_path, srv.url)
        bodies = list(srv.bodies)
    assert code == 0 and len(bodies) == 4
    assert all(b["logprobs"] is True and b["temperature"] == 0.0 and b["top_k"] == -1 for b in bodies)
    assert "top_logprobs" not in bodies[0], "only the chosen token's log-probability: the output is unchanged"
    t = _turns(out)[0]
    assert t["logprob_ok"] is True and t["degenerate"] is None and t["min_logprob"] == -0.05
    s = json.loads((out / "summary.json").read_text())
    assert s["n_degenerate"] == 0 and s["n_bad_logprob"] == 0 and "prereg" in s


def test_a_client_asks_for_logprobs_only_when_told_to():
    with LLMServer() as srv:
        OpenAICompatClient(srv.url, "m").complete([{"role": "user", "content": "Question: q\n"}])
        OpenAICompatClient(srv.url, "m", logprobs=True).complete([{"role": "user", "content": "Question: q\n"}])
        assert "logprobs" not in srv.bodies[0] and srv.bodies[1]["logprobs"] is True


def test_non_finite_logprobs_in_the_eval_fail_the_step_and_are_never_judged(tmp_path):
    with LLMServer("nan") as srv:
        code, out = _local(tmp_path, srv.url)
    s = json.loads((out / "summary.json").read_text())
    assert code == evaluate.EXIT_LLM_ERRORS and s["n_bad_logprob"] == 4 and s["n_llm_errors"] == 0
    assert "prereg" not in s, "a numerics failure is never published as a prereg FAIL"
    assert all(t["logprob_ok"] is False and t["min_logprob"] is None for t in _turns(out))


def test_degenerate_eval_answers_fail_the_step_and_are_never_judged(tmp_path):
    with LLMServer("degenerate") as srv:
        code, out = _local(tmp_path, srv.url)
    s = json.loads((out / "summary.json").read_text())
    assert code == evaluate.EXIT_LLM_ERRORS and s["n_degenerate"] == 4 and "prereg" not in s
    assert all(t["degenerate"] == "no letters" for t in _turns(out))


def test_a_logprob_below_the_greedy_bound_is_bad(tmp_path):
    class Low:
        label = llm.OPEN_WEIGHTS_LABEL
        last_finish_reason = "stop"
        last_logprobs = (-0.1, -25.0)
        logprobs = True

        def complete(self, messages):
            return ANSWER

    q = evaluate.load_questions(FIXTURES / "questions.jsonl")[:1]
    turns, _ = evaluate.run_eval(q, _rag(Low()), CONFIG)
    assert turns[0]["logprob_ok"] is False and turns[0]["min_logprob"] == -25.0
    assert evaluate.summarize(turns, CONFIG)["n_bad_logprob"] == 1
    Low.last_logprobs = ()
    turns, _ = evaluate.run_eval(q, _rag(Low()), CONFIG)
    assert turns[0]["logprob_ok"] is False, "asked for and missing is bad too"


def test_a_fake_llm_that_gives_no_logprobs_is_not_judged_on_them():
    q = evaluate.load_questions(FIXTURES / "questions.jsonl")[:1]
    turns, _ = evaluate.run_eval(q, _rag(llm.ScriptedFakeLLM(ANSWER)), CONFIG)
    assert turns[0]["logprob_ok"] is None and turns[0]["degenerate"] is None
    assert evaluate.summarize(turns, CONFIG)["n_bad_logprob"] == 0


def test_the_eval_uses_the_smoke_rules():
    assert evaluate.NUMERICS_MIN_LOGPROB == smoke.MIN_GREEDY_LOGPROB == -20.0
    assert evaluate.degenerate is smoke.degenerate


# ---------- 11: turns stream to disk ----------


def test_turns_are_on_disk_as_they_complete(tmp_path):
    out = tmp_path / "run"
    seen = []

    class Watch:
        label = llm.OPEN_WEIGHTS_LABEL
        last_finish_reason = "stop"

        def complete(self, messages):
            seen.append(len((out / "turns.jsonl").read_text().splitlines()))
            return ANSWER

    qs = evaluate.load_questions(FIXTURES / "questions.jsonl")
    writer = evaluate.RunWriter(out, dict(CONFIG, run_id="run"))
    assert json.loads((out / "config.json").read_text())["run_id"] == "run", "the config is written first"
    turns, spans = evaluate.run_eval(qs, _rag(Watch()), CONFIG, on_turn=writer.add)
    assert seen == [0, 1, 2, 3], "each answer was on disk before the next question was asked"
    assert not (out / "summary.json").exists(), "no summary until the run is finished"
    writer.finish(evaluate.summarize(turns, CONFIG))
    assert (out / "summary.json").exists() and len(_turns(out)) == 4
    assert len((out / "spans.jsonl").read_text().splitlines()) == len(spans)


def test_a_stopped_run_keeps_its_answers_but_writes_no_summary(tmp_path):
    with LLMServer("die:3") as srv:  # two answers, then the engine is gone
        code, out = _local(tmp_path, srv.url, "--max-consecutive-llm-errors", "2")
    assert code == evaluate.EXIT_LLM_DOWN
    assert not (out / "summary.json").exists() and (out / "config.json").exists()
    turns = _turns(out)
    assert [bool(t["error"]) for t in turns] == [False, False, True, True]


def test_the_written_files_are_the_same_whether_streamed_or_not(tmp_path):
    qs = evaluate.load_questions(FIXTURES / "questions.jsonl")
    cfg = dict(CONFIG, run_id="r")
    turns, spans = evaluate.run_eval(qs, _rag(llm.ExtractiveFakeLLM()), cfg)
    evaluate.write_run(tmp_path / "a", turns, spans, evaluate.summarize(turns, cfg), cfg)
    w = evaluate.RunWriter(tmp_path / "b", cfg)
    for t in turns:
        w.add(t, [s for s in spans if s["trace_id"] == t["trace_id"]])
    w.finish(evaluate.summarize(turns, cfg))
    for name in ("config.json", "summary.json", "turns.jsonl", "spans.jsonl"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes(), name


# ---------- 12: a truncated smoke answer fails the smoke ----------


def test_a_truncated_smoke_answer_fails_the_smoke(tmp_path):
    out = tmp_path / "smoke.json"
    with LLMServer("length") as srv:
        code = evaluate.main(["llm-smoke", "--questions", str(ROOT / "data" / "questions" / "k8s_text_v1.jsonl"),
                              "--llm-base-url", srv.url, "--llm-model", "Qwen/Qwen3-4B-Instruct-2507", "--out", str(out)])
    rec = json.loads(out.read_text())
    assert code == 1 and rec["ok"] is False
    assert all(any(p.startswith("TRUNCATED") for p in r["problems"]) for r in rec["results"])
