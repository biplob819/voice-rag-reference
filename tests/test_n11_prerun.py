"""N1.1 pre-run review 1 (L-9), findings 3, 4, 5, 8, 9 and 10, in the code the notebook runs.

- An LLM error is an infrastructure failure, not a prereg FAIL: `evaluate run` exits non-zero, writes no prereg
  verdict, and stops after a few consecutive errors (a hung engine). An LLM smoke step runs before the baseline.
- Precision is one name per model plus a separate check record; every model load passes the pinned revision.
- The repeatability verdict compares integer counts, and lives in <RUN>-prereg.json (D-12, D-13).
- The engine gets explicit neutral sampling, and the finish reason of every turn is recorded.
The GPU stack is stood in for by tests/n11_fakes.py; nothing here is a result.
"""
import json
import math
import re
from pathlib import Path

import pytest
from n11_fakes import LLMServer, fake_gpu_stack

from vrag import backends, evaluate, llm, smoke
from vrag.ingest import chunk_corpus
from vrag.llm import LLMError, OpenAICompatClient
from vrag.rag import TextRAG
from vrag.retrieve import HashingEmbedder, InMemoryStore, OverlapReranker, Retriever

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).parent / "fixtures"
QUESTIONS = ROOT / "data" / "questions" / "k8s_text_v1.jsonl"
LLM_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
EMBED_MODEL = "nvidia/llama-nemotron-embed-1b-v2"
RERANK_MODEL = "nvidia/llama-nemotron-rerank-1b-v2"
# Reproduced by the builder on 2026-12-07 from https://huggingface.co/api/models/<name> ("sha") and
# /api/models/<name>/revision/<sha>, without downloading any weights (L-12); they equal the reviewer's values.
HF_SHAS = {LLM_MODEL: "cdbee75f17c01a7cc42f958dc650907174af0554",
           EMBED_MODEL: "113abe4acafa848e77ead9c0623205e511932348",
           RERANK_MODEL: "828765652b05bd439c9789d2a6d093db1caa1443"}
CONFIG = {"config_id": "c", "label": llm.OPEN_WEIGHTS_LABEL, "simulated": False}
NEUTRAL = {"temperature": 0.0, "top_p": 1.0, "top_k": -1, "repetition_penalty": 1.0, "seed": 0}


def _cli(tmp_path, *extra, questions=FIXTURES / "questions.jsonl", out=None):
    out = out or tmp_path / "out" / "run"
    code = evaluate.main(["run", "--docs", str(FIXTURES / "k8s_docs"), "--questions", str(questions), "--out", str(out),
                          "--root", str(tmp_path), "--llm-model", LLM_MODEL, *extra])
    return code, out


def _local(tmp_path, url, *extra, **kw):
    """`evaluate run --backend local` with the real backends classes over the fake GPU stack: not simulated."""
    with fake_gpu_stack():
        return _cli(tmp_path, "--backend", "local", "--llm-base-url", url, *extra, **kw)


def _rag(model, k_final=4):
    retriever = Retriever(chunk_corpus(FIXTURES / "k8s_docs"), HashingEmbedder(), InMemoryStore(), OverlapReranker(),
                          k_search=8, k_final=k_final)
    retriever.index()
    return TextRAG(retriever, model)


# ---------- finding 10: explicit neutral sampling, finish reason per turn ----------


def test_local_requests_carry_explicit_neutral_sampling_and_the_token_cap():
    with LLMServer() as srv:
        OpenAICompatClient(srv.url, "m").complete([{"role": "user", "content": "Passages:\n\nQuestion: q\nAnswer:"}])
        body = srv.bodies[-1]
    assert {k: body[k] for k in NEUTRAL} == NEUTRAL and body["max_tokens"] == 512
    assert llm.NEUTRAL_SAMPLING == {k: v for k, v in NEUTRAL.items() if k != "seed"}


def test_hosted_requests_send_only_the_openai_sampling_fields(tmp_path, monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-FAKE-TEST-KEY-0123456789abcdef")
    with LLMServer() as srv:
        llm.hosted_client("m", root=tmp_path, base_url=srv.url).complete([{"role": "user", "content": "Question: q\n"}])
        body = srv.bodies[-1]
    assert body["temperature"] == 0.0 and body["top_p"] == 1.0 and body["seed"] == 0
    assert "top_k" not in body and "repetition_penalty" not in body, "vLLM-only fields are not sent to a hosted API"


def test_the_client_records_the_finish_reason_of_each_call():
    messages = [{"role": "user", "content": "Question: q\n"}]
    for mode, want in (("ok", "stop"), ("length", "length")):
        with LLMServer(mode) as srv:
            client = OpenAICompatClient(srv.url, "m")
            client.complete(messages)
            assert client.last_finish_reason == want


def test_every_turn_records_its_finish_reason_and_the_summary_counts_truncations(tmp_path):
    with LLMServer("length") as srv:
        code, out = _local(tmp_path, srv.url)
    assert code == 0
    turns = [json.loads(x) for x in (out / "turns.jsonl").read_text().splitlines()]
    s = json.loads((out / "summary.json").read_text())
    assert [t["finish_reason"] for t in turns] == ["length"] * 4 and s["n_truncated"] == 4
    with LLMServer() as srv:
        code, out = _local(tmp_path, srv.url, out=tmp_path / "ok")
    s = json.loads((out / "summary.json").read_text())
    assert code == 0 and s["n_truncated"] == 0
    assert {json.loads(x)["finish_reason"] for x in (out / "turns.jsonl").read_text().splitlines()} == {"stop"}


def test_an_errored_turn_has_no_finish_reason():
    class Boom:
        label = "x"
        last_finish_reason = "stop"  # left over from an earlier call: must not leak into the errored turn

        def complete(self, messages):
            raise LLMError("request to http://x failed: timed out")

    q = evaluate.load_questions(FIXTURES / "questions.jsonl")[0]
    turns, _ = evaluate.run_eval([q], _rag(Boom()), CONFIG, max_consecutive_errors=0)
    assert turns[0]["finish_reason"] is None and turns[0]["error"]


def test_the_written_config_records_the_sampling_and_the_token_cap(tmp_path):
    with LLMServer() as srv:
        code, out = _local(tmp_path, srv.url)
    cfg = json.loads((out / "config.json").read_text())
    assert code == 0 and cfg["sampling"] == NEUTRAL and cfg["max_tokens"] == 512 and cfg["temperature"] == 0.0


# ---------- finding 3: an LLM error is a failed step, never a prereg FAIL ----------


def test_the_summary_counts_llm_errors():
    ok = {k: False for k in ("correct", "citation_ok", "evidence_match", "grounded_correct", "citation_check_ok",
                             "evidence_retrieved", "evidence_in_search", "abstained")} | {"error": None, "finish_reason": "stop"}
    turns = [ok, dict(ok, error="HTTP 500", finish_reason=None), ok]
    s = evaluate.summarize(turns, CONFIG)
    assert s["n_llm_errors"] == 1
    assert "prereg" not in s, "a run with an LLM error is never judged against the prereg"
    assert "prereg" in evaluate.summarize([ok, ok], CONFIG) and evaluate.summarize([ok, ok], CONFIG)["n_llm_errors"] == 0


def test_one_llm_error_makes_the_run_exit_non_zero_with_no_prereg_verdict(tmp_path):
    with LLMServer("flaky:2") as srv:  # the second request (question 2 of 4) gets HTTP 500
        code, out = _local(tmp_path, srv.url)
    assert code == evaluate.EXIT_LLM_ERRORS != 0
    s = json.loads((out / "summary.json").read_text())
    assert s["n_llm_errors"] == 1 and s["n_questions"] == 4 and "prereg" not in s and s["simulated"] is False


def test_reviewer_repro_the_eval_command_with_the_llm_port_closed_writes_no_prereg_verdict(tmp_path, capsys):
    # The reviewer's reproduction: a real-looking run (not simulated) with nothing listening on the LLM port.
    code, _ = _local(tmp_path, "http://127.0.0.1:9/v1")
    assert code == evaluate.EXIT_LLM_DOWN != 0
    assert not list((tmp_path / "out").rglob("summary.json")), "no summary, so no prereg verdict, is written"
    assert "consecutive LLM errors" in capsys.readouterr().out


def test_the_run_stops_after_n_consecutive_llm_errors():
    calls = []

    class Down:
        label = "x"

        def complete(self, messages):
            calls.append(1)
            raise LLMError("request to http://x failed: connection refused")

    questions = evaluate.load_questions(FIXTURES / "questions.jsonl")
    with pytest.raises(evaluate.LLMUnavailable, match="3 consecutive LLM errors"):
        evaluate.run_eval(questions, _rag(Down()), CONFIG)
    assert len(calls) == evaluate.MAX_CONSECUTIVE_LLM_ERRORS == 3
    calls.clear()
    with pytest.raises(evaluate.LLMUnavailable):
        evaluate.run_eval(questions, _rag(Down()), CONFIG, max_consecutive_errors=2)
    assert len(calls) == 2


def test_errors_that_are_not_consecutive_do_not_stop_the_run():
    class Alternating:
        label = "x"
        n = 0

        def complete(self, messages):
            Alternating.n += 1
            if Alternating.n % 2:
                raise LLMError("HTTP 500")
            return "The fixture default restart policy is Always [P1]."

    questions = evaluate.load_questions(FIXTURES / "questions.jsonl") * 2
    turns, _ = evaluate.run_eval(questions, _rag(Alternating()), CONFIG, max_consecutive_errors=2)
    assert len(turns) == 8 and sum(bool(t["error"]) for t in turns) == 4
    turns, _ = evaluate.run_eval(questions, _rag(Alternating()), CONFIG, max_consecutive_errors=0)  # 0: never stop
    assert len(turns) == 8


def test_the_cli_takes_the_consecutive_error_limit(tmp_path):
    code, out = _local(tmp_path, "http://127.0.0.1:9/v1", "--max-consecutive-llm-errors", "0")
    s = json.loads((out / "summary.json").read_text())
    assert code == evaluate.EXIT_LLM_ERRORS and s["n_llm_errors"] == 4 and "prereg" not in s


# ---------- finding 3: the LLM smoke and the fp16 sanity guard ----------


@pytest.mark.parametrize("text, bad", [
    ("Secrets are stored unencrypted by default [P1].", False),
    ("The default restart policy is Always [P2]. It applies to every container in the Pod [P2].", False),
    ("", True), ("   ", True), ("!!!!!!!!!!!!!!!!!!!!!!!!", True), ("[P1] [P1] [P1] [P1] [P1] [P1]", True),
    ("the the the the the the the", True), ("Secrets �� are stored [P1].", True),
    ("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaa [P1].", True),
    ("Secrets are stored unencrypted" + " " * 30 + "by default [P1].", False),  # whitespace runs are layout, not decay
    (" ".join(["pod node"] * 15) + " [P1].", True),
])
def test_degenerate_output_is_recognised(text, bad):
    assert (smoke.degenerate(text) is not None) is bad, text


def test_the_smoke_prompts_are_three_questions_with_their_own_evidence_labelled():
    qs = evaluate.load_questions(QUESTIONS)
    prompts = smoke.smoke_prompts(qs)
    assert [qid for qid, _, _ in prompts] == [q["id"] for q in qs[:3]]
    for (qid, question, passages), q in zip(prompts, qs, strict=False):
        assert question == q["question"] and [p.label for p in passages] == [f"P{i}" for i in range(1, len(passages) + 1)]
        assert any(e in p.chunk.text for p in passages for e in q["evidence"]), "the question's own evidence is shown"
        assert len(passages) >= 2, "plus another question's evidence, so citing has a choice"


def _smoke(tmp_path, url, *extra):
    out = tmp_path / "smoke.json"
    code = evaluate.main(["llm-smoke", "--questions", str(QUESTIONS), "--llm-base-url", url, "--llm-model", LLM_MODEL,
                          "--out", str(out), *extra])
    return code, (json.loads(out.read_text()) if out.exists() else None)


def test_the_smoke_passes_on_a_healthy_engine_and_asks_for_logprobs(tmp_path):
    with LLMServer() as srv:
        code, rec = _smoke(tmp_path, srv.url)
        bodies = list(srv.bodies)
    assert code == 0 and rec["ok"] is True and len(rec["results"]) == 3 and rec["problems"] == []
    assert all(b["logprobs"] is True for b in bodies) and all({k: b[k] for k in NEUTRAL} == NEUTRAL for b in bodies)
    assert rec["llm_model"] == LLM_MODEL and rec["llm_base_url"] == srv.url and rec["label"] == llm.OPEN_WEIGHTS_LABEL
    assert rec["llm_revision"] == HF_SHAS[LLM_MODEL]
    assert all(r["finish_reason"] == "stop" and r["problems"] == [] and "[P" in r["answer"] for r in rec["results"])


@pytest.mark.parametrize("mode, problem", [("degenerate", "DEGENERATE"), ("nan", "LOGPROB_NOT_FINITE")])
def test_the_smoke_fails_on_degenerate_output_and_non_finite_logprobs(tmp_path, mode, problem):
    with LLMServer(mode) as srv:
        code, rec = _smoke(tmp_path, srv.url)
    assert code == 1 and rec["ok"] is False
    assert all(any(p.startswith(problem) for p in r["problems"]) for r in rec["results"]), rec


def test_the_smoke_fails_when_the_engine_is_unreachable(tmp_path):
    code, rec = _smoke(tmp_path, "http://127.0.0.1:9/v1")
    assert code == 1 and rec["ok"] is False and all(r["problems"][0].startswith("LLM_ERROR") for r in rec["results"])


@pytest.mark.parametrize("answer, finish, logprobs, problem", [
    ("", "stop", [-0.1], "EMPTY"),
    ("Secrets are stored unencrypted by default.", "stop", [-0.1], "NO_CITATION"),
    ("Secrets are stored unencrypted by default [P1].", "stop", None, "LOGPROBS_MISSING"),
    ("Secrets are stored unencrypted by default [P1].", "stop", [], "LOGPROBS_MISSING"),
    ("Secrets are stored unencrypted by default [P1].", "stop", [-0.1, math.inf], "LOGPROB_NOT_FINITE"),
    ("Secrets are stored unencrypted by default [P1].", "stop", [-0.1, -25.0], "LOGPROB_TOO_LOW"),
    ("Secrets are stored unencrypted by default [P1].", "length", [-0.1], "TRUNCATED"),
])
def test_each_smoke_check_on_its_own(answer, finish, logprobs, problem):
    problems = smoke.check_answer(answer, finish, logprobs, None)
    assert [p.split(":")[0] for p in problems] == [problem], problems
    assert smoke.check_answer("Secrets are stored unencrypted by default [P1].", "stop", [-0.1, -11.9], None) == []
    assert smoke.check_answer("", None, None, "request failed")[0] == "LLM_ERROR: request failed"


def test_the_smoke_refuses_a_hosted_endpoint(tmp_path):
    code, rec = _smoke(tmp_path, "https://integrate.api.nvidia.com/v1")
    assert code == 2 and rec is None


# ---------- findings 4 and 8: precision names, check records, pinned revisions ----------


def test_the_revisions_are_the_ones_reproduced_from_the_hf_api():
    assert backends.MODEL_REVISIONS == HF_SHAS
    assert (backends.LLM_MODEL, backends.EMBED_MODEL, backends.RERANK_MODEL) == (LLM_MODEL, EMBED_MODEL, RERANK_MODEL)


def test_every_backend_load_passes_the_pinned_revision():
    with fake_gpu_stack() as calls:
        e = backends.NemotronEmbedder(device="cpu")
        r = backends.NemotronReranker(device="cpu")
    assert e.revision == HF_SHAS[EMBED_MODEL] and r.revision == HF_SHAS[RERANK_MODEL]
    st = [c for c in calls if c["kind"] == "SentenceTransformer"]
    tok = [c for c in calls if c["kind"] == "AutoTokenizer"]
    mod = [c for c in calls if c["kind"] == "AutoModelForSequenceClassification"]
    assert [c["dtype"] for c in st] == ["float16", "float32"] and [c["dtype"] for c in mod] == ["float16", "float32"]
    assert len(tok) == 1
    assert all(c["revision"] == HF_SHAS[EMBED_MODEL] for c in st)
    assert all(c["revision"] == HF_SHAS[RERANK_MODEL] for c in tok + mod)


@pytest.mark.parametrize("bad", [None, "main", "113abe4", "G" * 40])
def test_a_backend_refuses_a_revision_that_is_not_a_commit(bad):
    with fake_gpu_stack(), pytest.raises(ValueError, match="40-hex"):
        backends.NemotronEmbedder(device="cpu", revision=bad)
    with fake_gpu_stack(), pytest.raises(ValueError, match="40-hex"):
        backends.NemotronReranker(device="cpu", revision=bad)


def test_precision_is_a_name_and_its_check_is_a_separate_record(monkeypatch):
    with fake_gpu_stack():
        e, r = backends.NemotronEmbedder(device="cpu"), backends.NemotronReranker(device="cpu")
    for m, minimum in ((e, backends.EMBED_MIN_COSINE), (r, backends.RERANK_MIN_PEARSON)):
        assert m.precision == "float16"
        assert set(m.precision_check) == set(backends.PRECISION_CHECK_KEYS)
        assert m.precision_check["used"] == "float16" and m.precision_check["fallback"] is False
        assert m.precision_check["minimum"] == minimum and m.precision_check["agreement"] >= minimum
    for flag, cls in (("nan-embed", backends.NemotronEmbedder), ("nan-rerank", backends.NemotronReranker)):
        monkeypatch.setenv("FAKE_FP16", flag)
        with fake_gpu_stack():
            m = cls(device="cpu")
        assert m.precision == "float32" and m.precision_check["fallback"] is True and m.precision_check["finite"] is False


def test_the_real_writer_records_precision_checks_and_revisions(tmp_path, monkeypatch):
    with LLMServer() as srv:
        code, out = _local(tmp_path, srv.url)
        monkeypatch.setenv("FAKE_FP16", "nan-rerank")
        code2, out2 = _local(tmp_path, srv.url, out=tmp_path / "fallback")
        code3, out3 = _local(tmp_path, srv.url, "--no-rerank", out=tmp_path / "norerank")
    assert code == code2 == code3 == 0
    cfg, fb, nr = (json.loads((o / "config.json").read_text()) for o in (out, out2, out3))
    assert cfg["embed_precision"] == cfg["rerank_precision"] == "float16"
    assert cfg["embed_precision_check"]["used"] == "float16" and cfg["rerank_precision_check"]["used"] == "float16"
    assert (cfg["embed_revision"], cfg["rerank_revision"], cfg["llm_revision"]) == \
        (HF_SHAS[EMBED_MODEL], HF_SHAS[RERANK_MODEL], HF_SHAS[LLM_MODEL])
    assert fb["rerank_precision"] == "float32" and fb["rerank_precision_check"]["fallback"] is True
    assert fb["embed_precision"] == "float16"
    assert nr["rerank_precision"] is None and nr["rerank_precision_check"] is None and nr["rerank_revision"] is None


def test_the_cli_refuses_a_revision_that_is_not_a_commit(tmp_path):
    with LLMServer() as srv, pytest.raises(SystemExit, match="40-hex"):
        _local(tmp_path, srv.url, "--llm-revision", "main")


def test_the_licences_in_the_run_outputs_are_the_data_card_ones():
    card = (ROOT / "DATA_CARD.md").read_text()
    rows = {r.split("|")[1].strip().split(" (")[0]: r.split("|")[3].strip()
            for r in card.split("## Models", 1)[1].split("\n## ", 1)[0].splitlines() if r.startswith("| ") and "/" in r}
    for model, licence in backends.MODEL_LICENCES.items():
        assert rows[model].startswith(licence), (model, rows[model], licence)
    assert set(backends.MODEL_LICENCES) == set(HF_SHAS)


def test_the_data_card_records_each_pinned_revision():
    card = (ROOT / "DATA_CARD.md").read_text()
    block = card.split("## Pinned model revisions", 1)[1].split("\n## ", 1)[0]
    for model, sha in HF_SHAS.items():
        assert re.search(rf"^\| {re.escape(model)} \| `{sha}` \|", block, re.MULTILINE), model


# ---------- finding 5: the repeatability verdict on integer counts, in <RUN>-prereg.json ----------


def _summary(counts: dict, n: int = 100, **kw) -> dict:
    base = dict.fromkeys(evaluate.RATE_FIELDS, 0)
    base.update(counts)
    s = {"config_id": "baseline", "label": llm.OPEN_WEIGHTS_LABEL, "simulated": False,
         "rubric_version": evaluate.RUBRIC_VERSION, "n_questions": n, "n_llm_errors": 0, "n_truncated": 0,
         "n_degenerate": 0, "n_bad_logprob": 0,
         "abstained": 0, "counts": base, **{k: v / n for k, v in base.items()}}
    s.update(kw)
    return s


def _three(r0, r1, nr=None, **kw):
    return {"r0": _summary(r0, **kw), "r1": _summary(r1, **kw), "norerank": _summary(nr or r0, **kw)}


def test_the_rerun_is_compared_on_counts_so_two_points_is_two_points():
    # In floats, a 2-point gap often comes out above 2 (0.90 vs 0.92 gives 2.0000000000000018): 69 of the 99
    # pairs a, a+2 out of 100 do. Comparing counts has no such edge.
    assert abs(0.90 - 0.92) * 100 > 2 and sum(abs(a / 100 - (a + 2) / 100) * 100 > 2 for a in range(99)) == 69
    for a in range(99):
        v = evaluate.prereg_verdict(_three({"correct": a, "grounded_correct": a + 2},
                                           {"correct": a + 2, "grounded_correct": a}), "n11-x")
        assert v["rerun"]["answer_correctness"] == {"diff": 2, "diff_pp": 2.0, "pass": True}, a
        assert v["rerun"]["grounded_correct"] == {"diff": 2, "diff_pp": 2.0, "pass": True}, a
    v = evaluate.prereg_verdict(_three({"correct": 81, "grounded_correct": 90}, {"correct": 84, "grounded_correct": 90}), "n11-x")
    assert v["rerun"]["answer_correctness"] == {"diff": 3, "diff_pp": 3.0, "pass": False} and v["rerun_pass"] is False


@pytest.mark.parametrize("correct, grounded, ok_c, ok_g", [(80, 0, True, False), (79, 0, False, False),
                                                           (90, 90, True, True), (89, 89, True, False),
                                                           (100, 100, True, True)])
def test_the_thresholds_are_counts_out_of_all_100_questions(correct, grounded, ok_c, ok_g):
    v = evaluate.prereg_verdict(_three({"correct": correct, "grounded_correct": grounded},
                                       {"correct": correct, "grounded_correct": grounded}), "n11-x")
    assert v["thresholds"] == {"answer_correctness_min_count": 80, "grounded_correct_min_count": 90,
                               "rerun_max_diff_count": 2, "n_questions": 100}
    assert v["baseline"] == {"answer_correctness_pass": ok_c, "grounded_correct_pass": ok_g}
    assert v["baseline_pass"] is (ok_c and ok_g) and v["prereg_pass"] is (ok_c and ok_g)


def test_the_verdict_holds_both_runs_the_diffs_the_flags_and_the_reranker_gain():
    r0 = {"correct": 85, "grounded_correct": 91, "citation_ok": 88, "evidence_match": 92, "evidence_retrieved": 95}
    nr = {"correct": 75, "grounded_correct": 80, "citation_ok": 70, "evidence_match": 81, "evidence_retrieved": 90}
    v = evaluate.prereg_verdict(_three(r0, dict(r0, correct=84), nr), "n11-x")
    assert v["run"] == "n11-x" and v["rubric_version"] == evaluate.RUBRIC_VERSION and "D-12" in v["reading"]
    assert v["runs"]["r0"]["counts"]["correct"] == 85 and v["runs"]["r1"]["counts"]["correct"] == 84
    assert set(v["runs"]) == {"r0", "r1"} and v["reranker_gain_unavailable"] is None
    assert v["reranker_gain_pp"] == {"answer_correctness": 10.0, "grounded_correct": 11.0, "citation_accuracy": 18.0,
                                     "exact_evidence_match": 11.0, "retrieval_hit_at_k": 5.0}
    assert v["rerun_pass"] is True and v["prereg_pass"] is True
    assert json.loads(json.dumps(v)) == v, "plain JSON"


@pytest.mark.parametrize("break_it, needle", [
    (lambda s: s.pop("r1"), "r1"),
    (lambda s: s["r0"].update(n_llm_errors=1), "LLM error"),
    (lambda s: s["r1"].update(n_degenerate=1), "degenerate"),
    (lambda s: s["r0"].update(n_bad_logprob=3), "log-probabilit"),
    (lambda s: s["r1"].update(simulated=True), "simulated"),
    (lambda s: s["r1"].update(n_questions=99), "n_questions"),
    (lambda s: s["r0"].update(rubric_version="vrag-evalkit-2"), "rubric"),
])
def test_the_verdict_is_never_computed_over_failed_runs(break_it, needle):
    s = _three({"correct": 90, "grounded_correct": 90}, {"correct": 90, "grounded_correct": 90})
    break_it(s)
    with pytest.raises(evaluate.VerdictError, match=needle):
        evaluate.prereg_verdict(s, "n11-x")


def test_d14_r0_is_judged_and_r1_only_has_to_agree_with_it():
    """D-14: r0 must clear the bars; r1 shows repeatability, within 2 questions of r0 on each prereg metric."""
    v = evaluate.prereg_verdict(_three({"correct": 95, "grounded_correct": 92}, {"correct": 93, "grounded_correct": 90}), "x")
    assert v["baseline_pass"] and v["rerun_pass"] and v["prereg_pass"]
    v = evaluate.prereg_verdict(_three({"correct": 95, "grounded_correct": 89}, {"correct": 95, "grounded_correct": 91}), "x")
    assert v["baseline_pass"] is False and v["rerun_pass"] is True and v["prereg_pass"] is False, "r1 clearing the bar does not help"
    v = evaluate.prereg_verdict(_three({"correct": 95, "grounded_correct": 93}, {"correct": 95, "grounded_correct": 90}), "x")
    assert v["baseline_pass"] is True and v["rerun_pass"] is False and v["prereg_pass"] is False, "the repeatability check fails"
    assert "answer_correctness_pass" not in json.dumps(v["runs"]), "r1 is not judged against the bars"


@pytest.mark.parametrize("break_it, why", [
    (lambda s: s.pop("norerank"), "no summary"),
    (lambda s: s["norerank"].update(n_llm_errors=2), "LLM error"),
    (lambda s: s["norerank"].update(n_bad_logprob=1), "log-probabilit"),
    (lambda s: s["norerank"].update(simulated=True), "simulated"),
    (lambda s: s["norerank"].update(n_questions=99), "n_questions"),
])
def test_a_failed_no_rerank_run_leaves_the_gain_unavailable_but_not_the_verdict(break_it, why):
    s = _three({"correct": 90, "grounded_correct": 90}, {"correct": 90, "grounded_correct": 90})
    break_it(s)
    v = evaluate.prereg_verdict(s, "x")
    assert v["reranker_gain_pp"] is None and why in v["reranker_gain_unavailable"]
    assert v["prereg_pass"] is True


def test_the_verdict_command_writes_the_prereg_file_and_refuses_a_missing_run(tmp_path, capsys):
    raw = tmp_path / "raw"
    for rep, s in _three({"correct": 81, "grounded_correct": 83}, {"correct": 83, "grounded_correct": 81}).items():
        (raw / f"n11-x-{rep}").mkdir(parents=True)
        (raw / f"n11-x-{rep}" / "summary.json").write_text(json.dumps(s))
    assert evaluate.main(["verdict", "--raw", str(raw), "--run", "n11-x"]) == 0
    v = json.loads((raw / "n11-x-prereg.json").read_text())
    assert v["rerun"]["answer_correctness"]["pass"] is True and "prereg FAIL" in capsys.readouterr().out
    (raw / "n11-x-prereg.json").unlink()
    (raw / "n11-x-norerank" / "summary.json").unlink()  # eval-norerank failed: the verdict is still written
    assert evaluate.main(["verdict", "--raw", str(raw), "--run", "n11-x"]) == 0
    assert json.loads((raw / "n11-x-prereg.json").read_text())["reranker_gain_pp"] is None
    (raw / "n11-x-prereg.json").unlink()
    (raw / "n11-x-r1" / "summary.json").unlink()
    assert evaluate.main(["verdict", "--raw", str(raw), "--run", "n11-x"]) == 1
    assert not (raw / "n11-x-prereg.json").exists()


def test_the_per_run_prereg_flags_use_counts():
    ok = {k: True for k in ("correct", "citation_ok", "evidence_match", "grounded_correct", "citation_check_ok",
                            "evidence_retrieved", "evidence_in_search")} | {"abstained": False, "error": None,
                                                                            "finish_reason": "stop"}
    turns = [dict(ok, grounded_correct=i < 90, correct=i < 80) for i in range(100)]
    s = evaluate.summarize(turns, CONFIG)
    assert s["counts"]["grounded_correct"] == 90 and s["counts"]["correct"] == 80
    assert s["prereg"]["grounded_correct_pass"] is True and s["prereg"]["answer_correctness_pass"] is True
    assert set(s["counts"]) == set(evaluate.RATE_FIELDS)


# ---------- records: the spec and the decisions say what the code does ----------


def test_the_spec_says_the_verdict_is_never_computed_over_runs_with_errors():
    spec = (ROOT / "specs" / "N1.1-text-rag" / "spec.md").read_text()
    section = spec.split("## Metrics on errors, timeouts and retries", 1)[1]
    for phrase in ("any LLM error fails the step", "never computed over runs that had errors",
                   f"{evaluate.MAX_CONSECUTIVE_LLM_ERRORS} consecutive LLM errors", "`finish_reason`", "`n_truncated`",
                   "`n_llm_errors`", "`counts`", "`n_degenerate`", "`n_bad_logprob`",
                   "keeps the answers already given"):
        assert phrase in section, phrase
    assert "errors are not paired between the baseline and the rerun, so a transient error" not in section


def test_the_owner_decision_on_the_prereg_reading_is_recorded():
    text = (ROOT / "docs" / "decisions.md").read_text()
    entry = text.split("## D-12:", 1)[1].split("\n## ", 1)[0]
    assert "**Decided by:** owner" in entry and "amends D-10" in entry
    assert "90% of all 100 questions" in entry and "implied by the 90% bar" in entry
    assert "counts against it" not in entry and "error" not in entry.lower(), "D-12 holds only what the owner chose"
    d14 = text.split("## D-14:", 1)[1].split("\n## ", 1)[0]
    assert "**Decided by:** owner" in d14 and "Judge r0; r1 within 2 (Recommended)" in d14
    assert "within 2 questions" in d14 and "the page says so" in d14
    d13 = text.split("## D-13:", 1)[1].split("\n## ", 1)[0]
    assert "D-14" in d13, "D-13 points at D-14"
    # Diff check: owner entries hold only the owner's choice; every builder reading is a builder note in D-13.
    for owner_entry in (entry, d14):
        for builder_words in ("because", "the two the prereg names", "answer correctness and grounded-correct",
                              "It does not say"):
            assert builder_words not in owner_entry, builder_words
    assert "Builder notes" in d13 and "-ln(151,936)" in d13 and "adds nothing beyond" in d13
    owner, _, builder = evaluate.PREREG_READING.partition("Builder reading (D-13):")
    assert builder and "the two the prereg names" not in owner and "answer correctness" in builder
    prereg = (ROOT / "docs" / "prereg.md").read_text()
    assert "grounded-correct (correct and citing a passage that contains the gold evidence) at least 90%" in prereg
