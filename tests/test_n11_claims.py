"""N1.1: lessons L-13, L-15 and L-16 (carried over from gpu-cluster-scheduler) applied to this repo.

L-13: what a decision or spec says is published or reported is found in the outputs.
L-15: numbers quoted in RUN-STATE or decisions are reproduced from committed data.
L-16: what every per-question metric does on an LLM error, a timeout or a retry is stated in the spec and tested.
"""
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import ClassVar

import pytest
from n11_fakes import LLMServer

from vrag import evaluate, llm
from vrag.ingest import chunk_corpus
from vrag.llm import LLMError, OpenAICompatClient
from vrag.rag import TextRAG
from vrag.retrieve import HashingEmbedder, InMemoryStore, OverlapReranker, Retriever

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).parent / "fixtures"
SPEC = ROOT / "specs" / "N1.1-text-rag" / "spec.md"
CONFIG = {"config_id": "c", "label": llm.OPEN_WEIGHTS_LABEL, "simulated": False}
OK_ANSWER = "The fixture default restart policy is Always [P1]."


def _rag(model):
    retriever = Retriever(chunk_corpus(FIXTURES / "k8s_docs"), HashingEmbedder(), InMemoryStore(), OverlapReranker(),
                          k_search=8, k_final=4)
    retriever.index()
    return TextRAG(retriever, model)


class _Server(BaseHTTPRequestHandler):
    hits: ClassVar[list[str]] = []

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        _Server.hits.append(self.path)
        if "/slow/" in self.path:
            time.sleep(0.6)
        code, payload = 200, {"choices": [{"message": {"content": OK_ANSWER}}]}
        if "/500/" in self.path:
            code, payload = 500, {"error": "overloaded"}
        if "/odd/" in self.path:
            payload = {"unexpected": True}
        data = json.dumps(payload).encode()
        try:
            self.send_response(code)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except OSError:  # the client gave up (timeout)
            pass

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    _Server.hits = []
    httpd = HTTPServer(("127.0.0.1", 0), _Server)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def _run_cli(tmp_path, *extra):
    out = tmp_path / "results" / "raw" / "run"
    code = evaluate.main(["run", "--docs", str(FIXTURES / "k8s_docs"), "--questions", str(FIXTURES / "questions.jsonl"),
                          "--out", str(out), "--root", str(tmp_path), *extra])
    return code, out


# ---------- L-13: what the decisions say is reported is in the written outputs ----------


def test_the_written_summary_reports_what_d5_and_d10_say_it_reports(tmp_path):
    code, out = _run_cli(tmp_path, "--backend", "fake")
    assert code == 0
    s = json.loads((out / "summary.json").read_text())
    # D-5: "every summary records the rubric version"; the summary "also reports hit at the first-stage search depth"
    assert s["rubric_version"] == "vrag-evalkit-3"
    assert 0.0 <= s["retrieval_hit_at_search_k"] <= 1.0 and s["retrieval_hit_at_search_k"] >= s["retrieval_hit_at_k"]
    # D-10: the scorer "reports three" next to correctness: citation accuracy, exact evidence match, grounded-correct
    for key in ("answer_correctness", "citation_accuracy", "exact_evidence_match", "grounded_correct",
                "citation_check_pass_rate", "retrieval_hit_at_k", "abstained", "n_questions", "label", "simulated"):
        assert key in s, key
    assert "prereg" not in s, "a simulated run is never compared with the owner's thresholds"


def test_the_written_config_records_the_precision_each_model_actually_used(tmp_path, monkeypatch):
    # D-9: "the precision used goes into config.json" (a real run reads it from the loaded model after the fp32 fallback)
    class Embed(HashingEmbedder):
        name, precision = "fake/embed", "float32"

        def __init__(self, *a, **k):
            super().__init__()

    class Rerank(OverlapReranker):
        name, precision = "fake/rerank", "float16"

        def __init__(self, *a, **k):
            super().__init__()

    from vrag import backends

    monkeypatch.setattr(backends, "NemotronEmbedder", Embed)
    monkeypatch.setattr(backends, "NemotronReranker", Rerank)
    monkeypatch.setattr(backends, "NumpyStore", InMemoryStore)
    with LLMServer() as srv:
        code, out = _run_cli(tmp_path, "--backend", "local", "--llm-model", "m", "--llm-base-url", srv.url)
        assert code == 0
        cfg = json.loads((out / "config.json").read_text())
        assert (cfg["embed_precision"], cfg["rerank_precision"]) == ("float32", "float16")
        assert (cfg["embed_model"], cfg["rerank_model"]) == ("fake/embed", "fake/rerank")
        code, _ = _run_cli(tmp_path, "--backend", "local", "--llm-model", "m", "--llm-base-url", srv.url,
                           "--no-rerank", "--out", str(tmp_path / "nr"))
    assert code == 0
    cfg = json.loads((tmp_path / "nr" / "config.json").read_text())
    assert cfg["rerank_model"] is None and cfg["rerank_precision"] is None and cfg["embed_precision"] == "float32"
    for key in ("git_sha", "corpus_commit", "questions_sha256", "seed", "llm_model", "llm_base_url", "k_final"):
        assert key in cfg, key


def test_a_real_run_summary_carries_the_prereg_comparison():
    turns = [{"correct": True, "citation_ok": True, "evidence_match": True, "grounded_correct": True,
              "citation_check_ok": True, "evidence_retrieved": True, "evidence_in_search": True, "abstained": False}] * 10
    s = evaluate.summarize(turns, {"config_id": "c", "label": "l", "simulated": False})
    assert s["prereg"] == {"answer_correctness_min": 0.8, "grounded_correct_min": 0.9,
                           "answer_correctness_pass": True, "grounded_correct_pass": True}
    worse = [dict(t, grounded_correct=False) for t in turns[:2]] + turns[2:]
    assert evaluate.summarize(worse, {"config_id": "c", "label": "l", "simulated": False})["prereg"]["grounded_correct_pass"] is False


# ---------- L-15: numbers in RUN-STATE and the decisions, reproduced from committed data ----------


def test_the_question_spread_quoted_in_run_state_is_what_the_file_holds():
    rows = [json.loads(ln) for ln in (ROOT / "data" / "questions" / "k8s_text_v1.jsonl").read_text().splitlines()]
    assert len(rows) == 100
    assert len({r["gold_path"] for r in rows}) == 96, "RUN-STATE: 100 questions over 96 pages"
    assert len({"/".join(r["gold_path"].split("/")[:2]) for r in rows}) == 31, "RUN-STATE: and 31 topic folders"
    state = (ROOT / "specs" / "N1.1-text-rag" / "RUN-STATE.md").read_text()
    assert "over 96 pages and 31 topic folders" in state


# ---------- L-16: errors, timeouts and retries ----------


def test_the_spec_states_what_every_metric_does_on_an_error():
    section = SPEC.read_text().split("## Metrics on errors, timeouts and retries", 1)[1]
    s = evaluate.summarize([{k: False for k in ("correct", "citation_ok", "evidence_match", "grounded_correct",
                                                "citation_check_ok", "evidence_retrieved", "evidence_in_search",
                                                "abstained")}], CONFIG)
    metrics = [k for k in s if k not in ("config_id", "label", "simulated", "rubric_version", "n_questions", "prereg")]
    for k in metrics:
        assert f"`{k}`" in section, f"the spec does not say what {k} does on an LLM error"
    for word in ("no retry", "120-second timeout", "never dropped", "`LLM_ERROR`", "`ok: false`"):
        assert word in section, word


def test_an_llm_error_is_a_failed_turn_with_every_stage_still_recorded():
    class Boom:
        label = "x"

        def complete(self, messages):
            raise LLMError("request to http://x failed: timed out")

    q = evaluate.load_questions(FIXTURES / "questions.jsonl")[0]
    turns, spans = evaluate.run_eval([q], _rag(Boom()), CONFIG)
    t = turns[0]
    assert t["answer"] == "" and t["error"] == "request to http://x failed: timed out"
    assert [t[k] for k in ("correct", "citation_ok", "evidence_match", "grounded_correct", "citation_check_ok", "abstained")] \
        == [False] * 6
    assert any(p.startswith("LLM_ERROR:") for p in t["citation_problems"]) and any(p.startswith("EMPTY") for p in t["citation_problems"])
    assert t["evidence_retrieved"] is True, "retrieval ran before the LLM call, so it still counts"
    assert {s["stage"]: s["ok"] for s in spans} == {"embed": True, "search": True, "rerank": True, "llm": False, "cite": True}


def test_errored_turns_stay_in_every_denominator():
    questions = evaluate.load_questions(FIXTURES / "questions.jsonl")
    n = len(questions)
    assert n >= 4

    class Flaky:
        label = "x"
        calls = 0

        def complete(self, messages):
            Flaky.calls += 1
            if Flaky.calls % 2 == 0:
                raise LLMError("HTTP 500 from http://x/v1/chat/completions: overloaded")
            return OK_ANSWER

    turns, _ = evaluate.run_eval(questions, _rag(Flaky()), CONFIG)
    errored = sum(1 for t in turns if t["error"])
    assert errored == n // 2
    s = evaluate.summarize(turns, CONFIG)
    assert s["n_questions"] == n
    assert s["abstained"] == 0, "an error is not an abstention"
    assert s["answer_correctness"] == sum(t["correct"] for t in turns) / n <= (n - errored) / n
    assert s["citation_check_pass_rate"] <= (n - errored) / n
    clean = [t for t in turns if not t["error"]]
    assert errored and s["retrieval_hit_at_k"] == sum(t["evidence_retrieved"] for t in turns) / n
    assert len(clean) + errored == n


def test_only_llm_errors_become_failed_turns_other_exceptions_stop_the_run():
    class Bug:
        label = "x"

        def complete(self, messages):
            raise ValueError("a bug, not an LLM failure")

    with pytest.raises(ValueError, match="a bug"):
        _rag(Bug()).answer("Which policy is the default?")


def test_a_timeout_an_http_error_and_a_bad_body_are_llm_errors_and_never_retried(server):
    messages = [{"role": "user", "content": "q"}]
    slow = OpenAICompatClient(f"{server}/slow/v1", "m", timeout=0.2)
    with pytest.raises(LLMError, match="failed"):
        slow.complete(messages)
    assert OpenAICompatClient(f"{server}/ok/v1", "m").timeout == 120.0, "the default timeout the spec states"
    with pytest.raises(LLMError, match="HTTP 500"):
        OpenAICompatClient(f"{server}/500/v1", "m").complete(messages)
    with pytest.raises(LLMError, match="unexpected response"):
        OpenAICompatClient(f"{server}/odd/v1", "m").complete(messages)
    time.sleep(0.8)  # long enough for a retry of the slow call to show up
    assert [h.split("/")[1] for h in _Server.hits] == ["slow", "500", "odd"], "one request per failed call"


def test_a_run_where_every_llm_call_fails_stops_early_and_writes_no_summary(tmp_path):
    # Changed on purpose at pre-run review 1 (D-13): this used to exit 0 and write a scored run. Since the re-review
    # the turns stream to disk, so the 3 errored turns that stopped it are kept; there is still no summary.
    code, out = _run_cli(tmp_path, "--backend", "local", "--retrieval", "fake", "--llm-model", "m",
                         "--llm-base-url", "http://127.0.0.1:9/v1")  # nothing listens on port 9
    assert code == evaluate.EXIT_LLM_DOWN and not (out / "summary.json").exists()
    assert len((out / "turns.jsonl").read_text().splitlines()) == 3 and (out / "config.json").exists()


def test_with_no_early_stop_a_run_where_every_llm_call_fails_still_writes_complete_results(tmp_path):
    code, out = _run_cli(tmp_path, "--backend", "local", "--retrieval", "fake", "--llm-model", "m",
                         "--llm-base-url", "http://127.0.0.1:9/v1", "--max-consecutive-llm-errors", "0")
    assert code == evaluate.EXIT_LLM_ERRORS
    turns = [json.loads(ln) for ln in (out / "turns.jsonl").read_text().splitlines()]
    s = json.loads((out / "summary.json").read_text())
    assert len(turns) == s["n_questions"] == 4 and all(t["error"] and t["answer"] == "" for t in turns)
    assert s["answer_correctness"] == s["grounded_correct"] == s["citation_accuracy"] == 0.0
    assert s["simulated"] is True and s["label"] == llm.OPEN_WEIGHTS_LABEL  # fake retrieval: the run is simulated
    assert re.search(r"request to http://127\.0\.0\.1:9/v1/chat/completions failed", turns[0]["error"])
