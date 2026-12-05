"""N1.1 contract: the text pipeline returns a checked, cited answer and the scorer reads it (fakes, offline)."""
import json
import subprocess
import sys
from pathlib import Path

from vrag.cite import split_sentences
from vrag.evaluate import TURN_FIELDS, load_questions, run_eval, summarize
from vrag.ingest import chunk_corpus
from vrag.llm import ExtractiveFakeLLM, ScriptedFakeLLM
from vrag.rag import TextRAG
from vrag.retrieve import HashingEmbedder, InMemoryStore, OverlapReranker, Retriever

FIXTURE = Path(__file__).parent / "fixtures"
CONFIG = {"config_id": "fake-baseline", "label": "fake (simulated)", "simulated": True}


def _rag(llm):
    chunks = chunk_corpus(FIXTURE / "k8s_docs")
    retriever = Retriever(chunks, HashingEmbedder(), InMemoryStore(), OverlapReranker(), k_search=8, k_final=4)
    retriever.index()
    return TextRAG(retriever, llm)


def test_text_rag_returns_checked_cited_answer_and_eval_scores():
    questions = load_questions(FIXTURE / "questions.jsonl")
    turns, spans = run_eval(questions, _rag(ExtractiveFakeLLM()), CONFIG)
    assert len(turns) == len(questions)
    for t in turns:
        assert set(TURN_FIELDS) <= set(t), set(TURN_FIELDS) - set(t)
        assert t["cited_ids"] and set(t["cited_ids"]) <= set(t["retrieved_ids"])
        assert t["citation_check_ok"] and t["citation_problems"] == []
        assert t["config_id"] == "fake-baseline" and t["transcript"] == t["question"] and t["wer"] is None
    summary = summarize(turns, CONFIG)
    assert summary["answer_correctness"] == 1.0
    assert summary["citation_accuracy"] == 1.0
    assert summary["retrieval_hit_at_k"] == 1.0
    stages = {(s["trace_id"], s["stage"]) for s in spans}
    for t in turns:
        assert {st for tid, st in stages if tid == t["trace_id"]} == {"embed", "search", "rerank", "llm", "cite"}
    assert all(s["dur_ms"] >= 0 and s["ok"] is True for s in spans)

    # An LLM that cites a passage it was not given, or makes a claim its citation does not support,
    # must be caught by the check and scored as a citation failure.
    for bad in ("The default restart policy is Always [P9].",
                "The default restart policy is Always, and Secrets are encrypted in etcd [P2]."):
        [turn], _ = run_eval(questions[:1], _rag(ScriptedFakeLLM(bad)), CONFIG)
        assert turn["citation_check_ok"] is False and turn["citation_ok"] is False, bad
        assert turn["correct"] is True, "correctness is scored on its own"
    # A faithful citation of the wrong page passes the check but is not citation-accurate.
    [turn], _ = run_eval(questions[:1], _rag(CiteFirstNonGold(questions[0]["gold_path"])), CONFIG)
    assert turn["citation_check_ok"] is True and turn["gold_cited"] is False
    assert turn["citation_ok"] is False, "citation accuracy also needs a cited chunk from the gold page"


class CiteFirstNonGold:
    """Copies the first sentence of the first passage that is not from the gold page, and cites it."""

    label = "fake (simulated)"

    def __init__(self, gold_path):
        self.gold_path = gold_path

    def complete(self, messages):
        blocks = messages[-1]["content"].split("\n\n[")
        for block in blocks:
            if "(source: " in block and f"(source: {self.gold_path}#" not in block:
                label = block.split("]", 1)[0].lstrip("[")
                first = split_sentences(block.split("\n", 2)[2])[0]
                return f"{first.rstrip('.')} [{label}]."
        raise AssertionError("every passage was from the gold page")


def test_eval_cli_runs_offline_with_the_fake_backend(tmp_path):
    out = tmp_path / "results" / "raw" / "fake-run"
    proc = subprocess.run(
        [sys.executable, "-m", "vrag.evaluate", "run", "--backend", "fake", "--docs", str(FIXTURE / "k8s_docs"),
         "--questions", str(FIXTURE / "questions.jsonl"), "--out", str(out), "--root", str(tmp_path)],
        capture_output=True, text=True, timeout=120, check=False)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    summary = json.loads((out / "summary.json").read_text())
    assert summary["simulated"] is True and summary["n_questions"] == 4
    assert summary["answer_correctness"] == 1.0
    config = json.loads((out / "config.json").read_text())
    assert config["backend"] == "fake" and config["label"] == "fake (simulated)"
    assert len((out / "turns.jsonl").read_text().splitlines()) == 4
    assert (out / "spans.jsonl").is_file()
