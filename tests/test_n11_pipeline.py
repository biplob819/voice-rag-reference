"""N1.1 contract: the text pipeline returns a checked, cited answer and the scorer reads it (fakes, offline)."""
import json
import re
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


def _rag(llm, known_ids=None):
    chunks = chunk_corpus(FIXTURE / "k8s_docs")
    retriever = Retriever(chunks, HashingEmbedder(), InMemoryStore(), OverlapReranker(), k_search=8, k_final=4)
    retriever.index()
    return TextRAG(retriever, llm, known_ids=known_ids)


class EchoCiteAll:
    """Echoes the question as its claim and cites every passage it was given."""

    label = "fake (simulated)"

    def complete(self, messages):
        user = messages[-1]["content"]
        labels = re.findall(r"^\[(P\d+)\] \(source:", user, re.MULTILINE)
        question = user.split("Question:", 1)[1].split("\n", 1)[0].strip().rstrip("?")
        return f"{question} {''.join(f'[{lab}]' for lab in labels)}."


class CiteFirstNonGold:
    """Copies the first sentence of the first passage that is not from the gold page, and cites it."""

    label = "fake (simulated)"

    def __init__(self, gold_path):
        self.gold_path = gold_path

    def complete(self, messages):
        for block in messages[-1]["content"].split("\n\n["):
            if "(source: " in block and f"(source: {self.gold_path}#" not in block:
                label = block.split("]", 1)[0].lstrip("[")
                first = split_sentences(block.split("\n", 2)[2])[0]
                return f"{first.rstrip('.')} [{label}]."
        raise AssertionError("every passage was from the gold page")


def test_text_rag_returns_checked_cited_answer_and_eval_scores():
    questions = load_questions(FIXTURE / "questions.jsonl")
    turns, spans = run_eval(questions, _rag(ExtractiveFakeLLM()), CONFIG)
    assert len(turns) == len(questions)
    for t in turns:
        assert set(TURN_FIELDS) <= set(t), set(TURN_FIELDS) - set(t)
        assert t["cited_ids"] and set(t["cited_ids"]) <= set(t["retrieved_ids"])
        assert t["citation_check_ok"] and t["citation_problems"] == [], t["citation_problems"]
        assert t["config_id"] == "fake-baseline" and t["transcript"] == t["question"] and t["wer"] is None
    summary = summarize(turns, CONFIG)
    assert summary["answer_correctness"] == 1.0
    assert summary["citation_accuracy"] == 1.0
    assert summary["retrieval_hit_at_k"] == 1.0
    stages = {(s["trace_id"], s["stage"]) for s in spans}
    for t in turns:
        assert {st for tid, st in stages if tid == t["trace_id"]} == {"embed", "search", "rerank", "llm", "cite"}
    assert all(s["dur_ms"] >= 0 and s["ok"] is True for s in spans)

    q1 = questions[:1]

    def one(llm, qs=q1, **kw):
        [turn], _ = run_eval(qs, _rag(llm, **kw), CONFIG)
        return turn

    # A passage the LLM was not given, or a claim with nothing to do with its passage: citation failures.
    for bad in ("It defaults to Always [P9].", "Secrets are encrypted in etcd [P1]."):
        turn = one(ScriptedFakeLLM(bad))
        assert turn["citation_check_ok"] is False and turn["citation_ok"] is False, bad
    assert one(ScriptedFakeLLM("It defaults to Always [P9]."))["correct"] is True, "correctness is scored on its own"
    # A wrong answer is wrong, and its citation does not support it.
    wrong = one(ScriptedFakeLLM("The fixture default restart policy is Never [P1]."))
    assert wrong["correct"] is False and wrong["citation_ok"] is False
    # A faithful citation of a passage without the evidence passes the check but is not citation-accurate.
    turn = one(CiteFirstNonGold(questions[0]["gold_path"]))
    assert turn["citation_check_ok"] is True and turn["evidence_cited"] is False and turn["citation_ok"] is False
    # An echo of the question, cited to one passage, fails the check as ECHO: the pipeline passes the question on.
    echo = one(ScriptedFakeLLM(questions[0]["question"].rstrip("?") + " [P1]."))
    assert echo["citation_check_ok"] is False and any(p.startswith("ECHO") for p in echo["citation_problems"]), echo
    # Echoing the question and citing everything scores zero on both metrics.
    echo, _ = run_eval(questions, _rag(EchoCiteAll()), CONFIG)
    assert summarize(echo, CONFIG)["answer_correctness"] == 0.0
    assert summarize(echo, CONFIG)["citation_accuracy"] == 0.0
    # The index the pipeline is given decides which chunk ids exist.
    good = one(ExtractiveFakeLLM())
    turn = one(ExtractiveFakeLLM(), known_ids={c for c in _rag(None).retriever.by_id if c not in good["cited_ids"]})
    assert turn["citation_check_ok"] is False and any("UNKNOWN_ID" in p for p in turn["citation_problems"])
    # Retrieval hit is judged on the evidence, so evidence that no passage holds is a miss.
    missing = [dict(questions[0], evidence=["a sentence that no fixture page contains anywhere at all"],
                    key_facts=["re:\\bnowhere at all\\b"])]
    assert one(ExtractiveFakeLLM(), qs=missing)["evidence_retrieved"] is False
    assert good["evidence_retrieved"] is True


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
