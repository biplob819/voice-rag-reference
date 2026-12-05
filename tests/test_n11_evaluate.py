"""N1.1 EvalKit-style scorer (D-5) and the question set."""
import json
from pathlib import Path

import pytest

from vrag import evaluate
from vrag.evaluate import QuestionSetError, answer_correct, load_questions, question_problems, summarize

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = Path(__file__).parent / "fixtures"
QUESTIONS = ROOT / "data" / "questions" / "k8s_text_v1.jsonl"


def test_key_fact_correctness():
    facts = [["Always"]]
    assert answer_correct("The default is Always [P1].", facts)
    assert answer_correct("the default is `always`", facts)
    assert not answer_correct("The default is OnFailure.", facts)
    assert answer_correct("It defaults to 6 [P1].", [["6", "six"]])
    assert answer_correct("Six retries.", [["6", "six"]])
    assert not answer_correct("It defaults to 16 [P1].", [["6", "six"]]), "numbers match on token boundaries"
    assert not answer_correct("Sixteen.", [["6", "six"]])
    two = [["30000-32767", "30000 to 32767"], ["--service-node-port-range"]]
    assert answer_correct("Set --service-node-port-range; default 30000-32767 [P2].", two)
    assert not answer_correct("Default 30000-32767 [P2].", two), "every key-fact group is required"
    assert not answer_correct("", facts)


def _turn(correct, citation_ok, gold_retrieved, abstained=False):
    return {"correct": correct, "citation_ok": citation_ok, "gold_retrieved": gold_retrieved,
            "abstained": abstained, "citation_check_ok": citation_ok or abstained, "gold_cited": citation_ok,
            "gold_in_search": gold_retrieved}


def test_summary_metrics():
    turns = [_turn(True, True, True), _turn(True, False, True), _turn(False, False, False),
             _turn(False, False, False, abstained=True)]
    s = summarize(turns, {"config_id": "c1", "label": "fake (simulated)", "simulated": True})
    assert s["n_questions"] == 4
    assert s["answer_correctness"] == pytest.approx(0.5)
    assert s["citation_accuracy"] == pytest.approx(0.25)
    assert s["retrieval_hit_at_k"] == pytest.approx(0.5)
    assert s["abstained"] == 1
    assert s["rubric_version"] == evaluate.RUBRIC_VERSION
    assert s["simulated"] is True and s["label"] == "fake (simulated)"
    with pytest.raises(ValueError):
        summarize([], {"config_id": "c1", "label": "x", "simulated": True})


def test_question_loader_rejects_bad_rows(tmp_path):
    good = [json.loads(ln) for ln in (FIXTURE / "questions.jsonl").read_text().splitlines()]
    assert question_problems(good) == []
    bad_cases = {
        "missing field": [{k: v for k, v in good[0].items() if k != "gold_quote"}],
        "duplicate id": [good[0], dict(good[1], id=good[0]["id"])],
        "provenance": [dict(good[0], provenance="scraped")],
        "fact not in quote": [dict(good[0], key_facts=[["Never"]])],
        "empty facts": [dict(good[0], key_facts=[])],
        "gold path outside sections": [dict(good[0], gold_path="reference/glossary/pod.md")],
        "gold path not markdown": [dict(good[0], gold_path="concepts/x.html")],
    }
    for name, rows in bad_cases.items():
        assert question_problems(rows), name
    path = tmp_path / "q.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in bad_cases["duplicate id"]) + "\n")
    with pytest.raises(QuestionSetError, match="duplicate"):
        load_questions(path)


def test_question_set_is_authored_grounded_and_sized():
    rows = load_questions(QUESTIONS)
    assert 30 <= len(rows) <= 50
    assert {r["provenance"] for r in rows} == {"authored for this repo"}
    assert len({r["gold_path"] for r in rows}) >= 25, "spread over many pages"
    assert {r["gold_path"].split("/")[0] for r in rows} == {"concepts", "tasks", "tutorials"}
    assert all(r["question"].endswith("?") for r in rows)


def test_verify_questions_against_a_snapshot(tmp_path):
    docs = FIXTURE / "k8s_docs"
    rows = load_questions(FIXTURE / "questions.jsonl")
    assert evaluate.verify_questions(rows, docs) == []
    changed = [dict(rows[0], gold_quote="If you leave the field out, the default restart policy is Never.",
                    key_facts=[["Never"]])]
    assert evaluate.verify_questions(changed, docs), "a quote that is not on the page"
    gone = [dict(rows[0], gold_path="concepts/missing.md")]
    assert evaluate.verify_questions(gone, docs), "a page that is not in the snapshot"
    wrapped = [dict(rows[2], gold_quote="range 31000-31999 unless you set one. Every node proxies that same port")]
    assert evaluate.verify_questions(wrapped, docs) == [], "quotes match across line wraps"
    ticks = [dict(rows[3], gold_quote="The timeoutSeconds field of a fixture probe defaults to 2 seconds.")]
    assert evaluate.verify_questions(ticks, docs) == [], "backticks are ignored on both sides"
