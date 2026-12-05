"""N1.1 EvalKit-style scorer (D-5 as amended by D-9) and the question set."""
import json
from pathlib import Path

import pytest

from vrag import evaluate
from vrag.evaluate import QuestionSetError, answer_correct, load_questions, question_problems, summarize

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = Path(__file__).parent / "fixtures"
QUESTIONS = ROOT / "data" / "questions" / "k8s_text_v1.jsonl"


def test_key_facts_and_distractors_decide_correctness():
    facts, wrong = ["re:\\balways\\b"], ["re:\\bnever\\b", "re:\\bonfailure\\b"]
    assert answer_correct("The default is Always [P1].", facts, wrong)
    assert answer_correct("the default is `always`", facts, wrong)
    assert not answer_correct("The default is OnFailure.", facts, wrong)
    assert not answer_correct("Always, OnFailure or Never.", facts, wrong), "listing every option is wrong"
    assert not answer_correct("Containers are not always restarted; the default is Never.", facts, wrong)
    six = ["re:\\b(6|six)\\b"]
    assert answer_correct("It defaults to 6 [P1].", six) and answer_correct("Six retries.", six)
    assert not answer_correct("It defaults to 16 [P1].", six), "numbers match on word boundaries"
    assert not answer_correct("16, not 6.", six, ["re:\\b(?!6\\b)\\d+\\b"]), "a swapped number is a distractor"
    two = ["30000-32767", "--service-node-port-range"]
    assert answer_correct("Set --service-node-port-range; default 30000-32767 [P2].", two)
    assert not answer_correct("Default 30000-32767 [P2].", two), "every key fact is required"
    assert not answer_correct("", facts)


def _turn(correct, citation_ok, retrieved, abstained=False, evidence_match=None):
    match = citation_ok if evidence_match is None else evidence_match
    return {"correct": correct, "citation_ok": citation_ok, "evidence_retrieved": retrieved,
            "abstained": abstained, "citation_check_ok": citation_ok or abstained, "evidence_cited": citation_ok,
            "evidence_in_search": retrieved, "evidence_match": match, "grounded_correct": correct and match}


def test_summary_metrics():
    turns = [_turn(True, True, True), _turn(True, False, True, evidence_match=True), _turn(False, False, False),
             _turn(False, False, False, abstained=True), _turn(True, False, True, evidence_match=False)]
    s = summarize(turns, {"config_id": "c1", "label": "fake (simulated)", "simulated": True})
    assert s["n_questions"] == 5
    assert s["answer_correctness"] == pytest.approx(0.6)
    assert s["citation_accuracy"] == pytest.approx(0.2)
    assert s["exact_evidence_match"] == pytest.approx(0.4)
    assert s["grounded_correct"] == pytest.approx(0.4)
    assert s["retrieval_hit_at_k"] == pytest.approx(0.6)
    assert s["abstained"] == 1
    assert s["rubric_version"] == evaluate.RUBRIC_VERSION == "vrag-evalkit-3"
    assert s["simulated"] is True and "prereg" not in s
    real = summarize(turns, {"config_id": "c1", "label": "open weights, self-run", "simulated": False})
    # The owner's prereg (D-10): the 90% bar is judged on grounded-correct, not on citation accuracy.
    assert real["prereg"] == {"answer_correctness_min": 0.8, "grounded_correct_min": 0.9,
                              "answer_correctness_pass": False, "grounded_correct_pass": False}
    with pytest.raises(ValueError):
        summarize([], {"config_id": "c1", "label": "x", "simulated": True})


def test_grounded_correct_needs_a_correct_answer_citing_the_exact_evidence():
    q = load_questions(FIXTURE / "questions.jsonl")[0]
    gold = (q["gold_path"] + "#a", "Title\n" + q["evidence"][0])
    other = ("concepts/x.md#b", "The fixture default restart policy has a value of Always for every Pod.")
    known = {gold[0], other[0]}
    ok = evaluate.judge(q, "The default is Always [P1].", {"P1": gold}, known)
    assert ok["correct"] and ok["evidence_match"] and ok["grounded_correct"]
    # Correct, and the cited passage holds the key facts, but not the gold evidence: not grounded-correct.
    loose = evaluate.judge(q, "The default is Always [P1].", {"P1": other}, known)
    assert loose["correct"] and loose["citation_ok"] and not loose["evidence_match"] and not loose["grounded_correct"]
    wrong = evaluate.judge(q, "The default is Never [P1].", {"P1": gold}, known)
    assert wrong["evidence_match"] and not wrong["grounded_correct"]


def test_entries_with_regex_syntax_must_carry_the_re_prefix():
    g = _fixture_rows()[0]
    for field in ("key_facts", "distractors"):
        for spec in (r"(?<!not )\bnever\b", r"\bnever\b", "never|onfailure", "never (ever)"):
            problems = question_problems([dict(g, **{field: [spec] + g[field][1:]})])
            assert any("re:" in p for p in problems), (field, spec, problems)
    assert question_problems([dict(g, distractors=["30 seconds", "kube-system", "/dev/termination-log"])]) == []


def _negated_variants(answer, spec):
    """Every match of a key fact in the answer, negated ('not X') or swapped out ('something else rather than X')."""
    pat = evaluate._pattern(spec)
    text = evaluate.normalize(answer)
    spans = [m.span() for m in pat.finditer(text)]
    assert spans, (spec, answer)
    for neg in ("not ", "never ", "something else rather than ", "something else instead of "):
        out = text
        for start, _ in reversed(spans):
            out = out[:start] + neg + out[start:]
        yield out


def test_negated_key_facts_are_rejected_for_every_question():
    passed = []
    for q in load_questions(QUESTIONS):
        for fact in q["key_facts"]:
            for variant in _negated_variants(q["gold_answer"], fact):
                if answer_correct(variant, q["key_facts"], q["distractors"]):
                    passed.append((q["id"], variant))
    assert passed == []


def _fixture_rows():
    return [json.loads(ln) for ln in (FIXTURE / "questions.jsonl").read_text().splitlines()]


def test_question_loader_rejects_bad_rows(tmp_path):
    good = _fixture_rows()
    assert question_problems(good) == []
    g = good[0]
    bad_cases = {
        "missing field": [{k: v for k, v in g.items() if k != "evidence"}],
        "duplicate id": [g, dict(good[1], id=g["id"])],
        "provenance": [dict(g, provenance="scraped")],
        "licence": [dict(g, evidence_licence="unknown")],
        "source url": [dict(g, evidence_source="https://example.com/")],
        "fact not in evidence": [dict(g, key_facts=["re:\\bnever ever\\b"], gold_answer="never ever")],
        "single-word phrase fact": [dict(g, key_facts=["Always"])],
        "too many facts": [dict(g, key_facts=["re:a", "re:l", "re:w", "re:y"])],
        "no distractors": [dict(g, distractors=[])],
        "bad regex": [dict(g, key_facts=["re:(always"])],
        "gold answer states a distractor": [dict(g, gold_answer="Always or Never.")],
        "fact in the question (echo passes)": [dict(g, question="Should I expect Always here?")],
        "question copies its evidence": [dict(g, question="If you leave the field out, what is the fixture default?")],
        "short evidence": [dict(g, evidence=["is Always"])],
        "gold path outside sections": [dict(g, gold_path="reference/glossary/pod.md")],
        "near-duplicate questions": [g, dict(g, id="fx-99", question=g["question"].replace("ends up", "winds up"))],
        "one question leaks another's answer": [g, dict(good[1], question=good[1]["question"] + " Is it Always?")],
    }
    expected = {"missing field": "missing", "duplicate id": "duplicate id", "provenance": "provenance",
                "licence": "evidence_licence", "source url": "evidence_source", "fact not in evidence": "not in its evidence",
                "single-word phrase fact": "multi-word", "too many facts": "at most", "no distractors": "distractors",
                "bad regex": "bad regex", "gold answer states a distractor": "gold_answer",
                "fact in the question (echo passes)": "echo would pass", "question copies its evidence": "copies",
                "short evidence": "4 words", "gold path outside sections": "gold_path",
                "near-duplicate questions": "duplicate questions", "one question leaks another's answer": "leaks"}
    for name, rows in bad_cases.items():
        problems = question_problems(rows)
        assert any(expected[name] in p for p in problems), (name, problems)
    path = tmp_path / "q.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in bad_cases["duplicate id"]) + "\n")
    with pytest.raises(QuestionSetError, match="duplicate"):
        load_questions(path)


def test_question_set_is_authored_grounded_spread_and_sized():
    rows = load_questions(QUESTIONS)  # also runs every per-row and pairwise check above
    assert len(rows) == 100, "the owner's size for the measured baseline (D-8)"
    assert {r["provenance"] for r in rows} == {"authored for this repo"}
    assert {r["evidence_licence"] for r in rows} == {"CC-BY-4.0"}
    pages = {r["gold_path"] for r in rows}
    assert len(pages) >= 80, "spread over many pages"
    topics = {"/".join(r["gold_path"].split("/")[:2]) for r in rows}
    assert len(topics) >= 20, "spread over many topics"
    assert {r["gold_path"].split("/")[0] for r in rows} == {"concepts", "tasks", "tutorials"}
    assert max(sum(r["gold_path"] == p for r in rows) for p in pages) <= 2, "no page dominates"
    assert all(r["question"].endswith("?") for r in rows)


def test_verify_questions_against_a_snapshot():
    docs = FIXTURE / "k8s_docs"
    rows = load_questions(FIXTURE / "questions.jsonl")
    assert evaluate.verify_questions(rows, docs) == []
    changed = [dict(rows[0], evidence=["If you leave the field out, the fixture default restart policy is Never."])]
    assert evaluate.verify_questions(changed, docs), "a span that is not on the page"
    gone = [dict(rows[0], gold_path="concepts/missing.md")]
    assert evaluate.verify_questions(gone, docs), "a page that is not in the snapshot"
    wrapped = [dict(rows[2], evidence=["31000-31999 unless you set one. Every node proxies that same port"])]
    assert evaluate.verify_questions(wrapped, docs) == [], "spans match across line wraps"
    ticks = [dict(rows[3], evidence=["The timeoutSeconds field of a fixture probe defaults to 2 seconds."])]
    assert evaluate.verify_questions(ticks, docs) == [], "backticks are ignored on both sides"
    across = [dict(rows[0], evidence=["default restart policy is Always. ## Termination When a fixture Pod is deleted"])]
    problems = evaluate.verify_questions(across, docs)
    assert len(problems) == 1 and "chunk boundary" in problems[0], problems


def test_abstention_is_never_correct_or_citation_accurate():
    from vrag.cite import ABSTAIN

    q = dict(_fixture_rows()[0], key_facts=["re:do not answer"], distractors=["re:\\bnever\\b"])
    r = evaluate.judge(q, ABSTAIN, {"P1": ("a#b", ABSTAIN)}, {"a#b"})
    assert r["abstained"] is True and r["correct"] is False and r["citation_ok"] is False
