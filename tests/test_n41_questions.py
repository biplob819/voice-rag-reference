"""N4.1: the trigger set (data/questions/k8s_agent_v1.jsonl): N1.1's rules on every row and across the union with the
100 (D-9), plus the step's own fields. One refusal case per rule (L-11). The snapshot checks skip, shown as skipped,
when the pinned snapshot is not on this machine."""
import json
from pathlib import Path

import pytest

from vrag import agent_eval
from vrag.evaluate import answer_correct, load_questions

ROOT = Path(__file__).resolve().parents[1]
FX = Path(__file__).parent / "fixtures"
SNAPSHOT = ROOT / "data" / "corpus" / "k8s" / "content" / "en" / "docs"
REAL = [json.loads(x) for x in (ROOT / agent_eval.TRIGGER_REL).read_text().splitlines() if x.strip()]
BASE = load_questions(ROOT / agent_eval.TEXT_REL)
FIXTURE_ROWS = [json.loads(x) for x in (FX / "agent_questions.jsonl").read_text().splitlines()]
FIXTURE_BASE = load_questions(FX / "questions.jsonl")


def test_the_real_trigger_set_passes_every_rule():
    assert agent_eval.trigger_problems(REAL, BASE) == []
    ids = [r["id"] for r in REAL]
    assert len(ids) == len(set(ids)) and all(i.startswith(("k8s-a", "k8s-l")) for i in ids)
    clar = [r for r in REAL if r["expected_action"] == "clarify"]
    look = [r for r in REAL if r["expected_action"] == "lookup"]
    assert len(clar) >= 12 and len(look) >= 6, "the spec's trigger set"
    assert all(r["provenance"] == "authored for this repo" and r["evidence_licence"] == "CC-BY-4.0" for r in REAL)


def test_the_spec_and_run_state_quote_the_trigger_sets_size():
    n_c = sum(r["expected_action"] == "clarify" for r in REAL)
    n_l = sum(r["expected_action"] == "lookup" for r in REAL)
    for rel in ("specs/N4.1-agent-step/RUN-STATE.md", "DATA_CARD.md"):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert f"{len(REAL)} questions ({n_c} clarify, {n_l} lookup)" in text, rel


def test_every_quote_is_in_the_pinned_snapshot():
    if not SNAPSHOT.is_dir():
        pytest.skip("the pinned snapshot is not on this machine (python -m vrag.corpus snapshot)")
    assert agent_eval.verify_trigger(REAL, SNAPSHOT) == []


def test_the_fixture_rows_pass_against_the_fixture_docs():
    assert agent_eval.trigger_problems(FIXTURE_ROWS, FIXTURE_BASE) == []
    assert agent_eval.verify_trigger(FIXTURE_ROWS, FX / "k8s_docs") == []


def _clar(**edit):
    return [dict(FIXTURE_ROWS[0], **edit), FIXTURE_ROWS[1]]


def _look(**edit):
    return [FIXTURE_ROWS[0], dict(FIXTURE_ROWS[1], **edit)]


@pytest.mark.parametrize("rows, needle", [
    (_clar(expected_action="answer"), "expected_action must be clarify or lookup"),
    (_clar(clarify_reply=""), "clarify_reply must be 1 to 25 words"),
    (_clar(clarify_reply=" ".join(["word"] * 26)), "clarify_reply must be 1 to 25 words"),
    (_clar(clarify_reply="I mean the 45 seconds a Pod gets."), "is in the clarify_reply"),
    (_clar(clarify_reply="it gets a grace period before the kubelet sends KILL"), "copies its evidence"),
    (_clar(alt_evidence=[]), "alt_path and alt_evidence are required"),
    (_clar(alt_path=""), "alt_path and alt_evidence are required"),
    (_clar(distractors=["re:\\b99 seconds\\b"]), "no distractor matches the other reading's evidence"),
    (_look(lookup_page="tasks/configure-pod-container/other"), "lookup_page must be gold_path without .md"),
    (_look(question="How often does the kubelet run the liveness check, on that page?"), "must name the page path"),
    (_look(question=FIXTURE_ROWS[1]["question"] + " 7 seconds?"), "is in the question itself"),
    ([FIXTURE_ROWS[0], dict(FIXTURE_ROWS[1], id="fx-a01")], "duplicate id"),
    ([FIXTURE_ROWS[0], dict(FIXTURE_ROWS[1], id="fx-01")], "duplicate id"),
    (_clar(question=FIXTURE_BASE[1]["question"]), "duplicate questions"),
])
def test_each_rule_refuses_its_own_case(rows, needle):
    problems = agent_eval.trigger_problems(rows, FIXTURE_BASE)
    assert any(needle in p for p in problems), problems


def test_the_alt_evidence_must_be_in_the_docs():
    rows = _clar(alt_evidence=["The timeoutSeconds field of a fixture probe defaults to 3 seconds."])
    assert any("alt_evidence is not in one chunk" in p for p in agent_eval.verify_trigger(rows, FX / "k8s_docs"))


def test_a_trigger_row_whose_text_answers_an_original_question_is_a_leak():
    leak = dict(FIXTURE_ROWS[1], question="On the page tasks/configure-pod-container/configure-probes, is the default "
                                          "timeout of 2 seconds ever too short?")
    problems = agent_eval.trigger_problems([FIXTURE_ROWS[0], leak], FIXTURE_BASE)
    assert any("leaks the answer to fx-04" in p for p in problems), problems


# ---------- D-31: the owner's "Fix both (Recommended)" for a09 and a15 ----------


def _row(qid):
    return next(r for r in REAL if r["id"] == qid)


def test_no_two_trigger_rows_share_a_key_fact():
    seen = {}
    for r in REAL:
        for f in r["key_facts"]:
            assert f not in seen, f"{r['id']} and {seen[f]} share the key fact {f!r}"
            seen[f] = r["id"]
    assert _row("k8s-a09")["key_facts"] != _row("k8s-a04")["key_facts"]


def test_a09_asks_about_a_jobs_retries_and_its_other_reading_is_the_probe():
    a09 = _row("k8s-a09")
    assert a09["gold_path"] == "concepts/workloads/controllers/job.md"
    assert a09["alt_path"] == "concepts/workloads/pods/probes.md"
    assert answer_correct("A Job retries until 6 Pods have failed (backoffLimit).", a09["key_facts"], a09["distractors"])
    assert not answer_correct("It gives up after 3 failures.", a09["key_facts"], a09["distractors"])


@pytest.mark.parametrize("answer, ok", [
    # a correct answer may quote the gold chunk's back-off cap (pre-run review of d7b68d4)
    ("The backoffLimit defaults to 6; failed Pods are recreated with a back-off delay capped at ten minutes [P1].", True),
    ("6 retries, with an exponential back-off delay (10s, 20s, 40s ...) capped at ten minutes [P1].", True),
    ("It gives up after 10 retries [P1].", False),
    ("A Job stops after five failures [P1].", False),
    ("The backoffLimit is 1 [P1].", False),
    ("It gives up after three failures [P1].", False),
])
def test_a09s_distractors_are_numbers_of_retries_not_any_number(answer, ok):
    a09 = _row("k8s-a09")
    assert answer_correct(answer, a09["key_facts"], a09["distractors"]) is ok


@pytest.mark.parametrize("answer, ok", [
    ("The pods are not allowed egress traffic [P1].", True),
    ("It does not allow any egress traffic from the selected pods [P1].", True),
    ("It blocks all egress traffic from those pods [P1].", True),
    ("It does not block egress traffic [P1].", False),
    ("It blocks all ingress traffic to those pods [P1].", False),
    # the pre-run review of d7b68d4: three wrong answers the bare `egress` key credited, one right answer it failed
    ("Egress traffic is allowed; only incoming connections are blocked.", False),
    ("The default deny egress policy blocks incoming connections to the pods.", False),
    ("It does not allow ingress traffic; egress is allowed.", False),
    ("It doesn't allow egress traffic [P1].", True),
    ("Egress traffic from the pods is not allowed [P1].", True),
    ("Egress is permitted [P1].", False),
])
def test_a15_credits_a_correct_negated_answer_under_d10(answer, ok):
    a15 = _row("k8s-a15")
    assert answer_correct(answer, a15["key_facts"], a15["distractors"]) is ok
