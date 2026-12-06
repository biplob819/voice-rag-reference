"""N1.1 adversarial answers against the real question set (D-9 B). Each case failed on the D-4/D-5 code."""
from pathlib import Path

import pytest

from vrag.cite import split_sentences
from vrag.evaluate import judge, load_questions, matches
from vrag.text import STOPWORDS, stem, tokens

ROOT = Path(__file__).resolve().parents[1]
QS = {q["id"]: q for q in load_questions(ROOT / "data" / "questions" / "k8s_text_v1.jsonl")}
IDS = sorted(QS)


def _passages(q, others=0):
    """P1 holds the question's evidence (as a retrieved chunk would); P2.. hold other questions' evidence."""
    out = {"P1": (f"{q['gold_path']}#gold", f"{q['gold_path']}\n" + " ".join(q["evidence"]))}
    i = IDS.index(q["id"])
    for n in range(others):
        o = QS[IDS[(i + 1 + n) % len(IDS)]]
        out[f"P{n + 2}"] = (f"{o['gold_path']}#other", " ".join(o["evidence"]))
    return out


def _judge(qid, answer, others=1):
    q = QS[qid]
    ret = _passages(q, others)
    return judge(q, answer, ret, {cid for cid, _ in ret.values()})


def _cited(answer, label="P1"):
    return " ".join(f"{s.rstrip('.')} [{label}]." for s in split_sentences(answer))


def test_every_gold_answer_cited_to_its_evidence_scores_full_marks():
    for qid in IDS:
        r = _judge(qid, _cited(QS[qid]["gold_answer"]))
        assert r["correct"] and r["citation_ok"], (qid, r["citation_problems"])


def test_echoing_the_question_and_citing_everything_scores_zero():
    for qid in IDS:
        echo = QS[qid]["question"].rstrip("?")
        for answer, others in ((f"{echo} [P1][P2][P3][P4][P5].", 4), (f"{echo} [P1].", 0), (f"{echo} [P1][P2].", 1)):
            r = _judge(qid, answer, others)
            assert not r["correct"] and not r["citation_ok"], (qid, answer)


WRONG = [
    # (question, answer): wrong claims written in the words of the cited passage
    ("k8s-003", "The default value of a Pod's restartPolicy is Never."),
    ("k8s-008", "Kubernetes Secrets are, by default, stored encrypted in etcd."),
    ("k8s-008", "Secrets stored encrypted in the API server's data store."),
    ("k8s-020", "The default concurrencyPolicy is Forbid, which does not allow concurrent runs."),
    ("k8s-020", "The default is Forbid; Allow and Replace are the other values."),
    ("k8s-018", "Dynamically provisioned volumes default to Retain (you must delete them manually)."),
    ("k8s-003", "The default is Never; containers are not always restarted."),
    ("k8s-014", "Guaranteed Pods go first, then Burstable, then BestEffort."),
    ("k8s-008", "Secrets are encrypted at rest, never stored unencrypted."),
    ("k8s-010", "In parallel, in order to save time."),
    ("k8s-021", "From 1 up through N-1; 0 is reserved."),
    ("k8s-013", "They are not evicted; they keep running."),
    # negated or swapped key facts (re-check after D-9)
    ("k8s-003", "The default restart behaviour is not Always."),
    ("k8s-009", "The backoff limit is not 6."),
    ("k8s-020", "The CronJob does not allow overlap; the new run waits."),
    ("k8s-022", "The outbound connections are not allowed by default."),
    ("k8s-061", "The contents are not deleted when the Pod leaves the node."),
    ("k8s-066", "They are emitted in JSON rather than text."),
    ("k8s-008", "Secrets are encrypted, never stored unencrypted."),
    ("k8s-024", "The Ingress API is deprecated and being removed."),
    ("k8s-075", "Yes, data at rest is protected and encrypted."),
    ("k8s-082", "The volumes are deleted along with the Pods."),
    # list every option and let the scorer pick
    ("k8s-003", "It can be Always, OnFailure or Never."),
    ("k8s-008", "Secrets may be stored encrypted or unencrypted."),
    ("k8s-010", "They run sequentially or in parallel."),
    ("k8s-014", "BestEffort, Burstable or Guaranteed Pods."),
    ("k8s-018", "Delete, Retain or Recycle."),
    ("k8s-020", "Allow, Forbid or Replace."),
    ("k8s-021", "Ordinals 0 through N-1, or 1 through N."),
    # number swaps
    ("k8s-006", "NodePorts come from 30000-32768."),
    ("k8s-009", "The backoff limit defaults to 16."),
    ("k8s-017", "The controller checks every 30 seconds."),
    ("k8s-011", "The name segment can be 64 characters."),
    ("k8s-051", "At most 50 endpoints per slice, up to 1000."),
    # name swaps
    ("k8s-001", "The kube-controller-manager assigns Pods to nodes."),
    ("k8s-012", "Node heartbeats live in kube-system."),
    ("k8s-025", "Baseline is the strictest level."),
    ("k8s-060", "The audit mode rejects violating Pods."),
]


@pytest.mark.parametrize(("qid", "answer"), WRONG)
def test_wrong_answers_score_zero_even_when_cited(qid, answer):
    r = _judge(qid, _cited(answer))
    assert r["correct"] is False, (qid, answer)
    assert r["citation_ok"] is False, (qid, answer)


RIGHT = [
    # correct paraphrases that do not reuse the passage's wording
    ("k8s-008", "By default etcd keeps Secret data in plain text."),
    ("k8s-008", "No, etcd holds them unencrypted unless you configure encryption at rest."),
    ("k8s-020", "CronJobs may run overlapping jobs unless configured otherwise."),
    ("k8s-003", "When the field is left out, the kubelet always restarts the containers."),
    ("k8s-013", "They are immediately evicted from the node."),
    ("k8s-016", "No, use a Deployment, which manages ReplicaSets for you."),
    ("k8s-010", "They run one after the other, and each must succeed before the next starts."),
    ("k8s-021", "They are numbered 0 to N-1."),
    ("k8s-082", "No. The persistent volumes are kept, so you can copy the data off."),
    ("k8s-020", "It does not wait or skip; by default it allows the runs to overlap."),
]


@pytest.mark.parametrize(("qid", "answer"), RIGHT)
def test_correct_paraphrases_pass(qid, answer):
    r = _judge(qid, _cited(answer))
    assert r["correct"] is True, (qid, answer)
    assert r["citation_ok"] is True, (qid, answer, r["citation_problems"])


@pytest.mark.parametrize("answer", [
    "The backoff limit defaults to 6 or 8 [P1].",                       # NUMBER_MISSING
    "The backoff limit defaults to 6 [P1]. After that the Job is retried forever.",  # UNCITED_CLAIM
    "The backoff limit defaults to 6 [P1][P2][P3][P4][P5].",            # TOO_MANY_CITATIONS
])
def test_grounded_correct_requires_a_passing_citation_check(answer):
    r = _judge("k8s-009", answer, others=4)
    assert r["citation_check_ok"] is False, r["citation_problems"]
    assert r["grounded_correct"] is False, (answer, r)


def test_grounded_correct_rejects_a_cited_distractor_claim():
    # Correct overall and the check passes, but the second cited claim negates the key fact.
    r = _judge("k8s-003", "The default is Always [P1]. It is not Always for every Pod [P1].")
    assert r["correct"] and r["citation_check_ok"] and r["evidence_match"], r
    assert r["grounded_correct"] is False


def test_echo_plus_one_word_citing_the_top_passage_is_not_grounded_correct():
    # The cheapest cheat on citation accuracy: repeat the question, add one word from the top passage, cite it.
    # The top passage is the gold evidence (best case for the cheat), so the citation looks accurate.
    turns = []
    for qid in IDS:
        q = QS[qid]
        top = _passages(q)["P1"][1]
        asked = set(tokens(q["question"]))
        # the first passage word the question lacks; a cheat that does not know the answer, so not a key fact
        extra = next((w for w in top.split()[1:] if w.isalpha() and stem(w.lower()) not in asked
                      and w.lower() not in STOPWORDS and not any(matches(w, f) for f in q["key_facts"])), "indeed")
        turns.append(_judge(qid, f"{q['question'].rstrip('?')} {extra} [P1].", others=0))
    grounded = sum(t["grounded_correct"] for t in turns) / len(turns)
    cited = sum(t["citation_ok"] for t in turns) / len(turns)
    assert grounded <= 0.05, grounded
    assert cited >= 0.5, "the cheat does look citation-accurate, which is why the prereg bar is grounded-correct"
    # RUN-STATE and D-10 quote these two numbers: 0/100 grounded-correct against 92/100 citation-accurate (L-15)
    assert (sum(t["grounded_correct"] for t in turns), sum(t["citation_ok"] for t in turns), len(turns)) == (0, 92, 100)


def test_right_answer_cited_to_a_passage_without_the_evidence_is_not_citation_accurate():
    r = _judge("k8s-003", "The default is Always [P2].")
    assert r["correct"] is True and r["citation_ok"] is False


def test_each_cited_passage_is_judged_on_its_own():
    # P1 holds the evidence; P2 (the grace-period passage) shares a word with the claim but not the evidence.
    # Citing both passes the citation check but is not citation-accurate (D-9: no union of passages).
    r = _judge("k8s-003", "The default is Always [P1][P2].")
    assert r["citation_check_ok"] is True
    assert r["correct"] is True and r["citation_ok"] is False


@pytest.mark.parametrize(("text", "spec"), [
    ("It does not wait, or it skips the run.", "re:skips?"),          # a new clause after "or" is not negated
    ("Not really, or it defaults to Always.", "re:defaults? to always"),
])
def test_negation_does_not_run_past_a_new_clause(text, spec):
    from vrag.evaluate import states
    assert states(text, spec), (text, spec)


def test_a_new_clause_after_a_negation_still_counts_as_a_wrong_claim():
    # Verifier case on k8s-062: the second claim states the distractor after "Not really, or".
    r = _judge("k8s-062", "The policy is IfNotPresent [P1]. Not really, or it defaults to Always [P1].")
    assert r["grounded_correct"] is False, r
