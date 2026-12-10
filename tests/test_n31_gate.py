"""N3.1 logical: per-sentence speaking (D-27). A claim is spoken only after its own citation check passes; the first
claim that fails stops the speech. The gate applies vrag.cite's rules claim by claim, so its pass or fail is always the
whole-answer check's, and what it spoke is always a prefix of the whole answer's claims. Nothing here is a result."""
import random

import pytest
from vrag.speak import SentenceGate

from vrag import cite
from vrag.cite import ABSTAIN, check_citations, split_claims

PASSAGES = {
    "P1": ("concepts/workloads/pods.md#restart", ("The default restartPolicy of a Pod is Always, and the kubelet "
           "restarts its containers with an exponential back-off delay.")),
    "P2": ("concepts/services/service.md#nodeport", ("A NodePort Service allocates a port from the range 30000-32767 "
           "on every node of the cluster.")),
    "P3": ("concepts/configuration/secret.md#info", ("Kubernetes Secrets are, by default, stored unencrypted in the "
           "API server's underlying data store (etcd).")),
    "P4": ("tasks/administer-cluster/kubeadm.md#port", "The API server listens on port 6443 by default."),
}
KNOWN = {cid for cid, _ in PASSAGES.values()}
QUESTION = "What does Kubernetes do by default?"

GOOD = ["The restartPolicy is Always [P1].", "A NodePort Service uses ports 30000-32767 [P2].",
        "Secrets are stored unencrypted in etcd [P3].", "The API server listens on port 6443 [P4].",
        "- The kubelet restarts containers with a back-off delay [P1]."]
BAD = ["The restartPolicy is Never [P2].",                     # IRRELEVANT_CITATION
       "The API server listens on port 8443 [P4].",              # NUMBER_MISSING
       "Secrets are encrypted [P9].",                            # UNKNOWN_ID
       "The default restartPolicy is Always.",                   # UNCITED_CLAIM
       "What does Kubernetes do by default [P1]?",               # ECHO
       "Pods restart [P1][P2][P3][P4]."]                         # TOO_MANY_CITATIONS


def _whole(answer):
    return check_citations(answer, PASSAGES, KNOWN, question=QUESTION)


def _stream(answer, sizes):
    """Feed the answer in pieces of the given sizes (cycled); return the gate and the claims it approved in order."""
    gate = SentenceGate(PASSAGES, KNOWN, QUESTION)
    spoken, i, n = [], 0, 0
    while i < len(answer):
        k = sizes[n % len(sizes)]
        spoken += gate.feed(answer[i:i + k])
        i, n = i + k, n + 1
    spoken += gate.finish(answer.strip())
    return gate, spoken


def _claim_texts(answer):
    return [c.text for c in split_claims(answer)]


# ---------- vrag.cite: the per-claim rules are one function, and check_citations uses it ----------


def test_check_citations_applies_check_claim_to_every_claim(monkeypatch):
    seen = []
    real = cite.check_claim

    def spy(claim, *a, **kw):
        seen.append(claim.text)
        return real(claim, *a, **kw)

    monkeypatch.setattr(cite, "check_claim", spy)
    answer = " ".join(GOOD[:3])
    assert _whole(answer).ok and seen == _claim_texts(answer)


@pytest.mark.parametrize("claim", GOOD + BAD)
def test_check_claim_gives_the_problems_the_whole_check_gives_for_a_one_claim_answer(claim):
    [c] = split_claims(claim)
    _, problems = cite.check_claim(c, PASSAGES, KNOWN, cite.content_tokens(QUESTION))
    whole = _whole(claim)
    if not whole.problems or whole.problems[0].code not in ("NO_CITATIONS",):
        assert [p.code for p in problems] == [p.code for p in whole.problems]
    else:
        assert [p.code for p in problems] == ["UNCITED_CLAIM"]


# ---------- the gate ----------


@pytest.mark.parametrize("sizes", [[1], [2, 5], [7], [1000]])
def test_a_passing_answer_is_spoken_claim_by_claim_in_order(sizes):
    answer = " ".join(GOOD[:3])
    gate, spoken = _stream(answer, sizes)
    assert gate.ok and not gate.problems and gate.mismatch is None
    assert spoken == _claim_texts(answer)


def test_a_claim_is_spoken_before_the_answer_ends():
    gate = SentenceGate(PASSAGES, KNOWN, QUESTION)
    assert gate.feed("The restartPolicy is Always [P1].") == [], "its citations may continue after the full stop"
    assert gate.feed(" A NodePort") == ["The restartPolicy is Always."], "final once the next claim has started"


def test_a_citation_after_the_full_stop_belongs_to_the_claim_before_it_is_spoken():
    gate = SentenceGate(PASSAGES, KNOWN, QUESTION)
    assert gate.feed("The restartPolicy is Always [P1]. [P") == []
    assert gate.feed("9]") == [] and gate.feed(" ") == []
    assert gate.feed("A NodePort Service uses ports 30000-32767 [P2].") == []
    assert not gate.ok and gate.problems[0].code == "UNKNOWN_ID", "[P9] attached to the first claim, which failed"


def test_a_bare_yes_joins_the_claim_after_it():
    answer = "Yes. Secrets are stored unencrypted in etcd [P3]. The API server listens on port 6443 [P4]."
    gate, spoken = _stream(answer, [1])
    assert gate.ok and spoken == ["Yes. Secrets are stored unencrypted in etcd.", "The API server listens on port 6443."]


@pytest.mark.parametrize("bad", BAD)
def test_the_first_failing_claim_stops_the_speech(bad):
    answer = f"{GOOD[0]} {bad} {GOOD[1]}"
    gate, spoken = _stream(answer, [3])
    assert not gate.ok and spoken == [_claim_texts(GOOD[0])[0]], "only the claim before the failure was spoken"
    assert gate.problems and not _whole(answer).ok


def test_a_failing_first_claim_speaks_nothing():
    gate, spoken = _stream(f"{BAD[0]} {GOOD[0]}", [1])
    assert not gate.ok and spoken == []


def test_the_exact_abstention_is_spoken_at_the_end_only():
    gate, spoken = _stream(ABSTAIN, [1])
    assert gate.ok and gate.abstained and spoken == [ABSTAIN]
    gate, spoken = _stream(f"{ABSTAIN} {GOOD[0]}", [1])
    assert not gate.ok and spoken == [] and gate.problems[0].code == "UNCITED_CLAIM", "as the whole check: not exact"


@pytest.mark.parametrize("answer, code", [("", "EMPTY"), ("   ", "EMPTY"), ("Pods restart.", "NO_CITATIONS"),
                                          ("[P1]", "NO_CITATIONS")])
def test_answers_decided_on_the_whole_text(answer, code):
    gate, spoken = _stream(answer, [1]) if answer else (SentenceGate(PASSAGES, KNOWN, QUESTION), [])
    if not answer:
        spoken = gate.finish("")
    assert not gate.ok and spoken == [] and gate.problems[0].code == code == _whole(answer).problems[0].code


def test_a_truncated_last_claim_fails_at_the_end_after_the_earlier_ones_were_spoken():
    answer = f"{GOOD[0]} {GOOD[1]} The API server listens on"
    gate, spoken = _stream(answer, [4])
    assert spoken == _claim_texts(answer)[:2] and not gate.ok and gate.problems[0].code == "UNCITED_CLAIM"


def test_an_unclosed_think_block_is_never_spoken():
    gate = SentenceGate(PASSAGES, KNOWN, QUESTION)
    assert gate.feed("<think>The restartPolicy is Always [P1]. Next one") == []
    assert gate.feed("</think>The restartPolicy is Always [P1]. A") == ["The restartPolicy is Always."]


def test_a_final_answer_unlike_the_stream_is_a_mismatch():
    gate = SentenceGate(PASSAGES, KNOWN, QUESTION)
    gate.feed(f"{GOOD[0]} {GOOD[1]}")
    gate.finish(f"{GOOD[2]} {GOOD[1]}")
    assert gate.mismatch and not gate.ok


def test_after_a_failure_nothing_more_is_approved():
    gate = SentenceGate(PASSAGES, KNOWN, QUESTION)
    gate.feed(f"{BAD[1]} {GOOD[0]} ")
    assert not gate.ok
    assert gate.feed(f"{GOOD[1]} {GOOD[2]} x") == [] and gate.finish(f"{BAD[1]} {GOOD[0]} {GOOD[1]} {GOOD[2]} x") == []


def test_the_gate_agrees_with_the_whole_check_on_random_answers():
    """Property: over 400 seeded answers of good and bad claims, streamed in random piece sizes, the gate passes
    exactly when check_citations passes, and what it spoke is a prefix of the answer's claims: all of them on a pass."""
    rng = random.Random(31)
    pool = GOOD + BAD + ["Yes.", "No.", "[P1]", ABSTAIN]
    for _ in range(400):
        claims = [rng.choice(pool) for _ in range(rng.randint(1, 4))]
        sep = rng.choice([" ", "\n", "  "])
        answer = sep.join(claims)
        sizes = [rng.randint(1, 9) for _ in range(5)]
        gate, spoken = _stream(answer, sizes)
        whole = _whole(answer.strip())
        assert gate.mismatch is None, answer
        assert gate.ok == whole.ok, (answer, gate.problems, whole.problems)
        texts = [ABSTAIN] if whole.abstained else _claim_texts(answer.strip())
        assert spoken == texts[:len(spoken)], (answer, spoken)
        if whole.ok:
            assert spoken == texts, answer
