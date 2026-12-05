"""N1.1 citation check (D-4): hand-made pass and fail cases for every rule."""
import pytest

from vrag.cite import ABSTAIN, SUPPORT_MIN, check_citations, split_claims, support

RETRIEVED = {
    "P1": ("concepts/workloads/pods/pod-lifecycle.md#restart-policy",
           ("Pod Lifecycle > Restart policy\nThe spec of a Pod has a restartPolicy field with possible values "
            "Always, OnFailure, and Never. The default value is Always.")),
    "P2": ("concepts/services-networking/service.md#type-nodeport",
           ("Service > NodePort\nThe control plane allocates a port from a range specified by "
            "--service-node-port-range flag (default: 30000-32767).")),
    "P3": ("concepts/x.md#greek", "X > Greek\nalpha beta gamma"),
}
KNOWN = {cid for cid, _ in RETRIEVED.values()} | {"concepts/storage/volumes.md#emptydir"}

CASES = [
    # (name, answer, ok, problem codes)
    ("supported single claim", "The default restart policy of a Pod is Always [P1].", True, []),
    ("two claims, two sources", ("The default restartPolicy value is Always [P1]. A NodePort comes from the "
                                 "range 30000-32767 by default [P2]."), True, []),
    ("citation after the full stop", "The default restart policy value is Always. [P1]", True, []),
    ("one claim citing two passages", ("The restartPolicy default is Always and NodePort ports default to "
                                       "30000-32767 [P1][P2]."), True, []),
    ("exact abstention", ABSTAIN, True, []),
    ("label not in the prompt", "The default restart policy is Always [P7].", False, ["UNKNOWN_ID"]),
    ("no citations at all", "The default restart policy is Always.", False, ["NO_CITATIONS"]),
    ("one claim left uncited", "The default restart policy is Always [P1]. NodePort uses 30000-32767.",
     False, ["UNCITED_CLAIM"]),
    ("number not in the cited text", "A NodePort comes from the range 30000-40000 by default [P2].",
     False, ["NUMBER_MISSING"]),
    ("number from the wrong passage", "The default restart policy allows 30000 restarts [P1].", False,
     ["NUMBER_MISSING"]),
    ("claim not supported by its citation", "Secrets are stored unencrypted in etcd by default [P1].", False,
     ["UNSUPPORTED"]),
    ("supported text, wrong passage cited", "The NodePort range defaults to 30000-32767 [P1].", False,
     ["NUMBER_MISSING", "UNSUPPORTED"]),
    ("support exactly at the 0.6 bar", "Alpha beta gamma delta epsilon [P3].", True, []),
    ("support 0.4, under the bar", "Alpha beta delta epsilon zeta [P3].", False, ["UNSUPPORTED"]),
    ("support 0.5, under the bar", "Alpha beta delta epsilon [P3].", False, ["UNSUPPORTED"]),
    ("abstention in lower case", ABSTAIN.lower(), False, ["NO_CITATIONS"]),
    ("abstention with extra words", ABSTAIN + " Sorry.", False, ["NO_CITATIONS"]),
    ("empty answer", "  ", False, ["EMPTY"]),
]


def test_citation_check_truth_table():
    for name, answer, ok, codes in CASES:
        report = check_citations(answer, RETRIEVED, KNOWN)
        assert report.ok is ok, (name, report.problems)
        assert sorted({p.code for p in report.problems}) == sorted(codes), (name, report.problems)
    good = check_citations(CASES[1][1], RETRIEVED, KNOWN)
    assert good.cited_ids == [RETRIEVED["P1"][0], RETRIEVED["P2"][0]]
    assert set(good.cited_ids) <= {cid for cid, _ in RETRIEVED.values()}
    assert check_citations(ABSTAIN, RETRIEVED, KNOWN).abstained is True
    stale = {"P1": ("concepts/gone.md#old", RETRIEVED["P1"][1])}  # retrieved, but no longer in the index
    report = check_citations("The default restart policy is Always [P1].", stale, KNOWN)
    assert not report.ok and [p.code for p in report.problems] == ["UNKNOWN_ID"]


def test_cited_chunk_must_exist_in_the_index():
    """A label that resolves to a chunk id the index does not hold is an unknown id, even if retrieved."""
    stale = {"P1": ("concepts/gone.md#old", RETRIEVED["P1"][1])}
    report = check_citations("The default restart policy is Always [P1].", stale, KNOWN)
    assert not report.ok and [p.code for p in report.problems] == ["UNKNOWN_ID"]


def test_claims_split_and_trailing_citations_attach_to_their_sentence():
    claims = split_claims("First claim here [P1]. Second claim. [P2][P3] Third one [P1, P2].")
    assert [c.labels for c in claims] == [["P1"], ["P2", "P3"], ["P1", "P2"]]
    assert claims[0].text == "First claim here."
    assert split_claims("Use kubectl version 1.31 [P1].")[0].labels == ["P1"]  # the 1.31 is not a split point


def test_abstention_must_be_exact():
    assert check_citations(ABSTAIN.lower(), RETRIEVED, KNOWN).ok is False
    assert check_citations(ABSTAIN + " Sorry.", RETRIEVED, KNOWN).ok is False
    assert check_citations("", RETRIEVED, KNOWN).ok is False


def test_support_threshold_edges():
    assert SUPPORT_MIN == 0.6
    cited = "alpha beta gamma"
    assert support("alpha beta gamma delta epsilon", cited) == pytest.approx(0.6)
    report = check_citations("alpha beta gamma delta epsilon [P1].", {"P1": ("x#a", cited)}, {"x#a"})
    assert report.ok, report.problems
    report = check_citations("alpha beta delta epsilon zeta [P1].", {"P1": ("x#a", cited)}, {"x#a"})
    assert [p.code for p in report.problems] == ["UNSUPPORTED"]
    assert support("Pods restart", "pod restarts") == 1.0  # plural folding on both sides
