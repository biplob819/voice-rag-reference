"""N1.1 citation check (D-4 as amended by D-9): hand-made pass and fail cases for every rule."""
from vrag.cite import ABSTAIN, MAX_CITATIONS, check_citations, split_claims

RETRIEVED = {
    "P1": ("concepts/workloads/pods/pod-lifecycle.md#restart-policy",
           ("Pod Lifecycle > Restart policy\nThe spec of a Pod has a restartPolicy field with possible values "
            "Always, OnFailure, and Never. The default value is Always.")),
    "P2": ("concepts/services-networking/service.md#type-nodeport",
           ("Service > NodePort\nThe control plane allocates a port from a range specified by "
            "--service-node-port-range flag (default: 30000-32767).")),
    "P3": ("concepts/x.md#greek", "X > Greek\nalpha beta gamma"),
    "P5": ("concepts/architecture/nodes.md#node", "Nodes > Node\nEach node runs a kubelet under one policy."),
    "P4": ("concepts/configuration/secret.md#caution",
           ("Secrets\nKubernetes Secrets are, by default, stored unencrypted in the API server's underlying data "
            "store (etcd).")),
}
KNOWN = {cid for cid, _ in RETRIEVED.values()} | {"concepts/storage/volumes.md#emptydir"}
Q_RESTART = "What value does a Pod's restartPolicy field take if you set nothing?"
Q_PORT = "Which ports does the control plane hand out to NodePort Services?"
Q_SECRET = "How does etcd hold Secret data by default?"

CASES = [
    # (name, question, answer, ok, problem codes)
    ("supported single claim", Q_RESTART, "It defaults to Always [P1].", True, []),
    ("two claims, two sources", Q_RESTART,
     "The default value is Always [P1]. NodePorts come from 30000-32767 by default [P2].", True, []),
    ("citation after the full stop", Q_RESTART, "The default value is Always. [P1]", True, []),
    ("exact abstention", Q_RESTART, ABSTAIN, True, []),
    ("negated paraphrase still finds its passage", Q_SECRET, "Secrets are not encrypted there [P4].", True, []),
    ("plain-language paraphrase", Q_SECRET, "It keeps them in plain text, in its data store [P4].", True, []),
    ("plural in the claim, singular in the passage", "Which agent is on every machine?", "Kubelets run there [P5].",
     True, []),
    ("-ies plural folds to -y", "What governs the kubelet on each node?", "Policies do [P5].", True, []),
    ("label not in the prompt", Q_RESTART, "The default is Always [P7].", False, ["UNKNOWN_ID"]),
    ("no citations at all", Q_RESTART, "The default is Always.", False, ["NO_CITATIONS"]),
    ("one claim left uncited", Q_RESTART, "The default is Always [P1]. NodePort uses 30000-32767.", False,
     ["UNCITED_CLAIM"]),
    ("number not in the cited text", Q_PORT, "They come from 30000-40000 by default [P2].", False,
     ["NUMBER_MISSING"]),
    ("each passage judged alone: the number is only in one of them", Q_RESTART,
     "The default is Always and NodePorts use 30000-32767 [P1][P2].", False, ["NUMBER_MISSING"]),
    ("a cited passage that has nothing to do with the claim", Q_RESTART,
     "The default restart behaviour is Always [P1][P3].", False, ["IRRELEVANT_CITATION"]),
    # Wrong but word-relevant: the gold-free check cannot see it; the scorer's distractors do (test_n11_adversarial).
    ("wrong claim on a relevant passage", Q_SECRET, "Secrets are not stored in etcd [P4].", True, []),
    ("echo of the question, cited", Q_RESTART, "What value does a Pod's restartPolicy field take [P1].", False,
     ["ECHO"]),
    ("too many citations", Q_RESTART, "The default is Always [P1][P2][P3][P4].", False, ["TOO_MANY_CITATIONS"]),
    ("abstention in lower case", Q_RESTART, ABSTAIN.lower(), False, ["NO_CITATIONS"]),
    ("abstention with extra words", Q_RESTART, ABSTAIN + " Sorry.", False, ["NO_CITATIONS"]),
    ("empty answer", Q_RESTART, "  ", False, ["EMPTY"]),
]


def test_citation_check_truth_table():
    assert MAX_CITATIONS == 3
    for name, question, answer, ok, codes in CASES:
        report = check_citations(answer, RETRIEVED, KNOWN, question=question)
        assert report.ok is ok, (name, report.problems)
        assert sorted({p.code for p in report.problems}) == sorted(codes), (name, report.problems)
    good = check_citations(CASES[1][2], RETRIEVED, KNOWN, question=Q_RESTART)
    assert good.cited_ids == [RETRIEVED["P1"][0], RETRIEVED["P2"][0]]
    assert [len(c.cited) for c in good.claims] == [1, 1], "each claim keeps its own cited passages"
    assert check_citations(ABSTAIN, RETRIEVED, KNOWN).abstained is True
    stale = {"P1": ("concepts/gone.md#old", RETRIEVED["P1"][1])}  # retrieved, but no longer in the index
    report = check_citations("The default is Always [P1].", stale, KNOWN, question=Q_RESTART)
    assert not report.ok and [p.code for p in report.problems] == ["UNKNOWN_ID"]
    # "not" is a content word: without it the negated claim below would look like an echo of the question.
    report = check_citations("Is it not encrypted [P4].", RETRIEVED, KNOWN, question="Is it encrypted?")
    assert [p.code for p in report.problems] == ["IRRELEVANT_CITATION"]


def test_claims_split_and_trailing_citations_attach_to_their_sentence():
    claims = split_claims("First claim here [P1]. Second claim. [P2][P3] Third one [P1, P2].")
    assert [c.labels for c in claims] == [["P1"], ["P2", "P3"], ["P1", "P2"]]
    assert claims[0].text == "First claim here."
    assert split_claims("Use kubectl version 1.31 [P1].")[0].labels == ["P1"]  # the 1.31 is not a split point
    assert split_claims("- one [P1]\n- two [P2]")[1].labels == ["P2"]
    yes = split_claims("No. The default is Always [P1].")
    assert [(c.text, c.labels) for c in yes] == [("No. The default is Always.", ["P1"])], "a bare no joins the next claim"
