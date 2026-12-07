"""N1.1 diff check of 0380905 (NOT READY on one item), in the code the notebook runs.

1. The degenerate rule, now applied to every eval turn, must not flag healthy text the answer copied from the corpus:
   a run of one character or of one word that appears verbatim in the turn's own passages is not decay, and table or
   rule characters never form a decaying run. Real garbage still fails.
3. summary.json is written atomically, through a temporary file outside the run folder.
5. Hosted check inverted: any nvidia.com host is hosted unless it is a known text host.
6. The boundary of the log-probability bound is exact.
The lines below are copied verbatim from kubernetes/website at the pinned commit 31bcbb6 (CC-BY-4.0, The Kubernetes
Authors); the path of each is named next to it. Nothing here is a result.
"""
import json
import os
from types import SimpleNamespace

import pytest

from vrag import evaluate, hosted, smoke
from vrag.ingest import Chunk
from vrag.retrieve import Passage

# content/en/docs/concepts/workloads/pods/pod-lifecycle.md:290 (the exit-code table of k8s-003's gold page)
POD_LIFECYCLE_SEPARATOR = "|-----------|-------------------------|---------------------------|------------------------|-------------------|"
# content/en/docs/reference/using-api/cel.md:1036
CEL = '<td><tt>quantity("9999999999999999999999999999999999999G").asApproximateFloat()</tt></td>'
# content/en/docs/tutorials/stateful-application/cassandra.md:177-178 (k8s-098's gold page)
CASSANDRA = "Datacenter: DC1-K8Demo\n======================\nStatus=Up/Down"
# content/en/docs/tasks/administer-cluster/access-cluster-api.md:287
NULL_ARGS = "V1PodList list = api.listPodForAllNamespaces(null, null, null, null, null, null, null, null, null);"
# content/en/docs/reference/setup-tools/kubeadm/generated/kubeadm.md:20
BOX = "┌──────────────────────────────────────────────────────────┐"
# Not found in the corpus at the pin (searched all of content/en/docs): an empty-cell table row; written for the test.
EMPTY_CELLS = "| Pod | Running | | | | | | |"


def _passages(*texts):
    return [Passage(f"P{i}", Chunk(f"c{i}", "concepts/x.md", "X", (), "", 0, t), 1.0) for i, t in enumerate(texts, 1)]


def _res(answer, *passage_texts, logprobs=(-0.1,)):
    return SimpleNamespace(error=None, answer=answer, logprobs=list(logprobs), logprobs_asked=True,
                           passages=_passages(*passage_texts))


@pytest.mark.parametrize("copied", [POD_LIFECYCLE_SEPARATOR, CEL, CASSANDRA, NULL_ARGS, BOX, EMPTY_CELLS])
def test_text_copied_from_the_passages_is_not_degenerate(copied):
    answer = f"The passage shows this [P1]: {copied}"
    assert evaluate.numerics(_res(answer, f"Some text.\n{copied}\nMore text."))["degenerate"] is None


@pytest.mark.parametrize("line", [POD_LIFECYCLE_SEPARATOR, CASSANDRA, BOX])
def test_table_and_rule_characters_never_form_a_decaying_run(line):
    """The second guard: even when the passages do not hold it (a reformatted table, say)."""
    assert smoke.degenerate(f"See the table [P1]. {line}") is None


@pytest.mark.parametrize("garbage, why", [
    ("Secrets are stored " + "a" * 20 + " [P1].", "character"),
    ("Secrets are stored " + "!" * 20 + " [P1].", "character"),
    ("Secrets are stored " + "9" * 25 + " [P1].", "character"),
    ("The answer is " + "foo " * 7 + "[P1].", "repeated"),
    ("The answer is " + "null, " * 9 + "[P1].", "repeated"),
])
def test_garbage_not_in_the_passages_still_fails(garbage, why):
    got = evaluate.numerics(_res(garbage, "Secrets are stored unencrypted by default.", CEL, POD_LIFECYCLE_SEPARATOR))
    assert got["degenerate"] is not None and why in got["degenerate"], got


def test_a_run_is_excused_only_if_that_same_run_is_in_the_passages():
    longer = "9" * 60  # longer than the CEL string's run, so not a copy of it
    assert evaluate.numerics(_res(f"It is quantity(\"{longer}G\") [P1].", CEL))["degenerate"] is not None
    assert evaluate.numerics(_res(NULL_ARGS.replace("null", "nil") + " [P1].", NULL_ARGS))["degenerate"] is not None


def test_a_replacement_character_is_excused_only_when_the_passage_has_it():
    assert evaluate.numerics(_res("The file shows � here [P1].", "Bytes � here."))["degenerate"] is None
    assert evaluate.numerics(_res("The file shows � here [P1].", "Bytes here."))["degenerate"] is not None


def test_none_of_the_gold_passages_of_the_100_questions_is_degenerate_when_copied():
    """The 13 gold pages with a 20-character run (re-verified on the pinned snapshot: k8s-003, 004, 008, 009, 015, 021,
    024, 028, 036, 064, 066, 086, 098) cannot be in the committed tests; their evidence spans, copied as answers, are."""
    qs = evaluate.load_questions(evaluate.REPO_ROOT / "data" / "questions" / "k8s_text_v1.jsonl")
    for q in qs:
        for e in q["evidence"]:
            assert evaluate.numerics(_res(f"{e} [P1].", e))["degenerate"] is None, q["id"]


def test_the_smoke_uses_the_same_passage_rule():
    assert smoke.check_answer(f"It reads {CEL} [P1].", "stop", [-0.1], None, passages=CEL) == []
    assert any(p.startswith("DEGENERATE") for p in smoke.check_answer(f"It reads {CEL} [P1].", "stop", [-0.1], None))


# ---------- 6: the bound is inclusive ----------


def test_the_logprob_bound_is_inclusive_at_exactly_minus_20():
    assert evaluate.numerics(_res("Secrets are stored unencrypted [P1].", "x", logprobs=(-0.1, -20.0)))["logprob_ok"] is True
    assert evaluate.numerics(_res("Secrets are stored unencrypted [P1].", "x", logprobs=(-20.000001,)))["logprob_ok"] is False


# ---------- 3: summary.json is written atomically ----------


def test_summary_is_written_through_a_temporary_file_outside_the_run_folder(tmp_path, monkeypatch):
    out = tmp_path / "raw" / "n11-x-r0"
    w = evaluate.RunWriter(out, {"config_id": "c", "label": "open weights, self-run", "run_id": "n11-x-r0"})
    seen = []
    real = os.replace

    def watch(src, dst):
        seen.append((src, dst))
        raise OSError("killed while writing")

    monkeypatch.setattr(os, "replace", watch)
    with pytest.raises(OSError):
        w.finish({"n_questions": 1})
    src, dst = seen[0]
    assert str(dst) == str(out / "summary.json") and not (out / "summary.json").exists()
    assert os.path.dirname(src) != str(out), "the temporary file is outside the run folder"
    assert os.path.basename(src).startswith("."), "and hidden, so the notebook's zip leaves it out"
    monkeypatch.setattr(os, "replace", real)
    w2 = evaluate.RunWriter(tmp_path / "raw" / "n11-x-r1", {"config_id": "c", "label": "l", "run_id": "n11-x-r1"})
    w2.finish({"n_questions": 1})
    assert json.loads((tmp_path / "raw" / "n11-x-r1" / "summary.json").read_text()) == {"n_questions": 1}
    assert not [p for p in (tmp_path / "raw").iterdir() if p.name.startswith(".")], "no temporary file is left after"


# ---------- 5: hosted check inverted ----------


@pytest.mark.parametrize("text, hosted_hosts", [
    ("POST https://integrate.api.nvidia.com/v1/chat/completions", ["integrate.api.nvidia.com"]),
    ("integrate.api.nvidia.com/v1", ["integrate.api.nvidia.com"]),            # no scheme
    ("https://build.nvidia.com:443/x", ["build.nvidia.com"]),                  # a port
    ("https://abc123.invocation.api.nvcf.nvidia.com/v2", ["abc123.invocation.api.nvcf.nvidia.com"]),  # subdomain
    ("https://integrate.api.nvidia.com./v1", ["integrate.api.nvidia.com"]),   # trailing dot
    ("https://user:pw@grpc.nvcf.nvidia.com:443", ["grpc.nvcf.nvidia.com"]),   # userinfo
    ("HTTPS://NEW-ENDPOINT.NVIDIA.COM/v1", ["new-endpoint.nvidia.com"]),       # any other nvidia.com host, any case
    ("grpcs://ai.api.nvidia.com", ["ai.api.nvidia.com"]),
    ("http://www.nvidia.com/Download/index.aspx", []),                          # text hosts
    ("see https://docs.nvidia.com/cuda/ and developer.nvidia.com/cuda-downloads", []),
    ("https://download.nvidia.com/XFree86/", []),
    ("https://build.nvidia.com.example.org/v1", []),                            # lookalikes
    ("https://build.nvidia.com-x.example.org/v1", []),
    ("https://evilnvidia.com/v1", []),
    ("no host here", []),
])
def test_any_nvidia_host_except_the_text_hosts_is_hosted(text, hosted_hosts):
    assert hosted.nvidia_hosted_hosts(text) == hosted_hosts


@pytest.mark.parametrize("ch", list(smoke.LAYOUT_CHARS))
def test_each_layout_character_never_forms_a_decaying_run(ch):
    assert smoke.degenerate(f"See the table [P1]. {ch * 30}") is None, repr(ch)
    assert smoke.degenerate(f"See the table [P1]. {'@' * 30}") is not None, "a run of another symbol still does"


def test_the_layout_characters_are_the_ones_the_diff_check_named():
    assert smoke.LAYOUT_CHARS == "-=_─│|*#~.:"
