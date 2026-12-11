"""N4.2: tools/n42_compare.py, the independent check. Its own counts and nearest rank, no import from vrag; it agrees with
vrag's summaries and verdict on the notebook's stand-in output, and counts the turns without an action whose answer is
the no-step answer word for word (D-33: the answer prompt does not drift). Nothing here is a result."""
import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest
from n42_fakes import READINGS, make_remote, run_notebook

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "n42_compare.py"


def _load():
    import importlib.util

    spec = importlib.util.spec_from_file_location("n42_compare", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_tool_imports_nothing_from_vrag():
    tree = ast.parse(TOOL.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert not any(a.name.split(".")[0] == "vrag" for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] != "vrag"
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in ("__import__", "exec", "eval")
    text = TOOL.read_text()
    assert "importlib" not in text and "runpy" not in text and "sys.path" not in text


@pytest.mark.parametrize("values, p, want", [([1, 2, 3, 4, 5], 50, 3), ([1, 2, 3, 4], 50, 2), ([5], 95, 5),
                                             ([3, 1, 2], 95, 3)])
def test_its_own_nearest_rank(values, p, want):
    assert _load().nearest_rank(values, p) == want


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    remote = make_remote(tmp_path_factory.mktemp("remote"), READINGS)
    with pytest.MonkeyPatch.context() as mp:
        return run_notebook(tmp_path_factory.mktemp("run"), mp, remote)


def test_it_reproduces_the_summaries_and_the_verdict(run):
    rid, raw = run.ns["RUN"], run.raw
    out = _load().compare(raw, rid, ROOT / "data" / "questions" / "k8s_agent_v1.jsonl")
    for name in ("nostep-r0", "step-r0", "step-r1"):
        s = json.loads((raw / f"{rid}-{name}" / "summary.json").read_text())
        assert out["runs"][name]["counts"] == s["counts"] and out["runs"][name]["actions"] == s["actions"]
        assert out["runs"][name]["n_llm_calls"] == s["n_llm_calls"]
    v = json.loads((raw / f"{rid}-verdict.json").read_text())
    for c in v["guard"]["checks"]:
        assert out["delta_original"][c["metric"]] == -c["drop"]
    assert out["rerun_diff"]["correct"] == v["rerun"]["metrics"]["correct"]["diff"]
    assert out["caps_hold"] and out["user_replies_scripted"]


def test_it_counts_the_no_action_turns_that_kept_the_no_step_answer(run):
    rid, raw = run.ns["RUN"], run.raw
    out = _load().compare(raw, rid, ROOT / "data" / "questions" / "k8s_agent_v1.jsonl")
    a = [json.loads(x) for x in (raw / f"{rid}-nostep-r0" / "turns.jsonl").read_text().splitlines()]
    b = [json.loads(x) for x in (raw / f"{rid}-step-r0" / "turns.jsonl").read_text().splitlines()]
    no_action = [(x, y) for x, y in zip(a, b, strict=True) if y["action"] in ("answer", "fallback")]
    assert out["no_action"]["n"] == len(no_action) > 0
    assert out["no_action"]["identical"] == sum(1 for x, y in no_action if x["answer"] == y["answer"]) == len(no_action)


def test_the_cli_prints_the_table(run):
    done = subprocess.run([sys.executable, str(TOOL), "--raw", str(run.raw), "--run", run.ns["RUN"], "--trigger",
                           str(ROOT / "data" / "questions" / "k8s_agent_v1.jsonl")], capture_output=True, text=True,
                          check=False)
    assert done.returncode == 0, done.stderr
    assert "no-action turns with the no-step answer" in done.stdout and "within 2:" in done.stdout


def test_it_reports_the_routers_time_and_tokens_and_n11s_published_counts(run, tmp_path):
    rid, raw = run.ns["RUN"], run.raw
    out = _load().compare(raw, rid, ROOT / "data" / "questions" / "k8s_agent_v1.jsonl")
    s = json.loads((raw / f"{rid}-step-r0" / "summary.json").read_text())
    assert out["runs"]["step-r0"]["router"] == s["router"]
    assert out["runs"]["nostep-r0"]["router"] is None
    assert out["n11_published"] is None, "the stand-in raw folder holds no N1.1 run"
    import shutil
    for name in ("nostep-r0", "step-r0", "step-r1"):
        shutil.copytree(raw / f"{rid}-{name}", tmp_path / f"{rid}-{name}")
    n11 = tmp_path / "n11-20261209T131404Z-r0"
    n11.mkdir()
    (n11 / "summary.json").write_text(json.dumps({"counts": {"correct": 88, "grounded_correct": 68,
                                                             "citation_check_ok": 81}}))
    out = _load().compare(tmp_path, rid, ROOT / "data" / "questions" / "k8s_agent_v1.jsonl")
    o = out["runs"]["step-r0"]["by_set"]["original"]
    assert out["n11_published"] == {"counts": {"correct": 88, "grounded_correct": 68, "citation_check_ok": 81},
                                    "delta": {k: o[k] - v for k, v in (("correct", 88), ("grounded_correct", 68),
                                                                       ("citation_check_ok", 81))}}
    done = subprocess.run([sys.executable, str(TOOL), "--raw", str(tmp_path), "--run", "n42-nope"],
                          capture_output=True, text=True, check=False)
    assert done.returncode == 1 and done.stderr.startswith("n42_compare:")
    done = subprocess.run([sys.executable, str(TOOL), "--raw", str(tmp_path), "--run", rid, "--trigger",
                           str(ROOT / "data" / "questions" / "k8s_agent_v1.jsonl")], capture_output=True, text=True,
                          check=False)
    assert "router p50" in done.stdout and "N1.1 published r0 (reported, not judged)" in done.stdout
