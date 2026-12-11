"""N4.1: tools/n41_compare.py, the independent check. It recomputes the counts with and without the step, the deltas,
the action table, the caps and the turn times from the committed turns, with its own nearest rank and no import from
vrag; on the notebook's stand-in output it agrees with vrag's summaries and verdict. Nothing here is a result."""
import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest
from n41_fakes import READINGS, make_remote, run_notebook

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "n41_compare.py"


def _load():
    import importlib.util

    spec = importlib.util.spec_from_file_location("n41_compare", TOOL)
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
                                             ([3, 1, 2], 95, 3), ([10, 20], 50, 10)])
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
        assert out["runs"][name]["counts"] == s["counts"]
        assert out["runs"][name]["by_set"] == {k: v["counts"] for k, v in s["by_set"].items()}
        assert out["runs"][name]["actions"] == s["actions"]
        assert out["runs"][name]["n_llm_calls"] == s["n_llm_calls"]
        assert out["runs"][name]["max_llm_calls_per_turn"] <= 2 and out["runs"][name]["max_actions_per_turn"] <= 1
    v = json.loads((raw / f"{rid}-verdict.json").read_text())
    for c in v["guard"]["checks"]:
        if c["reference"] == "in-session":
            assert out["delta_original"][c["metric"]] == -c["drop"]
    assert out["rerun_diff"]["correct"] == v["rerun"]["metrics"]["correct"]["diff"]
    assert out["user_replies_scripted"] is True


def test_the_cli_prints_the_table(run):
    done = subprocess.run([sys.executable, str(TOOL), "--raw", str(run.raw), "--run", run.ns["RUN"], "--trigger",
                           str(ROOT / "data" / "questions" / "k8s_agent_v1.jsonl")], capture_output=True, text=True,
                          check=False)
    assert done.returncode == 0, done.stderr
    assert "nostep-r0" in done.stdout and "step-r0" in done.stdout and "delta" in done.stdout


def _write_run(raw, rid, name, correct):
    d = raw / f"{rid}-{name}"
    d.mkdir(parents=True)
    rows = []
    for n in range(4):
        rows.append({"question_id": f"q{n}", "set": "original", "expected_action": "answer", "action": "answer",
                     "n_llm_calls": 1, "n_actions": 0, "turn_ms": 1.0 + n, "user_reply": None, "user_simulated": None,
                     **{f: n < correct for f in _load().FIELDS}})
    (d / "turns.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


@pytest.mark.parametrize("r0, r1", [(4, 1), (1, 4), (3, 1), (2, 2)])
def test_the_rerun_difference_is_absolute_and_judged_against_2(tmp_path, r0, r1):
    trig = tmp_path / "t.jsonl"
    trig.write_text("")
    for name, c in (("nostep-r0", 2), ("step-r0", r0), ("step-r1", r1)):
        _write_run(tmp_path, "n41-x", name, c)
    out = _load().compare(tmp_path, "n41-x", trig)
    assert out["rerun_diff"]["correct"] == abs(r1 - r0)
    assert out["rerun_pass"] is (abs(r1 - r0) <= 2)
    done = subprocess.run([sys.executable, str(TOOL), "--raw", str(tmp_path), "--run", "n41-x", "--trigger", str(trig)],
                          capture_output=True, text=True, check=False)
    assert ("within 2: PASS" if abs(r1 - r0) <= 2 else "within 2: FAIL") in done.stdout, done.stdout
