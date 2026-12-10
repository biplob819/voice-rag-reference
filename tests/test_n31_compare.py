"""N3.1: tools/n31_compare.py, the independent check of the configurations' p50s, the stage breakdown and the before
-> after table. It has its own nearest-rank and imports nothing from vrag (the verifier's N2.1 blocker), so a fault in
vrag.optim's verdict cannot agree with itself here. Run on the notebook's own output on stand-ins; nothing is a result."""
import ast
import importlib.util
import json
from pathlib import Path

import pytest
from n31_fakes import N31_READINGS, make_piper_hub, make_remote, run_notebook

from vrag import optim

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "n31_compare.py"


def _tool():
    spec = importlib.util.spec_from_file_location("n31_compare", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    hub, pins = make_piper_hub(tmp_path_factory.mktemp("hub"))
    remote = make_remote(tmp_path_factory.mktemp("remote"), N31_READINGS, pins)
    with pytest.MonkeyPatch.context() as mp:
        r = run_notebook(tmp_path_factory.mktemp("run"), mp, remote, hub)
    assert r.session["failed_step"] is None and r.session["group_failed"] == {}
    return r


def test_the_tool_imports_nothing_from_vrag_and_reaches_nothing_by_name():
    src = TOOL.read_text(encoding="utf-8")
    names = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            names |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            names.add(node.module or "")
        elif isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", "")) in (
                "__import__", "import_module", "spec_from_file_location", "run_path", "run_module"):
            raise AssertionError(f"dynamic import in the tool: line {node.lineno}")
    assert not [n for n in names if n == "vrag" or n.startswith("vrag.") or n in ("importlib", "runpy")], names
    assert "sys.path" not in src
    assert _tool().REPEATS == ("v0", "v1", "v2") and tuple(_tool().CONFIGS) == tuple(optim.CONFIGS)


def test_the_tool_reproduces_the_verdicts_p50s_counts_and_before_after(run):
    rid = run.ns["RUN"]
    c = _tool().compare(run.raw, rid)
    v = json.loads((run.raw / f"{rid}-verdict.json").read_text())
    for name in optim.CONFIGS:
        mine, theirs = c["configs"][name], v["configs"][name]
        assert mine["pooled"]["voice_to_voice"]["p50"] == theirs["p50_ms"], name
        assert mine["p50_per_repeat"] == theirs["p50_ms_per_repeat"], name
        assert mine["counts"] == theirs["counts"], name
        assert mine["identical_answers_to_baseline"] == theirs["identical_answers_to_baseline"], name
    for change, d in v["changes"].items():
        assert c["before_after"][d["config"]]["delta_ms"] == pytest.approx(d["delta_ms"]), change


def test_the_stage_parts_add_up_to_each_turns_voice_to_voice(run):
    c = _tool().compare(run.raw, run.ns["RUN"])
    for name, x in c["configs"].items():
        assert x["max_gap_ms"] < 5.0, name
        assert ("llm_to_sentence" in x["components"]) == (optim.CONFIGS[name].speak_mode == "per-sentence-pass")


def test_the_tool_prints_a_table(run, capsys):
    assert _tool().main(["--run", run.ns["RUN"], "--raw", str(run.raw)]) == 0
    out = capsys.readouterr().out
    for word in ("baseline", "combined", "voice-to-voice", "before", "after", "rerank"):
        assert word in out


@pytest.mark.parametrize("values, p, want", [
    ([5.0], 50, 5.0), ([3.0, 1.0, 2.0], 50, 2.0), ([4.0, 1.0, 3.0, 2.0], 50, 2.0),
    ([1.0, 2.0, 3.0, 4.0, 5.0], 50, 3.0),   # ceil(2.5) = 3rd; a round-half-even break gives the 2nd
    ([float(i) for i in range(1, 301)], 50, 150.0), ([float(i) for i in range(1, 101)], 95, 95.0),
    ([1.0, 2.0], 0, 1.0), ([1.0, 2.0], 100, 2.0), ([], 50, None),
])
def test_the_tools_own_nearest_rank(values, p, want):
    assert _tool().nearest_rank(values, p) == want
