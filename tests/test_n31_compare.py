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
    """On the notebook's run: the parts, the time between stages included, account for every turn's voice-to-voice
    exactly (the shares of the mean sum to 100%), and the per-sentence parts appear only in per-sentence mode. Bounding
    the wall-clock time between stages here was flaky under load (13.4 ms against 5); the tool's arithmetic is checked
    exactly on constructed spans below."""
    c = _tool().compare(run.raw, run.ns["RUN"])
    for name, x in c["configs"].items():
        assert sum(p["share_pct"] for p in x["components"].values()) == pytest.approx(100.0, abs=0.01), name
        assert ("llm_to_sentence" in x["components"]) == (optim.CONFIGS[name].speak_mode == "per-sentence-pass")


def _write_run(raw: Path, name: str, mode: str, gap: float) -> None:
    """Three repeats of one turn whose stages take fixed times, with `gap` ms unaccounted for."""
    for rep in ("v0", "v1", "v2"):
        d = raw / f"r-{name}-{rep}"
        d.mkdir(parents=True)
        (d / "config.json").write_text(json.dumps({"speak_mode": mode}))
        spans = [{"trace_id": "t", "stage": st, "ok": True, "dur_ms": ms} for st, ms in
                 (("asr", 100.0), ("embed", 10.0), ("search", 5.0), ("rerank", 85.0), ("cite", 1.0))]
        spans.append({"trace_id": "t", "stage": "llm", "ok": True, "dur_ms": 500.0, "ttft_ms": 200.0})
        spans.append({"trace_id": "t", "stage": "tts", "ok": True, "dur_ms": 400.0, "ttfa_ms": 299.0,
                      "speak_at_ms": 600.0})
        # after-check: 100+10+5+85+200+300+1+299 = 1000; per sentence: speak_at 600 + ttfa 299 = 899
        v2v = (1000.0 if mode == "after-check-pass" else 899.0) + gap
        turn = {"trace_id": "t", "question_id": "q1", "voice_to_voice_ms": v2v, "fallback": False, "answer": "a",
                "correct": True, "grounded_correct": True, "citation_check_ok": True}
        (d / "spans.jsonl").write_text("\n".join(json.dumps(x) for x in spans) + "\n")
        (d / "turns.jsonl").write_text(json.dumps(turn) + "\n")


@pytest.mark.parametrize("mode", ["after-check-pass", "per-sentence-pass"])
@pytest.mark.parametrize("gap", [0.0, 7.0])
def test_the_time_between_stages_is_exactly_what_the_spans_leave_unaccounted(tmp_path, mode, gap):
    _write_run(tmp_path, "x", mode, gap)
    b = _tool().config_breakdown(tmp_path, "r", "x")
    assert b["max_gap_ms"] == gap
    assert b["components"]["gaps"]["mean_ms"] == gap
    if mode == "per-sentence-pass":
        assert b["components"]["llm_to_sentence"]["mean_ms"] == 600.0 - 400.0  # speak_at less ASR..first token
    else:
        assert b["components"]["llm_rest"]["mean_ms"] == 300.0 and b["components"]["cite"]["mean_ms"] == 1.0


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
