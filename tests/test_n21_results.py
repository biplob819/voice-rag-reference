"""N2.1: the committed measured runs. The verdict in <RUN>-prereg.json is the one its committed summaries and WER records
give, and the per-stage latency breakdown quoted in the records (tools/n21_stage_breakdown.py, L-17) reproduces the
summaries' own percentiles and adds up to each turn's voice-to-voice time.

Skips, visibly, until a complete N2.1 run is landed.
"""
import importlib.util
import json
from pathlib import Path

import pytest

from vrag import voice_eval, wer_sets
from vrag.voice_prereg import READINGS

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
STAGES = ("asr", "embed", "search", "rerank", "llm", "cite", "ttft", "ttfa", "tts", "voice_to_voice",
          "voice_to_voice_answered")


def _tool():
    spec = importlib.util.spec_from_file_location("n21_stage_breakdown", ROOT / "tools" / "n21_stage_breakdown.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _complete_runs() -> list[str]:
    recs = [json.loads(p.read_text()) for p in sorted(RAW.glob("n21-*-landing.json"))]
    runs = [r["run"] for r in recs if r.get("status") == "complete"]
    if not runs:
        pytest.skip("no complete n21 run landed yet")
    return runs


def _summaries(run):
    return {rep: json.loads((RAW / f"{run}-{rep}" / "summary.json").read_text()) for rep in voice_eval.REPEATS}


def test_each_complete_run_carries_the_verdict_its_summaries_and_records_give():
    for run in _complete_runs():
        verdict = json.loads((RAW / f"{run}-prereg.json").read_text())
        records = {name: json.loads(voice_eval.wer_record_path(RAW, run, name).read_text()) for name in wer_sets.WER_SETS}
        again = voice_eval.voice_verdict(_summaries(run), run, READINGS, records)
        assert verdict == json.loads(json.dumps(again))


def test_the_rerun_is_published_as_it_was_judged():
    """Run n21-20261210T190959Z (tag n21-measured-v2, D-26): the prereg as a whole fails on latency."""
    run = "n21-20261210T190959Z"
    if run not in _complete_runs():
        pytest.skip(f"{run} is not landed")
    v = json.loads((RAW / f"{run}-prereg.json").read_text())
    assert v["prereg_pass"] is False
    assert v["latency"]["pass"] is False and v["latency"]["p50_ms"] == 4878.058 and v["latency"]["max_ms"] == 2500
    assert v["wer"]["judged"] is True and v["wer"]["pass"] is True and (v["wer"]["errors"], v["wer"]["ref_words"]) == (
        2378, 42916)
    assert v["rerun_pass"] is True and all(x["diff"] == 0 for x in v["rerun"].values())
    assert v["quality"]["judged"] is False and (v["quality"]["answer_correctness"], v["quality"]["grounded_correct"]) == (
        73, 66)


def test_the_stage_breakdown_reproduces_the_summaries_and_adds_up():
    tool = _tool()
    for run in _complete_runs():
        b = tool.breakdown(RAW, run)
        sums = _summaries(run)
        for rep, s in sums.items():
            for stage in STAGES:
                assert b["per_repeat"][rep][stage] == s["latency_ms"][stage]["p50"], (rep, stage)
        verdict = json.loads((RAW / f"{run}-prereg.json").read_text())
        assert b["pooled"]["voice_to_voice"]["p50"] == verdict["latency"]["p50_ms"]
        assert b["n_turns"] == 3 * 100 and b["max_gap_ms"] < 5, "each turn's stages add up to its voice-to-voice"
        parts = [b["components"][c]["mean_ms"] for c in tool.COMPONENTS]
        assert abs(sum(parts) - b["pooled"]["voice_to_voice"]["mean_ms"]) < 0.01
        assert abs(sum(b["components"][c]["share_pct"] for c in tool.COMPONENTS) - 100) < 0.01
        assert b["median_turn"]["voice_to_voice_ms"] == verdict["latency"]["p50_ms"]


def test_the_breakdown_tool_prints_a_table(capsys):
    tool = _tool()
    run = _complete_runs()[-1]
    assert tool.main(["--run", run]) == 0
    out = capsys.readouterr().out
    for word in ("ASR", "rerank", "LLM to first token", "TTS to first audio", "voice-to-voice", run):
        assert word in out


def test_the_breakdown_tool_imports_nothing_from_vrag():
    """Verifier FAIL (N2.1): the tool checked the summaries with the very percentile function that made them, so a
    fault there would agree with itself. It has its own nearest-rank and repeats, and imports no vrag module."""
    import ast

    src = (ROOT / "tools" / "n21_stage_breakdown.py").read_text(encoding="utf-8")
    names = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            names |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            names.add(node.module or "")
        elif isinstance(node, ast.Call):  # the verifier's second nit: an import by name is not an import statement
            called = getattr(node.func, "id", getattr(node.func, "attr", ""))
            assert called not in ("__import__", "import_module", "run_path", "run_module"), f"line {node.lineno}"
    assert not [n for n in names if n == "vrag" or n.startswith("vrag.") or n in ("importlib", "runpy")], names
    assert "sys.path.insert" not in src, "nothing put on the path to reach src/"
    assert _tool().REPEATS == ("v0", "v1", "v2")


@pytest.mark.parametrize("values, p, want", [
    ([5.0], 50, 5.0), ([5.0], 95, 5.0),
    ([3.0, 1.0, 2.0], 50, 2.0),            # ceil(1.5) = 2nd of 1, 2, 3
    ([4.0, 1.0, 3.0, 2.0], 50, 2.0),       # ceil(2.0) = 2nd: nearest rank never interpolates
    ([1.0, 2.0, 3.0, 4.0, 5.0], 50, 3.0),  # ceil(2.5) = 3rd; round() would give the 2nd (the verifier's N2.1 nit)
    ([float(i) for i in range(1, 101)], 95, 95.0),
    ([float(i) for i in range(1, 101)], 50, 50.0),
    ([float(i) for i in range(1, 301)], 50, 150.0),
    ([1.0, 2.0], 0, 1.0), ([1.0, 2.0], 100, 2.0),
    ([], 50, None),
])
def test_the_tools_own_nearest_rank(values, p, want):
    assert _tool().nearest_rank(values, p) == want
