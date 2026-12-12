"""N3.1: the committed measured run. Its verdict is the one its committed summaries and the owner's readings give (D-29);
the independent compare tool agrees on every configuration's p50 and the before -> after change; and the numbers
RUN-STATE quotes are what the committed files hold (L-10, L-12).

Skips, visibly, until a complete N3.1 run is landed.
"""
import importlib.util
import json
from pathlib import Path

import pytest

from vrag import optim, optim_prereg

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
RUN_STATE = ROOT / "specs" / "N3.1-optimisations" / "RUN-STATE.md"
RUN = "n31-20261212T000812Z"
REPEATS = ("v0", "v1", "v2")


def _tool():
    spec = importlib.util.spec_from_file_location("n31_compare", ROOT / "tools" / "n31_compare.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _complete_runs() -> list[str]:
    recs = [json.loads(p.read_text()) for p in sorted(RAW.glob("n31-*-landing.json"))]
    runs = [r["run"] for r in recs if r.get("status") == "complete"]
    if not runs:
        pytest.skip("no complete n31 run landed yet")
    return runs


def _summaries(run):
    return {n: {r: json.loads((RAW / f"{run}-{n}-{r}" / "summary.json").read_text()) for r in REPEATS}
            for n in optim.CONFIGS}


def test_each_complete_run_carries_the_verdict_its_summaries_and_readings_give():
    for run in _complete_runs():
        session = json.loads((RAW / f"{run}-session.json").read_text())
        assert session["readings"]["n31"] == optim_prereg.READINGS and session["failed_step"] is None
        assert session["group_failed"] == {}
        v = json.loads((RAW / f"{run}-verdict.json").read_text())
        assert v == json.loads(json.dumps(optim.opt_verdict(_summaries(run), run, session["readings"]["n31"])))


def test_the_independent_compare_tool_agrees_with_the_verdict():
    for run in _complete_runs():
        out = _tool().compare(RAW, run)
        v = json.loads((RAW / f"{run}-verdict.json").read_text())
        for name, c in v["configs"].items():
            assert out["before_after"][name]["after_ms"] == c["p50_ms"], name
        for change, d in v["changes"].items():
            assert out["before_after"][d["config"]]["delta_ms"] == pytest.approx(d["delta_ms"]), change


def test_the_numbers_run_state_quotes_are_the_committed_files():
    if not (RAW / f"{RUN}-landing.json").is_file():
        pytest.skip(f"{RUN} is not landed")
    text = RUN_STATE.read_text(encoding="utf-8")
    v = json.loads((RAW / f"{RUN}-verdict.json").read_text())
    o = v["overall"]
    assert o["pass"] is False and o["latency_pass"] is True and o["guard_pass"] is False and o["rerun_pass"] is True
    assert f"combined voice-to-voice p50 {o['p50_ms']:,.3f} ms" in text and "**N3.1 overall: FAIL**" in text
    for name, c in v["configs"].items():
        k = c["counts"]["v0"]
        drops = {ln["metric"]: ln["drop"] for ln in c["guard"]["lines"]}
        row = (f"| {name} | {c['p50_ms']:,.1f} | {k['correct']} ({drops['correct']}) | "
               f"{k['grounded_correct']} ({drops['grounded_correct']}) | {k['citation_check_ok']} "
               f"({drops['citation_check_ok']}) | {'pass' if c['guard']['lines'] and all(ln['pass'] for ln in c['guard']['lines']) else 'FAIL'} |")
        assert row in text, row
    s = json.loads((RAW / f"{RUN}-session.json").read_text())
    assert f"{s['session_hours']} session hours" in text
    steps = s["steps_min"]
    setup = list(steps)[:list(steps).index("verify-questions") + 1]  # gpu-check through verify-questions
    total = round(sum(steps[k] for k in setup), 2)
    with_engine = round(total + steps["vllm-start-base"] + steps["llm-smoke-base"], 2)
    assert f"setup {total} min (gpu-check through verify-questions, from session.json's steps_min)" in text
    assert f"{with_engine} min with the first vLLM start and its LLM smoke" in text
    assert "setup about 14 min" not in text, "a number that does not trace to results/ (verifier, 2026-12-12)"
    assert "The evidence points to the audio, not the pipeline" in text and "no same-audio control" in text
    assert "L-22" in text
    a = {t["question_id"]: t for t in map(json.loads, (RAW / "n21-20261210T190959Z-v0" / "turns.jsonl").read_text().splitlines())}
    b = {t["question_id"]: t for t in map(json.loads, (RAW / f"{RUN}-baseline-v0" / "turns.jsonl").read_text().splitlines())}
    same_tr = sum(1 for q in a if a[q]["transcript"] == b[q]["transcript"])
    lost = [q for q in a if a[q]["correct"] and not b[q]["correct"]]
    assert f"{same_tr} of 100 transcripts" in text and f"{len(lost)} correct answers lost" in text
    assert all(a[q]["transcript"] != b[q]["transcript"] for q in lost)
    assert all(a[q]["answer"] == b[q]["answer"] for q in a if a[q]["transcript"] == b[q]["transcript"])
