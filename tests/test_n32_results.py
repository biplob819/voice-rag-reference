"""N3.2: the committed measured run. Its verdict is the one its committed summaries, turns, audio manifest and the
owner's readings give (D-36); the independent compare tool agrees on every number the verdict holds; the seed check,
the seed match and every turn's audio checksum hold; and the numbers RUN-STATE and the compute log quote are what the
committed files hold (L-10, L-12).

Skips, visibly, until a complete N3.2 run is landed.
"""
import importlib.util
import json
from pathlib import Path

import pytest

from vrag import n32, n32_prereg, optim, tts_questions

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
RUN_STATE = ROOT / "specs" / "N3.2-optimisations-same-audio" / "RUN-STATE.md"
RUN = "n32-20261212T112024Z"
REPEATS = ("v0", "v1", "v2")


def _tool():
    spec = importlib.util.spec_from_file_location("n32_compare", ROOT / "tools" / "n32_compare.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _complete_runs() -> list[str]:
    recs = [json.loads(p.read_text()) for p in sorted(RAW.glob("n32-*-landing.json"))]
    runs = [r["run"] for r in recs if r.get("status") == "complete"]
    if not runs:
        pytest.skip("no complete n32 run landed yet")
    return runs


def _json(name):
    return json.loads((RAW / name).read_text())


def _turns(run, name, rep):
    return [json.loads(x) for x in (RAW / f"{run}-{name}-{rep}" / "turns.jsonl").read_text().splitlines() if x]


def test_each_complete_run_carries_the_verdict_its_summaries_turns_and_readings_give():
    for run in _complete_runs():
        session = _json(f"{run}-session.json")
        assert session["readings"]["n32"] == n32_prereg.READINGS
        assert session["failed_step"] is None and session["group_failed"] == {}
        summaries = {n: {r: _json(f"{run}-{n}-{r}/summary.json") for r in REPEATS} for n in optim.CONFIGS}
        turns = {f"{n}-{r}": _turns(run, n, r) for n in optim.CONFIGS for r in REPEATS}
        rows = _json(f"{run}-audio-manifest.json")["rows"]
        again = n32.verdict(summaries, run, session["readings"]["n32"], rows, turns)
        assert _json(f"{run}-verdict.json") == json.loads(json.dumps(again))


def test_the_independent_compare_tool_agrees_with_the_verdict():
    for run in _complete_runs():
        out = _tool().compare_n32(RAW, run)
        v = _json(f"{run}-verdict.json")
        for key in ("p50_ms", "latency_pass", "guard_pass", "rerun_pass", "pass"):
            assert out["overall"][key] == v["overall"][key], key
        assert out["same_audio"]["problems"] == v["same_audio"]["problems"] == []
        assert out["same_audio"]["turns_checked"] == v["same_audio"]["turns_checked"]
        for name, c in v["configs"].items():
            assert out["before_after"][name]["after_ms"] == c["p50_ms"], name
            drops = {ln["metric"]: ln["drop"] for ln in c["guard"]["lines"]}
            assert {m: g["drop"] for m, g in out["guard_in_session"][name].items()} == drops, name
            assert out["rerun"][name] == c["rerun"]["pass"], name


def test_the_seed_check_and_the_seed_match_hold():
    for run in _complete_runs():
        sc = _json(f"{run}-seed-check.json")
        rows = _json(f"{run}-audio-manifest.json")
        assert sc["ok"] is True and sc["problems"] == []
        assert sc["n"] == tts_questions.SEED_CHECK_N and len(sc["loads"]) == 2 and sc["loads"][0] == sc["loads"][1]
        assert sc["seed"] == rows["seed"] == tts_questions.AUDIO_SEED
        first = rows["rows"][: sc["n"]]
        assert [r["id"] for r in first] == sc["ids"] and [r["sha256"] for r in first] == sc["loads"][0]


def test_every_turn_heard_the_sessions_audio():
    for run in _complete_runs():
        sha = {r["id"]: r["sha256"] for r in _json(f"{run}-audio-manifest.json")["rows"]}
        n = 0
        for name in optim.CONFIGS:
            for rep in REPEATS:
                ts = _turns(run, name, rep)
                assert {t["question_id"] for t in ts} == set(sha), (name, rep)
                assert all(t["question_audio_sha256"] == sha[t["question_id"]] for t in ts), (name, rep)
                n += len(ts)
        assert n == _json(f"{run}-verdict.json")["same_audio"]["turns_checked"]


def test_the_numbers_run_state_and_the_compute_log_quote_are_the_committed_files():
    if not (RAW / f"{RUN}-landing.json").is_file():
        pytest.skip(f"{RUN} is not landed")
    text = RUN_STATE.read_text(encoding="utf-8")
    v = _json(f"{RUN}-verdict.json")
    o = v["overall"]
    assert f"combined voice-to-voice p50 {o['p50_ms']:,.3f} ms" in text
    assert f"**N3.2 overall: {'PASS' if o['pass'] else 'FAIL'}**" in text
    for name, c in v["configs"].items():
        k = c["counts"]["v0"]
        drops = {ln["metric"]: ln["drop"] for ln in c["guard"]["lines"]}
        row = (f"| {name} | {c['p50_ms']:,.1f} | {k['correct']} ({drops['correct']}) | "
               f"{k['grounded_correct']} ({drops['grounded_correct']}) | {k['citation_check_ok']} "
               f"({drops['citation_check_ok']}) | {'pass' if c['guard']['pass'] else 'FAIL'} | "
               f"{'pass' if c['rerun']['pass'] else 'FAIL'} |")
        assert row in text, row
    s = _json(f"{RUN}-session.json")
    assert f"{s['session_hours']} session hours" in text
    assert f"{v['same_audio']['turns_checked']:,} turns" in text
    landing = _json(f"{RUN}-landing.json")
    assert f"{len(landing['files'])} files landed" in text and landing["zip_sha256"] in text
    assert s["prereg_sha256"] in text
    assert "version 1" in text and "QUEUED" in text and "version 2" in text
    assert "N3.1's FAIL stands" in text
    log = (ROOT / "docs" / "compute-log.md").read_text(encoding="utf-8")
    row = next(ln for ln in log.splitlines() if RUN in ln)
    assert f"| {s['session_hours']} | 0 |" in row and "version 1" in row and "version 2" in row
