"""N4.2: the committed measured run. Its verdict is the one its committed summaries and the owner's readings give; every
summary is its turns'; the independent compare tool agrees; and the numbers RUN-STATE quotes are what the committed
files hold (L-10, L-12).

Skips, visibly, until a complete N4.2 run is landed.
"""
import importlib.util
import json
from pathlib import Path

import pytest

from vrag import agent2_eval, agent2_prereg

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
RUN_STATE = ROOT / "specs" / "N4.2-agent-step-v2" / "RUN-STATE.md"
RUN = "n42-20261211T154853Z"


def _tool():
    spec = importlib.util.spec_from_file_location("n42_compare", ROOT / "tools" / "n42_compare.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _complete_runs() -> list[str]:
    recs = [json.loads(p.read_text()) for p in sorted(RAW.glob("n42-*-landing.json"))]
    runs = [r["run"] for r in recs if r.get("status") == "complete"]
    if not runs:
        pytest.skip("no complete n42 run landed yet")
    return runs


def _turns(run, name):
    return [json.loads(x) for x in (RAW / f"{run}-{name}" / "turns.jsonl").read_text().splitlines()]


def test_each_complete_run_carries_the_verdict_its_summaries_and_readings_give():
    for run in _complete_runs():
        summaries = {n: json.loads((RAW / f"{run}-{n}" / "summary.json").read_text()) for n in agent2_eval.RUNS}
        for n, s in summaries.items():
            config = json.loads((RAW / f"{run}-{n}" / "config.json").read_text())
            assert json.loads(json.dumps(agent2_eval.summarize(_turns(run, n), config))) == s, n
        session = json.loads((RAW / f"{run}-session.json").read_text())
        assert session["readings"] == agent2_prereg.READINGS and session["failed_step"] is None
        v = json.loads((RAW / f"{run}-verdict.json").read_text())
        assert v == json.loads(json.dumps(agent2_eval.verdict(summaries, run, session["readings"])))


def test_the_independent_compare_tool_agrees_with_the_verdict():
    for run in _complete_runs():
        out = _tool().compare(RAW, run, ROOT / "data" / "questions" / "k8s_agent_v1.jsonl")
        v = json.loads((RAW / f"{run}-verdict.json").read_text())
        for c in v["guard"]["checks"]:
            assert out["delta_original"][c["metric"]] == -c["drop"], c["metric"]
        assert out["rerun_diff"] == {m: d["diff"] for m, d in v["rerun"]["metrics"].items()}
        assert out["runs"]["step-r0"]["actions"] == v["actions"] and out["caps_hold"] and out["user_replies_scripted"]
        assert out["n11_published"]["delta"] == v["n11_published"]["delta"]


def test_the_numbers_run_state_quotes_are_the_committed_files():
    if not (RAW / f"{RUN}-landing.json").is_file():
        pytest.skip(f"{RUN} is not landed")
    text = RUN_STATE.read_text(encoding="utf-8")
    v = json.loads((RAW / f"{RUN}-verdict.json").read_text())
    for c in v["guard"]["checks"]:
        assert f"| {c['metric']} | {c['without']} | {c['with']} | {c['drop']} | {'pass' if c['pass'] else 'FAIL'} |" in text
    assert v["pass"] is True and "**N4.2 overall: PASS**" in text
    tr = v["trigger"]
    for f in ("correct", "grounded_correct", "citation_check_ok"):
        assert f"`{f}` {tr['without'][f]} to {tr['with'][f]}" in text, f
    smoke = json.loads((RAW / f"{RUN}-action-smoke.json").read_text())
    assert f"{smoke['n_actions']} of {smoke['n_rows']} smoke rows" in text
    a, b = _turns(RUN, "nostep-r0"), _turns(RUN, "step-r0")
    acts = v["actions"]
    assert f"clarify on {acts['clarify']['clarify']} of 16 ambiguous trigger rows" in text
    assert f"lookup on {acts['lookup']['lookup']} of 8 page-naming rows" in text
    n_lookup = sum(row["lookup"] for row in acts.values())
    assert f"{n_lookup} lookup in the whole run" in text
    acted = [y for y in b[:100] if y["action"] != "answer"]
    assert f"{len(acted)} of N1.1's 100 took an action" in text
    gained = [y["question_id"] for x, y in zip(a, b, strict=True) if y["set"] == "trigger" and not x["correct"] and y["correct"]]
    assert f"gained ({', '.join(gained)})" in text
    s = json.loads((RAW / f"{RUN}-step-r0" / "summary.json").read_text())
    r = s["router"]
    assert f"router call p50 {r['ms']['p50']:,.0f} ms, p95 {r['ms']['p95']:,.0f} ms" in text
    assert f"prompt tokens p50 {r['prompt_tokens']['p50']:,}" in text and f"max {r['completion_tokens']['max']}" in text
    t0 = json.loads((RAW / f"{RUN}-nostep-r0" / "summary.json").read_text())["turn_ms"]["all"]["p50"]
    assert f"turn p50 {t0:,.0f} ms without the step and {s['turn_ms']['all']['p50']:,.0f} ms with it" in text
    import statistics

    mids = [statistics.median(t["turn_ms"] for t in _turns(RUN, n)) for n in ("nostep-r0", "step-r0")]
    assert f"the midpoint medians are {mids[0]:,.0f} ms and {mids[1]:,.0f} ms" in text
    assert "Every percentile in this file is nearest-rank" in text
    k080 = next(y for y in b if y["question_id"] == "k8s-080")
    first5 = k080["retrieved_ids"][:5]  # the first pass's passages; the lookup's chunks follow them
    assert k080["action"] == "lookup" and all(i.startswith(k080["lookup_page"] + ".md#") for i in first5)
    assert "all 5 of k8s-080's first passages already came from tasks/extend-kubectl/kubectl-plugins.md" in text
    out = _tool().compare(RAW, RUN, ROOT / "data" / "questions" / "k8s_agent_v1.jsonl")
    na = out["no_action"]
    assert f"{na['identical']} of {na['n']} turns without an action" in text
