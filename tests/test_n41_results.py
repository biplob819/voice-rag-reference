"""N4.1: the committed measured run. Its verdict is the one its committed summaries and the owner's readings give; every
summary is its turns'; the independent compare tool agrees; and the numbers RUN-STATE quotes (the verdict table, the
action table, the flipped questions) are what the committed turns hold (L-10, L-12).

Skips, visibly, until a complete N4.1 run is landed.
"""
import importlib.util
import json
from pathlib import Path

import pytest

from vrag import agent_eval, agent_prereg

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
RUN_STATE = ROOT / "specs" / "N4.1-agent-step" / "RUN-STATE.md"


def _tool():
    spec = importlib.util.spec_from_file_location("n41_compare", ROOT / "tools" / "n41_compare.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _complete_runs() -> list[str]:
    recs = [json.loads(p.read_text()) for p in sorted(RAW.glob("n41-*-landing.json"))]
    runs = [r["run"] for r in recs if r.get("status") == "complete"]
    if not runs:
        pytest.skip("no complete n41 run landed yet")
    return runs


def _turns(run, name):
    return [json.loads(x) for x in (RAW / f"{run}-{name}" / "turns.jsonl").read_text().splitlines()]


def test_each_complete_run_carries_the_verdict_its_summaries_and_readings_give():
    for run in _complete_runs():
        summaries = {n: json.loads((RAW / f"{run}-{n}" / "summary.json").read_text()) for n in agent_eval.RUNS}
        for n, s in summaries.items():
            config = json.loads((RAW / f"{run}-{n}" / "config.json").read_text())
            assert json.loads(json.dumps(agent_eval.summarize(_turns(run, n), config))) == s, n
        session = json.loads((RAW / f"{run}-session.json").read_text())
        assert session["readings"] == agent_prereg.READINGS and session["failed_step"] is None
        v = json.loads((RAW / f"{run}-verdict.json").read_text())
        assert v == json.loads(json.dumps(agent_eval.verdict(summaries, run, session["readings"])))


def test_the_independent_compare_tool_agrees_with_the_verdict():
    for run in _complete_runs():
        out = _tool().compare(RAW, run, ROOT / agent_eval.TRIGGER_REL)
        v = json.loads((RAW / f"{run}-verdict.json").read_text())
        for c in v["guard"]["checks"]:
            assert out["delta_original"][c["metric"]] == -c["drop"], c["metric"]
        assert out["rerun_diff"] == {m: d["diff"] for m, d in v["rerun"]["metrics"].items()}
        assert out["runs"]["step-r0"]["actions"] == v["actions"] and out["caps_hold"] and out["user_replies_scripted"]


def test_the_numbers_run_state_quotes_are_the_committed_turns():
    run = "n41-20261211T090649Z"
    if not (RAW / f"{run}-landing.json").is_file():
        pytest.skip(f"{run} is not landed")
    text = RUN_STATE.read_text(encoding="utf-8")
    a, b = _turns(run, "nostep-r0"), _turns(run, "step-r0")
    n11 = {t["question_id"]: t["answer"] for t in _turns("n11-20261209T131404Z", "r0")}
    assert all(t["answer"] == n11[t["question_id"]] for t in a[:100]), "nostep-r0 is N1.1's r0, answer for answer"
    assert "nostep-r0's 100 answers are N1.1 r0's, word for word" in text
    same = sum(1 for x, y in zip(a, b, strict=True) if x["answer"] == y["answer"])
    assert f"{same} of 124 answers are identical" in text
    assert all(t["action"] == "answer" and t["first_reply"] is None and t["n_llm_calls"] == 1 for t in b)
    assert "0 clarifying questions, 0 lookups and 0 fallbacks" in text
    pages = {json.loads(x)["id"]: json.loads(x).get("lookup_page")
             for x in (ROOT / agent_eval.TRIGGER_REL).read_text().splitlines() if x.strip()}
    look = [t for t in b if t["expected_action"] == "lookup"]
    assert len(look) == 8 and all(t["correct"] for t in look)
    assert all(any(i.startswith(pages[t["question_id"]] + ".md#") for i in t["retrieved_ids"]) for t in look)
    assert "On all 8 page-naming rows the named page was already among the passages" in text
    for f in ("correct", "grounded_correct", "citation_check_ok"):
        lost = [x["question_id"] for x, y in zip(a[:100], b[:100], strict=True) if x[f] and not y[f]]
        gained = [x["question_id"] for x, y in zip(a[:100], b[:100], strict=True) if not x[f] and y[f]]
        assert f"`{f}` lost {len(lost)} ({', '.join(lost)}), gained {len(gained)} ({', '.join(gained)})" in text, f
    v = json.loads((RAW / f"{run}-verdict.json").read_text())
    for c in v["guard"]["checks"]:
        assert f"| {c['metric']} | {c['without']} | {c['with']} | {c['drop']} | {'pass' if c['pass'] else 'FAIL'} |" in text
