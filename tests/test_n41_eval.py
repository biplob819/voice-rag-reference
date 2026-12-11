"""N4.1: the run with and without the step (text mode, as N1.1), the per-turn record, the summary, the owner's readings
(OWNER TO SET), the verdict, the prereg amendment, the backend smoke's memory guard (D-25) and the memory plan.
Offline, with fakes and the fixture docs. Nothing here is a result."""
import json
import re
from pathlib import Path

import pytest
from n11_fakes import LLMServer, fake_gpu_stack

from vrag import agent, agent_eval, agent_prereg, gpu_plan
from vrag import evaluate as ev
from vrag.agent_prereg import OWNER_TO_SET
from vrag.evaluate import RATE_FIELDS

ROOT = Path(__file__).resolve().parents[1]
FX = Path(__file__).parent / "fixtures"
DOCS = FX / "k8s_docs"
QS, TQS = FX / "questions.jsonl", FX / "agent_questions.jsonl"
READINGS_SET = {"max_drop": "2", "guard_metrics": "correct+grounded+citation-check", "guard_reference": "in-session",
                "guard_set": "original-100", "trigger_reading": "report", "rerun_scope": "step",
                "unneeded_actions": "report", "voice_measure": "text-only"}


def _run(tmp, url, step, *extra):
    out = tmp / f"run-{step}"
    code = agent_eval.main(["run", "--backend", "local", "--retrieval", "fake", "--docs", str(DOCS), "--questions",
                            str(QS), "--trigger-questions", str(TQS), "--out", str(out), "--llm-base-url", url,
                            "--llm-model", "m", "--step", step, "--config-id", step, "--k-search", "8", "--k-final", "4",
                            *extra])
    return code, out


def _turns(out):
    return [json.loads(x) for x in (out / "turns.jsonl").read_text().splitlines()]


# ---------- the question sets ----------


def test_the_sets_are_the_100_then_the_trigger_set_each_tagged():
    rows = agent_eval.load_sets(QS, TQS)
    assert [r["set"] for r in rows] == ["original"] * 4 + ["trigger"] * 2
    assert [r["expected_action"] for r in rows] == ["answer"] * 4 + ["clarify", "lookup"]


def test_the_real_sets_load_together():
    rows = agent_eval.load_sets(ROOT / agent_eval.TEXT_REL, ROOT / agent_eval.TRIGGER_REL)
    assert sum(r["set"] == "original" for r in rows) == 100 and sum(r["set"] == "trigger" for r in rows) >= 12
    assert {r["expected_action"] for r in rows if r["set"] == "trigger"} == {"clarify", "lookup"}


# ---------- the run ----------


def test_step_off_is_the_n11_path_request_for_request_and_turn_for_turn(tmp_path):
    with LLMServer() as srv:
        assert _run(tmp_path, srv.url, "off")[0] == 0
        agent_bodies = list(srv.bodies)
        srv.bodies.clear()
        n11_out = tmp_path / "n11"
        assert ev.main(["run", "--backend", "local", "--retrieval", "fake", "--docs", str(DOCS), "--questions",
                        str(agent_eval.write_union(QS, TQS, tmp_path / "union.jsonl")), "--out", str(n11_out),
                        "--llm-base-url", srv.url, "--llm-model", "m", "--config-id", "off", "--k-search", "8",
                        "--k-final", "4"]) == 0
        assert agent_bodies == srv.bodies, "the same request bodies, in the same order"
    a, b = _turns(tmp_path / "run-off"), _turns(n11_out)
    for ta, tb in zip(a, b, strict=True):
        assert {k: ta[k] for k in tb if k != "trace_id"} == {k: tb[k] for k in tb if k != "trace_id"}
        assert ta["action"] == "answer" and ta["n_llm_calls"] == 1 and ta["step"] is False


def test_step_on_records_every_turns_action_and_the_summary_counts_them(tmp_path):
    with LLMServer() as srv:
        code, out = _run(tmp_path, srv.url, "on")
    assert code == 0
    turns, s = _turns(out), json.loads((out / "summary.json").read_text())
    by_id = {t["question_id"]: t for t in turns}
    assert by_id["fx-a01"]["action"] == "clarify" and by_id["fx-a01"]["user_simulated"] is True
    assert by_id["fx-a01"]["user_reply"] == "I mean how long a deleted Pod gets before it is killed."
    assert by_id["fx-l01"]["action"] in ("lookup", "answer")
    for t in turns:
        assert t["step"] is True and 1 <= t["n_llm_calls"] <= agent.MAX_LLM_CALLS and t["n_actions"] <= 1
        assert t["expected_action"] == ("answer" if t["set"] == "original" else
                                        {"fx-a01": "clarify", "fx-l01": "lookup"}[t["question_id"]])
        assert isinstance(t["turn_ms"], float) and t["turn_ms"] > 0
    assert s["by_set"]["original"]["n"] == 4 and s["by_set"]["trigger"]["n"] == 2
    for f in RATE_FIELDS:
        assert s["by_set"]["original"]["counts"][f] + s["by_set"]["trigger"]["counts"][f] == s["counts"][f]
        assert sum(a["counts"][f] for a in s["by_action"].values()) == s["counts"][f]
    assert sum(sum(row.values()) for row in s["actions"].values()) == len(turns)
    assert s["actions"]["clarify"]["clarify"] == 1
    assert s["n_llm_calls"] == sum(t["n_llm_calls"] for t in turns) and s["max_llm_calls_per_turn"] <= 2
    assert s["n_unneeded_actions"] == sum(1 for t in turns if t["set"] == "original" and t["action"] != "answer")
    assert "prereg" not in s, "the N1.1 bars are not judged on this run; the N4.1 verdict is"
    c = json.loads((out / "config.json").read_text())
    assert c["step"] is True and c["agent_prompt_id"] == "agent-v1" and c["agent_caps"] == agent.CAPS
    assert c["trigger_questions_sha256"] == ev._sha256(TQS) and c["questions_sha256"] == ev._sha256(QS)


def test_the_run_refuses_a_hosted_llm(tmp_path):
    assert _run(tmp_path, "https://integrate.api.nvidia.com/v1", "on")[0] == 2
    assert not (tmp_path / "run-on").exists()


def test_an_llm_error_fails_the_step_and_three_in_a_row_stop_it(tmp_path):
    with LLMServer(mode="flaky:2") as srv:
        code, out = _run(tmp_path, srv.url, "on")
    assert code == ev.EXIT_LLM_ERRORS and json.loads((out / "summary.json").read_text())["n_llm_errors"] == 1
    with LLMServer(mode="die:1") as srv:
        code, out = _run(tmp_path / "dead", srv.url, "on")
    assert code == ev.EXIT_LLM_DOWN and not (out / "summary.json").exists()


# ---------- the readings ----------


OWNER_ANSWER = "Accept all (Recommended)"  # D-31: the owner's answer to OD-1 to OD-8, 2026-12-11
TRIGGER_ANSWER = "Fix both (Recommended)"  # D-31: the owner's answer on the trigger set's a09 and a15


def test_the_readings_are_the_owners_answer_d31():
    """D-31: "Accept all (Recommended)": every reading is the recommendation spec.md put first."""
    assert agent_prereg.READINGS == agent_prereg.RECOMMENDED == READINGS_SET
    assert agent_prereg.readings_problems() == [] and agent_eval.main(["readings"]) == 0


def test_d31_holds_the_owners_words_and_marks_the_expansion_as_the_orchestrators_reading():
    text = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    d31 = text[text.index("## D-31:"):]
    assert "Decided by:** owner" in d31 and f'"{OWNER_ANSWER}"' in d31 and f'"{TRIGGER_ANSWER}"' in d31
    assert "the expansion is the orchestrator's" in d31
    for k, v in READINGS_SET.items():
        assert f"`{k}` = `{v}`" in d31, k


def test_while_any_reading_is_unset_the_readings_command_refuses(monkeypatch):
    monkeypatch.setattr(agent_prereg, "READINGS", dict.fromkeys(agent_prereg.CHOICES, OWNER_TO_SET))
    assert agent_prereg.readings_problems() == [f"{k}: {OWNER_TO_SET}" for k in agent_prereg.CHOICES]
    assert agent_eval.main(["readings"]) == 1


def test_the_choices_are_the_spec_ods_and_the_recommendation_comes_first():
    spec = (ROOT / "specs" / "N4.1-agent-step" / "spec.md").read_text(encoding="utf-8")
    for n, (k, choices) in enumerate(agent_prereg.CHOICES.items(), start=1):
        line = next(ln for ln in spec.splitlines() if ln.startswith(f"- **OD-{n}, `{k}`"))
        assert f"Recommended: `{agent_prereg.RECOMMENDED[k]}`" in line, k
        for c in choices:
            assert f"`{c}`" in line, (k, c)
    assert set(agent_prereg.RECOMMENDED) == set(agent_prereg.CHOICES)


@pytest.mark.parametrize("key", list(READINGS_SET))
def test_one_unset_or_unknown_reading_is_named(key):
    assert agent_prereg.readings_problems(dict(READINGS_SET, **{key: OWNER_TO_SET})) == [f"{key}: {OWNER_TO_SET}"]
    bad = agent_prereg.readings_problems(dict(READINGS_SET, **{key: "something else"}))
    assert bad == [f"{key}: 'something else' is not one of {agent_prereg.CHOICES[key]}"]


def test_n11_published_needs_the_original_100():
    r = dict(READINGS_SET, guard_reference="n11-published", guard_set="all")
    want = "guard_reference n11-published counts only N1.1's 100: guard_set must be original-100"
    assert agent_prereg.readings_problems(r) == [want]


def test_the_readings_command_writes_what_it_read(tmp_path, monkeypatch):
    monkeypatch.setattr(agent_prereg, "READINGS", dict(READINGS_SET))
    assert agent_eval.main(["readings", "--json", str(tmp_path / "r.json")]) == 0
    assert json.loads((tmp_path / "r.json").read_text()) == READINGS_SET


def test_n11s_published_counts_are_the_committed_r0():
    s = json.loads((ROOT / "results" / "raw" / f"{agent_prereg.N11_RUN}-r0" / "summary.json").read_text())
    assert agent_prereg.N11_PUBLISHED == {k: s["counts"][k] for k in ("correct", "grounded_correct", "citation_check_ok")}


# ---------- the verdict, on hand-made summaries ----------


def _counts(c, g, k):
    return {f: 0 for f in RATE_FIELDS} | {"correct": c, "grounded_correct": g, "citation_check_ok": k}


def _summary(orig=(88, 68, 81), trig=(5, 3, 10), unneeded=0, step=True, **kw):
    o, t = _counts(*orig), _counts(*trig)
    s = {"simulated": False, "step": step, "n_questions": 124, "rubric_version": "vrag-evalkit-3",
         "counts": {f: o[f] + t[f] for f in RATE_FIELDS}, "n_llm_errors": 0, "n_degenerate": 0, "n_bad_logprob": 0,
         "by_set": {"original": {"n": 100, "counts": o}, "trigger": {"n": 24, "counts": t}},
         "n_unneeded_actions": unneeded, "actions": {"answer": {"answer": 100}}}
    return s | kw


def _sums(without=(88, 68, 81), with_=(88, 68, 81), r1=None, trig_without=(5, 3, 10), trig_with=(12, 9, 18), unneeded=0):
    return {"nostep-r0": _summary(without, trig_without, step=False),
            "step-r0": _summary(with_, trig_with, unneeded),
            "step-r1": _summary(r1 or with_, trig_with, unneeded)}


def test_the_verdict_refuses_while_any_reading_is_unset():
    with pytest.raises(agent_eval.VerdictError, match=OWNER_TO_SET):
        agent_eval.verdict(_sums(), "n41-x", dict.fromkeys(agent_prereg.CHOICES, OWNER_TO_SET))


@pytest.mark.parametrize("drop, ok", [(0, True), (2, True), (3, False)])
def test_each_guarded_count_may_fall_at_most_max_drop(drop, ok):
    for n, metric in enumerate(("correct", "grounded_correct", "citation_check_ok")):
        with_ = [88, 68, 81]
        with_[n] -= drop
        v = agent_eval.verdict(_sums(with_=tuple(with_), r1=tuple(with_)), "n41-x", READINGS_SET)
        assert v["guard"]["pass"] is ok and v["pass"] is ok, (metric, drop)
        check = next(c for c in v["guard"]["checks"] if c["metric"] == metric)
        assert check["drop"] == drop and check["without"] == [88, 68, 81][n]


def test_correct_plus_grounded_does_not_guard_the_citation_check():
    r = dict(READINGS_SET, guard_metrics="correct+grounded")
    v = agent_eval.verdict(_sums(with_=(88, 68, 70), r1=(88, 68, 70)), "n41-x", r)
    assert v["guard"]["pass"] and {c["metric"] for c in v["guard"]["checks"]} == {"correct", "grounded_correct"}


def test_a_gain_is_never_a_drop():
    v = agent_eval.verdict(_sums(with_=(95, 80, 90)), "n41-x", READINGS_SET)
    assert v["pass"] and all(c["drop"] < 0 for c in v["guard"]["checks"])


def test_the_reference_can_be_n11s_published_counts_or_both():
    sums = _sums(without=(80, 60, 75), with_=(85, 66, 80))  # better than in-session, 3 below N1.1 on correctness
    assert agent_eval.verdict(sums, "n41-x", READINGS_SET)["pass"]
    for ref in ("n11-published", "both"):
        v = agent_eval.verdict(sums, "n41-x", dict(READINGS_SET, guard_reference=ref))
        assert not v["pass"] and any(c["reference"] == "n11-published" and not c["pass"] for c in v["guard"]["checks"])


def test_the_guard_set_all_counts_the_trigger_set_too():
    sums = _sums(trig_without=(10, 8, 12), trig_with=(5, 3, 8))
    assert agent_eval.verdict(sums, "n41-x", READINGS_SET)["pass"]
    assert not agent_eval.verdict(sums, "n41-x", dict(READINGS_SET, guard_set="all"))["pass"]


def test_the_trigger_set_is_reported_or_must_be_no_worse():
    sums = _sums(trig_without=(10, 8, 12), trig_with=(9, 8, 12))
    v = agent_eval.verdict(sums, "n41-x", READINGS_SET)
    assert v["trigger"]["judged"] is False and v["trigger"]["pass"] is None and v["pass"]
    assert v["trigger"]["delta"]["correct"] == -1
    v = agent_eval.verdict(sums, "n41-x", dict(READINGS_SET, trigger_reading="no-worse"))
    assert v["trigger"]["pass"] is False and not v["pass"]


@pytest.mark.parametrize("r1, ok", [((86, 66, 0), True), ((85, 68, 81), False), ((88, 65, 81), False)])
def test_the_seeded_rerun_is_within_2_on_correct_and_grounded(r1, ok):
    v = agent_eval.verdict(_sums(r1=r1), "n41-x", READINGS_SET)
    assert v["rerun"]["pass"] is ok and v["pass"] is ok
    v = agent_eval.verdict(_sums(r1=r1), "n41-x", dict(READINGS_SET, rerun_scope="report"))
    assert v["rerun"]["judged"] is False and v["pass"]


@pytest.mark.parametrize("n, ok", [(5, True), (6, False)])
def test_unneeded_actions_are_reported_or_bounded_at_5(n, ok):
    v = agent_eval.verdict(_sums(unneeded=n), "n41-x", READINGS_SET)
    assert v["unneeded_actions"]["n"] == n and v["pass"]
    v = agent_eval.verdict(_sums(unneeded=n), "n41-x", dict(READINGS_SET, unneeded_actions="at-most-5"))
    assert v["unneeded_actions"]["pass"] is ok and v["pass"] is ok


@pytest.mark.parametrize("name, edit, needle", [
    ("step-r1", None, "step-r1: no summary"),
    ("step-r0", {"simulated": True}, "simulated"),
    ("nostep-r0", {"n_llm_errors": 1}, "LLM error"),
    ("step-r0", {"n_degenerate": 1}, "degenerate"),
    ("step-r0", {"n_bad_logprob": 2}, "log-probabilit"),
    ("nostep-r0", {"step": True}, "step"),
    ("step-r0", {"step": False}, "step"),
])
def test_the_verdict_refuses_an_unusable_run(name, edit, needle):
    sums = _sums()
    if edit is None:
        del sums[name]
    else:
        sums[name] = sums[name] | edit
    with pytest.raises(agent_eval.VerdictError, match=needle):
        agent_eval.verdict(sums, "n41-x", READINGS_SET)


def test_the_rerun_is_not_needed_when_it_is_only_reported():
    sums = _sums()
    del sums["step-r1"]
    v = agent_eval.verdict(sums, "n41-x", dict(READINGS_SET, rerun_scope="report"))
    assert v["rerun"]["judged"] is False and v["rerun"]["unavailable"] and v["pass"]


def test_the_verdict_command_writes_the_file_only_with_the_readings_set(tmp_path, monkeypatch):
    run = "n41-20261211T000000Z"
    for name, s in _sums().items():
        (tmp_path / f"{run}-{name}").mkdir()
        (tmp_path / f"{run}-{name}" / "summary.json").write_text(json.dumps(s))
    monkeypatch.setattr(agent_prereg, "READINGS", dict.fromkeys(agent_prereg.CHOICES, OWNER_TO_SET))
    assert agent_eval.main(["verdict", "--raw", str(tmp_path), "--run", run]) == 1
    assert not (tmp_path / f"{run}-verdict.json").exists()
    monkeypatch.setattr(agent_prereg, "READINGS", dict(READINGS_SET))
    assert agent_eval.main(["verdict", "--raw", str(tmp_path), "--run", run]) == 0
    v = json.loads((tmp_path / f"{run}-verdict.json").read_text())
    assert v["pass"] is True and v["readings"] == READINGS_SET


# ---------- the prereg ----------


def test_the_prereg_has_the_dated_n41_amendment_after_n31s_and_every_slot_is_filled():
    text = (ROOT / "docs" / "prereg.md").read_text(encoding="utf-8")
    start = text.index("N4.1 amendment, 2026-12-11")
    # Its own section: from its heading to the next amendment heading (N4.2's follows it; D-32), or the end.
    nxt = re.search(r"^N\d\.\d amendment", text[start + 1:], re.MULTILINE)
    amend = text[start:start + 1 + nxt.start()] if nxt else text[start:]
    heads = re.findall(r"^(N\d\.\d amendment(?: \d)?), (\d{4}-\d{2}-\d{2})", text, re.MULTILINE)
    names = [h for h, _ in heads]
    assert names.index("N4.1 amendment") == names.index("N3.1 amendment") + 1, "in date order, after N3.1's"
    assert [d for _, d in heads] == sorted(d for _, d in heads)
    for needle in ("D-30", "D-31", "before any measured N4.1 run", "no quality regression", "nostep-r0", "step-r0",
                   "step-r1", "specs/N4.1-agent-step/spec.md", "src/vrag/agent_prereg.py", "No threshold above is changed"):
        assert needle in amend, needle
    assert OWNER_TO_SET not in amend and f'"{OWNER_ANSWER}"' in amend
    for n, (k, v) in enumerate(READINGS_SET.items(), start=1):
        assert f"OD-{n}, `{k}` `{v}`" in amend, k
    assert "under 2.5 seconds" in text[:start] and "at least 90%" in text[:start], "the thresholds above are unchanged"


# ---------- the backend smoke and the memory plan (D-25) ----------


def test_the_backend_smoke_fails_without_headroom(tmp_path, monkeypatch):
    with fake_gpu_stack():
        monkeypatch.setenv("FAKE_GPU_PEAK_MIB", "9000")
        assert agent_eval.main(["backend-smoke", "--out", str(tmp_path / "ok.json")]) == 0
        rec = json.loads((tmp_path / "ok.json").read_text())
        assert rec["ok"] and rec["gpu_memory"]["max_allocated_mib"] == 9000
        monkeypatch.setenv("FAKE_GPU_PEAK_MIB", "14500")
        assert agent_eval.main(["backend-smoke", "--out", str(tmp_path / "full.json")]) == 1
        rec = json.loads((tmp_path / "full.json").read_text())
        assert not rec["ok"] and any("headroom" in p for p in rec["problems"])


def test_the_memory_plan_reads_the_agent_commands():
    run = ["-m", "vrag.agent_eval", "run", "--backend", "local", "--step", "on", "--embed-device", "cuda:0"]
    assert [x.model for x in gpu_plan.loads_for(run)] == [gpu_plan.EMBED_MODEL, gpu_plan.RERANK_MODEL]
    assert [x.model for x in gpu_plan.loads_for(["-m", "vrag.agent_eval", "backend-smoke"])] == \
        [gpu_plan.EMBED_MODEL, gpu_plan.RERANK_MODEL]
    assert gpu_plan.loads_for(run[:4] + ["fake"]) == []


# ---------- mutation pass 1 findings ----------


def test_the_summary_counts_any_action_on_the_100_as_unneeded_and_has_no_n11_bars(tmp_path):
    with LLMServer() as srv:
        _, out = _run(tmp_path, srv.url, "on")
    turns = _turns(out)
    config = json.loads((out / "config.json").read_text()) | {"simulated": False}
    for n, action in enumerate(("lookup", "fallback", "clarify")):
        turns[n] = turns[n] | {"action": action}
    s = agent_eval.summarize(turns, config)
    assert s["n_unneeded_actions"] == 3 and "prereg" not in s


def test_both_references_are_checked_with_both():
    v = agent_eval.verdict(_sums(), "n41-x", dict(READINGS_SET, guard_reference="both"))
    assert set(v["guard"]["references"]) == {"in-session", "n11-published"}
    assert {c["reference"] for c in v["guard"]["checks"]} == {"in-session", "n11-published"}


def test_a_voice_measurement_is_refused_until_it_is_built():
    problems = agent_prereg.readings_problems(dict(READINGS_SET, voice_measure="text-and-voice"))
    assert problems and "not built" in problems[0]
