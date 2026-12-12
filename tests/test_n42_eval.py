"""N4.2: the run with and without the router step (text mode, as N1.1 and N4.1), the action smoke (L-21's control), the
owner's readings (OWNER TO SET), the verdict, the prereg amendment and the memory plan. Offline, with fakes and the
fixture docs. Nothing here is a result."""
import json
import re
from pathlib import Path

import pytest
from n11_fakes import LLMServer

from vrag import agent2, agent2_eval, agent2_prereg, agent_eval, agent_prereg, gpu_plan
from vrag import evaluate as ev
from vrag.agent2_prereg import OWNER_TO_SET

ROOT = Path(__file__).resolve().parents[1]
FX = Path(__file__).parent / "fixtures"
DOCS = FX / "k8s_docs"
QS, TQS = FX / "questions.jsonl", FX / "agent_questions.jsonl"
D31 = {"max_drop": "2", "guard_metrics": "correct+grounded+citation-check", "guard_reference": "in-session",
       "guard_set": "original-100", "trigger_reading": "report", "rerun_scope": "step", "unneeded_actions": "report",
       "voice_measure": "text-only"}
READINGS_SET = {"design": "router-call", **D31, "smoke_min_actions": "1"}


def _args(url, out, *extra):
    return ["--backend", "local", "--retrieval", "fake", "--docs", str(DOCS), "--questions", str(QS),
            "--trigger-questions", str(TQS), "--out", str(out), "--llm-base-url", url, "--llm-model", "m",
            "--k-search", "8", "--k-final", "4", *extra]


def _run(tmp, url, step):
    out = tmp / f"run-{step}"
    return agent2_eval.main(["run", *_args(url, out, "--step", step, "--config-id", step)]), out


def _turns(out):
    return [json.loads(x) for x in (out / "turns.jsonl").read_text().splitlines()]


# ---------- the run ----------


def test_step_off_is_n41s_step_off(tmp_path):
    with LLMServer() as srv:
        assert _run(tmp_path, srv.url, "off")[0] == 0
        bodies = list(srv.bodies)
        srv.bodies.clear()
        out = tmp_path / "n41"
        assert agent_eval.main(["run", *_args(srv.url, out, "--step", "off", "--config-id", "off")]) == 0
        assert bodies == srv.bodies
    for a, b in zip(_turns(tmp_path / "run-off"), _turns(out), strict=True):
        assert {k: a[k] for k in b if k != "turn_ms"} == {k: b[k] for k in b if k != "turn_ms"}


def test_on_every_turn_without_an_action_the_answer_request_is_the_step_off_request(tmp_path):
    with LLMServer() as srv:
        assert _run(tmp_path, srv.url, "off")[0] == 0
        off = list(srv.bodies)
        srv.bodies.clear()
        assert _run(tmp_path, srv.url, "on")[0] == 0
        on = list(srv.bodies)
    routers = [b for b in on if "structured_outputs" in b]
    answers = [b for b in on if "structured_outputs" not in b]
    turns = _turns(tmp_path / "run-on")
    assert len(routers) == len(turns) == len(answers) == len(off)
    for b in routers:
        assert b["structured_outputs"] == {"json": agent2.ROUTER_SCHEMA} and b["max_tokens"] == agent2.ROUTER_MAX_TOKENS
        assert b["messages"][0]["content"] == agent2.ROUTER_PROMPT and b["logprobs"] is True
        assert (b["temperature"], b["top_p"], b["top_k"], b["repetition_penalty"], b["seed"]) == (0.0, 1.0, -1, 1.0, 0)
        assert {k: b[k] for k in ("temperature", "top_p", "top_k", "repetition_penalty", "seed")} == \
            {k: answers[0][k] for k in ("temperature", "top_p", "top_k", "repetition_penalty", "seed")}
    acted = [n for n, t in enumerate(turns) if t["action"] in ("clarify", "lookup")]
    assert acted, "the fake router clarifies the fixture's vague trigger question"
    for n, t in enumerate(turns):
        if n not in acted:
            assert answers[n] == off[n], t["question_id"]
        assert t["n_llm_calls"] == 2 and t["router_reply"] and t["router_action"] in ("answer", "clarify", "lookup", None)


def test_step_on_records_and_summarises_every_turn(tmp_path):
    with LLMServer() as srv:
        code, out = _run(tmp_path, srv.url, "on")
    assert code == 0
    turns, s = _turns(out), json.loads((out / "summary.json").read_text())
    by = {t["question_id"]: t for t in turns}
    assert by["fx-a01"]["action"] == "clarify" and by["fx-a01"]["user_simulated"] is True
    assert s == json.loads(json.dumps(agent2_eval.summarize(turns, json.loads((out / "config.json").read_text()))))
    assert s["actions"]["clarify"]["clarify"] == 1 and s["max_llm_calls_per_turn"] == 2 and "prereg" not in s
    c = json.loads((out / "config.json").read_text())
    assert c["step"] is True and c["design"] == "router-call" and c["router_prompt_id"] == "router-v1"
    assert c["router_schema_sha256"] == agent2.schema_sha256() and c["router_max_tokens"] == 96
    assert c["agent_caps"] == agent2.CAPS and c["agent_prompt_id"] is None


def test_the_run_refuses_a_hosted_llm(tmp_path):
    assert _run(tmp_path, "https://integrate.api.nvidia.com/v1", "on")[0] == 2


def test_an_llm_error_fails_the_step_and_three_in_a_row_stop_it(tmp_path):
    with LLMServer(mode="flaky:3") as srv:
        code, out = _run(tmp_path, srv.url, "on")
    assert code == ev.EXIT_LLM_ERRORS and json.loads((out / "summary.json").read_text())["n_llm_errors"] == 1
    with LLMServer(mode="die:1") as srv:
        code, out = _run(tmp_path / "dead", srv.url, "on")
    assert code == ev.EXIT_LLM_DOWN and not (out / "summary.json").exists()


# ---------- the action smoke (L-21) ----------


def _smoke(tmp, url, readings, monkeypatch, **env):
    monkeypatch.setattr(agent2_prereg, "READINGS", dict(readings))
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    out = tmp / "smoke.json"
    code = agent2_eval.main(["action-smoke", *_args(url, out)])
    return code, (json.loads(out.read_text()) if out.exists() else None)


def test_the_smoke_runs_the_router_on_the_clarify_rows_and_passes_when_enough_act(tmp_path, monkeypatch):
    with LLMServer() as srv:
        code, rec = _smoke(tmp_path, srv.url, READINGS_SET, monkeypatch)
    assert code == 0 and rec["ok"] and rec["min_actions"] == 1 and rec["n_actions"] == 1
    assert [r["question_id"] for r in rec["rows"]] == ["fx-a01"], "the trigger set's clarify rows, at most 8"
    assert rec["rows"][0]["action"] == "clarify" and rec["rows"][0]["executable"] is True
    assert all("structured_outputs" in b for b in srv.bodies), "the router alone, no answer call"


def test_the_smoke_fails_when_too_few_rows_act(tmp_path, monkeypatch):
    with LLMServer() as srv:
        code, rec = _smoke(tmp_path, srv.url, READINGS_SET, monkeypatch, FAKE_ROUTER="never")
    assert code == 1 and not rec["ok"] and rec["n_actions"] == 0
    assert any("fewer than smoke_min_actions" in p for p in rec["problems"])


def test_the_smoke_fails_on_a_router_error(tmp_path, monkeypatch):
    with LLMServer(mode="flaky:1") as srv:
        code, rec = _smoke(tmp_path, srv.url, READINGS_SET, monkeypatch)
    assert code == 1 and any("LLM error" in p for p in rec["problems"])


def test_the_smoke_refuses_while_the_readings_are_unset(tmp_path, monkeypatch):
    with LLMServer() as srv:
        code, rec = _smoke(tmp_path, srv.url, dict.fromkeys(agent2_prereg.CHOICES, OWNER_TO_SET), monkeypatch)
        assert srv.bodies == []
    assert code == 1 and rec is None


def test_the_smoke_takes_at_most_eight_clarify_rows():
    rows = agent_eval.load_sets(ROOT / agent_eval.TEXT_REL, ROOT / agent_eval.TRIGGER_REL)
    picked = agent2_eval.smoke_rows(rows)
    assert agent2_eval.SMOKE_ROWS == 8 and len(picked) == 8
    assert [r["id"] for r in picked] == [r["id"] for r in rows if r["expected_action"] == "clarify"][:8]


# ---------- the readings ----------


OWNER_ANSWER = "Accept all (Recommended)"  # D-34: the owner's answer to N4.2's OD-1 to OD-10, 2026-12-11


def test_the_readings_are_the_owners_answer_d34():
    assert agent2_prereg.READINGS == agent2_prereg.RECOMMENDED == READINGS_SET
    assert agent2_prereg.readings_problems() == [] and agent2_eval.main(["readings"]) == 0


def test_d34_holds_the_owners_words_and_marks_the_expansion_as_the_orchestrators_reading():
    text = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    d34 = text[text.index("## D-34:"):]
    assert "Decided by:** owner" in d34 and f'"{OWNER_ANSWER}"' in d34
    assert "the expansion is the orchestrator's" in d34
    for k, v in READINGS_SET.items():
        assert f"`{k}` = `{v}`" in d34, k


def test_while_any_reading_is_unset_the_readings_command_refuses(monkeypatch):
    monkeypatch.setattr(agent2_prereg, "READINGS", dict.fromkeys(agent2_prereg.CHOICES, OWNER_TO_SET))
    assert agent2_eval.main(["readings"]) == 1


def test_the_recommendations_carry_n41s_readings_over_and_the_spec_lists_them():
    assert agent2_prereg.RECOMMENDED == READINGS_SET
    assert {k: agent2_prereg.RECOMMENDED[k] for k in agent_prereg.CHOICES} == agent_prereg.READINGS, "D-31"
    spec = (ROOT / "specs" / "N4.2-agent-step-v2" / "spec.md").read_text(encoding="utf-8")
    for n, (k, choices) in enumerate(agent2_prereg.CHOICES.items(), start=1):
        line = next(ln for ln in spec.splitlines() if ln.startswith(f"- **OD-{n}, `{k}`"))
        assert f"Recommended: `{agent2_prereg.RECOMMENDED[k]}`" in line, k
        for c in choices:
            assert f"`{c}`" in line, (k, c)


@pytest.mark.parametrize("key", list(READINGS_SET))
def test_one_unset_or_unknown_reading_is_named(key):
    assert agent2_prereg.readings_problems(dict(READINGS_SET, **{key: OWNER_TO_SET})) == [f"{key}: {OWNER_TO_SET}"]
    bad = agent2_prereg.readings_problems(dict(READINGS_SET, **{key: "something else"}))
    assert bad == [f"{key}: 'something else' is not one of {agent2_prereg.CHOICES[key]}"]


@pytest.mark.parametrize("key, value, needle", [
    ("design", "tool-calling", "not built"), ("design", "other-model", "not built"),
    ("voice_measure", "text-and-voice", "not built"), ("guard_set", "all", "original-100"),
])
def test_a_reading_that_is_not_built_or_cannot_be_read_is_refused(key, value, needle):
    r = dict(READINGS_SET, **{key: value})
    if key == "guard_set":
        r["guard_reference"] = "n11-published"
    problems = agent2_prereg.readings_problems(r)
    assert problems and needle in problems[0]


# ---------- the verdict ----------


def _counts(c, g, k):
    return {f: 0 for f in ev.RATE_FIELDS} | {"correct": c, "grounded_correct": g, "citation_check_ok": k}


def _summary(orig=(88, 68, 81), step=True):
    o, t = _counts(*orig), _counts(10, 8, 19)
    return {"simulated": False, "step": step, "n_questions": 124, "rubric_version": "vrag-evalkit-3",
            "counts": {f: o[f] + t[f] for f in ev.RATE_FIELDS}, "n_llm_errors": 0, "n_degenerate": 0,
            "n_bad_logprob": 0, "by_set": {"original": {"n": 100, "counts": o}, "trigger": {"n": 24, "counts": t}},
            "n_unneeded_actions": 0, "actions": {"answer": {"answer": 100}}}


def _sums(with_=(88, 68, 81)):
    return {"nostep-r0": _summary(step=False), "step-r0": _summary(with_), "step-r1": _summary(with_)}


@pytest.mark.parametrize("key", ["design", "smoke_min_actions"])
def test_the_verdict_refuses_while_an_n42_only_reading_is_unset(key):
    with pytest.raises(agent_eval.VerdictError, match=f"{key}: {OWNER_TO_SET}"):
        agent2_eval.verdict(_sums(), "n42-x", dict(READINGS_SET, **{key: OWNER_TO_SET}))


def test_the_choices_are_these():
    assert agent2_prereg.CHOICES == {
        "design": ("router-call", "tool-calling", "other-model"),
        "max_drop": ("0", "1", "2", "3", "5"),
        "guard_metrics": ("correct+grounded", "correct+grounded+citation-check"),
        "guard_reference": ("in-session", "n11-published", "both"),
        "guard_set": ("original-100", "all"),
        "trigger_reading": ("report", "no-worse"),
        "rerun_scope": ("step", "report"),
        "unneeded_actions": ("report", "at-most-5"),
        "voice_measure": ("text-only", "text-and-voice"),
        "smoke_min_actions": ("1", "2", "4", "8"),
    }


def test_the_verdict_refuses_while_any_reading_is_unset():
    with pytest.raises(agent_eval.VerdictError, match=OWNER_TO_SET):
        agent2_eval.verdict(_sums(), "n42-x", dict.fromkeys(agent2_prereg.CHOICES, OWNER_TO_SET))


@pytest.mark.parametrize("drop, ok", [(2, True), (3, False)])
def test_the_verdict_is_n41s_on_the_carried_readings(drop, ok):
    v = agent2_eval.verdict(_sums((88, 68 - drop, 81)), "n42-x", READINGS_SET)
    base = agent_eval.verdict(_sums((88, 68 - drop, 81)), "n42-x", D31)
    assert v["pass"] is ok and v["guard"] == base["guard"] and v["rerun"] == base["rerun"]
    assert v["readings"] == READINGS_SET and v["design"] == "router-call"


def test_the_verdict_command_writes_the_file_only_with_the_readings_set(tmp_path, monkeypatch):
    run = "n42-20261211T000000Z"
    for name, s in _sums().items():
        (tmp_path / f"{run}-{name}").mkdir()
        (tmp_path / f"{run}-{name}" / "summary.json").write_text(json.dumps(s))
    monkeypatch.setattr(agent2_prereg, "READINGS", dict.fromkeys(agent2_prereg.CHOICES, OWNER_TO_SET))
    assert agent2_eval.main(["verdict", "--raw", str(tmp_path), "--run", run]) == 1
    monkeypatch.setattr(agent2_prereg, "READINGS", dict(READINGS_SET))
    assert agent2_eval.main(["verdict", "--raw", str(tmp_path), "--run", run]) == 0
    assert json.loads((tmp_path / f"{run}-verdict.json").read_text())["readings"] == READINGS_SET


# ---------- the prereg and the memory plan ----------


def test_the_prereg_ends_with_the_dated_n42_amendment_holding_the_owners_words():
    text = (ROOT / "docs" / "prereg.md").read_text(encoding="utf-8")
    start = text.index("N4.2 amendment, 2026-12-11")
    # Its own section: from its heading to the next amendment heading (N3.2's follows it; D-36), or the end.
    nxt = re.search(r"^N\d\.\d amendment", text[start + 1:], re.MULTILINE)
    amend = text[start:start + 1 + nxt.start()] if nxt else text[start:]
    heads = re.findall(r"^(N\d\.\d amendment(?: \d)?), (\d{4}-\d{2}-\d{2})", text, re.MULTILINE)
    names = [h for h, _ in heads]
    assert names.index("N4.2 amendment") == names.index("N4.1 amendment") + 1, "in date order, after N4.1's"
    assert [d for _, d in heads] == sorted(d for _, d in heads)
    for needle in ("D-32", "D-33", "D-34", "before any measured N4.2 run", "no quality regression", "nostep-r0",
                   "step-r0", "step-r1", "action smoke", "specs/N4.2-agent-step-v2/spec.md", "src/vrag/agent2_prereg.py",
                   "No threshold above is changed"):
        assert needle in amend, needle
    assert OWNER_TO_SET not in amend and f'"{OWNER_ANSWER}"' in amend, "every slot holds the owner's answer (D-34)"
    for n, (k, v) in enumerate(READINGS_SET.items(), start=1):
        assert f"OD-{n}, `{k}` `{v}`" in amend, k
    n41 = text.index("N4.1 amendment, 2026-12-11")
    assert "OWNER TO SET" not in text[n41:start], "N4.1's amendment is unchanged"
    assert "under 2.5 seconds" in text[:start] and "at least 90%" in text[:start], "the thresholds above are unchanged"


def test_the_memory_plan_reads_the_n42_commands():
    for cmd in ("run", "action-smoke"):
        args = ["-m", "vrag.agent2_eval", cmd, "--backend", "local", "--embed-device", "cuda:0"]
        assert [x.model for x in gpu_plan.loads_for(args)] == [gpu_plan.EMBED_MODEL, gpu_plan.RERANK_MODEL]
        assert gpu_plan.loads_for(args[:4] + ["fake"]) == []


# ---------- the pre-run review of a3b4efa ----------


def test_every_step_turn_records_the_routers_usage_finish_reason_and_time(tmp_path):
    with LLMServer() as srv:
        code, out = _run(tmp_path, srv.url, "on")
    assert code == 0
    turns, s = _turns(out), json.loads((out / "summary.json").read_text())
    for t in turns:
        assert t["router_usage"] == {"prompt_tokens": 100, "completion_tokens": 20}, "the fake engine's usage"
        assert t["router_finish_reason"] == "stop" and isinstance(t["router_ms"], float) and t["router_ms"] >= 0
    r = s["router"]
    assert r["n"] == len(turns) and r["prompt_tokens"]["total"] == 100 * len(turns)
    assert r["completion_tokens"] == {"total": 20 * len(turns), "p50": 20, "max": 20}
    assert r["finish_reasons"] == {"stop": len(turns)}
    ms = sorted(t["router_ms"] for t in turns)
    assert r["ms"] == {"p50": agent_eval.nearest_rank(ms, 50), "p95": agent_eval.nearest_rank(ms, 95)}


def test_a_step_off_run_has_no_router_record(tmp_path):
    with LLMServer() as srv:
        _, out = _run(tmp_path, srv.url, "off")
    turns, s = _turns(out), json.loads((out / "summary.json").read_text())
    assert all(t["router_usage"] is None and t["router_finish_reason"] is None and t["router_ms"] is None for t in turns)
    assert s["router"] is None


@pytest.mark.parametrize("mode, reason", [("notjson", "ROUTER_JSON"), ("unknown-page", "UNKNOWN_PAGE"),
                                          ("bad-clarify", "NOT_A_QUESTION")])
def test_the_smoke_never_counts_a_reply_that_does_not_act(tmp_path, monkeypatch, mode, reason):
    with LLMServer() as srv:
        code, rec = _smoke(tmp_path, srv.url, READINGS_SET, monkeypatch, FAKE_ROUTER=mode)
    assert code == 1 and rec["n_actions"] == 0
    assert [(r["action"], r["reason"], r["executable"]) for r in rec["rows"]] == [("malformed", reason, False)]


def test_the_verdict_reports_n11s_published_counts_next_to_the_in_session_reference_unjudged():
    v = agent2_eval.verdict(_sums((86, 63, 77)), "n42-x", READINGS_SET)
    n11 = v["n11_published"]
    assert n11["source"] == "n11-20261209T131404Z-r0" and n11["judged"] is False
    assert n11["counts"] == {"correct": 88, "grounded_correct": 68, "citation_check_ok": 81}
    assert n11["with_step"] == {"correct": 86, "grounded_correct": 63, "citation_check_ok": 77}
    assert n11["delta"] == {"correct": -2, "grounded_correct": -5, "citation_check_ok": -4}
    assert {c["reference"] for c in v["guard"]["checks"]} == {"in-session"}, "reported, never judged"
