"""N4.2: the router step measured with and without, in text mode, on N4.1's 124 questions (D-33).

    python -m vrag.agent2_eval run --step on|off --backend fake|local --docs <content/en/docs> --questions <100>
                                   --trigger-questions <trigger set> --out <dir> [vrag.evaluate run's other arguments]
    python -m vrag.agent2_eval action-smoke [run's retrieval and LLM arguments] --trigger-questions <set> --out <json>
    python -m vrag.agent2_eval readings [--json <path>]     exit 1 while any N4.2 reading is OWNER TO SET
    python -m vrag.agent2_eval verdict --raw <results/raw> --run <RUN>

`run --step off` is N1.1's code path, as N4.1's. `--step on` puts the router step (vrag.agent2.RouterAgentRAG) around
it, with the router call on its own client (96 tokens, structured outputs) and the scripted user (simulated). The
question sets, the per-turn record, the summary and the exit codes are N4.1's (vrag.agent_eval); each turn adds
`router_reply` and `router_action`.

`action-smoke` (L-21's control) runs the router alone, on the real engine with the run's retrieval, on the first
`SMOKE_ROWS` clarify rows of the trigger set, before any measured run. It exits 1, writing its record, when a router call
errors or fewer rows than the owner's `smoke_min_actions` give an executable action (clarify or lookup that parses and,
for a page, resolves); it refuses, writing nothing, while any reading is unset.

The verdict is N4.1's on the readings that carry over (vrag.agent_eval.verdict), with N4.2's readings and design named.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from vrag import agent, agent2, agent2_prereg, agent_eval, agent_prereg
from vrag import evaluate as ev
from vrag.agent_eval import RUNS, TEXT_REL, TRIGGER_REL, VerdictError, load_sets
from vrag.llm import LLMError

SMOKE_ROWS = 8  # the first 8 clarify rows of the trigger set (spec.md, "The action smoke")
__all__ = ["RUNS", "SMOKE_ROWS", "TEXT_REL", "TRIGGER_REL", "VerdictError", "smoke_rows", "summarize", "verdict"]


def summarize(turns, config: dict) -> dict:
    """N4.1's summary, plus the router call's time, tokens and finish reasons (reported, never judged); None without
    the step."""
    s = agent_eval.summarize(turns, config)
    if not config.get("step"):
        s["router"] = None
        return s
    nr = agent_eval.nearest_rank
    ms = [t["router_ms"] for t in turns if isinstance(t.get("router_ms"), (int, float))]
    used = [t["router_usage"] for t in turns if isinstance(t.get("router_usage"), dict)]
    prompt = [u["prompt_tokens"] for u in used]
    done = [u["completion_tokens"] for u in used]
    reasons: dict = {}
    for t in turns:
        if t.get("router_finish_reason") is not None:
            reasons[t["router_finish_reason"]] = reasons.get(t["router_finish_reason"], 0) + 1
    s["router"] = {"n": len(ms), "ms": {"p50": nr(ms, 50), "p95": nr(ms, 95)},
                   "prompt_tokens": {"total": sum(prompt), "p50": nr(prompt, 50)},
                   "completion_tokens": {"total": sum(done), "p50": nr(done, 50), "max": max(done) if done else None},
                   "finish_reasons": dict(sorted(reasons.items()))}
    return s


def score_turn(q: dict, res, config: dict, step: bool, turn_ms: float) -> dict:
    turn = agent_eval.score_agent_turn(q, res, config, step, turn_ms)
    turn["router_reply"] = getattr(res, "router_reply", None) if step else None
    turn["router_action"] = getattr(res, "router_action", None) if step else None
    turn["router_usage"] = getattr(res, "router_usage", None) if step else None
    turn["router_finish_reason"] = getattr(res, "router_finish_reason", None) if step else None
    turn["router_ms"] = getattr(res, "router_ms", None) if step else None
    return turn


def smoke_rows(rows) -> list[dict]:
    return [r for r in rows if r.get("expected_action") == "clarify"][:SMOKE_ROWS]


def verdict(summaries, run: str, readings) -> dict:
    """N4.1's verdict (vrag.agent_eval.verdict) on the readings that carry over, refusing while any N4.2 reading is
    unset; the record names every N4.2 reading and the design."""
    problems = agent2_prereg.readings_problems(readings)
    if problems:
        raise VerdictError("readings: " + "; ".join(problems))
    v = agent_eval.verdict(summaries, run, agent2_prereg.n41_readings(readings))
    v["readings"] = dict(readings)
    v["design"] = readings["design"]
    # The amendment: N1.1's published r0 is reported next to the in-session reference, never judged.
    got = summaries["step-r0"]["by_set"]["original"]["counts"]
    pub = agent_prereg.N11_PUBLISHED
    v["n11_published"] = {"source": f"{agent_prereg.N11_RUN}-r0", "judged": False, "counts": dict(pub),
                          "with_step": {k: got[k] for k in pub}, "delta": {k: got[k] - n for k, n in pub.items()}}
    return v


def _router_client(args):
    from vrag.llm import OpenAICompatClient

    if args.backend == "fake":
        return agent2.RouterFakeLLM()
    return OpenAICompatClient(args.llm_base_url, args.llm_model, api_key_env=args.llm_api_key_env, seed=args.seed,
                              max_tokens=agent2.ROUTER_MAX_TOKENS, extra_body=dict(agent2.ROUTER_REQUEST),
                              root=args.root, logprobs=True)


def _refuse_hosted(args) -> bool:
    from vrag.llm import is_hosted_url

    if args.backend != "fake" and is_hosted_url(args.llm_base_url):
        print(f"{args.cmd}: {args.llm_base_url} is not a local engine; the step is measured on open weights only (D-2, D-3)")
        return True
    return False


def _cmd_run(args) -> int:
    if _refuse_hosted(args):
        return 2
    rows = load_sets(args.questions, args.trigger_questions)
    step = args.step == "on"
    rag, config = ev._build(args)
    if args.backend == "fake":
        rag.llm = agent.AgentFakeLLM()
        config["llm_model"] = "fake-agent"
    user = agent.ScriptedUser({r["question"]: r["clarify_reply"] for r in rows if r.get("expected_action") == "clarify"})
    runner = agent2.RouterAgentRAG(rag, _router_client(args), user) if step else rag
    config.update({
        "step": step, "design": "router-call" if step else None, "agent_prompt_id": None,
        "router_prompt_id": agent2.ROUTER_PROMPT_ID if step else None,
        "router_prompt_sha256": agent2.router_prompt_sha256() if step else None,
        "router_schema_sha256": agent2.schema_sha256() if step else None,
        "router_max_tokens": agent2.ROUTER_MAX_TOKENS if step else None,
        "agent_caps": dict(agent2.CAPS) if step else None,
        "no_clarify_reply": agent.NO_CLARIFY_REPLY if step else None, "user_simulated": True,
        "trigger_questions_sha256": ev._sha256(args.trigger_questions),
        "n_questions_by_set": {k: sum(1 for r in rows if r["set"] == k) for k in agent_eval.SETS},
    })
    writer = ev.RunWriter(args.out, config, root=args.root)
    turns, streak = [], 0
    for q in rows:
        t0 = time.perf_counter()
        res = runner.answer(q["question"], trace_id=f"{config['config_id']}-{q['id']}")
        ms = (time.perf_counter() - t0) * 1000
        for s in res.spans:
            s["config_id"] = config["config_id"]
        turn = score_turn(q, res, config, step, res.turn_ms if step else ms)
        turns.append(turn)
        writer.add(turn, res.spans)
        streak = streak + 1 if res.error else 0
        if args.max_consecutive_llm_errors and streak >= args.max_consecutive_llm_errors:
            writer.close()
            print(f"run stopped: {streak} consecutive LLM errors after {len(turns)} of {len(rows)} questions "
                  f"(last: {res.error}); no summary, so no verdict.", flush=True)
            return ev.EXIT_LLM_DOWN
    summary = summarize(turns, config)
    writer.finish(summary)
    print(json.dumps({"step": step, "n": summary["n_questions"], "actions": summary["actions"],
                      "n_llm_calls": summary["n_llm_calls"]} | {k: summary[k] for k in ev.FAILURE_COUNTS}))
    failures = {k: summary[k] for k in ev.FAILURE_COUNTS if summary[k]}
    if failures:
        print(f"FAILED: {failures}: an infrastructure or numerics failure, so no verdict (exit {ev.EXIT_LLM_ERRORS})")
        return ev.EXIT_LLM_ERRORS
    return 0


def _write_json(path: Path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _cmd_action_smoke(args) -> int:
    problems = agent2_prereg.readings_problems()
    if problems:
        print(f"action-smoke: not run: the readings are not set ({'; '.join(problems)})")
        return 1
    if _refuse_hosted(args):
        return 2
    min_actions = int(agent2_prereg.READINGS["smoke_min_actions"])
    rows = smoke_rows(load_sets(args.questions, args.trigger_questions))
    rag, _ = ev._build(args)
    router = _router_client(args)
    pages = agent.PageIndex(rag.retriever.chunks)
    rec = {"ok": False, "min_actions": min_actions, "n_rows": len(rows), "n_actions": 0, "rows": [], "problems": [],
           "router_prompt_id": agent2.ROUTER_PROMPT_ID, "router_schema_sha256": agent2.schema_sha256(),
           "router_max_tokens": agent2.ROUTER_MAX_TOKENS, "llm_base_url": getattr(router, "base_url", None),
           "label": getattr(router, "label", None)}
    for q in rows:
        passages, _ids = rag.retriever.search(q["question"])
        row = {"question_id": q["id"], "router_reply": None, "action": None, "reason": None, "executable": False,
               "error": None}
        try:
            reply = router.complete(agent2.build_router_messages(q["question"], passages))
        except LLMError as exc:
            row["error"] = str(exc)
            rec["problems"].append(f"{q['id']}: LLM error on the router call: {exc}")
        else:
            a = agent2.parse_router(reply)
            if a.kind == "lookup" and pages.resolve(a.arg) is None:
                a = agent.Action("malformed", a.arg, "UNKNOWN_PAGE")
            row.update(router_reply=reply, action=a.kind, reason=a.reason, executable=a.kind in ("clarify", "lookup"))
        rec["rows"].append(row)
    rec["n_actions"] = sum(1 for r in rec["rows"] if r["executable"])
    if rec["n_actions"] < min_actions:
        rec["problems"].append(f"{rec['n_actions']} of {len(rows)} smoke rows gave an executable action, fewer than "
                               f"smoke_min_actions ({min_actions}): the step does not act on this engine (L-21)")
    rec["ok"] = not rec["problems"]
    _write_json(args.out, rec)
    for r in rec["rows"]:
        print(f"  {r['question_id']}: {r['action']} {r['reason'] or ''} | {(r['router_reply'] or r['error'] or '')[:120]!r}")
    print(f"action-smoke: {'OK' if rec['ok'] else 'FAIL'} ({rec['n_actions']} of {len(rows)} rows acted, at least "
          f"{min_actions} needed); wrote {args.out}", flush=True)
    return 0 if rec["ok"] else 1


def _cmd_readings(args) -> int:
    problems = agent2_prereg.readings_problems()
    if args.json:
        _write_json(args.json, dict(agent2_prereg.READINGS))
    for k, v in agent2_prereg.READINGS.items():
        print(f"  {k}: {v}")
    if problems:
        print(f"readings: {len(problems)} not set or not readable ({'; '.join(problems)}); the owner sets them "
              "(specs/N4.2-agent-step-v2/spec.md, OD-1 to OD-10)")
        return 1
    print("readings: every N4.2 reading is set")
    return 0


def _cmd_verdict(args) -> int:
    summaries = {}
    for name in RUNS:
        path = args.raw / f"{args.run}-{name}" / "summary.json"
        if path.is_file():
            summaries[name] = json.loads(path.read_text(encoding="utf-8"))
    try:
        v = verdict(summaries, args.run, agent2_prereg.READINGS)
    except VerdictError as exc:
        print(f"verdict: not computed: {exc}")
        return 1
    out = args.raw / f"{args.run}-verdict.json"
    _write_json(out, v)
    for c in v["guard"]["checks"]:
        print(f"guard {c['metric']} vs {c['reference']}: {c['without']} -> {c['with']} (drop {c['drop']}, at most "
              f"{v['guard']['max_drop']}: {'ok' if c['pass'] else 'FAIL'})")
    print(f"N4.2 {'PASS' if v['pass'] else 'FAIL'} (published either way); wrote {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="answer and score the 100 and the trigger set, with or without the router step")
    ev.add_run_args(r, backends=("fake", "local"))
    r.add_argument("--trigger-questions", type=Path, required=True)
    r.add_argument("--step", choices=("on", "off"), required=True)
    sm = sub.add_parser("action-smoke", help="the router alone on the first 8 clarify rows, before any measured run")
    ev.add_run_args(sm, backends=("fake", "local"))
    sm.add_argument("--trigger-questions", type=Path, required=True)
    rd = sub.add_parser("readings", help="exit 1 while any N4.2 reading is OWNER TO SET")
    rd.add_argument("--json", type=Path)
    vd = sub.add_parser("verdict", help="write <RUN>-verdict.json from the three runs and the owner's readings")
    vd.add_argument("--raw", type=Path, required=True)
    vd.add_argument("--run", required=True)
    args = ap.parse_args(argv)
    return {"run": _cmd_run, "action-smoke": _cmd_action_smoke, "readings": _cmd_readings,
            "verdict": _cmd_verdict}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
