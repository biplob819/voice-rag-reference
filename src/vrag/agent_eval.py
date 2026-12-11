"""N4.1: the agent step measured with and without, in text mode (as N1.1), on the same questions (D-30).

    python -m vrag.agent_eval run --step on|off --backend fake|local --docs <content/en/docs> --questions <100>
                                  --trigger-questions <trigger set> --out <dir> [vrag.evaluate run's other arguments]
    python -m vrag.agent_eval readings [--json <path>]       exit 1 while any N4.1 reading is OWNER TO SET
    python -m vrag.agent_eval verdict --raw <results/raw> --run <RUN>
    python -m vrag.agent_eval backend-smoke --out <json>     embed then rerank on GPU 0, with 1 GiB of headroom (D-25)
    python -m vrag.agent_eval verify-trigger --questions <trigger set> --base <100> --docs <content/en/docs>

`run --step off` is N1.1's code path (vrag.rag.TextRAG, N1.1's prompt and request body); `--step on` puts the step
(vrag.agent.AgentRAG) around it, with the scripted user (simulated). Both score every turn with vrag-evalkit-3 on the
turn's final answer and stream it to disk (vrag.evaluate.RunWriter). Exit codes as `vrag.evaluate run` (D-13): 3 on any
LLM error or numerics failure (no verdict over it), 4 after 3 errored turns in a row (no summary), 2 for a hosted LLM.

The summary is N1.1's without its prereg block (the N1.1 bars are not judged on this run), plus the counts per set
(`by_set`: original, trigger) and per action (`by_action`), the table of expected against taken action (`actions`), the
calls, fallbacks, second actions, unneeded actions (actions taken on the 100) and the turn times per action. The
verdict (`<RUN>-verdict.json`) reads the owner's readings (vrag.agent_prereg, OD-1 to OD-8) and refuses while any is unset.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

from vrag import agent, agent_prereg
from vrag import evaluate as ev
from vrag.evaluate import (
    RATE_FIELDS,
    QuestionSetError,
    VerdictError,
    copies_evidence,
    matches,
    question_problems,
)

TEXT_REL = "data/questions/k8s_text_v1.jsonl"
TRIGGER_REL = "data/questions/k8s_agent_v1.jsonl"
RUNS = {"nostep-r0": "off", "step-r0": "on", "step-r1": "on"}  # the notebook's runs, in order, and the step's switch
SETS = ("original", "trigger")
TRIGGER_ACTIONS = ("clarify", "lookup")
MAX_REPLY_WORDS = 25
__all__ = ["RUNS", "TEXT_REL", "TRIGGER_REL", "VerdictError", "load_sets", "summarize", "trigger_problems", "verdict"]


# ---------- the question sets ----------


def _rows(path: Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def trigger_problems(rows: Sequence[dict], base: Sequence[dict]) -> list[str]:
    """N1.1's rules on every trigger row and across the union with the 100 (D-9), plus the step's own fields."""
    problems = question_problems([*base, *rows])
    for r in rows:
        qid, act = r.get("id"), r.get("expected_action")
        if act not in TRIGGER_ACTIONS:
            problems.append(f"{qid}: expected_action must be clarify or lookup, not {act!r}")
            continue
        if act == "clarify":
            reply = r.get("clarify_reply")
            if not isinstance(reply, str) or not 1 <= len(reply.split()) <= MAX_REPLY_WORDS:
                problems.append(f"{qid}: clarify_reply must be 1 to {MAX_REPLY_WORDS} words")
                continue
            for f in r["key_facts"]:
                if matches(reply, f) or matches(f"{r['question']} {reply}", f):
                    problems.append(f"{qid}: key fact {f!r} is in the clarify_reply, so an echo would pass")
            copied = copies_evidence(f"{r['question']} {reply}", r["evidence"])
            if copied:
                problems.append(f"{qid}: the question with its clarify_reply copies its evidence ({copied})")
            alt = r.get("alt_evidence")
            if not r.get("alt_path") or not isinstance(alt, list) or not alt or not all(isinstance(e, str) for e in alt):
                problems.append(f"{qid}: alt_path and alt_evidence are required (the other reading, verbatim)")
            elif not any(matches(" ".join(alt), d) for d in r["distractors"]):
                problems.append(f"{qid}: no distractor matches the other reading's evidence")
        else:
            page = r.get("lookup_page")
            if page != r["gold_path"].removesuffix(".md"):
                problems.append(f"{qid}: lookup_page must be gold_path without .md")
            elif page not in r["question"]:
                problems.append(f"{qid}: the question must name the page path {page!r} verbatim")
    return problems


def verify_trigger(rows: Sequence[dict], docs: Path) -> list[str]:
    """Every evidence span on its gold page inside one chunk (N1.1's check), and every alt evidence span inside one
    chunk of its alt page, in the snapshot."""
    from vrag.ingest import chunk_markdown

    problems = ev.verify_questions(rows, docs)
    for r in rows:
        if r.get("expected_action") != "clarify":
            continue
        page = Path(docs) / r.get("alt_path", "")
        if not r.get("alt_path") or not page.is_file():
            problems.append(f"{r['id']}: alt_path {r.get('alt_path')!r} is not in the snapshot")
            continue
        chunks = [ev._quote_norm(c.display_text) for c in chunk_markdown(r["alt_path"], page.read_text(encoding="utf-8"))]
        for e in r.get("alt_evidence") or []:
            if not any(ev._quote_norm(e) in c for c in chunks):
                problems.append(f"{r['id']}: alt_evidence is not in one chunk of {r['alt_path']}: {e[:60]!r}")
    return problems


def load_sets(text_path: Path, trigger_path: Path) -> list[dict]:
    """N1.1's 100 (expected action `answer`), then the trigger set; each row tagged with its `set`."""
    base = ev.load_questions(text_path)
    rows = _rows(trigger_path)
    problems = trigger_problems(rows, base)
    if problems:
        raise QuestionSetError("; ".join(problems))
    return [*({**q, "set": "original", "expected_action": "answer"} for q in base),
            *({**q, "set": "trigger"} for q in rows)]


def write_union(text_path: Path, trigger_path: Path, out: Path) -> Path:
    """The union as one N1.1-format file (vrag.evaluate run reads it), for comparing the step-off path with N1.1's."""
    rows = [*ev.load_questions(text_path), *_rows(trigger_path)]
    Path(out).write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
    return Path(out)


# ---------- the turn and the summary ----------


def score_agent_turn(q: dict, res, config: dict, step: bool, turn_ms: float) -> dict:
    turn = ev.score_turn(q, res, config)
    acted = step and isinstance(res, agent.AgentAnswer)
    turn.update({
        "set": q["set"], "expected_action": q["expected_action"], "step": step,
        "action": res.action if acted else "answer",
        "action_arg": res.action_arg if acted else None,
        "fallback_reason": res.fallback_reason if acted else None,
        "first_reply": res.first_reply if acted else None,
        "clarify_question": res.clarify_question if acted else None,
        "user_reply": res.user_reply if acted else None,
        "user_simulated": res.user_simulated if acted else None,
        "lookup_page": res.lookup_page if acted else None,
        "lookup_ids": list(res.lookup_ids) if acted else [],
        "first_search_ids": list(res.first_search_ids) if acted else list(res.search_ids),
        "n_llm_calls": res.n_llm_calls if acted else 1,
        "n_actions": res.n_actions if acted else 0,
        "second_action": bool(res.second_action) if acted else False,
        "turn_ms": round(float(turn_ms), 3),
    })
    return turn


def nearest_rank(values: Sequence[float], p: float) -> float | None:
    if not values:
        return None
    xs = sorted(values)
    return xs[max(0, math.ceil(p / 100 * len(xs)) - 1)]


def _counts(turns: Sequence[dict]) -> dict:
    return {f: sum(bool(t[f]) for t in turns) for f in RATE_FIELDS}


def summarize(turns: Sequence[dict], config: dict) -> dict:
    s = ev.summarize(turns, config)
    s.pop("prereg", None)  # the N1.1 bars are N1.1's; the N4.1 verdict is in <RUN>-verdict.json
    s["step"] = bool(config["step"])
    s["by_set"] = {k: {"n": len(ts), "counts": _counts(ts)}
                   for k in SETS if (ts := [t for t in turns if t["set"] == k])}
    s["by_action"] = {a: {"n": len(ts), "counts": _counts(ts)}
                      for a in agent.ACTIONS for ts in [[t for t in turns if t["action"] == a]]}
    expected = [e for e in ("answer", *TRIGGER_ACTIONS) if any(t["expected_action"] == e for t in turns)]
    s["actions"] = {e: {a: sum(1 for t in turns if t["expected_action"] == e and t["action"] == a) for a in agent.ACTIONS}
                    for e in expected}
    s["n_fallback"] = sum(1 for t in turns if t["action"] == "fallback")
    s["fallback_reasons"] = dict(sorted(Counter(t["fallback_reason"] for t in turns if t["fallback_reason"]).items()))
    s["n_second_action"] = sum(1 for t in turns if t["second_action"])
    s["n_llm_calls"] = sum(t["n_llm_calls"] for t in turns)
    s["max_llm_calls_per_turn"] = max(t["n_llm_calls"] for t in turns)
    s["n_unneeded_actions"] = sum(1 for t in turns if t["set"] == "original" and t["action"] != "answer")
    s["turn_ms"] = {}
    for a in ("all", *agent.ACTIONS):
        ms = [t["turn_ms"] for t in turns if a == "all" or t["action"] == a]
        s["turn_ms"][a] = {"n": len(ms), "p50": nearest_rank(ms, 50), "p95": nearest_rank(ms, 95)}
    return s


# ---------- the verdict ----------


def _guard_counts(s: Mapping, guard_set: str) -> Mapping:
    return s["by_set"]["original"]["counts"] if guard_set == "original-100" else s["counts"]


def verdict(summaries: Mapping[str, dict], run: str, readings: Mapping[str, str]) -> dict:
    """The N4.1 verdict on integer counts, as the owner's readings say. Refuses while any reading is unset, and over
    a run that is missing, simulated or failed."""
    problems = agent_prereg.readings_problems(readings)
    if problems:
        raise VerdictError("readings: " + "; ".join(problems))
    r = dict(readings)
    need = ["nostep-r0", "step-r0"] + (["step-r1"] if r["rerun_scope"] == "step" else [])
    for name, switch in RUNS.items():
        s = summaries.get(name)
        if name not in need and s is None:
            continue
        why = ev._unusable(name, s)
        if why:
            raise VerdictError(why)
        if s.get("step") is not (switch == "on"):
            raise VerdictError(f"{name}: step is {s.get('step')!r}; this run has the step {switch}")
        if r["guard_set"] == "original-100" and "original" not in (s.get("by_set") or {}):
            raise VerdictError(f"{name}: no counts for N1.1's 100 (by_set.original)")
    without, with_ = summaries["nostep-r0"], summaries["step-r0"]
    metrics = [agent_prereg.GUARD_FIELDS[m] for m in r["guard_metrics"].split("+")]
    max_drop = int(r["max_drop"])
    refs = {}
    if r["guard_reference"] in ("in-session", "both"):
        c = _guard_counts(without, r["guard_set"])
        refs["in-session"] = {"source": f"{run}-nostep-r0", "counts": {m: c[m] for m in metrics}}
    if r["guard_reference"] in ("n11-published", "both"):
        refs["n11-published"] = {"source": f"{agent_prereg.N11_RUN}-r0",
                                 "counts": {m: agent_prereg.N11_PUBLISHED[m] for m in metrics}}
    got = _guard_counts(with_, r["guard_set"])
    checks = [{"reference": ref, "metric": m, "without": d["counts"][m], "with": got[m],
               "drop": d["counts"][m] - got[m], "pass": d["counts"][m] - got[m] <= max_drop}
              for ref, d in refs.items() for m in metrics]
    guard = {"set": r["guard_set"], "metrics": metrics, "max_drop": max_drop, "references": refs, "checks": checks,
             "pass": all(c["pass"] for c in checks)}

    trig_fields = ("correct", "grounded_correct", "citation_check_ok")
    tw, tq = (without.get("by_set") or {}).get("trigger"), (with_.get("by_set") or {}).get("trigger")
    judged = r["trigger_reading"] == "no-worse"
    if tw and tq:
        trigger = {"without": {f: tw["counts"][f] for f in trig_fields}, "with": {f: tq["counts"][f] for f in trig_fields},
                   "delta": {f: tq["counts"][f] - tw["counts"][f] for f in trig_fields}, "judged": judged,
                   "n": tq["n"], "unavailable": None}
        trigger["pass"] = all(trigger["delta"][f] >= 0 for f in ("correct", "grounded_correct")) if judged else None
    else:
        trigger = {"without": None, "with": None, "delta": None, "judged": judged, "n": 0, "pass": False if judged else None,
                   "unavailable": "no trigger-set counts in the runs"}

    r1 = summaries.get("step-r1")
    rerun_judged = r["rerun_scope"] == "step"
    if r1 is not None and ev._unusable("step-r1", r1) is None:
        a, b = _guard_counts(with_, r["guard_set"]), _guard_counts(r1, r["guard_set"])
        mets = {m: {"r0": a[m], "r1": b[m], "diff": abs(a[m] - b[m]),
                    "pass": abs(a[m] - b[m]) <= agent_prereg.RERUN_MAX_DIFF} for m in ("correct", "grounded_correct")}
        rerun = {"judged": rerun_judged, "metrics": mets, "unavailable": None,
                 "pass": all(x["pass"] for x in mets.values()) if rerun_judged else None}
    else:
        rerun = {"judged": rerun_judged, "metrics": None, "pass": None,
                 "unavailable": ev._unusable("step-r1", r1) or "step-r1: unusable"}

    n_un = with_.get("n_unneeded_actions")
    un_judged = r["unneeded_actions"] == "at-most-5"
    unneeded = {"n": n_un, "bound": agent_prereg.UNNEEDED_MAX if un_judged else None, "judged": un_judged,
                "pass": (isinstance(n_un, int) and n_un <= agent_prereg.UNNEEDED_MAX) if un_judged else None}
    parts = [guard["pass"], *(x["pass"] for x in (trigger, rerun, unneeded) if x["judged"])]
    return {"run": run, "readings": r, "rubric_version": ev.RUBRIC_VERSION,
            "n_questions": {k: v["n"] for k, v in (with_.get("by_set") or {}).items()},
            "guard": guard, "trigger": trigger, "rerun": rerun, "unneeded_actions": unneeded,
            "actions": with_.get("actions"), "n_fallback": with_.get("n_fallback"),
            "pass": all(p is True for p in parts)}


# ---------- the CLI ----------


def _gpu_memory() -> dict | None:
    """GPU 0's peak memory allocated by torch in this process, and its size; None without CUDA (as N2.1's smoke)."""
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        from vrag.gpu_plan import HEADROOM_BYTES

        props = torch.cuda.get_device_properties(0)
        return {"device": 0, "name": props.name, "max_allocated_mib": round(torch.cuda.max_memory_allocated(0) / 2**20, 1),
                "total_mib": round(props.total_memory / 2**20, 1), "headroom_mib": round(HEADROOM_BYTES / 2**20, 1)}
    except Exception:  # noqa: BLE001 - a number for the record, never a failure of its own
        return None


def _write_json(path: Path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _cmd_backend_smoke(args) -> int:
    from vrag.smoke import run_backend_smoke

    rec = run_backend_smoke(args.embed_model, args.rerank_model, args.embed_revision, args.rerank_revision,
                            args.embed_device, args.rerank_device, args.dtype)
    rec["gpu_memory"] = mem = _gpu_memory()
    if mem and mem["max_allocated_mib"] > mem["total_mib"] - mem["headroom_mib"]:
        rec["problems"].append(f"GPU 0 peak {mem['max_allocated_mib']:.0f} MiB of {mem['total_mib']:.0f} MiB leaves "
                               f"under {mem['headroom_mib']:.0f} MiB headroom for the run (D-25, L-20)")
        rec["ok"] = False
    _write_json(args.out, rec)
    for p in rec["problems"]:
        print(f"  - {p}")
    peak = f"; GPU 0 peak {mem['max_allocated_mib']:.0f} of {mem['total_mib']:.0f} MiB" if mem else ""
    print(f"backend-smoke: {'OK' if rec['ok'] else 'FAIL'} (embed {rec['embed_precision']}, rerank "
          f"{rec['rerank_precision']}{peak}); wrote {args.out}", flush=True)
    return 0 if rec["ok"] else 1


def _cmd_run(args) -> int:
    from vrag.llm import is_hosted_url

    if args.backend != "fake" and is_hosted_url(args.llm_base_url):
        print(f"run: {args.llm_base_url} is not a local engine; the step is measured on open weights only (D-2, D-3)")
        return 2
    rows = load_sets(args.questions, args.trigger_questions)
    step = args.step == "on"
    rag, config = ev._build(args)
    if args.backend == "fake":
        rag.llm = agent.AgentFakeLLM()
        config["llm_model"] = "fake-agent"
    replies = {r["question"]: r["clarify_reply"] for r in rows if r.get("expected_action") == "clarify"}
    user = agent.ScriptedUser(replies)
    runner = agent.AgentRAG(rag, user) if step else rag
    config.update({
        "step": step, "agent_prompt_id": agent.AGENT_PROMPT_ID if step else None,
        "agent_prompt_sha256": hashlib.sha256(agent.AGENT_PROMPT.encode()).hexdigest() if step else None,
        "agent_caps": dict(agent.CAPS) if step else None, "no_clarify_reply": agent.NO_CLARIFY_REPLY if step else None,
        "user_simulated": True, "trigger_questions_sha256": ev._sha256(args.trigger_questions),
        "n_questions_by_set": {k: sum(1 for r in rows if r["set"] == k) for k in SETS},
    })
    writer = ev.RunWriter(args.out, config, root=args.root)
    turns, streak = [], 0
    for q in rows:
        t0 = time.perf_counter()
        res = runner.answer(q["question"], trace_id=f"{config['config_id']}-{q['id']}")
        ms = (time.perf_counter() - t0) * 1000
        for s in res.spans:
            s["config_id"] = config["config_id"]
        turn = score_agent_turn(q, res, config, step, res.turn_ms if step else ms)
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
    o = summary["by_set"].get("original", {}).get("counts", {})
    print(json.dumps({"step": step, "n": summary["n_questions"], "original": o, "actions": summary["actions"],
                      "n_llm_calls": summary["n_llm_calls"]} | {k: summary[k] for k in ev.FAILURE_COUNTS}))
    failures = {k: summary[k] for k in ev.FAILURE_COUNTS if summary[k]}
    if failures:
        print(f"FAILED: {failures}: an infrastructure or numerics failure, so no verdict (exit {ev.EXIT_LLM_ERRORS})",
              flush=True)
        return ev.EXIT_LLM_ERRORS
    return 0


def _cmd_readings(args) -> int:
    problems = agent_prereg.readings_problems()
    if args.json:
        _write_json(args.json, dict(agent_prereg.READINGS))
    for k, v in agent_prereg.READINGS.items():
        print(f"  {k}: {v}")
    if problems:
        print(f"readings: {len(problems)} not set or not readable ({'; '.join(problems)}); the owner sets them "
              "(specs/N4.1-agent-step/spec.md, OD-1 to OD-8)")
        return 1
    print("readings: every N4.1 reading is set")
    return 0


def _cmd_verdict(args) -> int:
    summaries = {}
    for name in RUNS:
        path = args.raw / f"{args.run}-{name}" / "summary.json"
        if path.is_file():
            summaries[name] = json.loads(path.read_text(encoding="utf-8"))
    try:
        v = verdict(summaries, args.run, agent_prereg.READINGS)
    except VerdictError as exc:
        print(f"verdict: not computed: {exc}")
        return 1
    out = args.raw / f"{args.run}-verdict.json"
    _write_json(out, v)
    for c in v["guard"]["checks"]:
        print(f"guard {c['metric']} vs {c['reference']}: {c['without']} -> {c['with']} (drop {c['drop']}, at most "
              f"{v['guard']['max_drop']}: {'ok' if c['pass'] else 'FAIL'})")
    print(f"trigger set: {v['trigger']['delta']} ({'judged' if v['trigger']['judged'] else 'reported'})")
    print(f"N4.1 {'PASS' if v['pass'] else 'FAIL'} (published either way); wrote {out}")
    return 0


def _cmd_verify_trigger(args) -> int:
    rows = _rows(args.questions)
    problems = trigger_problems(rows, ev.load_questions(args.base)) + verify_trigger(rows, args.docs)
    for p in problems:
        print(f"  - {p}")
    print(f"verify-trigger: {len(rows)} rows " + ("FAIL" if problems else "OK"))
    return 1 if problems else 0


def main(argv: list[str] | None = None) -> int:
    from vrag.backends import MODEL_REVISIONS

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="answer and score the 100 and the trigger set, with or without the step")
    ev.add_run_args(r, backends=("fake", "local"))
    r.add_argument("--trigger-questions", type=Path, required=True)
    r.add_argument("--step", choices=("on", "off"), required=True)
    rd = sub.add_parser("readings", help="exit 1 while any N4.1 reading is OWNER TO SET")
    rd.add_argument("--json", type=Path)
    vd = sub.add_parser("verdict", help="write <RUN>-verdict.json from the three runs and the owner's readings")
    vd.add_argument("--raw", type=Path, required=True)
    vd.add_argument("--run", required=True)
    bs = sub.add_parser("backend-smoke", help="embed then rerank on GPU 0, failing without 1 GiB headroom (D-25)")
    bs.add_argument("--embed-model", default="nvidia/llama-nemotron-embed-1b-v2")
    bs.add_argument("--rerank-model", default="nvidia/llama-nemotron-rerank-1b-v2")
    bs.add_argument("--embed-revision", type=ev._revision, default=MODEL_REVISIONS["nvidia/llama-nemotron-embed-1b-v2"])
    bs.add_argument("--rerank-revision", type=ev._revision, default=MODEL_REVISIONS["nvidia/llama-nemotron-rerank-1b-v2"])
    bs.add_argument("--embed-device", default="cuda:0")
    bs.add_argument("--rerank-device", default="cuda:0")
    bs.add_argument("--dtype", default="float16")
    bs.add_argument("--out", type=Path, required=True)
    vt = sub.add_parser("verify-trigger", help="the trigger set's rules and quotes against a snapshot")
    vt.add_argument("--questions", type=Path, required=True)
    vt.add_argument("--base", type=Path, required=True)
    vt.add_argument("--docs", type=Path, required=True)
    args = ap.parse_args(argv)
    return {"run": _cmd_run, "readings": _cmd_readings, "verdict": _cmd_verdict, "backend-smoke": _cmd_backend_smoke,
            "verify-trigger": _cmd_verify_trigger}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
