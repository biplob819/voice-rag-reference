#!/usr/bin/env python3
"""N4.2, the independent check: the router step with and without, recomputed from the committed turns.

    python3 tools/n42_compare.py --raw results/raw --run <n42-RUN> --trigger data/questions/k8s_agent_v1.jsonl [--json]

Reads only <RUN>-nostep-r0, -step-r0 and -step-r1/turns.jsonl and the trigger set. It imports nothing from vrag: its own
counts, its own nearest rank, its own copy of the caps and the scripted user's fixed reply, so a bug in vrag's summary
or verdict cannot hide in it. It prints, per run, the counts on N1.1's 100 and on the trigger set, the table of expected
against taken action, the calls and the turn times; then the change with the step (step-r0 minus nostep-r0) and the
seeded rerun's difference (step-r1 against step-r0), and how many turns without an action (answer or fallback) kept
the no-step answer word for word (D-33: the answer request does not change without an action). Exit 1 when a run is
missing or a turn breaks a cap.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

RUNS = ("nostep-r0", "step-r0", "step-r1")
FIELDS = ("correct", "citation_ok", "evidence_match", "grounded_correct", "citation_check_ok", "evidence_retrieved",
          "evidence_in_search")
ACTIONS = ("answer", "clarify", "lookup", "fallback")
EXPECTED = ("answer", "clarify", "lookup")
SETS = ("original", "trigger")
MAX_LLM_CALLS, MAX_ACTIONS = 2, 1  # the step's caps (D-33: the router and the answer), copied here on purpose
RERUN_MAX = 2  # the prereg's seeded-rerun line: within 2 of 100, on counts
NO_CLARIFY_REPLY = "Please answer the question as I asked it."


def nearest_rank(values, p):
    """The value at rank ceil(p/100 x n) of the sorted values (1-based), so every percentile is a measured value."""
    xs = sorted(values)
    if not xs:
        return None
    return xs[max(1, math.ceil(p / 100 * len(xs))) - 1]


def _turns(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _counts(turns) -> dict:
    return {f: sum(1 for t in turns if t[f]) for f in FIELDS}


def one_run(turns: list[dict]) -> dict:
    expected = [e for e in EXPECTED if any(t["expected_action"] == e for t in turns)]
    times = {a: [t["turn_ms"] for t in turns if a == "all" or t["action"] == a] for a in ("all", *ACTIONS)}
    return {
        "n": len(turns),
        "counts": _counts(turns),
        "by_set": {s: _counts(ts) for s in SETS if (ts := [t for t in turns if t["set"] == s])},
        "actions": {e: {a: sum(1 for t in turns if t["expected_action"] == e and t["action"] == a) for a in ACTIONS}
                    for e in expected},
        "n_llm_calls": sum(t["n_llm_calls"] for t in turns),
        "max_llm_calls_per_turn": max(t["n_llm_calls"] for t in turns),
        "max_actions_per_turn": max(t["n_actions"] for t in turns),
        "turn_ms": {a: {"n": len(v), "p50": nearest_rank(v, 50), "p95": nearest_rank(v, 95)} for a, v in times.items()},
    }


N11_RUN = "n11-20261209T131404Z"  # N1.1's published r0, reported next to the in-session reference (never judged)
N11_FIELDS = ("correct", "grounded_correct", "citation_check_ok")


def router_record(turns: list[dict]):
    """The router call's time, tokens and finish reasons over a run's turns; None for a run without the step."""
    if not any(t.get("step") for t in turns):
        return None
    ms = [t["router_ms"] for t in turns if isinstance(t.get("router_ms"), (int, float))]
    used = [t["router_usage"] for t in turns if isinstance(t.get("router_usage"), dict)]
    prompt = [u["prompt_tokens"] for u in used]
    done = [u["completion_tokens"] for u in used]
    reasons: dict = {}
    for t in turns:
        if t.get("router_finish_reason") is not None:
            reasons[t["router_finish_reason"]] = reasons.get(t["router_finish_reason"], 0) + 1
    return {"n": len(ms), "ms": {"p50": nearest_rank(ms, 50), "p95": nearest_rank(ms, 95)},
            "prompt_tokens": {"total": sum(prompt), "p50": nearest_rank(prompt, 50)},
            "completion_tokens": {"total": sum(done), "p50": nearest_rank(done, 50), "max": max(done) if done else None},
            "finish_reasons": dict(sorted(reasons.items()))}


def compare(raw: Path, run: str, trigger: Path) -> dict:
    replies = {}
    for line in Path(trigger).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if row.get("expected_action") == "clarify":
                replies[row["id"]] = row["clarify_reply"]
    turns = {name: _turns(Path(raw) / f"{run}-{name}" / "turns.jsonl") for name in RUNS}
    out = {"run": run, "runs": {name: one_run(ts) for name, ts in turns.items()}}
    for name, ts in turns.items():
        out["runs"][name]["router"] = router_record(ts)
    n11 = Path(raw) / f"{N11_RUN}-r0" / "summary.json"
    out["n11_published"] = None
    if n11.is_file():
        c = json.loads(n11.read_text(encoding="utf-8"))["counts"]
        got = out["runs"]["step-r0"]["by_set"]["original"]
        out["n11_published"] = {"counts": {f: c[f] for f in N11_FIELDS}, "delta": {f: got[f] - c[f] for f in N11_FIELDS}}
    a, b = out["runs"]["nostep-r0"]["by_set"], out["runs"]["step-r0"]["by_set"]
    for s in SETS:
        if s in a and s in b:
            out[f"delta_{s}"] = {f: b[s][f] - a[s][f] for f in ("correct", "grounded_correct", "citation_check_ok")}
    r0, r1 = out["runs"]["step-r0"]["by_set"]["original"], out["runs"]["step-r1"]["by_set"]["original"]
    out["rerun_diff"] = {f: abs(r1[f] - r0[f]) for f in ("correct", "grounded_correct")}
    out["rerun_pass"] = all(d <= RERUN_MAX for d in out["rerun_diff"].values())
    pairs = [(x, y) for x, y in zip(turns["nostep-r0"], turns["step-r0"], strict=True)
             if y["action"] in ("answer", "fallback")]
    out["no_action"] = {"n": len(pairs), "identical": sum(1 for x, y in pairs if x["answer"] == y["answer"]),
                        "differ": [y["question_id"] for x, y in pairs if x["answer"] != y["answer"]]}
    clar = [t for name in ("step-r0", "step-r1") for t in turns[name] if t["action"] == "clarify"]
    out["user_replies_scripted"] = all(t["user_reply"] == replies.get(t["question_id"], NO_CLARIFY_REPLY)
                                       and t["user_simulated"] is True for t in clar)
    out["caps_hold"] = all(r["max_llm_calls_per_turn"] <= MAX_LLM_CALLS and r["max_actions_per_turn"] <= MAX_ACTIONS
                           for r in out["runs"].values())
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=Path("results/raw"))
    ap.add_argument("--run", required=True)
    ap.add_argument("--trigger", type=Path, default=Path("data/questions/k8s_agent_v1.jsonl"))
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    try:
        out = compare(args.raw, args.run, args.trigger)
    except (OSError, KeyError, ValueError) as exc:
        print(f"n42_compare: cannot read the run: {exc!r}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(out, indent=1, sort_keys=True))
    else:
        print(f"{'run':<10} {'set':<9} {'correct':>8} {'grounded':>9} {'cite-ok':>8}   calls  turn p50 ms")
        for name, r in out["runs"].items():
            for s, c in r["by_set"].items():
                print(f"{name:<10} {s:<9} {c['correct']:>8} {c['grounded_correct']:>9} {c['citation_check_ok']:>8}   "
                      f"{r['n_llm_calls']:>5}  {r['turn_ms']['all']['p50']}")
            print(f"{'':<10} actions (expected: taken) {r['actions']}")
        for s in SETS:
            if f"delta_{s}" in out:
                print(f"delta with the step ({s}): {out[f'delta_{s}']}")
        for name, r in out["runs"].items():
            if r["router"]:
                rr = r["router"]
                print(f"{name}: router p50 {rr['ms']['p50']} ms, p95 {rr['ms']['p95']} ms; prompt tokens "
                      f"{rr['prompt_tokens']['total']}, completion tokens {rr['completion_tokens']['total']} "
                      f"(max {rr['completion_tokens']['max']}); finish reasons {rr['finish_reasons']}")
        if out["n11_published"]:
            print(f"N1.1 published r0 (reported, not judged): {out['n11_published']['counts']}; step-r0 minus it: "
                  f"{out['n11_published']['delta']}")
        na = out["no_action"]
        print(f"no-action turns with the no-step answer (step-r0): {na['identical']} of {na['n']}"
              + (f"; differ: {', '.join(na['differ'])}" if na["differ"] else ""))
        print(f"seeded rerun difference (original): {out['rerun_diff']}, within {RERUN_MAX}: "
              f"{'PASS' if out['rerun_pass'] else 'FAIL'}; replies scripted: {out['user_replies_scripted']}; "
              f"caps hold: {out['caps_hold']}")
    return 0 if out["caps_hold"] else 1


if __name__ == "__main__":
    sys.exit(main())
