"""N3.2: N3.1's changes re-measured on the same audio (D-35, D-36).

    python -m vrag.n32 readings [--json <path>]    exit 1 while the readings or the prereg amendment are unfilled
    python -m vrag.n32 verdict --raw <results/raw> --run <RUN>

The verdict is N3.1's (vrag.optim.opt_verdict) read as the owner set N3.2 (vrag.n32_prereg): the guard against the
in-session baseline, at most 2 of 100 (D-27's bound, which the owner kept) on correct, grounded-correct and the
citation-check pass count, read on v0; the combined configuration's p50 strictly under 2,500 ms with its own guard
required; the seeded rerun on the combined configuration. Before it, the same-audio check (vrag.same_audio, the owner's
OD-8): every repeat of a configuration must have heard exactly the session manifest's question audio, by sha256, or the
configuration is not judged, with why. A repeat with a summary but no turns has no audio proof, so it is not judged; a
bad or empty manifest judges nothing.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from vrag import n32_prereg, optim, optim_prereg, same_audio, voice_prereg
from vrag.optim import VerdictError

REPEATS = ("v0", "v1", "v2")
# What is built for each N3.2 reading: the owner's answers (D-36). Any other choice needs a build change first.
BUILT = {"guard_reference": "in-session", "seeded_audio": "seed", "max_drop": str(optim_prereg.GUARD_MAX_DROP),
         "configs": "all-seven", "latency_bar": "under-2500", "same_audio_proof": "per-turn"}


def opt_readings(readings: Mapping[str, str]) -> dict:
    """N3.1's verdict readings (vrag.optim_prereg) that N3.2's readings give."""
    return {"guard_metrics": readings["guard_metrics"], "guard_reference": "in-session-baseline",
            "guard_repeats": readings["guard_repeats"], "overall_guard": "required",
            "rerun_scope": readings["rerun_scope"]}


def verdict(summaries: Mapping[str, Mapping[str, dict]], run: str, readings: Mapping[str, str],
            manifest_rows: Sequence[Mapping], turns: Mapping[str, Sequence[Mapping]]) -> dict:
    """`summaries`: {configuration: {repeat: summary}}; `turns`: {"<configuration>-<repeat>": [turn, ...]}."""
    problems = n32_prereg.readings_problems(readings)
    if problems:
        raise VerdictError("readings: " + "; ".join(problems))
    off = [f"{k} {readings[k]!r}" for k, v in BUILT.items() if readings[k] != v]
    if off:
        raise VerdictError(f"not built: {', '.join(off)}; only the owner's answers (D-36) are")
    sa = same_audio.problems(manifest_rows, turns)
    # Every summarised repeat needs its audio proof: same_audio checks only the repeats it is given (finding 3).
    sa += [f"{name}-{rep}: no turns, so no audio proof" for name, reps in summaries.items() for rep in reps
           if f"{name}-{rep}" not in turns]
    bad = sorted({p.split(": ", 1)[0].rsplit("-", 1)[0] for p in sa if not p.startswith("manifest:")} & set(optim.CONFIGS))
    if any(p.startswith("manifest:") for p in sa):
        bad = list(optim.CONFIGS)
    v = optim.opt_verdict({n: r for n, r in summaries.items() if n not in bad}, run, opt_readings(readings))
    for name in bad:
        v["configs"].setdefault(name, {})
        v["configs"][name]["judged"] = False
        v["configs"][name]["why"] = "the same-audio check failed (vrag.same_audio)"
    v["n32_readings"] = dict(readings)
    v["same_audio"] = {"problems": sa, "not_judged": bad, "turns_checked": sum(len(t) for t in turns.values())}
    return v


def _load(raw: Path, run: str):
    summaries: dict = {}
    turns: dict = {}
    for name in optim.CONFIGS:
        for rep in REPEATS:
            d = raw / f"{run}-{name}-{rep}"
            if (d / "summary.json").is_file():
                summaries.setdefault(name, {})[rep] = json.loads((d / "summary.json").read_text(encoding="utf-8"))
            if (d / "turns.jsonl").is_file():
                turns[f"{name}-{rep}"] = [json.loads(x) for x in (d / "turns.jsonl").read_text(encoding="utf-8").splitlines()
                                          if x.strip()]
    man = json.loads((raw / f"{run}-audio-manifest.json").read_text(encoding="utf-8"))
    return summaries, turns, man.get("rows") or []


def _write_json(path: Path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _cmd_readings(args) -> int:
    problems = n32_prereg.run_problems()
    if args.json:
        _write_json(args.json, {"n32": dict(n32_prereg.READINGS), "n31": dict(optim_prereg.READINGS),
                                "voice": dict(voice_prereg.READINGS)})
    for k, v in n32_prereg.READINGS.items():
        print(f"  {k}: {v}")
    if problems:
        print(f"readings: not ready ({'; '.join(problems)})")
        return 1
    print("readings: every N3.2 reading is set and docs/prereg.md has the filled N3.2 amendment")
    return 0


def _cmd_verdict(args) -> int:
    try:
        summaries, turns, rows = _load(args.raw, args.run)
        v = verdict(summaries, args.run, n32_prereg.READINGS, rows, turns)
    except (VerdictError, OSError, ValueError) as exc:
        print(f"verdict: not computed: {exc}")
        return 1
    out = args.raw / f"{args.run}-verdict.json"
    _write_json(out, v)
    for change, d in v["changes"].items():
        print(f"{change}: p50 {d['before_ms']} -> {d['after_ms']} ms, guard {d['guard_pass']}, pass {d['pass']}")
    o = v["overall"]
    print(f"same audio: {len(v['same_audio']['problems'])} problems, not judged {v['same_audio']['not_judged']}")
    print(f"combined p50 {o['p50_ms']} ms; N3.2 overall: {o['pass']} (published either way); wrote {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    rd = sub.add_parser("readings", help="exit 1 while the N3.2 readings or the prereg amendment are unfilled")
    rd.add_argument("--json", type=Path)
    vd = sub.add_parser("verdict", help="write <RUN>-verdict.json")
    vd.add_argument("--raw", type=Path, required=True)
    vd.add_argument("--run", required=True)
    args = ap.parse_args(argv)
    return {"readings": _cmd_readings, "verdict": _cmd_verdict}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
