"""Where a measured N2.1 run's voice-to-voice time goes, stage by stage, from its committed spans and turns.

    python3 tools/n21_stage_breakdown.py --run n21-20261210T190959Z [--json]

Reads results/raw/<RUN>-v0|v1|v2/{spans,turns}.jsonl, read only. Each turn's voice-to-voice time runs from the start of
ASR to the first answer audio (spec.md), so it is the sum of the stage spans before TTS plus TTS's time to first audio,
and the gaps between spans. The answer is spoken only after the full answer passes the citation check (D-20), so the
whole LLM span counts, split here into the time to the first token and the rest of the generation.

Percentiles are nearest-rank, pooled over the three repeats' turns, as the prereg's p50 is (D-19): the value at
index ceil(p/100 x n) - 1 of the sorted values, never interpolated. The tool computes them itself and imports nothing
from vrag (the verifier's check of N2.1): it is an independent check of the summaries and the verdict, which
vrag.voice_eval computed, so a fault in that code cannot agree with itself here. Per-stage p50s do not add up to the
voice-to-voice p50; the means do, so the shares are of the mean.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
REPEATS = ("v0", "v1", "v2")  # the three repeats of the 100 questions (spec.md, "Repeats")
# The parts of one turn's voice-to-voice time, in order; they add up to it exactly.
COMPONENTS = ("asr", "embed", "search", "rerank", "llm_ttft", "llm_rest", "cite", "tts_ttfa", "gaps")
LABELS = {"asr": "ASR (Parakeet, batch)", "embed": "embed the transcript", "search": "search",
          "rerank": "rerank", "llm_ttft": "LLM to first token", "llm_rest": "LLM, first token to last",
          "cite": "citation check", "tts_ttfa": "TTS to first audio (Kokoro)", "gaps": "between stages"}
SPAN_STAGES = ("asr", "embed", "search", "rerank", "llm", "cite", "tts")


def nearest_rank(values, p: float) -> float | None:
    """The value at index ceil(p/100 x n) - 1 of the sorted values (at least the first); None when there are none.
    The rank is computed with exact fractions, so 50 of 100 values is the 50th, not a float's neighbour."""
    vals = sorted(values)
    if not vals:
        return None
    k = math.ceil(Fraction(p) * len(vals) / 100)
    return vals[min(max(k, 1), len(vals)) - 1]


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _stats(values: list[float], total_mean: float | None = None) -> dict:
    mean = sum(values) / len(values)
    out = {"n": len(values), "p50": nearest_rank(values, 50), "p95": nearest_rank(values, 95), "mean_ms": round(mean, 3)}
    if total_mean:
        out["share_pct"] = round(100 * mean / total_mean, 3)
    return out


def breakdown(raw: Path, run: str) -> dict:
    per_repeat, rows = {}, []
    for rep in REPEATS:
        spans = _jsonl(raw / f"{run}-{rep}" / "spans.jsonl")
        turns = _jsonl(raw / f"{run}-{rep}" / "turns.jsonl")
        by: dict[str, dict] = {}
        for sp in spans:
            if sp.get("ok"):
                by.setdefault(sp["trace_id"], {})[sp["stage"]] = sp
        vals: dict[str, list[float]] = {s: [] for s in (*SPAN_STAGES, "ttft", "ttfa", "voice_to_voice",
                                                        "voice_to_voice_answered")}
        for t in turns:
            s = by.get(t["trace_id"], {})
            for stage in SPAN_STAGES:
                if stage in s:
                    vals[stage].append(s[stage]["dur_ms"])
            if "llm" in s and s["llm"].get("ttft_ms") is not None:
                vals["ttft"].append(s["llm"]["ttft_ms"])
            if "tts" in s and s["tts"].get("ttfa_ms") is not None:
                vals["ttfa"].append(s["tts"]["ttfa_ms"])
            v2v = t.get("voice_to_voice_ms")
            if v2v is None:
                continue
            vals["voice_to_voice"].append(v2v)
            if not t.get("fallback"):
                vals["voice_to_voice_answered"].append(v2v)
            llm = s["llm"]
            row = {"repeat": rep, "question_id": t["question_id"], "fallback": bool(t.get("fallback")),
                   "voice_to_voice_ms": v2v, "asr": s["asr"]["dur_ms"], "embed": s["embed"]["dur_ms"],
                   "search": s["search"]["dur_ms"], "rerank": s["rerank"]["dur_ms"], "llm_ttft": llm["ttft_ms"],
                   "llm_rest": llm["dur_ms"] - llm["ttft_ms"], "cite": s["cite"]["dur_ms"],
                   "tts_ttfa": s["tts"]["ttfa_ms"]}
            row["gaps"] = v2v - sum(row[c] for c in COMPONENTS if c != "gaps")
            rows.append(row)
        per_repeat[rep] = {k: nearest_rank(v, 50) for k, v in vals.items()}
    v2v_all = [r["voice_to_voice_ms"] for r in rows]
    total_mean = sum(v2v_all) / len(v2v_all)
    p50 = nearest_rank(v2v_all, 50)
    median = next(r for r in rows if r["voice_to_voice_ms"] == p50)
    return {
        "run": run, "repeats": list(REPEATS), "n_turns": len(rows),
        "n_fallback": sum(r["fallback"] for r in rows),
        "per_repeat": per_repeat,
        "pooled": {"voice_to_voice": _stats(v2v_all),
                   "voice_to_voice_answered": _stats([r["voice_to_voice_ms"] for r in rows if not r["fallback"]])},
        "components": {c: _stats([r[c] for r in rows], total_mean) for c in COMPONENTS},
        "max_gap_ms": round(max(abs(r["gaps"]) for r in rows), 3),
        "median_turn": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in median.items()},
    }


def table(b: dict) -> str:
    lines = [f"{b['run']}: {b['n_turns']} turns over {', '.join(b['repeats'])} ({b['n_fallback']} fallback turns)",
             "", "| Part of voice-to-voice | p50 ms | p95 ms | mean ms | share of mean | median turn ms |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for c in COMPONENTS:
        x = b["components"][c]
        lines.append(f"| {LABELS[c]} | {x['p50']:.1f} | {x['p95']:.1f} | {x['mean_ms']:.1f} | {x['share_pct']:.1f}% | "
                     f"{b['median_turn'][c]:.1f} |")
    v, a = b["pooled"]["voice_to_voice"], b["pooled"]["voice_to_voice_answered"]
    lines.append(f"| **voice-to-voice** | **{v['p50']:.1f}** | {v['p95']:.1f} | {v['mean_ms']:.1f} | 100% | "
                 f"{b['median_turn']['voice_to_voice_ms']:.1f} |")
    lines.append(f"| voice-to-voice, answered turns only ({a['n']}) | {a['p50']:.1f} | {a['p95']:.1f} | "
                 f"{a['mean_ms']:.1f} | | |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--raw", type=Path, default=RAW)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    b = breakdown(args.raw, args.run)
    print(json.dumps(b, indent=1, sort_keys=True) if args.json else table(b))
    return 0


if __name__ == "__main__":
    sys.exit(main())
