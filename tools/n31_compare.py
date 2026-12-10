"""The N3.1 before -> after table, recomputed from a run's committed turns and spans: every configuration's voice-to-voice
p50 (pooled and per repeat), its stage breakdown, its quality counts, the answers identical to the baseline's, and each
configuration's change against the in-session baseline.

    python3 tools/n31_compare.py --run n31-<stamp> [--raw results/raw] [--json]

Reads results/raw/<RUN>-<config>-v0|v1|v2/{config.json,turns.jsonl,spans.jsonl}, read only. Percentiles are nearest
rank, pooled over the three repeats' turns as the prereg's p50 is (D-19): the value at index ceil(p/100 x n) - 1 of the
sorted values, never interpolated. The tool computes everything itself and imports nothing from vrag (the verifier's
N2.1 blocker), so it is an independent check of the summaries and of vrag.optim's verdict.

Voice-to-voice runs from the start of ASR to the first audio. After the check (`after-check-pass`, N2.1's mode) the
whole LLM span is on the path: ASR + embed + search + rerank + LLM to first token + the rest of the LLM + citation check
+ TTS to first audio + the gaps. Per sentence (`per-sentence-pass`, D-27) the first sentence is spoken while the LLM
goes on: ASR + embed + search + rerank + LLM to first token + first token to the first checked sentence (`speak_at_ms`
less the parts before it) + TTS to first audio + the gaps. Per-stage p50s do not add up to the voice-to-voice p50; the
means do, so the shares are of the mean.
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
REPEATS = ("v0", "v1", "v2")
# The configurations in the notebook's order (spec.md, "The five changes"); "baseline" is the in-session N2.1 path.
CONFIGS = ("baseline", "o1-short", "o2-specdec", "o3-rerank", "o4-ttft", "o5-sentence", "combined")
COUNTS = ("correct", "grounded_correct", "citation_check_ok")
AFTER_CHECK = ("asr", "embed", "search", "rerank", "llm_ttft", "llm_rest", "cite", "tts_ttfa", "gaps")
PER_SENTENCE = ("asr", "embed", "search", "rerank", "llm_ttft", "llm_to_sentence", "tts_ttfa", "gaps")
LABELS = {"asr": "ASR", "embed": "embed", "search": "search", "rerank": "rerank", "llm_ttft": "LLM to first token",
          "llm_rest": "LLM, first token to last", "llm_to_sentence": "LLM, first token to the first checked sentence",
          "cite": "citation check", "tts_ttfa": "TTS to first audio", "gaps": "between stages"}


def nearest_rank(values, p: float) -> float | None:
    vals = sorted(values)
    if not vals:
        return None
    k = math.ceil(Fraction(p) * len(vals) / 100)
    return vals[min(max(k, 1), len(vals)) - 1]


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _stats(values: list[float], total_mean: float | None = None) -> dict:
    if not values:
        return {"n": 0, "p50": None, "p95": None, "mean_ms": None}
    mean = sum(values) / len(values)
    out = {"n": len(values), "p50": nearest_rank(values, 50), "p95": nearest_rank(values, 95), "mean_ms": round(mean, 3)}
    if total_mean:
        out["share_pct"] = round(100 * mean / total_mean, 3)
    return out


def _row(t: dict, s: dict, per_sentence: bool) -> dict:
    v2v = t["voice_to_voice_ms"]
    row = {"question_id": t["question_id"], "fallback": bool(t.get("fallback")), "voice_to_voice_ms": v2v,
           "asr": s["asr"]["dur_ms"], "embed": s["embed"]["dur_ms"], "search": s["search"]["dur_ms"],
           "rerank": s["rerank"]["dur_ms"] if "rerank" in s else 0.0, "llm_ttft": s["llm"]["ttft_ms"],
           "tts_ttfa": s["tts"]["ttfa_ms"]}
    before = sum(row[k] for k in ("asr", "embed", "search", "rerank", "llm_ttft"))
    if per_sentence:
        row["llm_to_sentence"] = s["tts"]["speak_at_ms"] - before
        row["gaps"] = v2v - s["tts"]["speak_at_ms"] - row["tts_ttfa"]
    else:
        row["llm_rest"] = s["llm"]["dur_ms"] - s["llm"]["ttft_ms"]
        row["cite"] = s["cite"]["dur_ms"]
        row["gaps"] = v2v - sum(row[k] for k in AFTER_CHECK if k != "gaps")
    return row


def config_breakdown(raw: Path, run: str, name: str) -> dict | None:
    folders = [Path(raw) / f"{run}-{name}-{rep}" for rep in REPEATS]
    if not all((f / "turns.jsonl").is_file() and (f / "spans.jsonl").is_file() for f in folders):
        return None
    mode = json.loads((folders[0] / "config.json").read_text(encoding="utf-8"))["speak_mode"]
    per_sentence = mode == "per-sentence-pass"
    parts = PER_SENTENCE if per_sentence else AFTER_CHECK
    rows, per_rep, counts, answers = [], {}, {}, {}
    for rep, folder in zip(REPEATS, folders, strict=True):
        turns = _jsonl(folder / "turns.jsonl")
        by: dict[str, dict] = {}
        for sp in _jsonl(folder / "spans.jsonl"):
            if sp.get("ok"):
                by.setdefault(sp["trace_id"], {})[sp["stage"]] = sp
        v2v = [t["voice_to_voice_ms"] for t in turns if t.get("voice_to_voice_ms") is not None]
        per_rep[rep] = nearest_rank(v2v, 50)
        counts[rep] = {k: sum(bool(t[k]) for t in turns) for k in COUNTS}
        answers[rep] = [t["answer"] for t in turns]
        rows += [_row(t, by[t["trace_id"]], per_sentence) for t in turns if t.get("voice_to_voice_ms") is not None]
    v2v_all = [r["voice_to_voice_ms"] for r in rows]
    total_mean = sum(v2v_all) / len(v2v_all) if v2v_all else None
    return {"speak_mode": mode, "n_turns": len(rows), "n_fallback": sum(r["fallback"] for r in rows),
            "p50_per_repeat": per_rep, "counts": counts, "answers_v0": answers["v0"],
            "pooled": {"voice_to_voice": _stats(v2v_all),
                       "voice_to_voice_answered": _stats([r["voice_to_voice_ms"] for r in rows if not r["fallback"]])},
            "components": {c: _stats([r[c] for r in rows], total_mean) for c in parts},
            "max_gap_ms": round(max((abs(r["gaps"]) for r in rows), default=0.0), 3)}


def compare(raw: Path, run: str) -> dict:
    configs = {}
    for name in CONFIGS:
        b = config_breakdown(raw, run, name)
        if b is not None:
            configs[name] = b
    base = configs.get("baseline")
    before = base["pooled"]["voice_to_voice"]["p50"] if base else None
    table = {}
    for name, b in configs.items():
        if base is not None and len(b["answers_v0"]) == len(base["answers_v0"]):
            b["identical_answers_to_baseline"] = sum(x == y for x, y in zip(b["answers_v0"], base["answers_v0"],
                                                                            strict=True))
        else:
            b["identical_answers_to_baseline"] = None
        after = b["pooled"]["voice_to_voice"]["p50"]
        table[name] = {"before_ms": before, "after_ms": after,
                       "delta_ms": None if before is None or after is None else after - before}
    for b in configs.values():
        del b["answers_v0"]
    return {"run": run, "repeats": list(REPEATS), "configs": configs, "before_after": table}


def table(c: dict) -> str:
    lines = [f"{c['run']}: voice-to-voice p50 pooled over {', '.join(c['repeats'])}, before (baseline) -> after", "",
             ("| Configuration | before ms | after ms | change ms | p95 ms | correct (v0) | grounded (v0) | check pass (v0) |"
              " same answers |"), "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    fmt = (lambda x: "" if x is None else f"{x:.1f}")
    for name, b in c["configs"].items():
        ba, v0 = c["before_after"][name], b["counts"]["v0"]
        lines.append(f"| {name} | {fmt(ba['before_ms'])} | {fmt(ba['after_ms'])} | {fmt(ba['delta_ms'])} | "
                     f"{fmt(b['pooled']['voice_to_voice']['p95'])} | {v0['correct']} | {v0['grounded_correct']} | "
                     f"{v0['citation_check_ok']} | {b['identical_answers_to_baseline']} |")
    for name, b in c["configs"].items():
        lines += ["", f"{name} ({b['speak_mode']}): where the voice-to-voice time goes", "",
                  "| Part | p50 ms | mean ms | share of mean |", "| --- | ---: | ---: | ---: |"]
        for part, x in b["components"].items():
            lines.append(f"| {LABELS[part]} | {fmt(x['p50'])} | {fmt(x['mean_ms'])} | {fmt(x.get('share_pct'))}% |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--raw", type=Path, default=RAW)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    c = compare(args.raw, args.run)
    print(json.dumps(c, indent=1, sort_keys=True) if args.json else table(c))
    return 0


if __name__ == "__main__":
    sys.exit(main())
