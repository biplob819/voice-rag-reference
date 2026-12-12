"""The N3.2 before -> after table (N3.1's, tools/n31_compare.py), recomputed from a run's committed turns and spans: every configuration's voice-to-voice
p50 (pooled and per repeat), its stage breakdown, its quality counts, the answers identical to the baseline's, and each
configuration's change against the in-session baseline. N3.2 adds (D-36): the same-audio check, every turn's
`question_audio_sha256` against the session's audio manifest (results/raw/<RUN>-audio-manifest.json); the quality guard
against the in-session baseline on v0 (at most 2 of 100 on correct, grounded-correct and citation-check passes); the
rerun (v0 against v1, within 2 of 100 on correct and grounded-correct); and the combined pass (p50 strictly under
2,500 ms, its guard and its rerun).

    python3 tools/n32_compare.py --run n32-<stamp> [--raw results/raw] [--json]

Reads results/raw/<RUN>-<config>-v0|v1|v2/{config.json,turns.jsonl,spans.jsonl}, read only. Percentiles are nearest
rank, pooled over the three repeats' turns as the prereg's p50 is (D-19): the value at index ceil(p/100 x n) - 1 of the
sorted values, never interpolated. The tool computes everything itself and imports nothing from vrag (the verifier's
N2.1 blocker), so it is an independent check of the summaries and of vrag.n32's verdict.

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
RERUN_COUNTS = ("correct", "grounded_correct")
MAX_DROP = 2  # the owner's OD-3 (D-36): each guarded count may fall at most 2 of 100 against the in-session baseline
RERUN_MAX = 2  # the prereg's seeded-rerun line: within 2 of 100
P50_MAX_MS = 2500  # the prereg's 2.5 s, strict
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


def same_audio_problems(manifest_rows: list[dict], repeats: dict[str, list[dict]]) -> list[str]:
    """Every repeat heard each manifest file once, by sha256 (the same wording as the vrag check, written apart)."""
    out, shas = [], {}
    for row in manifest_rows:
        qid, sha = row.get("id"), row.get("sha256")
        if qid in shas:
            out.append(f"manifest: {qid}: duplicate row")
        elif not (isinstance(sha, str) and len(sha) == 64 and all(ch in "0123456789abcdef" for ch in sha)):
            out.append(f"manifest: {qid}: {sha!r} is not a 64-hex sha256")
        else:
            shas[qid] = sha
    if not manifest_rows:
        return ["manifest: no rows"]
    if out:
        return out
    for name, turns in repeats.items():
        heard: dict = {}
        for t in turns:
            heard[t.get("question_id")] = heard.get(t.get("question_id"), 0) + 1
        for qid in shas:
            if heard.get(qid, 0) == 0:
                out.append(f"{name}: {qid}: not heard")
            elif heard[qid] > 1:
                out.append(f"{name}: {qid}: heard {heard[qid]} times")
        for t in turns:
            qid = t.get("question_id")
            if qid not in shas:
                out.append(f"{name}: {qid}: not in the manifest")
            elif "question_audio_sha256" not in t:
                out.append(f"{name}: {qid}: no question_audio_sha256")
            elif t["question_audio_sha256"] != shas[qid]:
                out.append(f"{name}: {qid}: question audio {str(t['question_audio_sha256'])[:8]}, the manifest's "
                           f"{shas[qid][:8]}")
    return out


def compare_n32(raw: Path, run: str) -> dict:
    """N3.1's table plus N3.2's checks. A configuration is judged only when its three repeats are here and every one
    of them heard the session's audio (vrag.n32 reads the same): a repeat with a summary but no turns has no audio
    proof, and a bad or empty manifest judges nothing. The guard, the rerun and before -> after are reported for
    judged configurations only; the N3.2 pass needs both combined and its baseline judged, on the same audio."""
    c = compare(raw, run)
    rows = json.loads((Path(raw) / f"{run}-audio-manifest.json").read_text(encoding="utf-8")).get("rows") or []
    repeats = {f"{n}-{r}": _jsonl(Path(raw) / f"{run}-{n}-{r}" / "turns.jsonl") for n in CONFIGS for r in REPEATS
               if (Path(raw) / f"{run}-{n}-{r}" / "turns.jsonl").is_file()}
    sa = same_audio_problems(rows, repeats)
    sa += [f"{n}-{r}: no turns, so no audio proof" for n in CONFIGS for r in REPEATS
           if (Path(raw) / f"{run}-{n}-{r}" / "summary.json").is_file() and f"{n}-{r}" not in repeats]
    if any(p.startswith("manifest:") for p in sa):
        not_judged = list(CONFIGS)
    else:
        not_judged = sorted({p.split(": ", 1)[0].rsplit("-", 1)[0] for p in sa} & set(CONFIGS))
    judged = [n for n in CONFIGS if n in c["configs"] and n not in not_judged]
    c["same_audio"] = {"problems": sa, "not_judged": not_judged, "turns_checked": sum(len(t) for t in repeats.values())}
    base = c["configs"]["baseline"] if "baseline" in judged else None
    before = base["pooled"]["voice_to_voice"]["p50"] if base else None
    c["before_after"] = {}
    for name in CONFIGS:
        after = c["configs"][name]["pooled"]["voice_to_voice"]["p50"] if name in judged else None
        c["before_after"][name] = {"before_ms": before, "after_ms": after,
                                   "delta_ms": None if before is None or after is None else after - before}
    c["guard_in_session"], c["rerun"] = {}, {}
    for name in judged:
        b = c["configs"][name]
        if base is not None:
            c["guard_in_session"][name] = {
                m: {"drop": base["counts"]["v0"][m] - b["counts"]["v0"][m],
                    "pass": base["counts"]["v0"][m] - b["counts"]["v0"][m] <= MAX_DROP} for m in COUNTS}
        c["rerun"][name] = all(abs(b["counts"]["v0"][m] - b["counts"]["v1"][m]) <= RERUN_MAX for m in RERUN_COUNTS)
    if "combined" not in judged:
        c["overall"] = {"pass": None, "latency_pass": None,
                        "why": "combined is missing, or a repeat of it did not hear the session's audio"}
        return c
    p50 = c["configs"]["combined"]["pooled"]["voice_to_voice"]["p50"]
    lat = p50 < P50_MAX_MS
    guard = all(g["pass"] for g in c["guard_in_session"]["combined"].values()) if base is not None else None
    rerun = c["rerun"]["combined"]
    c["overall"] = {"p50_ms": p50, "latency_pass": lat, "guard_pass": guard, "rerun_pass": rerun,
                    "pass": False if (not lat or guard is False or not rerun) else (None if guard is None else True)}
    if guard is None:
        c["overall"]["why"] = "the baseline is missing, or a repeat of it did not hear the session's audio"
    return c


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
    c = compare_n32(args.raw, args.run)
    if args.json:
        print(json.dumps(c, indent=1, sort_keys=True))
    else:
        print(table(c))
        print(f"\nsame audio: {len(c['same_audio']['problems'])} problems over {c['same_audio']['turns_checked']} turns")
        for p in c["same_audio"]["problems"][:20]:
            print(f"  {p}")
        print(f"combined: {c['overall']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
