"""N6.1: the derived numbers the dashboard and the rendered docs quote, written to results/n61-site/summary.json.

Two kinds of entry (D-39):
- derived values no results file holds: the latency budget (each configuration's mean voice-to-voice time split
  exactly into its stages), the error browser (every question the headline configuration failed, with the stages that
  went wrong), every pre-registered verdict as its file publishes it, and the GPU totals summed from the compute log.
  tests/test_n61_summary.py recomputes each from the raw files without vrag;
- `display`: every number the README, the case study and portfolio.yml quote, as the text shown with the source file,
  JSON pointer and format it came from. tests/test_n61_summary.py resolves each one with its own reader.

Every run quoted must be self-run on open weights: a run labelled hosted, or with no record that it was self-run, is
refused (D-2), with the reference kit's check.

    python -m vrag.site build    # writes this file and site/index.html
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from vrag.kit import run_hosted_problem

SUMMARY = "results/n61-site/summary.json"
RAW = "results/raw"
COMPUTE_LOG = "docs/compute-log.md"
PREREG = "docs/prereg.md"

N11 = "n11-20261209T131404Z"      # text baseline
N21A = "n21-20261210T160806Z"     # voice loop, first attempt: landed partial (out of memory), no verdict
N21 = "n21-20261210T190959Z"      # voice loop
N31 = "n31-20261212T000812Z"      # speed changes, first run
N32 = "n32-20261212T112024Z"      # speed changes re-run on the same audio
N41 = "n41-20261211T090649Z"      # agent step, first design
N42 = "n42-20261211T154853Z"      # agent step, redesign
RUNS = {"text": N11, "voice_first": N21A, "voice": N21, "speed_first": N31, "speed_same_audio": N32,
        "agent_first": N41, "agent_redesign": N42}

CONFIGS = ("baseline", "o1-short", "o2-specdec", "o3-rerank", "o4-ttft", "o5-sentence", "combined")
CONFIG_NAME = {"baseline": "No change: the baseline", "o1-short": "Shorter answers",
               "o2-specdec": "Speculative decoding (n-gram)", "o3-rerank": "Rerank fewer candidates, in one batch",
               "o4-ttft": "Fewer passages, with prefix caching",
               "o5-sentence": "Speak each sentence once its citation passes", "combined": "All five together"}
REPEATS = ("v0", "v1", "v2")
STAGES = ("asr", "embed", "search", "rerank", "llm", "cite")          # before the answer starts to be spoken
PARTS = (*STAGES, "tts", "gaps")
PART_NAME = {"asr": "ASR", "embed": "Embed", "search": "Search", "rerank": "Rerank",
             "llm": "LLM, until speaking starts", "cite": "Citation check", "tts": "TTS, to first audio",
             "gaps": "Between stages"}
LABELS = ("misheard", "wrong passage", "wrong answer", "bad citation")
ERRORS_CONFIG, ERRORS_REPEAT = "combined", "v0"   # the headline configuration; its guard is judged on v0


def raw(name: str) -> str:
    return f"{RAW}/{name}"


def verdict_src(run: str) -> str:
    return raw(f"{run}-verdict.json") if run in (N31, N32, N41, N42) else raw(f"{run}-prereg.json")


def turns_src(config: str = ERRORS_CONFIG, repeat: str = ERRORS_REPEAT) -> str:
    return raw(f"{N32}-{config}-{repeat}/turns.jsonl")


class SummaryError(Exception):
    pass


def _load(root: Path, rel: str):
    p = root / rel
    if rel.endswith(".jsonl"):
        return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
    return json.loads(p.read_text(encoding="utf-8"))


def resolve(doc, ptr: str):
    v = doc
    for part in ptr[1:].split("/"):
        part = part.replace("~1", "/").replace("~0", "~")
        v = v[int(part)] if isinstance(v, list) else v[part]
    return v


def hosted_problems(root: Path) -> list[str]:
    """Why any run the page quotes cannot be published under D-2 (empty when none)."""
    out = []
    for run in RUNS.values():
        p = run_hosted_problem(Path(root) / RAW, run)
        if p:
            out.append(p)
    return out


# ---------------------------------------------------------------- the latency budget

def turn_parts(spans: list[dict], turn: dict) -> dict[str, float]:
    """One turn's voice-to-voice time split exactly into its parts. Voice-to-voice runs from the start of ASR to the
    first answer audio: TTS start - ASR start + TTS's time to first audio. Each stage before TTS counts only inside that
    window (in per-sentence mode the LLM can still be writing while the first sentence is spoken); the rest is the
    gaps between stages."""
    by = {s["stage"]: s for s in spans}
    a, w = by["asr"]["start_ms"], by["tts"]["start_ms"]
    parts = {}
    for st in STAGES:
        s = by.get(st)
        parts[st] = 0.0 if s is None else max(0.0, min(s["start_ms"] + s["dur_ms"], w) - max(s["start_ms"], a))
    parts["tts"] = by["tts"]["ttfa_ms"]
    parts["gaps"] = turn["voice_to_voice_ms"] - sum(parts.values())
    return parts


def budget(root: Path) -> dict:
    configs = []
    for c in CONFIGS:
        sums = dict.fromkeys(PARTS, 0.0)
        total, n = 0.0, 0
        for rep in REPEATS:
            d = f"{RAW}/{N32}-{c}-{rep}"
            spans: dict[str, list[dict]] = {}
            for s in _load(root, f"{d}/spans.jsonl"):
                spans.setdefault(s["trace_id"], []).append(s)
            for t in _load(root, f"{d}/turns.jsonl"):
                if t.get("voice_to_voice_ms") is None:
                    continue
                for k, v in turn_parts(spans[t["trace_id"]], t).items():
                    sums[k] += v
                total += t["voice_to_voice_ms"]
                n += 1
        configs.append({"config": c, "n": n, "mean_ms": round(total / n, 3),
                        "parts_ms": {k: round(v / n, 3) for k, v in sums.items()}})
    return {"run": N32, "repeats": list(REPEATS), "parts": list(PARTS), "configs": configs}


# ---------------------------------------------------------------- the error browser

def labels(turn: dict) -> list[str]:
    """The stages that went wrong for one question, in pipeline order (D-39)."""
    out = []
    if (turn.get("wer_counts") or {}).get("errors"):
        out.append("misheard")
    if not turn["evidence_retrieved"]:
        out.append("wrong passage")
    if not turn["correct"]:
        out.append("wrong answer")
    elif not turn["grounded_correct"]:
        out.append("bad citation")
    return out


def errors(root: Path) -> dict:
    turns = _load(root, turns_src())
    rows = []
    for i, t in enumerate(turns):
        if t["grounded_correct"]:
            continue
        wc = t.get("wer_counts") or {}
        rows.append({"row": i, "question_id": t["question_id"], "labels": labels(t),
                     "word_errors": wc.get("errors", 0), "ref_words": wc.get("ref_words", 0),
                     "fallback": bool(t["fallback"])})
    return {"run": N32, "config": ERRORS_CONFIG, "repeat": ERRORS_REPEAT, "src": turns_src(), "n": len(turns),
            "failed": len(rows), "counts": {lab: sum(lab in r["labels"] for r in rows) for lab in LABELS},
            "rows": rows}


# ---------------------------------------------------------------- the compute log and the verdicts

def compute(root: Path) -> dict:
    rows = [ln for ln in (root / COMPUTE_LOG).read_text(encoding="utf-8").splitlines() if ln.startswith("| 20")]
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    return {"sessions": len(cells), "hours": round(sum(float(c[3]) for c in cells), 3),
            "usd": round(sum(float(c[4]) for c in cells), 2)}


AMENDMENT = {N31: "N3.1 amendment", N32: "N3.2 amendment", N41: "N4.1 amendment", N42: "N4.2 amendment"}


def rerun_bars(root: Path) -> dict:
    """The seeded-repeat bar of each run whose verdict file holds none: read from that run's own amendment paragraph
    in docs/prereg.md, on the line that sets its rerun_scope ("... within 2 of ..."), with the line's number."""
    lines = (root / PREREG).read_text(encoding="utf-8").splitlines()
    out = {}
    for run, head in AMENDMENT.items():
        start = next(i for i, ln in enumerate(lines) if ln.startswith(head + ","))
        end = next((i for i in range(start + 1, len(lines)) if not lines[i].strip()), len(lines))
        for i in range(start, end):
            m = re.search(r"within (\d+) of", lines[i])
            if "rerun_scope" in lines[i] and m:
                out[run] = {"max_diff": int(m.group(1)), "line": i + 1}
                break
        else:
            raise SummaryError(f"{PREREG}: no seeded-repeat bar in the {head}")
    return out


def verdicts(docs: dict) -> list[dict]:
    """Every pre-registered verdict, as its file publishes it (PASS only when the file says true)."""
    def word(src: str, ptr: str) -> str:
        v = resolve(docs[src], ptr)
        if not isinstance(v, bool):
            raise SummaryError(f"{src} {ptr} is not true or false: {v!r}")
        return "PASS" if v else "FAIL"

    rows = [("Text baseline", N11, "/prereg_pass"), ("Voice loop", N21, "/prereg_pass"),
            ("Speed changes, first run", N31, "/overall/pass"), ("Speed changes, re-run on the same audio", N32,
                                                                 "/overall/pass"),
            ("Agent step, first design", N41, "/pass"), ("Agent step, redesign", N42, "/pass")]
    out = [{"name": n, "run": r, "src": verdict_src(r), "ptr": p, "verdict": word(verdict_src(r), p)}
           for n, r, p in rows]
    land = raw(f"{N21A}-landing.json")
    out.insert(1, {"name": "Voice loop, first attempt", "run": N21A, "src": land, "ptr": "/status",
                   "verdict": resolve(docs[land], "/status")})
    return out


# ---------------------------------------------------------------- build

def build(root: Path) -> dict:
    root = Path(root)
    hosted = hosted_problems(root)
    if hosted:
        raise SummaryError("; ".join(hosted))
    s = {"note": "derived numbers for the dashboard and the rendered docs; see vrag.summary", "runs": dict(RUNS),
         "budget": budget(root), "errors": errors(root), "compute": compute(root), "rerun_bars": rerun_bars(root)}
    files = [verdict_src(r) for r in (N11, N21, N31, N32, N41, N42)] + [
        raw(f"{N21A}-landing.json"), raw(f"{N21A}-session.json"), raw(f"{N11}-r0/summary.json"),
        raw(f"{N21}-v0/summary.json"), raw(f"{N21}-session.json"), raw(f"{N42}-step-r0/summary.json"),
        raw(f"{N42}-action-smoke.json"), raw(f"{N32}-baseline-v0/summary.json"),
        raw(f"{N32}-combined-v0/summary.json")]
    docs = {f: _load(root, f) for f in files}
    s["verdicts"] = verdicts(docs)
    docs[SUMMARY] = s
    disp: dict[str, dict] = {}

    def d(key: str, src: str, ptr: str, fmt: str, scale: float | None = None) -> None:
        v = resolve(docs[src], ptr)
        x = {"src": src, "ptr": ptr, "fmt": fmt}
        if fmt == "s":
            x["text"] = str(v)
        else:
            if isinstance(v, bool) or v is None:
                raise SummaryError(f"{src} {ptr} is not a number: {v!r}")
            if scale is not None:
                x["scale"] = scale
            x["text"] = format(float(v) * (scale or 1), fmt)
        if key in disp:
            raise SummaryError(f"display key {key} twice")
        disp[key] = x

    v11, v21, v31, v32 = (verdict_src(r) for r in (N11, N21, N31, N32))
    v41, v42 = verdict_src(N41), verdict_src(N42)
    # every verdict as published
    for i, row in enumerate(s["verdicts"]):
        d(f"verdict_{row['run'][:3]}" + ("_first" if row["run"] == N21A else ""), SUMMARY, f"/verdicts/{i}/verdict",
          "s")
    # the headline: the same-audio re-run (N3.2)
    d("n32_p50", v32, "/overall/p50_ms", ",.0f")
    d("target_ms", v32, "/overall/max_ms", ",.0f")
    d("target_s", v32, "/overall/max_ms", ".1f", 0.001)
    d("max_drop", v32, "/owner_set/guard_max_drop", ".0f")
    for c in ("baseline", "combined"):
        for m in ("correct", "grounded_correct", "citation_check_ok"):
            d(f"n32_{c}_{m}", v32, f"/configs/{c}/counts/v0/{m}", ".0f")
    d("n32_turns_checked", v32, "/same_audio/turns_checked", ",.0f")
    d("n32_rerun_diff", v32, "/configs/combined/rerun/diffs/grounded_correct", ".0f")
    # the speed changes, both runs
    for run, v in (("n31", v31), ("n32", v32)):
        d(f"{run}_baseline_p50", v, "/configs/baseline/p50_ms", ",.0f")
        for k, ch in json.loads(json.dumps(docs[v]["changes"])).items():
            d(f"{run}_{ch['config']}_p50", v, f"/changes/{k}/after_ms", ",.0f")
            d(f"{run}_{ch['config']}_faster", v, f"/changes/{k}/delta_ms", ",.0f", -1)
    d("n31_p50", v31, "/overall/p50_ms", ",.0f")
    for m in ("correct", "grounded_correct", "citation_check_ok"):
        d(f"n31_combined_{m}", v31, f"/configs/combined/counts/v0/{m}", ".0f")
        d(f"n31_reference_{m}", v31, f"/reference/counts/{m}", ".0f")
    # the text baseline (N1.1)
    d("n_questions", raw(f"{N11}-r0/summary.json"), "/n_questions", ".0f")
    d("n11_correct", raw(f"{N11}-r0/summary.json"), "/counts/correct", ".0f")
    d("n11_grounded", raw(f"{N11}-r0/summary.json"), "/counts/grounded_correct", ".0f")
    d("n11_correct_min", v11, "/thresholds/answer_correctness_min_count", ".0f")
    d("n11_grounded_min", v11, "/thresholds/grounded_correct_min_count", ".0f")
    d("n11_rerank_gain", v11, "/reranker_gain_pp/grounded_correct", ".0f")
    # the voice loop (N2.1)
    d("n21_p50", v21, "/latency/p50_ms", ",.0f")
    d("n21_wer", v21, "/wer/corpus_pct", ".2f")
    d("n21_wer_max", v21, "/thresholds/wer_max_pct", ".0f")
    d("n21_wer_rows", v21, "/wer/n_rows", ",.0f")
    d("n21_libri", v21, "/wer_reported/librispeech-test-clean/corpus_pct", ".2f")
    d("n21_libri_published", v21, "/wer_reported/librispeech-test-clean/published_pct", ".2f")
    d("n21_k8s_wer", v21, "/wer_reported/k8s-loop-piper/corpus_pct", ".2f")
    d("n21_correct", v21, "/quality/answer_correctness", ".0f")
    d("n21_grounded", v21, "/quality/grounded_correct", ".0f")
    d("n21_repeat_min", raw(f"{N21}-session.json"), "/steps_min/eval-v0", ".2f")
    # the agent step (N4.1, N4.2)
    for run, v in (("n41", v41), ("n42", v42)):
        for i, ck in enumerate(docs[v]["guard"]["checks"]):
            d(f"{run}_{ck['metric']}_with", v, f"/guard/checks/{i}/with", ".0f")
            d(f"{run}_{ck['metric']}_without", v, f"/guard/checks/{i}/without", ".0f")
        for m in ("correct", "grounded_correct"):
            d(f"{run}_trigger_{m}_with", v, f"/trigger/with/{m}", ".0f")
            d(f"{run}_trigger_{m}_without", v, f"/trigger/without/{m}", ".0f")
        d(f"{run}_questions", v, "/n_questions/original", ".0f")
        d(f"{run}_trigger_n", v, "/n_questions/trigger", ".0f")
    d("n42_router_p50", raw(f"{N42}-step-r0/summary.json"), "/router/ms/p50", ",.0f")
    d("n42_smoke_actions", raw(f"{N42}-action-smoke.json"), "/n_actions", ".0f")
    d("n42_smoke_rows", raw(f"{N42}-action-smoke.json"), "/n_rows", ".0f")
    d("n42_lookups", v42, "/actions/answer/lookup", ".0f")
    # the error browser and the latency budget
    d("errors_failed", SUMMARY, "/errors/failed", ".0f")
    d("errors_n", SUMMARY, "/errors/n", ".0f")
    for lab in LABELS:
        d(f"errors_{lab.replace(' ', '_')}", SUMMARY, f"/errors/counts/{lab}", ".0f")
    # cost
    d("gpu_usd", SUMMARY, "/compute/usd", ".0f")
    d("gpu_hours", SUMMARY, "/compute/hours", ".1f")
    d("gpu_sessions", SUMMARY, "/compute/sessions", ".0f")
    s["display"] = disp
    return s


def write(root: Path) -> dict:
    s = build(root)
    out = Path(root) / SUMMARY
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(s, indent=1, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return s
