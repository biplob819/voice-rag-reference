"""N3.1 optimisations: five changes behind flags, the seven configurations, the engine flags each needs, the extra
records, and the verdict (specs/N3.1-optimisations/spec.md; the values and their evidence are D-28's).

    python -m vrag.optim configs                     each configuration, its flags and its engine flags
    python -m vrag.optim readings [--json out]       exit 1 while any N3.1 (or N2.1 voice) reading is OWNER TO SET
    python -m vrag.optim verdict --raw ... --run ... <RUN>-verdict.json from every configuration's three repeats

The client-side fields of a configuration (prompt, token cap, search and rerank depth, rerank batch, passages, speak
mode) are applied by `voice_eval run --opt-config <name>` to the objects the N2.1 path builds (`apply`); the engine-side
fields (speculative decoding, prefix caching) are vLLM serve arguments (`serve_args`, `serve_env`), passed by the
notebook and compared by vrag.land_opt with the session record. `baseline` is N2.1, field for field.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import shlex
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from vrag import evaluate, optim_prereg, voice_eval
from vrag.backends import LLM_MODEL, MODEL_REVISIONS
from vrag.llm import SYSTEM_PROMPT, is_hosted_url
from vrag.voice_eval import REPEATS, percentile

CHANGES = ("short-answer", "spec-decode", "rerank-fewer", "ttft", "per-sentence")
# The N1.1 prompt with only its length rule changed (D-28).
N11_LENGTH_RULE = "- Keep the answer short: one to three sentences."
SHORT_LENGTH_RULE = "- Keep the answer short: one or two sentences."
assert SYSTEM_PROMPT.count(N11_LENGTH_RULE) == 1, "the N1.1 prompt's length rule moved"
PROMPTS = {"n11": SYSTEM_PROMPT, "short-v1": SYSTEM_PROMPT.replace(N11_LENGTH_RULE, SHORT_LENGTH_RULE)}
# vLLM v0.34.0 `--speculative-config` (D-28): n-gram prompt lookup, 4 proposed tokens, a 2- to 4-token window.
NGRAM = {"method": "ngram", "num_speculative_tokens": 4, "prompt_lookup_max": 4, "prompt_lookup_min": 2}
_LLM_REV = MODEL_REVISIONS[LLM_MODEL]
# Run n21-20261210T190959Z's `llm_serve_args`, word for word (the N2.1 notebook's LLM_SERVE_ARGS).
N21_SERVE_ARGS = (f"--revision {_LLM_REV} --tokenizer-revision {_LLM_REV} --dtype half --max-model-len 8192 "
                  "--gpu-memory-utilization 0.85 --no-enable-prefix-caching --generation-config vllm "
                  "--attention-backend TRITON_ATTN --seed 0")
DEV_MODE_ENV = {"VLLM_SERVER_DEV_MODE": "1"}  # registers POST /reset_prefix_cache (vLLM v0.34.0, D-28)
ENGINE_COUNTERS = ("vllm:prefix_cache_queries", "vllm:prefix_cache_hits", "vllm:spec_decode_num_drafts",
                   "vllm:spec_decode_num_draft_tokens", "vllm:spec_decode_num_accepted_tokens")
OPT_FAILURE_COUNTS = (*voice_eval.FAILURE_COUNTS, "n_speak_errors")
GUARD_COUNTS = ("correct", "grounded_correct", "citation_check_ok")
GUARD_METRICS = {"correct+grounded": ("correct", "grounded_correct"),
                 "correct+citation-check": ("correct", "citation_check_ok"),
                 "correct+grounded+citation-check": GUARD_COUNTS}
RERUN_COUNTS = ("correct", "grounded_correct")  # the prereg's rerun line names these two (D-14)
# N2.1's published numbers (run n21-20261210T190959Z: v0's summary counts and the verdict's pooled p50), the reference
# the owner named (D-27); tests/test_n31_verdict.py checks them against results/raw.
N21_REFERENCE = {"run": "n21-20261210T190959Z", "counts": {"correct": 73, "grounded_correct": 66, "citation_check_ok": 85},
                 "v2v_p50_ms": 4878.058}
VERDICT_READING = ("Owner (D-27, the prereg, D-19): the combined voice-to-voice p50, nearest rank, pooled over v0 to v2, "
                   "strictly under 2500 ms; each guarded count may fall at most 2 of 100. OD-1 to OD-5 (readings): "
                   "which counts are guarded, against what, on which repeats, whether the combined pass needs its "
                   "guard, and where the rerun line is judged. Builder (D-28): each change's latency is reported before "
                   "(the in-session baseline) -> after, with N2.1's p50 next to it; a configuration with a missing, "
                   "failed or simulated repeat is not judged.")


@dataclass(frozen=True)
class OptConfig:
    name: str
    flags: tuple[str, ...]
    prompt: str = "n11"
    max_tokens: int = 512
    k_search: int = 20
    k_final: int = 5
    rerank_candidates: int | None = None  # None: every search candidate, as N2.1
    rerank_batch: int = 8                 # NemotronReranker's default batch
    prefix_caching: bool = False
    spec_decode: dict | None = None
    speak_mode: str = "after-check-pass"


CHANGE_VALUES = {
    "short-answer": {"prompt": "short-v1", "max_tokens": 128},
    "spec-decode": {"spec_decode": NGRAM},
    "rerank-fewer": {"rerank_candidates": 10, "rerank_batch": 10},
    "ttft": {"k_final": 3, "prefix_caching": True},
    "per-sentence": {"speak_mode": "per-sentence-pass"},
}
FIELDS_OF = {c: tuple(v) for c, v in CHANGE_VALUES.items()}
CHANGE_CONFIG = {"short-answer": "o1-short", "spec-decode": "o2-specdec", "rerank-fewer": "o3-rerank",
                 "ttft": "o4-ttft", "per-sentence": "o5-sentence"}


def config_for(name: str, flags: tuple[str, ...]) -> OptConfig:
    values: dict = {}
    for c in flags:
        values.update(CHANGE_VALUES[c])
    return OptConfig(name, tuple(flags), **values)


CONFIGS: dict[str, OptConfig] = {"baseline": config_for("baseline", ())}
CONFIGS.update({CHANGE_CONFIG[c]: config_for(CHANGE_CONFIG[c], (c,)) for c in CHANGES})
CONFIGS["combined"] = config_for("combined", CHANGES)


def engine_group(cfg: OptConfig) -> str:
    if cfg.spec_decode and cfg.prefix_caching:
        return "both"
    return "spec" if cfg.spec_decode else ("prefix" if cfg.prefix_caching else "base")


ENGINE_GROUPS: dict[str, tuple[str, ...]] = {g: tuple(n for n, c in CONFIGS.items() if engine_group(c) == g)
                                             for g in ("base", "spec", "prefix", "both")}


def serve_args(cfg: OptConfig) -> str:
    args = N21_SERVE_ARGS
    if cfg.prefix_caching:
        args = args.replace("--no-enable-prefix-caching", "--enable-prefix-caching")
    if cfg.spec_decode:
        args += " --speculative-config " + shlex.quote(json.dumps(cfg.spec_decode))
    return args


def serve_env(cfg: OptConfig) -> dict[str, str]:
    return dict(DEV_MODE_ENV) if cfg.prefix_caching else {}


def prompt_sha256(name: str) -> str:
    return hashlib.sha256(PROMPTS[name].encode("utf-8")).hexdigest()


def apply(cfg: OptConfig, rag, config: dict) -> None:
    """Set the configuration's client-side fields on the objects the N2.1 path built, and record every field."""
    rag.system_prompt = PROMPTS[cfg.prompt]
    r = rag.retriever
    r.k_search, r.k_final, r.rerank_candidates = cfg.k_search, cfg.k_final, cfg.rerank_candidates
    if r.reranker is not None:
        r.reranker.batch_size = cfg.rerank_batch
    rag.llm.max_tokens = cfg.max_tokens
    config.update({"opt_config": cfg.name, "opt_flags": list(cfg.flags), "system_prompt_sha256": prompt_sha256(cfg.prompt),
                   "max_tokens": cfg.max_tokens, "k_search": cfg.k_search, "k_final": cfg.k_final,
                   "rerank_candidates": cfg.rerank_candidates, "rerank_batch": cfg.rerank_batch,
                   "prefix_caching": cfg.prefix_caching, "spec_decode": cfg.spec_decode, "serve_args": serve_args(cfg),
                   "n31_readings": dict(optim_prereg.READINGS)})


# ---------- the engine: prefix-cache reset and counters ----------


class EngineError(RuntimeError):
    """The engine refused or failed a control request (the prefix-cache reset)."""


def _root(base_url: str) -> str:
    u = urllib.parse.urlsplit(base_url)
    return f"{u.scheme}://{u.netloc}"


def reset_prefix_cache(base_url: str, tries: int = 3, wait: float = 1.0) -> None:
    """POST /reset_prefix_cache to the local engine (vLLM's dev mode). It may refuse while blocks are held, so it is
    tried `tries` times; never sent to a hosted URL (D-2, D-3)."""
    if is_hosted_url(base_url):
        raise EngineError(f"{base_url} is not a local engine; the prefix-cache reset goes only to the self-run engine")
    url, last = f"{_root(base_url)}/reset_prefix_cache", "no attempt"
    for n in range(tries):
        try:
            req = urllib.request.Request(url, data=b"", method="POST")
            with urllib.request.urlopen(req, timeout=30) as resp:
                body = json.loads(resp.read() or b"{}")
            if body.get("success") is True:
                return
            last = f"success {body.get('success')!r}"
        except (urllib.error.URLError, OSError, ValueError) as exc:
            last = f"{type(exc).__name__}: {exc}"
        if n + 1 < tries:
            time.sleep(wait)
    raise EngineError(f"prefix-cache reset at {url} failed {tries} times (last: {last})")


def engine_counters(base_url: str, timeout: float = 10.0) -> dict | None:
    """The engine's ENGINE_COUNTERS from GET /metrics, each summed over its label sets (None when absent); None when
    the page cannot be read. Prometheus names counters `<name>_total`."""
    if is_hosted_url(base_url):
        return None
    try:
        with urllib.request.urlopen(f"{_root(base_url)}/metrics", timeout=timeout) as resp:
            text = resp.read().decode("utf-8", "replace")
    except (urllib.error.URLError, OSError, ValueError):
        return None
    out: dict[str, float | None] = dict.fromkeys(ENGINE_COUNTERS)
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        name = line.split("{", 1)[0].split(" ", 1)[0]
        base = name.removesuffix("_total")
        if base in out:
            try:
                value = float(line.rsplit(" ", 1)[1])
            except (IndexError, ValueError):
                continue
            out[base] = (out[base] or 0.0) + value
    return out


def engine_delta(before: dict | None, after: dict | None) -> dict:
    """The counters' change over the recorded turns, or null with why."""
    if before is None or after is None:
        return {"counters": None, "why": "the engine's /metrics page could not be read"}
    return {"counters": {k: (None if before.get(k) is None or after.get(k) is None else after[k] - before[k])
                         for k in ENGINE_COUNTERS}, "why": None}


# ---------- records ----------


def opt_turn_fields(va) -> dict:
    """What an N3.1 turn adds: the search candidates and their rerank scores, and the per-sentence speech."""
    rag = va.rag
    return {"search_ids": list(rag.search_ids) if rag is not None else [],
            "rerank_scores": list(rag.rerank_scores) if rag is not None and rag.rerank_scores is not None else None,
            "n_spoken": va.n_spoken, "partial_spoken": bool(va.partial_spoken), "speak_error": va.speak_error}


def summarize_opt(turns, spans, config: dict) -> dict:
    s = voice_eval.summarize_voice(turns, spans, config)
    ok = [x for x in spans if x.get("ok") and x["stage"] == "tts" and x.get("speak_at_ms") is not None]
    s["latency_ms"]["speak_at"] = voice_eval._dist([x["speak_at_ms"] for x in ok])
    s.update({"opt_config": config.get("opt_config"), "opt_flags": config.get("opt_flags"),
              "n_partial_spoken": sum(1 for t in turns if t.get("partial_spoken")),
              "n_speak_errors": sum(1 for t in turns if t.get("speak_error")),
              "answers_sha256": [hashlib.sha256(t["answer"].encode("utf-8")).hexdigest() for t in turns]})
    return s


def opt_failures(summary: Mapping) -> dict[str, int]:
    return {k: summary[k] for k in OPT_FAILURE_COUNTS if summary.get(k)}


# ---------- the verdict ----------


class VerdictError(ValueError):
    """The verdict cannot be computed at all: unset readings."""


def _unusable(name: str, rep: str, s) -> str | None:
    if not isinstance(s, Mapping):
        return f"{name}-{rep}: no summary"
    if s.get("opt_config") != name:
        return f"{name}-{rep}: the summary is of {s.get('opt_config')!r}"
    if s.get("simulated") is not False:
        return f"{name}-{rep}: simulated, so it is never judged"
    for k in OPT_FAILURE_COUNTS:
        if s.get(k) != 0:
            return f"{name}-{rep}: {k} is {s.get(k)!r}; the step failed, so it is never judged (D-13)"
    if s.get("rubric_version") != evaluate.RUBRIC_VERSION:
        return f"{name}-{rep}: rubric {s.get('rubric_version')!r}, expected {evaluate.RUBRIC_VERSION}"
    if not isinstance(s.get("n_questions"), int) or s["n_questions"] <= 0 or not s.get("voice_to_voice_values_ms"):
        return f"{name}-{rep}: no questions or no voice-to-voice values"
    return None


def _all_of(values) -> bool | None:
    values = list(values)
    return False if any(v is False for v in values) else (None if any(v is None for v in values) else True)


def _config_block(name: str, reps: Mapping | None) -> dict:
    block = {"judged": False, "why": None, "p50_ms": None, "p50_ms_per_repeat": None, "p95_ms": None,
             "stage_p50_ms": None, "counts": None, "n_questions": None, "n_fallback": None, "n_partial_spoken": None,
             "identical_answers_to_baseline": None}
    why = None if reps else f"{name}: no repeats"
    for rep in REPEATS:
        why = why or _unusable(name, rep, (reps or {}).get(rep))
    if why:
        block["why"] = why
        return block
    s = {rep: reps[rep] for rep in REPEATS}
    n = s["v0"]["n_questions"]
    if any(x["n_questions"] != n for x in s.values()):
        block["why"] = f"{name}: n_questions differs between the repeats"
        return block
    pooled = [v for x in s.values() for v in x["voice_to_voice_values_ms"]]
    block.update(judged=True, p50_ms=percentile(pooled, 50), p95_ms=percentile(pooled, 95), n_questions=n,
                 p50_ms_per_repeat={rep: percentile(x["voice_to_voice_values_ms"], 50) for rep, x in s.items()},
                 stage_p50_ms={rep: {k: (d or {}).get("p50") for k, d in x["latency_ms"].items()} for rep, x in s.items()},
                 counts={rep: {k: x["counts"][k] for k in GUARD_COUNTS} for rep, x in s.items()},
                 n_fallback={rep: x.get("n_fallback") for rep, x in s.items()},
                 n_partial_spoken={rep: x.get("n_partial_spoken") for rep, x in s.items()})
    return block


def _guard(block: dict, base: dict, readings: Mapping, reference: Mapping) -> dict:
    out = {"judged": False, "pass": None, "why": None, "max_drop": optim_prereg.GUARD_MAX_DROP, "lines": []}
    if not block["judged"]:
        out["why"] = "the configuration is not judged"
        return out
    refs = []
    if readings["guard_reference"] in ("n21-published", "both"):
        refs.append(("n21-published", {rep: reference["counts"] for rep in REPEATS}))
    if readings["guard_reference"] in ("in-session-baseline", "both"):
        if not base["judged"]:
            out["why"] = "the in-session baseline is not judged"
            return out
        refs.append(("in-session-baseline", base["counts"]))
    reps = ("v0",) if readings["guard_repeats"] == "v0" else REPEATS
    for rep in reps:
        for ref_name, ref in refs:
            for m in GUARD_METRICS[readings["guard_metrics"]]:
                got, want = block["counts"][rep][m], ref[rep][m]
                out["lines"].append({"repeat": rep, "reference": ref_name, "metric": m, "reference_count": want,
                                     "count": got, "drop": want - got,
                                     "pass": want - got <= optim_prereg.GUARD_MAX_DROP})
    out.update(judged=True, **{"pass": all(x["pass"] for x in out["lines"])})
    return out


def _rerun(block: dict) -> dict:
    if not block["judged"]:
        return {"judged": False, "pass": None, "diffs": None}
    n, c = block["n_questions"], block["counts"]
    diffs = {m: abs(c["v0"][m] - c["v1"][m]) for m in RERUN_COUNTS}
    return {"judged": True, "diffs": diffs, "pass": all(d * 100 <= evaluate.RERUN_MAX_PP * n for d in diffs.values())}


def opt_verdict(summaries: Mapping[str, Mapping[str, dict]], run: str, readings: Mapping[str, str],
                reference: Mapping = N21_REFERENCE) -> dict:
    """`summaries`: {configuration: {repeat: summary}}. Refuses (VerdictError) while a reading is unset; a configuration
    that cannot be judged is reported as not judged, with why, and the lines that need it are null."""
    problems = optim_prereg.readings_problems(readings)
    if problems:
        raise VerdictError(f"{run}: N3.1 readings unset or invalid: {'; '.join(problems)}")
    configs = {name: _config_block(name, summaries.get(name)) for name in CONFIGS}
    base = configs["baseline"]
    for name, block in configs.items():
        if block["judged"] and base["judged"]:
            mine = summaries[name]["v0"].get("answers_sha256") or []
            theirs = summaries["baseline"]["v0"].get("answers_sha256") or []
            if len(mine) == len(theirs):
                block["identical_answers_to_baseline"] = sum(a == b for a, b in zip(mine, theirs, strict=True))
        block["guard"] = _guard(block, base, readings, reference)
        block["rerun"] = _rerun(block)
    scope = readings["rerun_scope"]
    changes = {}
    for change in CHANGES:
        name = CHANGE_CONFIG[change]
        b = configs[name]
        before, after = base["p50_ms"], b["p50_ms"]
        delta = None if before is None or after is None else after - before
        needs = [b["guard"]["pass"]] + ([b["rerun"]["pass"]] if scope == "every-config" else [])
        changes[change] = {"config": name, "before_ms": before, "after_ms": after, "delta_ms": delta,
                           "delta_pct": None if delta is None else 100 * delta / before,
                           "n21_before_ms": reference["v2v_p50_ms"], "guard_pass": b["guard"]["pass"],
                           "rerun_pass": b["rerun"]["pass"], "pass": _all_of(needs) if b["judged"] else None}
    comb = configs["combined"]
    overall = {"config": "combined", "p50_ms": comb["p50_ms"], "max_ms": optim_prereg.V2V_P50_MAX_MS,
               "latency_pass": None, "guard_pass": comb["guard"]["pass"], "rerun_pass": comb["rerun"]["pass"],
               "pass": None, "why": comb["why"]}
    if comb["judged"]:
        overall["latency_pass"] = comb["p50_ms"] < optim_prereg.V2V_P50_MAX_MS
        needs = [overall["latency_pass"]]
        if readings["overall_guard"] == "required":
            needs.append(overall["guard_pass"])
        if scope in ("combined", "every-config"):
            needs.append(overall["rerun_pass"])
        overall["pass"] = _all_of(needs)
    return {"run": run, "readings": dict(readings), "reading": VERDICT_READING,
            "owner_set": {"guard_max_drop": optim_prereg.GUARD_MAX_DROP, "v2v_p50_max_ms": optim_prereg.V2V_P50_MAX_MS,
                          "latency_pooling": optim_prereg.LATENCY_POOLING, "speak_mode": optim_prereg.SPEAK_MODE},
            "reference": dict(reference), "configs": configs, "changes": changes, "overall": overall}


# ---------- CLI ----------


def read_summaries(raw: Path, run: str) -> dict:
    out: dict = {}
    for name in CONFIGS:
        for rep in REPEATS:
            path = Path(raw) / f"{run}-{name}-{rep}" / "summary.json"
            if path.is_file():
                out.setdefault(name, {})[rep] = json.loads(path.read_text(encoding="utf-8"))
    return out


def _cmd_configs(_args) -> int:
    for name, cfg in CONFIGS.items():
        fields = {k: v for k, v in dataclasses.asdict(cfg).items() if k not in ("name", "flags")}
        print(f"{name} ({engine_group(cfg)}): flags {list(cfg.flags)}; {fields}")
        print(f"    vllm serve ... {serve_args(cfg)}  env {serve_env(cfg)}")
    return 0


def _cmd_readings(args) -> int:
    from vrag.voice_prereg import READINGS as VOICE_READINGS
    from vrag.voice_prereg import readings_problems as voice_problems

    problems = [f"N3.1 {p}" for p in optim_prereg.readings_problems()] + [f"N2.1 {p}" for p in voice_problems()]
    for k, v in optim_prereg.READINGS.items():
        print(f"  {k}: {v}   (choices: {', '.join(optim_prereg.CHOICES[k])})")
    if args.json:
        voice_eval._write_json(args.json, {"n31": dict(optim_prereg.READINGS), "voice": dict(VOICE_READINGS)})
    if problems:
        print(f"readings: {len(problems)} not set by the owner ({optim_prereg.OWNER_TO_SET}): {'; '.join(problems)}; an "
              "optimised measured run refuses until every one is set (src/vrag/optim_prereg.py, OD-1 to OD-5)")
        return 1
    print("readings: all set")
    return 0


def _cmd_verdict(args) -> int:
    try:
        v = opt_verdict(read_summaries(args.raw, args.run), args.run, optim_prereg.READINGS)
    except VerdictError as exc:
        print(f"verdict: not computed: {exc}")
        return 1
    out = Path(args.raw) / f"{args.run}-verdict.json"
    voice_eval._write_json(out, v)
    for change, d in v["changes"].items():
        print(f"{change} ({d['config']}): p50 {d['before_ms']} -> {d['after_ms']} ms (N2.1 {d['n21_before_ms']}); "
              f"guard {d['guard_pass']}; pass {d['pass']}")
    o = v["overall"]
    print(f"combined voice-to-voice p50 {o['p50_ms']} ms (bar: under {o['max_ms']} ms): latency {o['latency_pass']}, "
          f"guard {o['guard_pass']}, rerun {o['rerun_pass']}; N3.1 overall "
          f"{({True: 'PASS', False: 'FAIL', None: 'NOT JUDGED'})[o['pass']]} (published either way); wrote {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("configs", help="each configuration, its flags and engine flags")
    rd = sub.add_parser("readings", help="exit 1 while any N3.1 or N2.1 voice reading is OWNER TO SET")
    rd.add_argument("--json", type=Path)
    vd = sub.add_parser("verdict", help="write <RUN>-verdict.json")
    vd.add_argument("--raw", type=Path, required=True)
    vd.add_argument("--run", required=True)
    args = ap.parse_args(argv)
    return {"configs": _cmd_configs, "readings": _cmd_readings, "verdict": _cmd_verdict}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
