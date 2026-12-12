"""N2.1 voice evaluation: the spoken question set, the question audio, the WER sets, the voice run, its summary and
the verdict.

    python -m vrag.voice_eval spoken [--write]              the spoken form of the 100 questions (D-18)
    python -m vrag.voice_eval make-audio --tts piper|fake ...   the loop's question audio (Piper, D-22), with its manifest
    python -m vrag.voice_eval check-audio --audio-dir ...   a question audio folder against its manifest
    python -m vrag.voice_eval wer-set --set <name> --asr parakeet ...   WER on a public set (vrag.wer_sets, D-22)
    python -m vrag.voice_eval readings [--json out]         exit 1 while any owner reading is OWNER TO SET
    python -m vrag.voice_eval speech-smoke --asr parakeet --tts kokoro ...   TTS into ASR on one sentence
    python -m vrag.voice_eval run --backend fake|local ...  one repeat of the voice loop over the question audio
    python -m vrag.voice_eval verdict --raw ... --run ...   <RUN>-prereg.json from the WER sets and the three repeats

The voice loop is self-run on open weights only (D-2, D-3): a hosted LLM URL is refused. A measured run (`--backend
local`) and the verdict refuse while any owner reading in vrag.voice_prereg is unset. Fake runs are labelled simulated.
D-22: the 8% WER line is judged on HeySQuAD_human (a wer-set record); LibriSpeech and the loop's own Piper audio are
reported. No audio, transcript or dataset text goes into a record.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import re
import sys
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from vrag import evaluate, wer_sets
from vrag.asr import ASR_MODEL, ASR_REVISION, word_errors
from vrag.audio import Audio, AudioError, audio_problem, concat, read_wav, write_wav
from vrag.tts import TTS_MODEL, TTS_REVISION, TTS_VOICE
from vrag.tts_questions import PIPER_NAME, PIPER_VOICES_REVISION, SEED_CHECK_N
from vrag.voice import STAGES
from vrag.voice_prereg import (
    BUILT_SPEAK_MODES,
    CHOICES,
    OWNER_TO_SET,
    READINGS,
    V2V_P50_MAX_MS,
    WER_MAX_PCT,
    readings_problems,
)

REPO_ROOT = evaluate.REPO_ROOT
TEXT_REL = "data/questions/k8s_text_v1.jsonl"
SPOKEN_REL = "data/questions/k8s_voice_v1.jsonl"
MANIFEST = "manifest.json"
AUDIO_SUFFIXES = (".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg", ".opus", ".webm", ".aiff", ".aif", ".caf")
SAMPLE_RATE = 16000  # question audio: 16 kHz mono 16-bit PCM WAV, what Parakeet takes
SOURCES = ("recorded", "synthesised")
REPEATS = ("v0", "v1", "v2")
SPOKEN_RULE = "vrag-spoken-1"
FAILURE_COUNTS = ("n_asr_errors", "n_llm_errors", "n_tts_errors", "n_bad_audio", "n_degenerate", "n_bad_logprob")
VOICE_TURN_FIELDS = (*evaluate.TURN_FIELDS, "spoken", "wer_counts", "audio_source", "asr_error", "tts_error", "bad_audio",
                     "spoken_text", "ttft_ms", "ttfa_ms", "voice_to_voice_ms", "question_audio_s", "answer_audio_s",
                     "answer_audio_sha256", "repeat", "fallback", "text_scores")
# A fallback turn (D-20) is scored as failed on these; the text answer's own values are kept in `text_scores`.
FALLBACK_FAILS = ("correct", "evidence_match")
MAX_CONSECUTIVE_ERRORS = 3
# The loop's question audio for each `loop_audio` reading (D-22): the synthesiser every manifest row must name.
LOOP_AUDIO = {"piper-ljspeech-high": PIPER_NAME}
LOOP_WER_NAME = "k8s-loop-piper"
SUSPECT_WER_NAME = "heysquad-suspect-rows"  # D-24: the frozen suspect rows of the judged set, reported only
EXIT_ERRORS = 3
EXIT_DOWN = 4
SMOKE_TEXT = "Which port does the API server listen on? It serves on port 6443 by default."
SMOKE_MAX_WER = 0.5  # an engineering sanity bound (the models load and roughly work), not a prereg threshold
VERDICT_READING = ("Owner readings in vrag.voice_prereg.READINGS (recorded in this file; D-19, D-20, D-22, D-24). "
                   "Builder reading (D-18, D-23): the bars are strict ('under'); WER is judged on the wer_set record "
                   "only, from integer counts (corpus) or exact fractions (mean), and only when that record is complete "
                   "and clean, else the WER line is not judged and neither is the prereg as a whole (prereg_pass "
                   "null); the reported sets never decide it (D-24); latency from measured values (nearest-rank p50); "
                   "the seeded rerun is v1 against v0 on integer counts, within 2 points (D-12).")


class VoiceSetError(ValueError):
    """The spoken set or the question audio does not match the question set."""


class VoiceUnavailable(RuntimeError):
    """Three turns in a row failed (or a warm-up turn failed): a stage is down, so the run stopped."""


class VerdictError(ValueError):
    """The repeats cannot be judged: unset readings, a missing or failed repeat, simulated data."""


# ---------- the spoken form (D-18) ----------

LEXICON = {"kubectl": "kube control", "KUBECONFIG": "kube config"}
KEEP = {"QoS", "IPv4", "IPv6"}
_CAMEL = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z]{2,})")
_FILE_EXT = re.compile(r"\b([\w-]+)\.(yml|yaml|json|conf|md|txt)\b")
_WORD = re.compile(r"[A-Za-z][A-Za-z0-9']*")
_HYPHEN = re.compile(r"(?<=\w)-(?=\w)")


def spoken_form(question: str) -> str:
    """The question as it is read aloud (and the WER reference): a fixed rule, so the set is reproducible.
    Lexicon words (kubectl, KUBECONFIG), file names ("x.yml" -> "x dot yml"), camelCase split ("NodePort" -> "Node
    Port"), hyphens to spaces, backticks dropped. Digits and the rest stay as written."""
    text = question.replace("`", "")
    for word, said in LEXICON.items():
        text = re.sub(rf"\b{re.escape(word)}\b", said, text)
    text = _FILE_EXT.sub(r"\1 dot \2", text)
    text = _WORD.sub(lambda m: m.group(0) if m.group(0) in KEEP else _CAMEL.sub(" ", m.group(0)), text)
    text = _HYPHEN.sub(" ", text)
    return " ".join(text.split())


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def spoken_rows(questions: Sequence[dict]) -> list[dict]:
    return [{"id": q["id"], "question_sha256": _sha(q["question"]), "spoken": spoken_form(q["question"]),
             "rule": SPOKEN_RULE} for q in questions]


def load_spoken(path: Path, questions: Sequence[dict]) -> list[dict]:
    """The committed spoken set, checked row by row against the question set it was made from."""
    rows = [json.loads(ln) for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_id = {r.get("id"): r for r in rows}
    problems = []
    if len(by_id) != len(rows):
        problems.append("a question id appears twice")
    for q in questions:
        r = by_id.get(q["id"])
        if r is None:
            problems.append(f"{q['id']}: no spoken form")
        elif r.get("question_sha256") != _sha(q["question"]):
            problems.append(f"{q['id']}: the question changed since its spoken form was made (rerun `spoken --write`)")
        elif r.get("rule") != SPOKEN_RULE or not isinstance(r.get("spoken"), str) or not r["spoken"].strip():
            problems.append(f"{q['id']}: rule {r.get('rule')!r} or an empty spoken form")
    extra = set(by_id) - {q["id"] for q in questions}
    if extra:
        problems.append(f"spoken forms for questions not in the set: {sorted(extra)}")
    if problems:
        raise VoiceSetError("; ".join(problems))
    return [by_id[q["id"]] for q in questions]


# ---------- question audio ----------


def _synth(tts) -> dict:
    return {"model": tts.name, "revision": getattr(tts, "revision", None), "voice": getattr(tts, "voice", None),
            "package": getattr(tts, "package", None)}


def make_audio(rows: Sequence[dict], tts, out_dir: Path, answer_tts: str = TTS_MODEL) -> dict:
    """Synthesise every spoken question into <id>.wav and write the manifest, each row labelled synthesised with its
    synthesiser. The answer TTS may not make the questions: ASR would then hear its own pipeline's voice. The first
    question is said twice, and `repeat_identical` records whether the two takes are the same bytes (Piper's noise
    may make them differ; the manifest's hashes are this run's either way)."""
    if tts.name == answer_tts:
        raise VoiceSetError(f"{tts.name} is the answer TTS; the question audio needs another synthesiser or a recording")
    if tts.sample_rate != SAMPLE_RATE:
        raise VoiceSetError(f"{tts.name} speaks at {tts.sample_rate} Hz; question audio is {SAMPLE_RATE} Hz")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    man_rows = []
    for r in rows:
        audio = concat(list(tts.stream(r["spoken"])))
        if audio_problem(audio):
            raise VoiceSetError(f"{r['id']}: synthesised audio is {audio_problem(audio)}")
        data = write_wav(audio)
        (out_dir / f"{r['id']}.wav").write_bytes(data)
        man_rows.append({"id": r["id"], "file": f"{r['id']}.wav", "sha256": hashlib.sha256(data).hexdigest(),
                         "sample_rate": audio.sample_rate, "duration_s": round(audio.duration_s, 6),
                         "source": "synthesised", "synthesiser": _synth(tts)})
    again = write_wav(concat(list(tts.stream(rows[0]["spoken"])))) if rows else b""
    manifest = {"rows": man_rows, "simulated": tts.name.startswith("fake"), "rule": SPOKEN_RULE,
                "repeat_identical": bool(rows) and hashlib.sha256(again).hexdigest() == man_rows[0]["sha256"],
                "attribution": getattr(tts, "attribution", None)}
    if getattr(tts, "seed", None) is not None:  # N3.2 (D-36): the fixed seed the audio was made with
        manifest["seed"] = tts.seed
    (out_dir / MANIFEST).write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def _manifest(audio_dir: Path) -> tuple[dict | None, list[str]]:
    try:
        man = json.loads((Path(audio_dir) / MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return None, [f"{MANIFEST}: missing or not JSON: {exc}"]
    if not isinstance(man, dict) or not isinstance(man.get("rows"), list) or not isinstance(man.get("simulated"), bool):
        return None, [f"{MANIFEST}: needs rows (a list) and simulated (true or false)"]
    return man, []


def manifest_row_problems(row) -> list[str]:
    """The fields of one manifest row, without its file (vrag.land_voice checks landed manifests with this too)."""
    if not isinstance(row, dict) or not isinstance(row.get("id"), str):
        return [f"manifest row {row!r}: not an object with an id"]
    rid, out = row["id"], []
    if row.get("file") != f"{rid}.wav":
        out.append(f"{rid}: file name {row.get('file')!r}, expected {rid}.wav")
    if row.get("source") not in SOURCES:
        out.append(f"{rid}: source {row.get('source')!r} is not one of {SOURCES}")
    elif row["source"] == "synthesised" and not (isinstance(row.get("synthesiser"), dict) and row["synthesiser"].get("model")):
        out.append(f"{rid}: synthesised audio must name its synthesiser")
    elif row["source"] == "recorded" and row.get("synthesiser") is not None:
        out.append(f"{rid}: recorded audio has no synthesiser")
    if row.get("sample_rate") != SAMPLE_RATE:
        out.append(f"{rid}: sample rate {row.get('sample_rate')!r}, expected {SAMPLE_RATE}")
    if not (isinstance(row.get("sha256"), str) and re.fullmatch(r"[0-9a-f]{64}", row["sha256"])):
        out.append(f"{rid}: sha256 is not 64 hex")
    d = row.get("duration_s")
    if not (isinstance(d, (int, float)) and not isinstance(d, bool) and math.isfinite(d) and d > 0):
        out.append(f"{rid}: duration_s must be a positive number")
    return out


def check_audio(audio_dir: Path, rows: Sequence[dict]) -> list[str]:
    """Every spoken question has exactly one 16 kHz mono WAV whose bytes match the manifest's sha256."""
    audio_dir = Path(audio_dir)
    man, problems = _manifest(audio_dir)
    if man is None:
        return problems
    seen: dict[str, dict] = {}
    for row in man["rows"]:
        if isinstance(row, dict) and row.get("id") in seen:
            problems.append(f"{row['id']}: listed twice in the manifest")
            continue
        problems += manifest_row_problems(row)
        if isinstance(row, dict) and isinstance(row.get("id"), str):
            seen[row["id"]] = row
    wanted = [r["id"] for r in rows]
    for rid in wanted:
        if rid not in seen:
            problems.append(f"no audio for {rid} in the manifest")
    extra = set(seen) - set(wanted)
    if extra:
        problems.append(f"the manifest lists audio for questions not in the set: {sorted(extra)}")
    for rid in wanted:
        row = seen.get(rid)
        if row is None or row.get("file") != f"{rid}.wav":
            continue
        path = audio_dir / f"{rid}.wav"
        if not path.is_file() or path.is_symlink():
            problems.append(f"{rid}: {path.name} is missing (or a symlink)")
            continue
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != row.get("sha256"):
            problems.append(f"{rid}: {path.name} does not match its sha256 in the manifest")
            continue
        try:
            audio = read_wav(data)
        except AudioError as exc:
            problems.append(f"{rid}: not a 16 kHz mono 16-bit PCM WAV: {exc}")
            continue
        if audio.sample_rate != SAMPLE_RATE:
            problems.append(f"{rid}: WAV sample rate {audio.sample_rate}, expected {SAMPLE_RATE}")
        if audio_problem(audio):
            problems.append(f"{rid}: the WAV is {audio_problem(audio)}")
    return problems


def load_audio_set(audio_dir: Path, rows: Sequence[dict]) -> dict[str, dict]:
    """{id: {"audio", "source", "sha256"}} after check_audio passes; else VoiceSetError with every problem."""
    problems = check_audio(audio_dir, rows)
    if problems:
        raise VoiceSetError("; ".join(problems))
    man, _ = _manifest(audio_dir)
    by_id = {r["id"]: r for r in man["rows"]}
    return {r["id"]: {"audio": read_wav((Path(audio_dir) / f"{r['id']}.wav").read_bytes()),
                      "source": by_id[r["id"]]["source"], "sha256": by_id[r["id"]]["sha256"]} for r in rows}


def manifest_sha256(audio_dir: Path) -> str:
    return hashlib.sha256((Path(audio_dir) / MANIFEST).read_bytes()).hexdigest()


# ---------- the run ----------


@dataclass
class VoiceItem:
    q: dict
    spoken: dict
    audio: Audio
    source: str


def items_for(questions: Sequence[dict], spoken: Sequence[dict], audio_set: Mapping[str, dict]) -> list[VoiceItem]:
    return [VoiceItem(q, s, audio_set[q["id"]]["audio"], audio_set[q["id"]]["source"])
            for q, s in zip(questions, spoken, strict=True)]


def _unscored(q: dict, why: str) -> dict:
    """The text scores of a turn whose pipeline never ran (an ASR error): nothing correct, nothing retrieved."""
    return {"retrieved_ids": [], "answer": "", "correct": False, "citation_ok": False, "evidence_match": False,
            "grounded_correct": False, "citation_check_ok": False, "citation_problems": [f"ASR_ERROR: {why}"],
            "evidence_cited": False, "abstained": False, "cited_ids": [], "evidence_retrieved": False,
            "evidence_in_search": False, "error": None, "finish_reason": None, "degenerate": None, "min_logprob": None,
            "logprob_ok": None}


def turn_error(va) -> str | None:
    if va.asr_error:
        return f"ASR: {va.asr_error}"
    if va.rag is not None and va.rag.error:
        return f"LLM: {va.rag.error}"
    if va.tts_error:
        return f"TTS: {va.tts_error}"
    if va.bad_audio:
        return f"bad answer audio: {va.bad_audio}"
    if getattr(va, "speak_error", None):  # N3.1: the per-sentence gate disagreed with the whole-answer check
        return f"speak gate: {va.speak_error}"
    return None


def score_voice_turn(item: VoiceItem, va, config: dict) -> dict:
    q = item.q
    trace = va.spans[0]["trace_id"] if va.spans else f"{config['config_id']}-{q['id']}"
    if va.rag is not None:
        base = evaluate.score_turn(q, va.rag, config)
    else:
        base = {"trace_id": trace, "question_id": q["id"], "question": q["question"], **_unscored(q, va.asr_error),
                "config_id": config["config_id"], "label": config["label"]}
    text_scores = None
    if va.fallback:  # the caller heard the fixed line, not the answer (D-20); citation_ok and grounded_correct are
        text_scores = {k: base[k] for k in FALLBACK_FAILS}  # already false, as the check failed
        base.update(dict.fromkeys(FALLBACK_FAILS, False), citation_ok=False, grounded_correct=False)
    counts = word_errors(item.spoken["spoken"], va.transcript)
    base.update({
        "trace_id": trace,
        "spoken": item.spoken["spoken"],
        "transcript": va.transcript,
        "wer": counts["errors"] / counts["ref_words"],
        "wer_counts": counts,
        "audio_source": item.source,
        "asr_error": va.asr_error,
        "tts_error": va.tts_error,
        "bad_audio": va.bad_audio,
        "spoken_text": va.spoken_text,
        "ttft_ms": va.ttft_ms,
        "ttfa_ms": va.ttfa_ms,
        "voice_to_voice_ms": va.voice_to_voice_ms,
        "question_audio_s": round(va.question_audio_s, 6),
        "answer_audio_s": None if va.answer_audio_s is None else round(va.answer_audio_s, 6),
        "answer_audio_sha256": va.answer_audio.sha256() if va.answer_audio is not None else None,
        "repeat": config.get("repeat"),
        "fallback": va.fallback,
        "text_scores": text_scores,
    })
    if config.get("record_audio_sha"):  # N3.2 (D-36, OD-8): the question audio this turn heard, as its WAV's sha256
        base["question_audio_sha256"] = hashlib.sha256(write_wav(item.audio)).hexdigest()
    return base


def run_voice(items: Sequence[VoiceItem], voice_rag, config: dict, max_consecutive_errors: int | None = MAX_CONSECUTIVE_ERRORS,
              warmup: int = 0, on_turn=None, after_warmup=None, extra=None) -> tuple[list[dict], list[dict]]:
    """Every item through the voice loop, scored. `warmup` turns (the first items again) run first and are not
    recorded; a warm-up turn with an error stops the run (VoiceUnavailable). `max_consecutive_errors` turns in a row
    with any error stop it too (0 or None: never). N3.1: `after_warmup` runs once, after the warm-ups and before the
    first recorded turn (the prefix-cache reset, the engine counters); an exception from it stops the run
    (VoiceUnavailable). `extra(va)` adds fields to each turn (vrag.optim.opt_turn_fields). Without them, as N2.1."""
    for n in range(warmup):
        item = items[n % len(items)]
        va = voice_rag.turn(item.audio, trace_id=f"{config['config_id']}-warmup-{n}")
        why = turn_error(va)
        if why:
            raise VoiceUnavailable(f"warm-up turn {n + 1} of {warmup} failed ({why}), so the run did not start")
    if after_warmup is not None:
        try:
            after_warmup()
        except Exception as exc:
            raise VoiceUnavailable(f"before the first recorded turn: {type(exc).__name__}: {exc}") from exc
    turns, spans = [], []
    streak = 0
    for item in items:
        va = voice_rag.turn(item.audio, trace_id=f"{config['config_id']}-{item.q['id']}")
        for s in va.spans:
            s["config_id"] = config["config_id"]
        turn = score_voice_turn(item, va, config)
        if extra is not None:
            turn.update(extra(va))
        turns.append(turn)
        spans.extend(va.spans)
        if on_turn is not None:
            on_turn(turn, va.spans)
        why = turn_error(va)
        streak = streak + 1 if why else 0
        if max_consecutive_errors and streak >= max_consecutive_errors:
            raise VoiceUnavailable(f"{streak} consecutive turns with errors after {len(turns)} of {len(items)} questions "
                                   f"(last: {why}); a stage is down, so the run stopped early")
    return turns, spans


def percentile(values: Sequence[float], p: float) -> float | None:
    """Nearest rank: the value at index ceil(p/100 * n) - 1 of the sorted values; None when there are none."""
    vals = sorted(values)
    if not vals:
        return None
    k = max(1, math.ceil(Fraction(p) * len(vals) / 100))
    return vals[k - 1]


def _dist(values: Sequence[float]) -> dict:
    return {"p50": percentile(values, 50), "p95": percentile(values, 95), "n": len(values)}


def summarize_voice(turns: Sequence[dict], spans: Sequence[dict], config: dict) -> dict:
    """N1.1's text summary (no verdict) plus the WER, the error counts and the latency per stage."""
    s = evaluate.summarize(turns, config)
    s.pop("prereg", None)  # a voice summary carries no verdict; <RUN>-prereg.json does
    wc = {k: sum(t["wer_counts"][k] for t in turns) for k in ("sub", "dele", "ins", "errors", "ref_words")}
    ok = [x for x in spans if x.get("ok")]
    latency = {st: _dist([x["dur_ms"] for x in ok if x["stage"] == st]) for st in STAGES}
    latency["ttft"] = _dist([x["ttft_ms"] for x in ok if x["stage"] == "llm" and x.get("ttft_ms") is not None])
    latency["ttfa"] = _dist([x["ttfa_ms"] for x in ok if x["stage"] == "tts" and x.get("ttfa_ms") is not None])
    v2v = [t["voice_to_voice_ms"] for t in turns if t["voice_to_voice_ms"] is not None]
    latency["voice_to_voice"] = _dist(v2v)  # fallback turns included: to the first fallback audio (spec)
    latency["voice_to_voice_answered"] = _dist([t["voice_to_voice_ms"] for t in turns
                                                if t["voice_to_voice_ms"] is not None and not t["fallback"]])
    s.update({
        "mode": "voice",
        "repeat": config.get("repeat"),
        "speak_mode": config.get("speak_mode"),
        "asr_model": config.get("asr_model"),
        "tts_model": config.get("tts_model"),
        "n_asr_errors": sum(1 for t in turns if t["asr_error"]),
        "n_tts_errors": sum(1 for t in turns if t["tts_error"]),
        "n_bad_audio": sum(1 for t in turns if t["bad_audio"]),
        "n_fallback": sum(1 for t in turns if t["fallback"]),  # a result (the answer failed the check), not an error
        "n_empty_transcripts": sum(1 for t in turns if not t["asr_error"] and not t["transcript"].strip()),
        "wer_counts": wc,
        "wer": wc["errors"] / wc["ref_words"],
        "wer_mean": sum(t["wer"] for t in turns) / len(turns),
        "wer_per_question": [[t["wer_counts"]["errors"], t["wer_counts"]["ref_words"]] for t in turns],
        "voice_to_voice_values_ms": v2v,
        "latency_ms": latency,
        "audio_sources": dict(Counter(t["audio_source"] for t in turns)),
        "audio_synthesiser": config.get("audio_synthesiser"),
    })
    return s


def failures(summary: Mapping) -> dict[str, int]:
    return {k: summary[k] for k in FAILURE_COUNTS if summary.get(k)}


# ---------- the speech smoke ----------


def speech_smoke(asr, tts, text: str = SMOKE_TEXT) -> dict:
    """The real TTS says one sentence and the real ASR hears it, before the engine starts: both models load at their
    pinned commits, the audio is finite and not silent, and the transcript is close to the sentence."""
    rec = {"ok": False, "text": text, "transcript": None, "wer": None, "asr_model": getattr(asr, "name", None),
           "asr_revision": getattr(asr, "revision", None), "asr_precision": getattr(asr, "precision", None),
           "tts_model": getattr(tts, "name", None), "tts_revision": getattr(tts, "revision", None),
           "tts_voice": getattr(tts, "voice", None), "audio_s": None, "ttfa_ms": None, "tts_ms": None, "asr_ms": None,
           "max_wer": SMOKE_MAX_WER, "error": None, "problems": []}
    problems = rec["problems"]
    try:
        t0 = time.perf_counter()
        chunks = []
        for chunk in tts.stream(text):
            if not chunks:
                rec["ttfa_ms"] = round((time.perf_counter() - t0) * 1000, 3)
            chunks.append(chunk)
        rec["tts_ms"] = round((time.perf_counter() - t0) * 1000, 3)
        if not chunks:
            problems.append("TTS gave no audio")
            return rec
        audio = concat(chunks)
        rec["audio_s"] = round(audio.duration_s, 6)
        if audio_problem(audio):
            problems.append(f"TTS audio is {audio_problem(audio)}")
            return rec
        t1 = time.perf_counter()
        rec["transcript"] = asr.transcribe(audio)
        rec["asr_ms"] = round((time.perf_counter() - t1) * 1000, 3)
    except Exception as exc:  # noqa: BLE001 - recorded: a load-time or CUDA clash fails this step within minutes
        rec["error"] = f"{type(exc).__name__}: {exc}"
        problems.append(rec["error"])
        return rec
    c = word_errors(text, rec["transcript"])
    rec["wer"] = c["errors"] / c["ref_words"]
    if rec["wer"] > SMOKE_MAX_WER:
        problems.append(f"WER {rec['wer']:.2f} on the smoke sentence is above {SMOKE_MAX_WER}: {rec['transcript']!r}")
    rec["ok"] = not problems
    return rec


# ---------- the verdict ----------


def _unusable(rep: str, s) -> str | None:
    if not isinstance(s, Mapping):
        return f"{rep}: no summary"
    if s.get("simulated") is not False:
        return f"{rep}: simulated, so it is never judged against the prereg"
    for k in FAILURE_COUNTS:
        if s.get(k) != 0:
            return f"{rep}: {k} is {s.get(k)!r}; the step failed, so it is never judged (D-13)"
    if s.get("rubric_version") != evaluate.RUBRIC_VERSION:
        return f"{rep}: rubric {s.get('rubric_version')!r}, expected {evaluate.RUBRIC_VERSION}"
    n = s.get("n_questions")
    if not isinstance(n, int) or n <= 0 or len(s.get("wer_per_question") or []) != n:
        return f"{rep}: n_questions is not a positive count matching wer_per_question"
    if len(s.get("voice_to_voice_values_ms") or []) == 0:
        return f"{rep}: no voice-to-voice values"
    return None


def _wer_record(wer_records: Mapping[str, dict], name: str, file_pins) -> tuple[dict | None, str | None]:
    """(the record, None) when it can be judged; (the record or None, why not) otherwise."""
    ws = wer_sets.WER_SETS[name]
    rec = wer_records.get(name)
    if rec is None:
        return None, f"{name}: no record (python -m vrag.voice_eval wer-set --set {name})"
    problems = wer_sets.record_problems(rec, ws, complete=True, file_pins=file_pins)
    if problems:
        return rec, f"{name}: {'; '.join(problems)}"
    return rec, None


def _subset_wer(rec: dict | None, suspect: Mapping, why: str | None = None, sha256: str | None = None) -> dict:
    """D-24: the corpus and mean WER on the frozen suspect ids of the judged record, reported only. `why`: the judged
    record cannot be judged, so neither is computed."""
    out = {"judged": False, "list": wer_sets.SUSPECT_REL, "list_sha256": sha256 or wer_sets.SUSPECT_SHA256,
           "rule": suspect.get("rule"), "n_rows": len(suspect["ids"]), "computed": False, "why": why,
           "corpus_pct": None, "mean_pct": None, "errors": None, "ref_words": None}
    if why is not None or rec is None:
        return out
    by_id = {r[0]: r for r in rec["rows"]}
    missing = [i for i in suspect["ids"] if i not in by_id]
    if missing:
        out["why"] = f"{len(missing)} listed ids are not in the record (first: {missing[0]})"
        return out
    rows = [by_id[i] for i in suspect["ids"]]
    errors, ref = sum(r[1] + r[2] + r[3] for r in rows), sum(r[4] for r in rows)
    mean = sum((Fraction(r[1] + r[2] + r[3], r[4]) for r in rows), Fraction(0)) / len(rows) if rows else None
    out.update(computed=True, errors=errors, ref_words=ref, corpus_pct=_pct(Fraction(errors, ref)) if ref else None,
               mean_pct=_pct(mean) if mean is not None else None)
    return out


def _pct(x: Fraction) -> float:
    return float(x * 100)


def voice_verdict(summaries: Mapping[str, dict], run: str, readings: Mapping[str, str],
                  wer_records: Mapping[str, dict], file_pins: Mapping[str, str] | None = None,
                  suspect: Mapping | None = None, suspect_sha256: str | None = None) -> dict:
    """The voice lines of the prereg, read the owner's way (`readings`; D-19, D-20, D-22).

    WER: judged on the `wer_set` record only (HeySQuAD_human validation, every row), strictly under WER_MAX_PCT, as
    corpus WER (integer counts) or the mean of per-row WERs (exact fractions). The `wer_check` record (LibriSpeech) and
    the loop's own WER over the three repeats (Piper audio) are reported, never judged, and so is the WER on the frozen
    suspect rows of the judged set (`suspect`, default the committed list, with `suspect_sha256`, default
    wer_sets.SUSPECT_SHA256; D-24). A judged record that is missing,
    partial, failed or not at its pins leaves the WER line not judged (`pass` null, with why) and `prereg_pass` null;
    the latency, rerun and quality lines are still computed (pre-run review 3, major 1). A reported record never
    decides anything: missing or partial, it is reported as such (D-24, minor 4). Latency: voice-to-voice p50
    under V2V_P50_MAX_MS, strictly, nearest rank, pooled over the repeats or each repeat. Rerun: v1 against v0 within
    2 questions per 100 on answer correctness and grounded-correct. Quality: judged against N1.1's bars only if the
    owner reads it so. Refuses (VerdictError) what it cannot judge at all: unset readings, a missing, failed or
    simulated repeat, loop audio that is not the reading's synthesiser. `file_pins` replaces the dataset files'
    pinned sha256 values (tests only)."""
    problems = readings_problems(readings)
    if problems:
        raise VerdictError(f"{run}: owner readings unset or invalid: {'; '.join(problems)}")
    if readings["speak_mode"] not in BUILT_SPEAK_MODES:
        raise VerdictError(f"{run}: speak mode {readings['speak_mode']!r} is not built; built: {BUILT_SPEAK_MODES}")
    for rep in REPEATS:
        why = _unusable(rep, summaries.get(rep))
        if why:
            raise VerdictError(f"{run}-{why}")
    s = {rep: summaries[rep] for rep in REPEATS}
    n = s["v0"]["n_questions"]
    if any(x["n_questions"] != n for x in s.values()):
        raise VerdictError(f"{run}: n_questions differs between the repeats")
    synth = LOOP_AUDIO[readings["loop_audio"]]
    for rep, x in s.items():
        if x.get("speak_mode") != readings["speak_mode"]:
            raise VerdictError(f"{run}-{rep}: speak_mode {x.get('speak_mode')!r}, the reading is {readings['speak_mode']!r}")
        if x.get("audio_sources") != {"synthesised": n} or x.get("audio_synthesiser") != synth:
            raise VerdictError(f"{run}-{rep}: the loop audio is {x.get('audio_sources')!r} from "
                               f"{x.get('audio_synthesiser')!r}; the reading {readings['loop_audio']!r} is every "
                               f"question synthesised by {synth} (D-22)")
    if suspect is None:
        suspect = wer_sets.load_suspect()
    judged, why = _wer_record(wer_records, readings["wer_set"], file_pins)
    hs = wer_sets.WER_SETS[readings["wer_set"]]
    wer = {"judged": False, "set": hs.name, "repo_id": hs.repo_id, "revision": hs.revision, "n_rows": None,
           "reference_field": hs.reference_field, "aggregate": readings["wer_aggregate"], "corpus_pct": None,
           "mean_pct": None, "errors": None, "ref_words": None, "max_pct": WER_MAX_PCT, "pass": None, "why": why,
           "attribution": hs.attribution}
    if why is None:
        corpus, mean = wer_sets.aggregate(judged, "corpus"), wer_sets.aggregate(judged, "mean")
        value = corpus if readings["wer_aggregate"] == "corpus" else mean
        wer.update(judged=True, n_rows=judged["n_rows"], corpus_pct=_pct(corpus), mean_pct=_pct(mean),
                   errors=judged["wer_counts"]["errors"], ref_words=judged["wer_counts"]["ref_words"])
        wer["pass"] = value * 100 < WER_MAX_PCT
    check, check_why = _wer_record(wer_records, readings["wer_check"], file_pins)
    ls = wer_sets.WER_SETS[readings["wer_check"]]
    reported_check = {"judged": False, "complete": check_why is None, "why": check_why, "repo_id": ls.repo_id,
                      "revision": ls.revision, "n_rows": None, "corpus_pct": None, "mean_pct": None, "errors": None,
                      "ref_words": None, "published_pct": ls.published_wer_pct, "attribution": ls.attribution}
    if check is not None and not wer_sets.record_problems(check, ls, complete=False, file_pins=file_pins) \
            and check["rows"]:
        reported_check.update(n_rows=check["n_rows"], corpus_pct=_pct(wer_sets.aggregate(check, "corpus")),
                              mean_pct=_pct(wer_sets.aggregate(check, "mean")),
                              errors=check["wer_counts"]["errors"], ref_words=check["wer_counts"]["ref_words"])
    loop_errors = sum(x["wer_counts"]["errors"] for x in s.values())
    loop_ref = sum(x["wer_counts"]["ref_words"] for x in s.values())
    loop_per_q = [Fraction(e, r) for x in s.values() for e, r in x["wer_per_question"]]
    reported_suspect = _subset_wer(judged, suspect, None if why is None else f"the judged record cannot be judged ({why})",
                                   suspect_sha256)
    wer_reported = {
        ls.name: reported_check,
        LOOP_WER_NAME: {"judged": False, "synthesiser": synth, "repeats": list(REPEATS),
                        "corpus_pct": _pct(Fraction(loop_errors, loop_ref)),
                        "mean_pct": _pct(sum(loop_per_q, Fraction(0)) / len(loop_per_q)),
                        "errors": loop_errors, "ref_words": loop_ref},
        SUSPECT_WER_NAME: reported_suspect,
    }

    per_rep = {rep: percentile(x["voice_to_voice_values_ms"], 50) for rep, x in s.items()}
    pooled = percentile([v for x in s.values() for v in x["voice_to_voice_values_ms"]], 50)
    if readings["latency_pooling"] == "pooled":
        lat_pass = pooled < V2V_P50_MAX_MS
    else:
        lat_pass = all(v < V2V_P50_MAX_MS for v in per_rep.values())
    latency = {"pooling": readings["latency_pooling"], "p50_ms": pooled, "p50_ms_per_repeat": per_rep,
               "max_ms": V2V_P50_MAX_MS, "pass": lat_pass}

    rerun = {}
    for k in evaluate.PREREG:
        f = evaluate.RATES[k]
        diff = abs(s["v0"]["counts"][f] - s["v1"]["counts"][f])
        rerun[k] = {"diff": diff, "pass": diff * 100 <= evaluate.RERUN_MAX_PP * n}
    rerun_pass = all(v["pass"] for v in rerun.values())

    c0 = s["v0"]["counts"]
    quality = {"judged": readings["voice_quality"] == "judge", "answer_correctness": c0["correct"],
               "grounded_correct": c0["grounded_correct"], "n_questions": n, "pass": None}
    if quality["judged"]:
        for k in evaluate.PREREG:
            quality[f"{k}_pass"] = evaluate._passes(c0[evaluate.RATES[k]], n, evaluate.PREREG_PCT[k])
        quality["pass"] = all(quality[f"{k}_pass"] for k in evaluate.PREREG)

    lines = [wer["pass"], latency["pass"], rerun_pass] + ([quality["pass"]] if quality["judged"] else [])
    # A judged line that failed fails the prereg even when the WER line is not judged; null only if every judged line
    # passed and the WER line could not be judged (pre-run review 3 minor).
    prereg_pass = False if any(x is False for x in lines) else (None if wer["pass"] is None else True)
    return {"run": run, "readings": dict(readings), "reading": VERDICT_READING, "n_questions": n,
            "rubric_version": evaluate.RUBRIC_VERSION,
            "thresholds": {"v2v_p50_max_ms": V2V_P50_MAX_MS, "wer_max_pct": WER_MAX_PCT,
                           "rerun_max_diff_count": evaluate.RERUN_MAX_PP * n // 100},
            "runs": {rep: {"counts": {k: x["counts"][k] for k in ("correct", "grounded_correct")},
                           "wer_counts": x["wer_counts"], "voice_to_voice_p50_ms": per_rep[rep]} for rep, x in s.items()},
            "wer": wer, "wer_reported": wer_reported, "latency": latency, "rerun": rerun, "rerun_pass": rerun_pass,
            "quality": quality, "prereg_pass": prereg_pass}


# ---------- CLI ----------


def _asr(kind: str, revision: str, device: str):
    if kind == "fake":
        from vrag.asr import FakeASR

        return FakeASR()
    from vrag.asr import ParakeetASR

    return ParakeetASR(revision=revision, device=device)


def _tts(kind: str, revision: str, device: str, voice: str, seed: int | None = None):
    from vrag.tts import FakeTTS, KokoroTTS

    if kind == "fake":
        return FakeTTS()
    if kind == "piper":  # the question synthesiser (D-22), never the answer TTS; N3.2 makes it with a fixed seed (D-36)
        from vrag.tts_questions import PiperQuestionTTS

        return PiperQuestionTTS(revision=revision or PIPER_VOICES_REVISION, seed=seed)
    return KokoroTTS(revision=revision, device=device, voice=voice)


def _write_json(path: Path, obj) -> None:
    """Written whole: to a temporary file, then renamed over `path`, so a kill mid-write never leaves half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _cmd_spoken(args) -> int:
    rows = spoken_rows(evaluate.load_questions(args.questions))
    text = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)
    if args.write:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(f"spoken: wrote {len(rows)} rows to {args.out}")
        return 0
    same = args.out.is_file() and args.out.read_text(encoding="utf-8") == text
    print(f"spoken: {args.out} {'matches' if same else 'does NOT match'} the rule ({SPOKEN_RULE})")
    return 0 if same else 1


def _spoken_set(args) -> list[dict]:
    return load_spoken(args.spoken, evaluate.load_questions(args.questions))


def _cmd_make_audio(args) -> int:
    revision = args.piper_revision if args.tts == "piper" else None
    try:
        man = make_audio(_spoken_set(args), _tts(args.tts, revision, "cpu", TTS_VOICE, args.seed), args.out)
    except VoiceSetError as exc:
        print(f"make-audio: refused: {exc}")
        return 1
    if args.copy_manifest:  # the run's record of the audio: hashes and the synthesiser, never the audio itself
        args.copy_manifest.parent.mkdir(parents=True, exist_ok=True)
        args.copy_manifest.write_bytes((Path(args.out) / MANIFEST).read_bytes())
    total = sum(r["duration_s"] for r in man["rows"])
    print(f"make-audio: {len(man['rows'])} files in {args.out} (synthesised by {man['rows'][0]['synthesiser']['model']}, "
          f"{total / 60:.1f} min, repeat_identical={man['repeat_identical']}, simulated={man['simulated']})")
    return 0


def seed_check(rows: Sequence[dict], make_tts, seed: int, n: int) -> dict:
    """N3.2 (D-36): the fixed seed reproduces the question audio on this machine. Two fresh loads of the synthesiser,
    each with the seed set before it loads, say the first `n` spoken questions in order; the run may go on only if
    every file is byte-identical between the loads (the sha256 of each WAV, as the manifest computes it). A check of
    fewer than 1 question proves nothing, so it fails."""
    if n < 1:
        return {"ok": False, "seed": seed, "n": n, "ids": [], "loads": [[], []],
                "problems": [f"n {n}: the seed check needs at least 1 question"]}
    rows = list(rows)[:n]
    loads = []
    for _ in range(2):
        tts = make_tts(seed)
        loads.append([hashlib.sha256(write_wav(concat(list(tts.stream(r["spoken"]))))).hexdigest() for r in rows])
    differ = sum(a != b for a, b in zip(*loads, strict=True))
    why = f"two fresh loads with seed {seed} do not reproduce the audio on this machine: {differ} of {len(rows)} differ"
    problems = [] if loads[0] == loads[1] else [why]
    return {"ok": not problems, "seed": seed, "n": len(rows), "ids": [r["id"] for r in rows], "loads": loads,
            "problems": problems}


def _cmd_seed_check(args) -> int:
    rec = seed_check(_spoken_set(args), lambda seed: _tts("piper", args.piper_revision, "cpu", TTS_VOICE, seed),
                     args.seed, args.n)
    try:
        import onnxruntime

        rec["onnxruntime"] = getattr(onnxruntime, "__version__", None)
    except ImportError:
        rec["onnxruntime"] = None
    _write_json(args.out, rec)
    for p in rec["problems"]:
        print(f"  - {p}")
    print(f"seed-check: {'OK' if rec['ok'] else 'FAIL'} (seed {rec['seed']}, {rec['n']} questions, two fresh loads); "
          f"wrote {args.out}", flush=True)
    return 0 if rec["ok"] else 1


def _cmd_check_audio(args) -> int:
    if args.audio_dir is None or not Path(args.audio_dir).is_dir():
        print(f"check-audio: no question audio folder at {args.audio_dir!r}")
        return 1
    problems = check_audio(args.audio_dir, _spoken_set(args))
    for p in problems[:50]:
        print(f"  - {p}")
    if problems:
        print(f"check-audio: FAIL ({len(problems)} problems)")
        return 1
    if args.copy_manifest:
        args.copy_manifest.parent.mkdir(parents=True, exist_ok=True)
        args.copy_manifest.write_bytes((Path(args.audio_dir) / MANIFEST).read_bytes())
    man, _ = _manifest(args.audio_dir)
    print(f"check-audio: OK ({len(man['rows'])} files, sources {dict(Counter(r['source'] for r in man['rows']))})")
    return 0


def _cmd_readings(args) -> int:
    problems = readings_problems(READINGS)
    for k, v in READINGS.items():
        print(f"  {k}: {v}   (choices: {', '.join(CHOICES[k])})")
    if args.json:
        _write_json(args.json, dict(READINGS))
    if problems:
        print(f"readings: {len(problems)} not set by the owner ({OWNER_TO_SET}); a measured voice run refuses until "
              "every one is set in src/vrag/voice_prereg.py")
        return 1
    print("readings: all set")
    return 0


def _cmd_wer_set(args) -> int:
    """One WER set, every row (D-22): exit 0 clean, 1 if its files or rows are not the pinned ones, 3 if any row had
    an ASR error (record written, never judged), 4 if 3 in a row stopped it (record written). The record is rewritten
    whole every CHECKPOINT_EVERY rows, marked incomplete, so a kill at the step budget leaves the rows so far (pre-run
    review 3, major 1); a bad row leaves the rows before it, marked failed."""
    ws = wer_sets.WER_SETS[args.set]
    try:
        asr = _asr(args.asr, args.asr_revision, args.asr_device)
        paths = wer_sets.fetch(ws)
        rec = wer_sets.evaluate_set(ws, wer_sets.iter_rows(ws, paths), asr,
                                    checkpoint=lambda partial: _write_json(args.out, partial))
        if not rec["rows"]:
            raise wer_sets.WerSetError(f"{ws.name}: the pinned files hold no rows")
    except (wer_sets.WerSetError, OSError, ValueError) as exc:
        kept = (f"the rows scored before it are in {args.out}, marked incomplete" if Path(args.out).exists()
                else "nothing written")
        print(f"wer-set {ws.name}: FAIL, {kept}: {type(exc).__name__}: {exc}", flush=True)
        return 1
    _write_json(args.out, rec)
    print(f"wer-set {ws.name} ({'judged' if ws.judged else 'reported, not judged'}): {rec['n_rows']} of {ws.n_rows} "
          f"rows, corpus WER {rec['wer']:.4f}, mean {rec['wer_mean']:.4f}, {rec['n_asr_errors']} ASR errors, "
          f"{rec['audio_s_total'] / 3600:.2f} h of audio in {rec['asr_s_total'] / 60:.1f} min of ASR; wrote {args.out}",
          flush=True)
    if rec["stopped"]:
        print(f"wer-set {ws.name}: stopped: {rec['stopped']} (exit {EXIT_DOWN})", flush=True)
        return EXIT_DOWN
    if rec["n_asr_errors"]:
        print(f"FAILED: {rec['n_asr_errors']} ASR errors, so the set is never judged (exit {EXIT_ERRORS})", flush=True)
        return EXIT_ERRORS
    return 0


def _load_backends(args, rec: dict):
    """Embed and rerank on their devices at their pinned commits, each used once on the probe passages, so they hold
    their memory while the speech models load next to them (pre-run review 3, minor 5). Fills `rec` as it goes."""
    from vrag import backends

    rec.update(embed_model=backends.EMBED_MODEL, rerank_model=backends.RERANK_MODEL, embed_revision=args.embed_revision,
               rerank_revision=args.rerank_revision, embed_device=args.embed_device, rerank_device=args.rerank_device,
               dtype=args.dtype, embed_precision=None, rerank_precision=None, embed_dim=None, rerank_scores=None)
    embedder = backends.NemotronEmbedder(backends.EMBED_MODEL, device=args.embed_device, dtype=args.dtype,
                                         revision=args.embed_revision)
    rec["embed_precision"] = embedder.precision
    embedder.embed_documents(list(backends.PROBE_TEXTS))
    rec["embed_dim"] = len(embedder.embed_query(backends.PROBE_QUERY))
    reranker = backends.NemotronReranker(backends.RERANK_MODEL, device=args.rerank_device, dtype=args.dtype,
                                         revision=args.rerank_revision)
    rec["rerank_precision"] = reranker.precision
    rec["rerank_scores"] = [float(x) for x in reranker.rerank(backends.PROBE_QUERY, list(backends.PROBE_TEXTS))]
    return embedder, reranker


def _gpu_memory() -> dict | None:
    """GPU 0's peak memory allocated by torch in this process, and its size; None without CUDA."""
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        props = torch.cuda.get_device_properties(0)
        from vrag.gpu_plan import HEADROOM_BYTES

        return {"device": 0, "name": props.name, "max_allocated_mib": round(torch.cuda.max_memory_allocated(0) / 2**20, 1),
                "total_mib": round(props.total_memory / 2**20, 1), "headroom_mib": round(HEADROOM_BYTES / 2**20, 1)}
    except Exception:  # noqa: BLE001 - a number for the record, never a failure of its own
        return None


def backends_pins() -> tuple[str, str]:
    from vrag import backends

    return backends.MODEL_REVISIONS[backends.EMBED_MODEL], backends.MODEL_REVISIONS[backends.RERANK_MODEL]


def _cmd_speech_smoke(args) -> int:
    rec, held, backends_rec = None, None, ({} if args.with_backends else None)
    try:
        # The voice run's order (`_cmd_run`: ASR, TTS, then embed and rerank), so the smoke's peak is the run's (L-20).
        asr = _asr(args.asr, args.asr_revision, args.asr_device)
        tts = _tts(args.tts, args.tts_revision, args.tts_device, args.tts_voice)
        if args.with_backends:
            held = _load_backends(args, backends_rec)
    except Exception as exc:  # noqa: BLE001 - a load failure is this step's failure, recorded
        import traceback

        traceback.print_exc()
        rec = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "problems": [f"load: {type(exc).__name__}: {exc}"],
               "asr_model": None if args.asr == "fake" else ASR_MODEL, "asr_revision": args.asr_revision,
               "tts_model": None if args.tts == "fake" else TTS_MODEL, "tts_revision": args.tts_revision}
    if rec is None:
        rec = speech_smoke(asr, tts)
    rec["backends"] = backends_rec
    rec["gpu_memory"] = _gpu_memory()
    mem = rec["gpu_memory"]
    if mem and mem["max_allocated_mib"] > mem["total_mib"] - mem["headroom_mib"]:
        rec["problems"].append(f"GPU 0 peak {mem['max_allocated_mib']:.0f} MiB of {mem['total_mib']:.0f} MiB leaves "
                               f"under {mem['headroom_mib']:.0f} MiB headroom for the voice run (L-20)")
        rec["ok"] = False
    del held  # the backends stayed loaded through the smoke
    _write_json(args.out, rec)
    for p in rec["problems"]:
        print(f"  - {p}")
    mem = rec["gpu_memory"]
    peak = f"; GPU 0 peak {mem['max_allocated_mib']:.0f} of {mem['total_mib']:.0f} MiB" if mem else ""
    print(f"speech-smoke: {'OK' if rec['ok'] else 'FAIL'} (transcript {rec.get('transcript')!r}, WER {rec.get('wer')}"
          f"{', with embed and rerank loaded' if args.with_backends else ''}{peak}); wrote {args.out}", flush=True)
    return 0 if rec["ok"] else 1


def _cmd_run(args) -> int:
    from vrag.llm import is_hosted_url
    from vrag.tts import FakeTTS
    from vrag.voice import VoiceRAG

    if args.backend != "fake" and is_hosted_url(args.llm_base_url):
        print(f"run: {args.llm_base_url} is not a local engine; the voice loop is self-run on open weights (D-2, D-3)")
        return 2
    if args.backend != "fake":
        problems = readings_problems(READINGS)
        if problems:
            print(f"run: refused, the owner's readings are unset: {'; '.join(problems)} (src/vrag/voice_prereg.py)")
            return 2
    opt = None
    if args.opt_config:  # N3.1: a configuration of vrag.optim; without it this is the N2.1 path, unchanged
        from vrag import optim, optim_prereg

        opt = optim.CONFIGS[args.opt_config]
        problems = optim_prereg.readings_problems()
        if args.backend != "fake" and problems:
            print(f"run: refused, the N3.1 readings are unset: {'; '.join(problems)} (src/vrag/optim_prereg.py)")
            return 2
    questions = evaluate.load_questions(args.questions)
    try:
        spoken = load_spoken(args.spoken, questions)
        audio = load_audio_set(args.audio_dir, spoken)
    except (VoiceSetError, OSError) as exc:
        print(f"run: refused, the question audio does not check: {exc}")
        return 2
    asr = _asr(args.asr, args.asr_revision, args.asr_device)
    tts = _tts(args.tts, args.tts_revision, args.tts_device, args.tts_voice)
    vr = VoiceRAG(asr, None, tts, speak_mode=opt.speak_mode if opt else args.speak_mode)
    rag, config = evaluate._build(args)
    vr.rag = rag
    if opt:
        optim.apply(opt, rag, config)
    man, _ = _manifest(args.audio_dir)
    synths = {(r.get("synthesiser") or {}).get("model") for r in man["rows"]}
    fake_speech = args.asr == "fake" or isinstance(tts, FakeTTS)
    config.update({
        "mode": "voice",
        "simulated": bool(config["simulated"] or fake_speech or man["simulated"]),
        "asr_model": getattr(asr, "name", None), "asr_revision": getattr(asr, "revision", None),
        "asr_precision": getattr(asr, "precision", None),
        "tts_model": getattr(tts, "name", None), "tts_revision": getattr(tts, "revision", None),
        "tts_voice": getattr(tts, "voice", None), "tts_precision": getattr(tts, "precision", None),
        "speak_mode": vr.speak_mode, "repeat": args.repeat, "warmup": args.warmup, "stages": list(STAGES),
        "readings": dict(READINGS), "spoken_sha256": evaluate._sha256(args.spoken),
        "audio_manifest_sha256": manifest_sha256(args.audio_dir), "audio_simulated": man["simulated"],
        "audio_sources": dict(Counter(a["source"] for a in audio.values())),
        "audio_synthesiser": synths.pop() if len(synths) == 1 else None,  # one synthesiser for every question, or none
        "created_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
    })
    if args.record_audio_sha:  # N3.2 (D-36): every turn records the sha256 of the question audio it heard
        config["record_audio_sha"] = True
    writer = evaluate.RunWriter(args.out, config, root=args.root)
    counters: dict = {}
    after_warmup = extra = None
    if opt:
        local = args.backend != "fake"

        def _after_warmup():
            if opt.prefix_caching and local:  # no recorded turn may reuse a warm-up's or an earlier repeat's prompt
                optim.reset_prefix_cache(args.llm_base_url)
            counters["before"] = optim.engine_counters(args.llm_base_url) if local else None

        after_warmup, extra = _after_warmup, optim.opt_turn_fields
    try:
        turns, spans = run_voice(items_for(questions, spoken, audio), vr, config, args.max_consecutive_errors,
                                 warmup=args.warmup, on_turn=writer.add, after_warmup=after_warmup, extra=extra)
    except VoiceUnavailable as exc:
        writer.close()
        print(f"run stopped: {exc}. The turns so far are in {args.out}; no summary, so no verdict.", flush=True)
        return EXIT_DOWN
    if opt:
        after = optim.engine_counters(args.llm_base_url) if args.backend != "fake" else None
        engine = optim.engine_delta(counters.get("before"), after)
        if args.backend == "fake":
            engine["why"] = "no engine (fake backend)"
        _write_json(Path(args.out) / "engine.json", engine)  # before the summary, which is written last
        summary = optim.summarize_opt(turns, spans, config)
    else:
        summary = summarize_voice(turns, spans, config)
    paths = writer.finish(summary)
    lat = summary["latency_ms"]
    print(json.dumps({"n": summary["n_questions"], "wer": round(summary["wer"], 4), "label": summary["label"],
                      "simulated": summary["simulated"], "answer_correctness": summary["answer_correctness"],
                      "grounded_correct": summary["grounded_correct"],
                      "p50_ms": {k: lat[k]["p50"] for k in ("asr", "llm", "ttft", "ttfa", "voice_to_voice")},
                      **{k: summary[k] for k in FAILURE_COUNTS}}))
    print(f"wrote {', '.join(str(p) for p in paths.values())}")
    bad = optim.opt_failures(summary) if opt else failures(summary)
    if bad:
        print(f"FAILED: {bad}: an infrastructure or numerics failure, so no verdict (exit {EXIT_ERRORS})", flush=True)
        return EXIT_ERRORS
    return 0


def wer_record_path(raw: Path, run: str, name: str) -> Path:
    return Path(raw) / f"{run}-wer-{wer_sets.WER_SETS[name].short}.json"


def _cmd_verdict(args) -> int:
    summaries, records = {}, {}
    for rep in REPEATS:
        path = args.raw / f"{args.run}-{rep}" / "summary.json"
        if path.is_file():
            summaries[rep] = json.loads(path.read_text(encoding="utf-8"))
    for name in wer_sets.WER_SETS:
        path = wer_record_path(args.raw, args.run, name)
        if path.is_file():
            records[name] = json.loads(path.read_text(encoding="utf-8"))
    try:
        v = voice_verdict(summaries, args.run, READINGS, records)
    except VerdictError as exc:
        print(f"verdict: not computed: {exc}")
        return 1
    out = args.raw / f"{args.run}-prereg.json"
    _write_json(out, v)
    w, lat = v["wer"], v["latency"]
    if w["judged"]:
        print(f"WER judged on {w['set']} ({w['aggregate']}, {w['n_rows']} rows): corpus {w['corpus_pct']:.2f}%, mean "
              f"{w['mean_pct']:.2f}% (bar: under {WER_MAX_PCT}%: {'pass' if w['pass'] else 'FAIL'})")
    else:
        print(f"WER on {w['set']}: NOT JUDGED ({w['why']}); the other lines are computed, the prereg is not judged")
    for name, r in v["wer_reported"].items():
        pct = f"corpus {r['corpus_pct']:.2f}%" if r.get("corpus_pct") is not None else "no number"
        note = f" (the model card states {r['published_pct']}%)" if r.get("published_pct") is not None else ""
        why = f" [{r['why']}]" if r.get("why") else ""
        print(f"WER reported, not judged, on {name}: {pct}{note}{why}")
    print(f"voice-to-voice p50 ({lat['pooling']}): {lat['p50_ms']} ms, per repeat {lat['p50_ms_per_repeat']} "
          f"(bar: under {V2V_P50_MAX_MS} ms: {'pass' if lat['pass'] else 'FAIL'})")
    for k, d in v["rerun"].items():
        print(f"seeded rerun v1 vs v0 {k}: {d['diff']} apart ({'ok' if d['pass'] else 'FAIL'})")
    pp = v["prereg_pass"]
    print(f"prereg (voice lines): {({True: 'PASS', False: 'FAIL', None: 'NOT JUDGED'})[pp]} (published either way); "
          f"wrote {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    from vrag.evaluate import _revision

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("spoken", help="the spoken form of every question (D-18)")
    sp.add_argument("--questions", type=Path, default=REPO_ROOT / TEXT_REL)
    sp.add_argument("--out", type=Path, default=REPO_ROOT / SPOKEN_REL)
    sp.add_argument("--write", action="store_true", help="write the file (default: check it)")
    for name, helptext in (("make-audio", "synthesise the question audio, labelled synthesised"),
                           ("check-audio", "check a question audio folder against its manifest")):
        p = sub.add_parser(name, help=helptext)
        p.add_argument("--questions", type=Path, default=REPO_ROOT / TEXT_REL)
        p.add_argument("--spoken", type=Path, default=REPO_ROOT / SPOKEN_REL)
        p.add_argument("--copy-manifest", type=Path, help="copy the manifest here (the run's record; no audio)")
        if name == "make-audio":
            p.add_argument("--tts", choices=("fake", "piper"), required=True,
                           help="the question synthesiser (D-22: piper); it may not be the answer TTS")
            p.add_argument("--piper-revision", type=_revision, default=PIPER_VOICES_REVISION)
            p.add_argument("--out", type=Path, required=True, help="the audio folder: outside the repo")
            p.add_argument("--seed", type=int, help="N3.2 (D-36): make the audio with this fixed seed, recorded")
        else:
            p.add_argument("--audio-dir", type=Path)
    sc = sub.add_parser("seed-check", help="N3.2: the fixed seed reproduces the question audio on this machine")
    sc.add_argument("--questions", type=Path, default=REPO_ROOT / TEXT_REL)
    sc.add_argument("--spoken", type=Path, default=REPO_ROOT / SPOKEN_REL)
    sc.add_argument("--piper-revision", type=_revision, default=PIPER_VOICES_REVISION)
    sc.add_argument("--seed", type=int, required=True)
    sc.add_argument("--n", type=int, default=SEED_CHECK_N)
    sc.add_argument("--out", type=Path, required=True)
    ws = sub.add_parser("wer-set", help="WER on a pinned public speech set, every row (D-22)")
    ws.add_argument("--set", choices=tuple(wer_sets.WER_SETS), required=True)
    ws.add_argument("--asr", choices=("fake", "parakeet"), required=True)
    ws.add_argument("--asr-revision", type=_revision, default=ASR_REVISION)
    ws.add_argument("--asr-device", default="cuda:0")
    ws.add_argument("--out", type=Path, required=True, help="<RUN>-wer-<short>.json")
    rd = sub.add_parser("readings", help="the owner's readings; exit 1 while any is OWNER TO SET")
    rd.add_argument("--json", type=Path, help="also write the readings here")

    def speech_args(p):
        p.add_argument("--asr", choices=("fake", "parakeet"), required=True)
        p.add_argument("--tts", choices=("fake", "kokoro"), required=True)
        p.add_argument("--asr-revision", type=_revision, default=ASR_REVISION)
        p.add_argument("--tts-revision", type=_revision, default=TTS_REVISION)
        p.add_argument("--asr-device", default="cuda:0")
        p.add_argument("--tts-device", default="cuda:0")
        p.add_argument("--tts-voice", default=TTS_VOICE)

    ss = sub.add_parser("speech-smoke", help="TTS into ASR on one sentence, before the engine")
    speech_args(ss)
    ss.add_argument("--with-backends", action="store_true",
                    help="also load embed and rerank after the speech models and keep them, as the voice run does (GPU 0 holds all four)")
    ss.add_argument("--embed-revision", type=_revision, default=backends_pins()[0])
    ss.add_argument("--rerank-revision", type=_revision, default=backends_pins()[1])
    ss.add_argument("--embed-device", default="cuda:0")
    ss.add_argument("--rerank-device", default="cuda:0")
    ss.add_argument("--dtype", default="float16", choices=("float16", "float32"))
    ss.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("run", help="one repeat of the voice loop over the question audio")
    evaluate.add_run_args(r, backends=("fake", "local"))
    speech_args(r)
    r.add_argument("--spoken", type=Path, required=True)
    r.add_argument("--audio-dir", type=Path, required=True)
    r.add_argument("--repeat", choices=REPEATS, default="v0")
    r.add_argument("--warmup", type=int, default=0, help="unrecorded turns before the run (the notebook uses 2)")
    r.add_argument("--record-audio-sha", action="store_true",
                   help="N3.2 (D-36): record the sha256 of the question audio on every turn")
    r.add_argument("--speak-mode", default="after-check-pass", choices=("after-check-pass",))
    from vrag.optim import CONFIGS as OPT_CONFIGS

    r.add_argument("--opt-config", choices=tuple(OPT_CONFIGS),
                   help="N3.1: apply this vrag.optim configuration (its speak mode, prompt, token cap, depths); "
                        "without it the N2.1 run, unchanged")
    r.add_argument("--max-consecutive-errors", type=int, default=MAX_CONSECUTIVE_ERRORS)
    vd = sub.add_parser("verdict", help="write <RUN>-prereg.json from the WER sets and the three repeats")
    vd.add_argument("--raw", type=Path, required=True)
    vd.add_argument("--run", required=True)
    args = ap.parse_args(argv)
    return {"spoken": _cmd_spoken, "make-audio": _cmd_make_audio, "check-audio": _cmd_check_audio,
            "seed-check": _cmd_seed_check,
            "wer-set": _cmd_wer_set, "readings": _cmd_readings, "speech-smoke": _cmd_speech_smoke, "run": _cmd_run,
            "verdict": _cmd_verdict}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
