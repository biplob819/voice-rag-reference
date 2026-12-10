"""N2.1 voice evaluation: the spoken question set, the question audio, the voice run, its summary and the verdict.

    python -m vrag.voice_eval spoken [--write]              the spoken form of the 100 questions (D-18)
    python -m vrag.voice_eval make-audio --tts fake ...     a synthesised question set, labelled, with its manifest
    python -m vrag.voice_eval check-audio --audio-dir ...   a recorded (or synthesised) set against its manifest
    python -m vrag.voice_eval record-manifest --audio-dir ...   check the owner's recordings, write their checksums
    python -m vrag.voice_eval reading-list [--write]        the recording kit's list of questions to read
    python -m vrag.voice_eval readings [--json out]         exit 1 while any owner reading is OWNER TO SET
    python -m vrag.voice_eval speech-smoke --asr parakeet --tts kokoro ...   TTS into ASR on one sentence
    python -m vrag.voice_eval run --backend fake|local ...  one repeat of the voice loop over the question audio
    python -m vrag.voice_eval verdict --raw ... --run ...   <RUN>-prereg.json from the three repeats

The voice loop is self-run on open weights only (D-2, D-3): a hosted LLM URL is refused. A measured run (`--backend
local`) and the verdict refuse while any owner reading in vrag.voice_prereg is unset. Fake runs are labelled simulated.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import re
import sys
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from vrag import evaluate
from vrag.asr import ASR_MODEL, ASR_REVISION, word_errors
from vrag.audio import Audio, AudioError, audio_problem, concat, read_wav, write_wav
from vrag.tts import TTS_MODEL, TTS_REVISION, TTS_VOICE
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
AUDIO_MANIFEST_REL = "data/questions/k8s_voice_v1_audio_manifest.json"  # the recorded set's checksums (D-19); no audio
READING_LIST_REL = "docs/recording/questions-to-read.txt"
AUDIO_SUFFIXES = (".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg", ".opus", ".webm", ".aiff", ".aif", ".caf")
MIN_S_PER_WORD, MAX_S_PER_WORD, MAX_PAD_S = 0.12, 1.2, 4.0  # duration sanity for a recording of a spoken question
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
EXIT_ERRORS = 3
EXIT_DOWN = 4
SMOKE_TEXT = "Which port does the API server listen on? It serves on port 6443 by default."
SMOKE_MAX_WER = 0.5  # an engineering sanity bound (the models load and roughly work), not a prereg threshold
VERDICT_READING = ("Owner readings in vrag.voice_prereg.READINGS (recorded in this file). Builder reading (D-18): the "
                   "bars are strict ('under'); WER and latency are computed from integer counts and measured values "
                   "(nearest-rank p50); the seeded rerun is v1 against v0 on integer counts, within 2 points (D-12).")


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
    return {"model": tts.name, "revision": getattr(tts, "revision", None), "voice": getattr(tts, "voice", None)}


def make_audio(rows: Sequence[dict], tts, out_dir: Path, answer_tts: str = TTS_MODEL) -> dict:
    """Synthesise every spoken question into <id>.wav and write the manifest, each row labelled synthesised with its
    synthesiser. The answer TTS may not make the questions: ASR would then hear its own pipeline's voice."""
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
    manifest = {"rows": man_rows, "simulated": tts.name.startswith("fake"), "rule": SPOKEN_RULE}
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


def reading_list(rows: Sequence[dict]) -> str:
    """The recording kit's list: one line per question, the id, a tab, the spoken form to read."""
    return "".join(f"{r['id']}\t{r['spoken']}\n" for r in rows)


def _duration_bounds(spoken: str) -> tuple[float, float]:
    n = len(spoken.split())
    return round(MIN_S_PER_WORD * n, 3), round(MAX_S_PER_WORD * n + MAX_PAD_S, 3)


def recording_problems(audio_dir: Path, rows: Sequence[dict]) -> tuple[list[str], list[dict]]:
    """Check a folder of the owner's recordings before its manifest is written: one <id>.wav per question, 16 kHz mono
    16-bit PCM, a duration that fits the question, not silent, and nothing else that looks like audio.
    Returns (problems, manifest rows)."""
    audio_dir = Path(audio_dir)
    problems, man_rows = [], []
    wanted = {r["id"] for r in rows}
    for p in sorted(audio_dir.iterdir()) if audio_dir.is_dir() else []:
        if p.suffix.lower() in AUDIO_SUFFIXES and (p.suffix.lower() != ".wav" or p.stem not in wanted):
            problems.append(f"{p.name}: not a question id's .wav (expected k8s-001.wav ... k8s-100.wav only)")
    for r in rows:
        path = audio_dir / f"{r['id']}.wav"
        if not path.is_file() or path.is_symlink():
            problems.append(f"{r['id']}: {path.name} is missing")
            continue
        data = path.read_bytes()
        try:
            audio = read_wav(data)
        except AudioError as exc:
            problems.append(f"{r['id']}: not a mono 16-bit PCM WAV ({exc}); convert it, for example "
                            f"afconvert -f WAVE -d LEI16@16000 -c 1 in.m4a {path.name}")
            continue
        if audio.sample_rate != SAMPLE_RATE:
            problems.append(f"{r['id']}: {audio.sample_rate} Hz, expected 16 kHz; convert it, for example "
                            f"afconvert -f WAVE -d LEI16@16000 -c 1 {path.name} fixed.wav")
            continue
        lo, hi = _duration_bounds(r["spoken"])
        if not lo <= audio.duration_s <= hi:
            problems.append(f"{r['id']}: {audio.duration_s:.2f} s is outside {lo}-{hi} s for "
                            f"{len(r['spoken'].split())} words; wrong file, cut short, or a long silence?")
        why = audio_problem(audio)
        peak = max((abs(x) for x in audio.samples()), default=0)
        if why:
            problems.append(f"{r['id']}: the recording is {why}")
        elif peak < 0.02 * 32767:
            problems.append(f"{r['id']}: very quiet (peak {peak / 32767:.3f} of full scale); re-record closer to the mic")
        man_rows.append({"id": r["id"], "file": path.name, "sha256": hashlib.sha256(data).hexdigest(),
                         "sample_rate": SAMPLE_RATE, "duration_s": round(audio.duration_s, 6), "source": "recorded",
                         "synthesiser": None})
    return problems, man_rows


def write_recorded_manifest(audio_dir: Path, rows: Sequence[dict], spoken_path: Path) -> dict:
    """The manifest of a checked recording folder, written into the folder (it travels with the private dataset).
    Raises VoiceSetError with every problem; writes nothing then."""
    problems, man_rows = recording_problems(audio_dir, rows)
    if problems:
        raise VoiceSetError("; ".join(problems))
    manifest = {"rows": man_rows, "simulated": False, "rule": SPOKEN_RULE,
                "spoken_sha256": hashlib.sha256(Path(spoken_path).read_bytes()).hexdigest()}
    text = json.dumps(manifest, indent=1, sort_keys=True) + "\n"
    (Path(audio_dir) / MANIFEST).write_text(text, encoding="utf-8")
    return manifest


def manifest_matches(audio_dir: Path, expected: Path) -> list[str]:
    """The folder's manifest is the committed one, byte for byte (so the run hears exactly the checked recordings)."""
    try:
        want = Path(expected).read_bytes()
    except OSError:
        why = f"no committed audio manifest at {expected}: the recordings are not checked in yet"
        return [f"{why} (python -m vrag.voice_eval record-manifest)"]
    got = (Path(audio_dir) / MANIFEST).read_bytes() if (Path(audio_dir) / MANIFEST).is_file() else b""
    if got != want:
        return [f"the folder's {MANIFEST} is not the committed {Path(expected).name}: different recordings"]
    return []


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
    return base


def run_voice(items: Sequence[VoiceItem], voice_rag, config: dict, max_consecutive_errors: int | None = MAX_CONSECUTIVE_ERRORS,
              warmup: int = 0, on_turn=None) -> tuple[list[dict], list[dict]]:
    """Every item through the voice loop, scored. `warmup` turns (the first items again) run first and are not
    recorded; a warm-up turn with an error stops the run (VoiceUnavailable). `max_consecutive_errors` turns in a row
    with any error stop it too (0 or None: never)."""
    for n in range(warmup):
        item = items[n % len(items)]
        va = voice_rag.turn(item.audio, trace_id=f"{config['config_id']}-warmup-{n}")
        why = turn_error(va)
        if why:
            raise VoiceUnavailable(f"warm-up turn {n + 1} of {warmup} failed ({why}), so the run did not start")
    turns, spans = [], []
    streak = 0
    for item in items:
        va = voice_rag.turn(item.audio, trace_id=f"{config['config_id']}-{item.q['id']}")
        for s in va.spans:
            s["config_id"] = config["config_id"]
        turn = score_voice_turn(item, va, config)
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


def voice_verdict(summaries: Mapping[str, dict], run: str, readings: Mapping[str, str]) -> dict:
    """The voice lines of the prereg, read the owner's way (`readings`), over the three repeats.

    WER: under WER_MAX_PCT, strictly, as corpus WER (total errors over total reference words, all repeats) or the mean
    of per-question WERs (exact fractions). Latency: voice-to-voice p50 under V2V_P50_MAX_MS, strictly, nearest rank,
    pooled over the repeats or each repeat. Rerun: v1 against v0 within 2 questions per 100 on answer correctness and
    grounded-correct. Quality: judged against N1.1's bars only if the owner reads it so. Refuses (VerdictError) runs
    it cannot judge, and WER on audio the owner's reading does not accept."""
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
    for rep, x in s.items():
        if x.get("speak_mode") != readings["speak_mode"]:
            raise VerdictError(f"{run}-{rep}: speak_mode {x.get('speak_mode')!r}, the reading is {readings['speak_mode']!r}")
    sources = set().union(*(x.get("audio_sources", {}) for x in s.values()))
    qa = readings["question_audio"]
    if qa in ("recorded", "synthesised") and sources != {qa}:
        raise VerdictError(f"{run}: the WER bar is read on {qa} questions (owner reading), but the audio is {sorted(sources)}")
    wer_judged = sources == {"recorded"} if qa == "synthesised-then-recorded" else True

    errors = sum(x["wer_counts"]["errors"] for x in s.values())
    ref = sum(x["wer_counts"]["ref_words"] for x in s.values())
    per_q = [Fraction(e, r) for x in s.values() for e, r in x["wer_per_question"]]
    mean = sum(per_q, Fraction(0)) / len(per_q)
    corpus = Fraction(errors, ref)
    value = corpus if readings["wer_aggregate"] == "corpus" else mean
    wer = {"judged": wer_judged, "aggregate": readings["wer_aggregate"], "source": sorted(sources),
           "corpus_pct": float(corpus * 100), "mean_pct": float(mean * 100), "errors": errors, "ref_words": ref,
           "max_pct": WER_MAX_PCT, "pass": (value * 100 < WER_MAX_PCT) if wer_judged else None}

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

    lines = [latency["pass"], rerun_pass] + ([quality["pass"]] if quality["judged"] else [])
    prereg_pass = None if not wer_judged else bool(wer["pass"] and all(lines))
    return {"run": run, "readings": dict(readings), "reading": VERDICT_READING, "n_questions": n,
            "rubric_version": evaluate.RUBRIC_VERSION,
            "thresholds": {"v2v_p50_max_ms": V2V_P50_MAX_MS, "wer_max_pct": WER_MAX_PCT,
                           "rerun_max_diff_count": evaluate.RERUN_MAX_PP * n // 100},
            "runs": {rep: {"counts": {k: x["counts"][k] for k in ("correct", "grounded_correct")},
                           "wer_counts": x["wer_counts"], "voice_to_voice_p50_ms": per_rep[rep]} for rep, x in s.items()},
            "wer": wer, "latency": latency, "rerun": rerun, "rerun_pass": rerun_pass, "quality": quality,
            "prereg_pass": prereg_pass}


# ---------- CLI ----------


def _asr(kind: str, revision: str, device: str):
    if kind == "fake":
        from vrag.asr import FakeASR

        return FakeASR()
    from vrag.asr import ParakeetASR

    return ParakeetASR(revision=revision, device=device)


def _tts(kind: str, revision: str, device: str, voice: str):
    from vrag.tts import FakeTTS, KokoroTTS

    if kind == "fake":
        return FakeTTS()
    return KokoroTTS(revision=revision, device=device, voice=voice)


def _write_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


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
    try:
        man = make_audio(_spoken_set(args), _tts(args.tts, None, "cpu", TTS_VOICE), args.out)
    except VoiceSetError as exc:
        print(f"make-audio: refused: {exc}")
        return 1
    print(f"make-audio: {len(man['rows'])} files in {args.out} (synthesised, simulated={man['simulated']})")
    return 0


def _cmd_check_audio(args) -> int:
    if args.audio_dir is None or not Path(args.audio_dir).is_dir():
        print(f"check-audio: no question audio folder at {args.audio_dir!r}")
        return 1
    problems = check_audio(args.audio_dir, _spoken_set(args))
    if args.expect_manifest:
        problems += manifest_matches(args.audio_dir, args.expect_manifest)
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


def _cmd_record_manifest(args) -> int:
    rows = _spoken_set(args)
    try:
        man = write_recorded_manifest(args.audio_dir, rows, args.spoken)
    except VoiceSetError as exc:
        for p in str(exc).split("; ")[:120]:
            print(f"  - {p}")
        print("record-manifest: FAIL; nothing written. Fix or re-record the files above and run it again.")
        return 1
    problems = check_audio(args.audio_dir, rows)
    if problems:  # cannot happen after the checks above; kept as the last line of defence
        print("record-manifest: the written manifest does not check:", problems[:5])
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes((Path(args.audio_dir) / MANIFEST).read_bytes())
    total = sum(r["duration_s"] for r in man["rows"])
    print(f"record-manifest: OK, {len(man['rows'])} recordings, {total / 60:.1f} min of audio. Wrote "
          f"{Path(args.audio_dir) / MANIFEST} (goes into the private dataset) and {args.out} (commit this one; "
          "it holds checksums only, never audio)")
    return 0


def _cmd_reading_list(args) -> int:
    text = reading_list(_spoken_set(args))
    if args.write:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(f"reading-list: wrote {args.out}")
        return 0
    same = args.out.is_file() and args.out.read_text(encoding="utf-8") == text
    print(f"reading-list: {args.out} {'matches' if same else 'does NOT match'} the spoken set")
    return 0 if same else 1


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


def _cmd_speech_smoke(args) -> int:
    rec = None
    try:
        asr = _asr(args.asr, args.asr_revision, args.asr_device)
        tts = _tts(args.tts, args.tts_revision, args.tts_device, args.tts_voice)
    except Exception as exc:  # noqa: BLE001 - a load failure is this step's failure, recorded
        import traceback

        traceback.print_exc()
        rec = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "problems": [f"load: {type(exc).__name__}: {exc}"],
               "asr_model": None if args.asr == "fake" else ASR_MODEL, "asr_revision": args.asr_revision,
               "tts_model": None if args.tts == "fake" else TTS_MODEL, "tts_revision": args.tts_revision}
    if rec is None:
        rec = speech_smoke(asr, tts)
    _write_json(args.out, rec)
    for p in rec["problems"]:
        print(f"  - {p}")
    print(f"speech-smoke: {'OK' if rec['ok'] else 'FAIL'} (transcript {rec.get('transcript')!r}, WER {rec.get('wer')}); "
          f"wrote {args.out}", flush=True)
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
    questions = evaluate.load_questions(args.questions)
    try:
        spoken = load_spoken(args.spoken, questions)
        audio = load_audio_set(args.audio_dir, spoken)
    except (VoiceSetError, OSError) as exc:
        print(f"run: refused, the question audio does not check: {exc}")
        return 2
    asr = _asr(args.asr, args.asr_revision, args.asr_device)
    tts = _tts(args.tts, args.tts_revision, args.tts_device, args.tts_voice)
    vr = VoiceRAG(asr, None, tts, speak_mode=args.speak_mode)
    rag, config = evaluate._build(args)
    vr.rag = rag
    man, _ = _manifest(args.audio_dir)
    fake_speech = args.asr == "fake" or isinstance(tts, FakeTTS)
    config.update({
        "mode": "voice",
        "simulated": bool(config["simulated"] or fake_speech or man["simulated"]),
        "asr_model": getattr(asr, "name", None), "asr_revision": getattr(asr, "revision", None),
        "asr_precision": getattr(asr, "precision", None),
        "tts_model": getattr(tts, "name", None), "tts_revision": getattr(tts, "revision", None),
        "tts_voice": getattr(tts, "voice", None), "tts_precision": getattr(tts, "precision", None),
        "speak_mode": args.speak_mode, "repeat": args.repeat, "warmup": args.warmup, "stages": list(STAGES),
        "readings": dict(READINGS), "spoken_sha256": evaluate._sha256(args.spoken),
        "audio_manifest_sha256": manifest_sha256(args.audio_dir), "audio_simulated": man["simulated"],
        "audio_sources": dict(Counter(a["source"] for a in audio.values())),
        "created_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
    })
    writer = evaluate.RunWriter(args.out, config, root=args.root)
    try:
        turns, spans = run_voice(items_for(questions, spoken, audio), vr, config, args.max_consecutive_errors,
                                 warmup=args.warmup, on_turn=writer.add)
    except VoiceUnavailable as exc:
        writer.close()
        print(f"run stopped: {exc}. The turns so far are in {args.out}; no summary, so no verdict.", flush=True)
        return EXIT_DOWN
    summary = summarize_voice(turns, spans, config)
    paths = writer.finish(summary)
    lat = summary["latency_ms"]
    print(json.dumps({"n": summary["n_questions"], "wer": round(summary["wer"], 4), "label": summary["label"],
                      "simulated": summary["simulated"], "answer_correctness": summary["answer_correctness"],
                      "grounded_correct": summary["grounded_correct"],
                      "p50_ms": {k: lat[k]["p50"] for k in ("asr", "llm", "ttft", "ttfa", "voice_to_voice")},
                      **{k: summary[k] for k in FAILURE_COUNTS}}))
    print(f"wrote {', '.join(str(p) for p in paths.values())}")
    bad = failures(summary)
    if bad:
        print(f"FAILED: {bad}: an infrastructure or numerics failure, so no verdict (exit {EXIT_ERRORS})", flush=True)
        return EXIT_ERRORS
    return 0


def _cmd_verdict(args) -> int:
    summaries = {}
    for rep in REPEATS:
        path = args.raw / f"{args.run}-{rep}" / "summary.json"
        if path.is_file():
            summaries[rep] = json.loads(path.read_text(encoding="utf-8"))
    try:
        v = voice_verdict(summaries, args.run, READINGS)
    except VerdictError as exc:
        print(f"verdict: not computed: {exc}")
        return 1
    out = args.raw / f"{args.run}-prereg.json"
    _write_json(out, v)
    w, lat = v["wer"], v["latency"]
    print(f"WER ({w['aggregate']}, {', '.join(w['source'])}): corpus {w['corpus_pct']:.2f}%, mean {w['mean_pct']:.2f}% "
          f"(bar: under {WER_MAX_PCT}%: {'not judged' if not w['judged'] else 'pass' if w['pass'] else 'FAIL'})")
    print(f"voice-to-voice p50 ({lat['pooling']}): {lat['p50_ms']} ms, per repeat {lat['p50_ms_per_repeat']} "
          f"(bar: under {V2V_P50_MAX_MS} ms: {'pass' if lat['pass'] else 'FAIL'})")
    for k, d in v["rerun"].items():
        print(f"seeded rerun v1 vs v0 {k}: {d['diff']} apart ({'ok' if d['pass'] else 'FAIL'})")
    pp = v["prereg_pass"]
    print(f"prereg (voice lines): {'not judged' if pp is None else 'PASS' if pp else 'FAIL'} (published either way); "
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
        if name == "make-audio":
            p.add_argument("--tts", choices=("fake",), required=True,
                           help="the question synthesiser; it may not be the answer TTS (only the fake is built)")
            p.add_argument("--out", type=Path, required=True)
        else:
            p.add_argument("--audio-dir", type=Path)
            p.add_argument("--copy-manifest", type=Path, help="copy the checked manifest here (the run's record)")
            p.add_argument("--expect-manifest", type=Path,
                           help="the folder's manifest must be this committed one, byte for byte")
    rm = sub.add_parser("record-manifest", help="check the owner's recordings and write their checksum manifest")
    rm.add_argument("--audio-dir", type=Path, required=True, help="the folder of k8s-001.wav ... (outside the repo)")
    rm.add_argument("--questions", type=Path, default=REPO_ROOT / TEXT_REL)
    rm.add_argument("--spoken", type=Path, default=REPO_ROOT / SPOKEN_REL)
    rm.add_argument("--out", type=Path, default=REPO_ROOT / AUDIO_MANIFEST_REL, help="the committed copy")
    rl = sub.add_parser("reading-list", help="the recording kit's list of questions to read")
    rl.add_argument("--questions", type=Path, default=REPO_ROOT / TEXT_REL)
    rl.add_argument("--spoken", type=Path, default=REPO_ROOT / SPOKEN_REL)
    rl.add_argument("--out", type=Path, default=REPO_ROOT / READING_LIST_REL)
    rl.add_argument("--write", action="store_true")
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
    ss.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("run", help="one repeat of the voice loop over the question audio")
    evaluate.add_run_args(r, backends=("fake", "local"))
    speech_args(r)
    r.add_argument("--spoken", type=Path, required=True)
    r.add_argument("--audio-dir", type=Path, required=True)
    r.add_argument("--repeat", choices=REPEATS, default="v0")
    r.add_argument("--warmup", type=int, default=0, help="unrecorded turns before the run (the notebook uses 2)")
    r.add_argument("--speak-mode", default="after-check-pass", choices=("after-check-pass",))
    r.add_argument("--max-consecutive-errors", type=int, default=MAX_CONSECUTIVE_ERRORS)
    vd = sub.add_parser("verdict", help="write <RUN>-prereg.json from the three repeats")
    vd.add_argument("--raw", type=Path, required=True)
    vd.add_argument("--run", required=True)
    args = ap.parse_args(argv)
    return {"spoken": _cmd_spoken, "make-audio": _cmd_make_audio, "check-audio": _cmd_check_audio,
            "record-manifest": _cmd_record_manifest, "reading-list": _cmd_reading_list,
            "readings": _cmd_readings, "speech-smoke": _cmd_speech_smoke, "run": _cmd_run,
            "verdict": _cmd_verdict}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
