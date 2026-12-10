"""Check and land the N2.1 Kaggle results zip into results/raw/.

    python -m vrag.land_voice path/to/n21_results.zip [--check] [--expect-commit <40 hex> | --tag n21-measured-v1]

The zip is untrusted. It is read, never run: every member name, type and size is checked before anything is written,
the files are extracted into a fresh temporary folder that is deleted at the end, and nothing is overwritten. Hosted
output (D-2), model weights and audio are refused. Nothing is committed and no catalog row changes.

The contract (notebooks/kaggle/n21_voice_loop.ipynb writes it; vrag.voice_eval defines the files):

    results/raw/<RUN>-session.json          the session record: commit, readings, model_revisions, model_licences,
                                            failed_step (null, or one of STEPS) with error and error_tail, versions
    results/raw/<RUN>-pip-freeze.txt        the venv's packages (empty if it never existed)
    results/raw/<RUN>-backend-smoke.json    embed and rerank on the GPU (as N1.1)
    results/raw/<RUN>-speech-smoke.json     TTS into ASR on one sentence, at the pinned commits
    results/raw/<RUN>-llm-smoke.json        three questions through the engine (as N1.1)
    results/raw/<RUN>-audio-manifest.json   the loop's question audio, made by Piper in the session (D-22): ids, sha256
                                            and durations, every row synthesised by the pinned Piper voice; no audio
    results/raw/<RUN>-wer-heysquad.json     WER on HeySQuAD_human validation (judged) and LibriSpeech test-clean
    results/raw/<RUN>-wer-librispeech.json  (reported): ids and counts per row, aggregates, pins (vrag.wer_sets)
    results/raw/<RUN>-prereg.json           the voice verdict, recomputed here from the records, summaries and readings
    results/raw/<RUN>-vllm.log              the engine's log
    results/raw/<RUN>-v0|v1|v2/             config.json, turns.jsonl, spans.jsonl, summary.json (summary last: a
                                            stopped repeat has none and lands as incomplete)

A run with `failed_step` set lands as partial; a complete run needs every file above and three summaries.
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import hashlib
import json
import re
import stat
import subprocess
import sys
import tempfile
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from vrag import backends, voice_eval, wer_sets
from vrag.asr import ASR_LICENCE, ASR_MODEL, ASR_REVISION, word_errors
from vrag.evaluate import REPO_ROOT
from vrag.hosted import HOSTED_LABEL, hosted_requests
from vrag.land import (
    OTHER_WEIGHT_SUFFIXES,
    WEIGHT_SUFFIXES,
    Report,
    _json,
    _jsonl,
    _name_problems,
    check_secrets,
    check_text,
)
from vrag.llm import OPEN_WEIGHTS_LABEL, is_hosted_url
from vrag.tts import TTS_LICENCE, TTS_MODEL, TTS_REVISION
from vrag.tts_questions import (
    PIPER_LICENCE,
    PIPER_NAME,
    PIPER_PACKAGE,
    PIPER_VOICE,
    PIPER_VOICE_FILES,
    PIPER_VOICES_REPO,
    PIPER_VOICES_REVISION,
)
from vrag.voice import FALLBACK_TEXT, SPEAK_MODES, STAGES

NOTEBOOK = Path("notebooks/kaggle/n21_voice_loop.ipynb")
QUESTIONS_REL = voice_eval.TEXT_REL
SPOKEN_REL = voice_eval.SPOKEN_REL
PREREG_REL = "docs/prereg.md"
N_QUESTIONS = 100
STEPS = ("gpu-check", "clone", "owner-set", "install", "venv-check", "backend-smoke", "speech-smoke", "prereg",
         "question-audio", "snapshot", "verify-questions", "vllm-start", "llm-smoke", "eval-v0", "eval-v1", "eval-v2",
         "wer-heysquad", "wer-librispeech", "verdict")
# Pre-run review 3, major 1: the WER sets run after the loop and are soft. A failure or overrun of one is recorded in
# the session's `wer_failed` ({step: why}); it skips no later step and makes the run partial, not failed.
WER_STEPS = tuple(f"wer-{ws.short}" for ws in wer_sets.WER_SETS.values())
WER_SETS_REL = "src/vrag/wer_sets.py"
REPEATS = voice_eval.REPEATS
MODEL_REVISIONS = {**backends.MODEL_REVISIONS, ASR_MODEL: ASR_REVISION, TTS_MODEL: TTS_REVISION}
MODEL_LICENCES = {**backends.MODEL_LICENCES, ASR_MODEL: ASR_LICENCE, TTS_MODEL: TTS_LICENCE}
# What the session records of the question synthesiser and the WER sets (D-22): the notebook's cell 1 holds the same.
QUESTION_TTS_PINS = {"package": PIPER_PACKAGE, "licence": PIPER_LICENCE, "voices_repo": PIPER_VOICES_REPO,
                     "revision": PIPER_VOICES_REVISION, "voice": PIPER_VOICE, "files": dict(PIPER_VOICE_FILES)}
WER_SET_PINS = {name: {"repo_id": ws.repo_id, "revision": ws.revision, "split": ws.split, "n_rows": ws.n_rows,
                       "files": wer_sets.pins_for(ws), "licence": ws.licence, "judged": ws.judged}
                for name, ws in wer_sets.WER_SETS.items()}
LOOP_SYNTHESISER = {"model": PIPER_NAME, "revision": PIPER_VOICES_REVISION, "voice": PIPER_VOICE,
                    "package": PIPER_PACKAGE}
WER_FILES = {f"wer-{ws.short}.json": name for name, ws in wer_sets.WER_SETS.items()}
TOP_FILES = ("session.json", "pip-freeze.txt", "backend-smoke.json", "speech-smoke.json", "llm-smoke.json",
             "audio-manifest.json", *WER_FILES, "prereg.json", "vllm.log")
RUN_FILES = ("config.json", "summary.json", "turns.jsonl", "spans.jsonl")
COMPLETE_NEEDS = ("session.json", "backend-smoke.json", "speech-smoke.json", "llm-smoke.json", "audio-manifest.json",
                  *WER_FILES, "prereg.json")
AUDIO_SUFFIXES = (".wav", ".flac", ".mp3", ".ogg", ".opus", ".m4a", ".webm", ".aac")
MAX_MEMBER_BYTES = 32 * 1024 * 1024
MAX_TOTAL_BYTES = 64 * 1024 * 1024
MAX_MEMBERS = 64
RUN_ID = r"n21-\d{8}T\d{6}Z"
_NAME = re.compile(rf"^results/raw/({RUN_ID})-(?:(?:{'|'.join(re.escape(f) for f in TOP_FILES)})"
                   rf"|(?:{'|'.join(REPEATS)})/(?:{'|'.join(re.escape(f) for f in RUN_FILES)}))$")
_DIR = re.compile(rf"^(?:results/?|results/raw/?|results/raw/{RUN_ID}-(?:{'|'.join(REPEATS)})/?)$")
_HEX40 = re.compile(r"^[0-9a-f]{40}$")
NO_COMMIT_STEPS = ("gpu-check", "clone")  # a run that failed here has no clone, so no commit and no readings


@dataclass
class Landing:
    problems: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    status: str | None = None  # "complete" or "partial"; None when the zip was refused
    run: str | None = None
    incomplete: list[str] = field(default_factory=list)  # repeats stopped before their summary
    landed: list[Path] = field(default_factory=list)
    zip_sha256: str = ""
    files: dict[str, bytes] = field(default_factory=dict, repr=False)  # the checked files, for land()


def _git_show_at(repo: Path, commit: str, rel: str) -> bytes | None:
    """The file at the commit, or None; never the working tree."""
    try:
        out = subprocess.run(["git", "show", f"{commit}:{rel}"], cwd=repo, capture_output=True, check=False, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout if out.returncode == 0 else None


def wer_pins_at(repo: Path, commit: str) -> dict | None:
    """Pre-run review 3, minor 6: the dataset pins as the commit holds them (git show, never the working tree), so an
    edited checkout cannot change what the records are checked against. Read, never run: the module's literals are
    parsed. Returns {"FILE_SHA256", "SUSPECT_SHA256", "WER_SETS": {name: {field: value}}, "suspect_bytes"}, or None
    when the file, a pin or the suspect list cannot be read at the commit."""
    import ast

    src = _git_show_at(repo, commit, WER_SETS_REL)
    if src is None:
        return None
    try:
        tree = ast.parse(src.decode("utf-8"))
        consts, sets = {}, {}
        for node in tree.body:
            if not (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)):
                continue
            name, value = node.targets[0].id, node.value
            if name in ("FILE_SHA256", "SUSPECT_SHA256", "SUSPECT_REL"):
                consts[name] = ast.literal_eval(value)
            elif isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == "WerSet":
                kw = {k.arg: ast.literal_eval(k.value) for k in value.keywords}
                sets[kw["name"]] = kw
        if not (isinstance(consts.get("FILE_SHA256"), dict) and isinstance(consts.get("SUSPECT_SHA256"), str)
                and isinstance(consts.get("SUSPECT_REL"), str) and sets):
            return None
    except (SyntaxError, ValueError, UnicodeDecodeError, KeyError, TypeError):
        return None
    suspect = _git_show_at(repo, commit, consts["SUSPECT_REL"])
    if suspect is None:
        return None
    return {"FILE_SHA256": consts["FILE_SHA256"], "SUSPECT_SHA256": consts["SUSPECT_SHA256"], "WER_SETS": sets,
            "suspect_bytes": suspect}


def _git_show(repo: Path, commit: str | None, rel: str) -> bytes | None:
    if commit:
        try:
            out = subprocess.run(["git", "show", f"{commit}:{rel}"], cwd=repo, capture_output=True, check=False, timeout=60)
            if out.returncode == 0:
                return out.stdout
        except (OSError, subprocess.TimeoutExpired):
            pass
    try:
        return (Path(repo) / rel).read_bytes()
    except OSError:
        return None


# ---------- the members ----------


def inspect_members(zf: zipfile.ZipFile, rep: Report) -> tuple[list[zipfile.ZipInfo], set[str]]:
    infos = zf.infolist()
    if len(infos) > MAX_MEMBERS:
        rep.bad(f"zip: {len(infos)} members, at most {MAX_MEMBERS}")
    total = sum(i.file_size for i in infos)
    if total > MAX_TOTAL_BYTES:
        rep.bad(f"zip: {total} bytes uncompressed, at most {MAX_TOTAL_BYTES}")
    seen: set[str] = set()
    runs: set[str] = set()
    files = []
    for i in infos:
        name = i.filename
        bad = _name_problems(name)
        kind = stat.S_IFMT(i.external_attr >> 16)
        if kind == stat.S_IFLNK:
            bad.append(f"{name!r}: symlink")
        elif kind not in (0, stat.S_IFREG, stat.S_IFDIR):
            bad.append(f"{name!r}: special file (not a regular file or folder)")
        if i.flag_bits & 0x1:
            bad.append(f"{name!r}: encrypted member")
        low = name.lower()
        if low.endswith(WEIGHT_SUFFIXES + OTHER_WEIGHT_SUFFIXES):
            bad.append(f"{name!r}: model weights are never landed")
        if low.endswith(AUDIO_SUFFIXES):
            bad.append(f"{name!r}: audio is never landed (the manifest's sha256 values stand for it)")
        if "cache/hosted" in name:
            bad.append(f"{name!r}: hosted cache content (D-2)")
        if i.file_size > MAX_MEMBER_BYTES:
            bad.append(f"{name!r}: {i.file_size} bytes, at most {MAX_MEMBER_BYTES} per file")
        key = low.rstrip("/")
        if key in seen:
            bad.append(f"{name!r}: duplicate member")
        seen.add(key)
        if not bad:
            if name.endswith("/") or kind == stat.S_IFDIR:
                if not _DIR.match(name):
                    bad.append(f"{name!r}: unexpected folder")
            elif not (m := _NAME.match(name)):
                bad.append(f"{name!r}: unexpected layout (expected results/raw/n21-<run>-... files only)")
            else:
                files.append(i)
                runs.add(m.group(1))
        for b in bad:
            rep.bad(f"zip: {b}")
    if len(runs) > 1:
        rep.bad(f"zip: files from more than one run: {sorted(runs)}")
    return files, runs


def extract(zf: zipfile.ZipFile, infos: list[zipfile.ZipInfo], dest: Path, rep: Report) -> dict[str, Path]:
    out: dict[str, Path] = {}
    root = dest.resolve()
    for i in infos:
        rel = i.filename.removeprefix("results/raw/")
        target = (dest / rel).resolve()
        if not target.is_relative_to(root):
            rep.bad(f"zip: {i.filename!r}: resolves outside the extraction folder")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        written = 0
        with zf.open(i) as src, open(target, "xb") as dst:
            while chunk := src.read(1 << 20):
                written += len(chunk)
                if written > MAX_MEMBER_BYTES:
                    rep.bad(f"zip: {i.filename!r}: more than {MAX_MEMBER_BYTES} bytes when read")
                    break
                dst.write(chunk)
        out[rel] = target
    return out


def check_hosted(files: dict[str, Path], rep: Report) -> None:
    """No request to a hosted endpoint and no hosted label anywhere in the run (D-2)."""
    for rel, path in sorted(files.items()):
        text = path.read_text(encoding="utf-8", errors="replace")
        reqs = hosted_requests(text)
        if reqs:
            rep.bad(f"{rel}: names a hosted endpoint ({reqs[0]}); hosted output is never landed (D-2)")
        if HOSTED_LABEL in text:
            rep.bad(f"{rel}: carries the hosted label; hosted output is never landed (D-2)")


# ---------- the contract ----------


def check_session(s, run: str, readings: Mapping, expect_commit: str, prereg: bytes | None, rep: Report) -> None:
    w = f"{run}-session.json"
    if not isinstance(s, dict):
        rep.bad(f"{w}: not an object")
        return
    failed = s.get("failed_step")
    if failed is not None and failed not in STEPS:
        rep.bad(f"{w}: failed_step {failed!r} is not a notebook step ({', '.join(STEPS)})")
    if s.get("run") != run or s.get("provider") != "kaggle" or not isinstance(s.get("repo_tag"), str):
        rep.bad(f"{w}: run, provider or repo_tag is wrong")
    early = failed in NO_COMMIT_STEPS
    commit = s.get("commit")
    if not (commit is None and early) and commit != expect_commit:
        rep.bad(f"{w}: commit {commit!r}, expected {expect_commit}")
    got = s.get("readings")
    if not (got is None and early) and got != dict(readings):
        rep.bad(f"{w}: readings {got!r} are not the owner's readings {dict(readings)!r}")
    if s.get("model_revisions") != MODEL_REVISIONS:
        rep.bad(f"{w}: model_revisions differ from the pinned commits ({MODEL_REVISIONS})")
    if s.get("model_licences") != MODEL_LICENCES:
        rep.bad(f"{w}: model_licences differ from the DATA_CARD licences")
    if s.get("question_tts") != QUESTION_TTS_PINS:
        rep.bad(f"{w}: question_tts {s.get('question_tts')!r} is not the pinned Piper voice ({QUESTION_TTS_PINS})")
    if s.get("wer_sets") != WER_SET_PINS:
        rep.bad(f"{w}: wer_sets differ from the pinned datasets ({WER_SET_PINS})")
    sha = s.get("prereg_sha256")
    if sha is not None and prereg is not None and sha != hashlib.sha256(prereg).hexdigest():
        rep.bad(f"{w}: prereg_sha256 is not the sha256 of {PREREG_REL} at the commit")
    if failed is None and (sha is None or s.get("error") is not None):
        rep.bad(f"{w}: a run with no failed step needs prereg_sha256 and no error")
    if failed is not None and not s.get("error"):
        rep.bad(f"{w}: failed_step {failed!r} without an error")
    wf = s.get("wer_failed", {})
    if not (isinstance(wf, dict) and all(k in WER_STEPS and isinstance(v, str) and v for k, v in wf.items())):
        rep.bad(f"{w}: wer_failed {wf!r} must map WER steps ({', '.join(WER_STEPS)}) to why each failed")


def wer_failed_steps(session) -> set[str]:
    wf = session.get("wer_failed") if isinstance(session, dict) else None
    return set(wf) & set(WER_STEPS) if isinstance(wf, dict) else set()


def check_speech_smoke(rec, run: str, failed: str | None, rep: Report) -> None:
    w = f"{run}-speech-smoke.json"
    if not isinstance(rec, dict):
        rep.bad(f"{w}: not an object")
        return
    if rec.get("ok") is not True and failed != "speech-smoke":
        rep.bad(f"{w}: speech-smoke ok is {rec.get('ok')!r} but the session names no failed speech-smoke step")
    if rec.get("ok") is True and (rec.get("asr_revision") != ASR_REVISION or rec.get("tts_revision") != TTS_REVISION):
        rep.bad(f"{w}: speech-smoke ran at asr_revision {rec.get('asr_revision')!r}, tts_revision "
                f"{rec.get('tts_revision')!r}, not the pinned commits")


def check_manifest(man, run: str, spoken: list[dict], rep: Report) -> None:
    """The loop's question audio (D-22): one row per question, in order, each synthesised by the pinned Piper voice."""
    w = f"{run}-audio-manifest.json"
    if not isinstance(man, dict) or not isinstance(man.get("rows"), list) or not isinstance(man.get("simulated"), bool):
        rep.bad(f"{w}: the manifest needs rows and simulated")
        return
    for row in man["rows"]:
        for p in voice_eval.manifest_row_problems(row):
            rep.bad(f"{w}: manifest {p}")
        if isinstance(row, dict) and row.get("synthesiser") != LOOP_SYNTHESISER:
            rep.bad(f"{w}: manifest {row.get('id')}: synthesiser {row.get('synthesiser')!r} is not the pinned Piper "
                    f"voice {LOOP_SYNTHESISER} (D-22)")
    ids = [r.get("id") if isinstance(r, dict) else None for r in man["rows"]]
    if ids != [r["id"] for r in spoken]:
        rep.bad(f"{w}: the manifest's question ids are not the {len(spoken)} questions in order")
    if man["simulated"]:
        rep.bad(f"{w}: the manifest says simulated; a measured run's audio is not")


def check_repeat(rep_name: str, run: str, files: dict[str, Path], session: dict, questions: list[dict],
                 spoken: list[dict], expected: dict[str, bytes], rep: Report) -> tuple[dict | None, bool]:
    """(summary or None, complete). Checks the repeat's config, every turn's WER, the spans and the summary."""
    w = f"{run}-{rep_name}"
    missing = [f for f in ("config.json", "turns.jsonl", "spans.jsonl") if f"{w}/{f}" not in files]
    if missing:
        rep.bad(f"{w}: missing {', '.join(missing)}")
        return None, False
    has_summary = f"{w}/summary.json" in files
    config = _json(files[f"{w}/config.json"], rep, f"{w}/config.json")
    turns = _jsonl(files[f"{w}/turns.jsonl"], rep, f"{w}/turns.jsonl", cut_ok=not has_summary)
    spans = _jsonl(files[f"{w}/spans.jsonl"], rep, f"{w}/spans.jsonl", cut_ok=not has_summary)
    if not isinstance(config, dict) or turns is None or spans is None:
        return None, False
    c = f"{w}/config.json"
    for key, want in (("repeat", rep_name), ("simulated", False), ("backend", "local"), ("label", OPEN_WEIGHTS_LABEL),
                      ("asr_model", ASR_MODEL), ("asr_revision", ASR_REVISION), ("tts_model", TTS_MODEL),
                      ("tts_revision", TTS_REVISION), ("speak_mode", SPEAK_MODES[0]), ("audio_synthesiser", PIPER_NAME),
                      ("llm_revision", MODEL_REVISIONS[backends.LLM_MODEL]),
                      ("embed_revision", MODEL_REVISIONS[backends.EMBED_MODEL]),
                      ("rerank_revision", MODEL_REVISIONS[backends.RERANK_MODEL])):
        if config.get(key) != want:
            rep.bad(f"{c}: {key} is {config.get(key)!r}, expected {want!r}")
    if is_hosted_url(str(config.get("llm_base_url"))):
        rep.bad(f"{c}: llm_base_url {config.get('llm_base_url')!r} is hosted; the voice loop is self-run (D-2, D-3)")
    if config.get("readings") != session.get("readings"):
        rep.bad(f"{c}: readings differ from the session's")
    for key, rel in (("questions_sha256", QUESTIONS_REL), ("spoken_sha256", SPOKEN_REL),
                     ("audio_manifest_sha256", "audio-manifest.json")):
        data = expected.get(rel)
        if data is not None and config.get(key) != hashlib.sha256(data).hexdigest():
            rep.bad(f"{c}: {key} does not match {rel}")
    t = f"{w}/turns.jsonl"
    ids = [x.get("question_id") for x in turns]
    want = [q["id"] for q in questions]
    if (has_summary and ids != want) or (not has_summary and ids != want[:len(ids)]):
        rep.bad(f"{t}: the question ids are not the question set's, in order")
        return None, False
    by_id = {r["id"]: r for r in spoken}
    for x in turns:
        qid = x["question_id"]
        if x.get("spoken") != by_id[qid]["spoken"] or not isinstance(x.get("transcript"), str):
            rep.bad(f"{t}: {qid}: the spoken form or the transcript is wrong")
            continue
        counts = word_errors(x["spoken"], x["transcript"])
        if x.get("wer_counts") != counts or x.get("wer") != counts["errors"] / counts["ref_words"]:
            rep.bad(f"{t}: {qid}: wer {x.get('wer')!r} is not the WER of its transcript against its spoken form")
        if x.get("label") != OPEN_WEIGHTS_LABEL or x.get("config_id") != config.get("config_id"):
            rep.bad(f"{t}: {qid}: label or config_id differs from the config")
        for p in fallback_problems(x):
            rep.bad(f"{t}: {qid}: {p}")
    traces = {x.get("trace_id") for x in turns}
    for n, sp in enumerate(spans, start=1):
        if sp.get("stage") not in STAGES:
            rep.bad(f"{w}/spans.jsonl: line {n}: stage {sp.get('stage')!r} is not one of {STAGES}")
        elif sp.get("trace_id") not in traces:
            rep.bad(f"{w}/spans.jsonl: line {n}: trace_id {sp.get('trace_id')!r} is not a turn's")
    if not has_summary:
        return None, False
    summary = _json(files[f"{w}/summary.json"], rep, f"{w}/summary.json")
    if not isinstance(summary, dict):
        return None, False
    try:
        again = voice_eval.summarize_voice(turns, spans, config)
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
        rep.bad(f"{w}/summary.json: cannot be recomputed from the turns: {exc!r}")
        return None, False
    for k in sorted(set(again) | set(summary)):
        if summary.get(k) != again.get(k):
            rep.bad(f"{w}/summary.json: summary field {k!r} differs from the one recomputed from the turns and spans")
    bad = voice_eval.failures(summary)
    if bad and session.get("failed_step") != f"eval-{rep_name}":
        rep.bad(f"{w}/summary.json: failure counts {bad} but the session names no failed eval-{rep_name}")
    return summary, True


def fallback_problems(turn: Mapping) -> list[str]:
    """D-20: an answer that failed the citation check is never spoken. Such a turn says FALLBACK_TEXT, is marked
    `fallback`, and scores nothing correct; a turn that passed is not a fallback. Turns where no answer reached the
    check's verdict (an ASR or LLM error) are skipped."""
    if turn.get("asr_error") or turn.get("error"):
        return []
    out = []
    passed, fb = turn.get("citation_check_ok") is True, turn.get("fallback") is True
    if not passed and not fb:
        out.append("the answer failed the citation check but was spoken (no fallback, D-20)")
    if fb and passed:
        out.append("a fallback on an answer that passed the citation check")
    if fb and turn.get("spoken_text") != FALLBACK_TEXT:
        out.append(f"a fallback turn's spoken text {turn.get('spoken_text')!r} is not the fixed fallback line")
    if fb and any(turn.get(k) for k in ("correct", "grounded_correct", "evidence_match", "citation_ok")):
        out.append("a fallback turn is scored as correct; it must score as failed (D-20)")
    return out


def check_wer_record(rec, rel: str, name: str, failed: str | None, file_pins, rep: Report,
                     wer_failed: frozenset | set = frozenset()) -> dict | None:
    """A WER-set record: its shape, pins and arithmetic always; a record with ASR errors or stopped early (a
    checkpoint) only with the session naming its step as failed, in failed_step or wer_failed. Returns the record when
    it is well formed."""
    ws = wer_sets.WER_SETS[name]
    problems = wer_sets.record_problems(rec, ws, complete=False, file_pins=file_pins)
    for p in problems:
        rep.bad(f"{rel}: {p}")
    if problems:
        return None
    step = f"wer-{ws.short}"
    bad = rec.get("n_asr_errors") or rec.get("stopped") or len(rec["rows"]) != ws.n_rows
    if bad and failed != step and step not in wer_failed:
        rep.bad(f"{rel}: {rec.get('n_asr_errors')} ASR errors, stopped {rec.get('stopped')!r}, {len(rec['rows'])} of "
                f"{ws.n_rows} rows, but the session names no failed {step}")
    return rec


def check(zip_path: Path, repo: Path = REPO_ROOT, readings: Mapping | None = None,
          expect_commit: str | None = None, file_pins: Mapping[str, str] | None = None) -> Landing:
    """Check the zip against the contract. `readings`: the owner's readings the run must carry (default: the module's);
    `expect_commit`: the commit the run must have cloned (the notebook's tag in `repo` when not given); `file_pins`:
    the dataset files' sha256 values, which must be the commit's (default: the commit's, read by wer_pins_at)."""
    from vrag.voice_prereg import READINGS

    readings = dict(READINGS if readings is None else readings)
    res, rep = Landing(), Report()
    repo = Path(repo)
    if expect_commit is None:
        expect_commit = tag_commit(repo, notebook_tag(repo))
    if not expect_commit or not _HEX40.match(expect_commit):
        res.problems = [f"expected: {expect_commit!r} is not a 40-hex git sha (pass --expect-commit or cut the tag)"]
        return res
    try:
        res.zip_sha256 = hashlib.sha256(Path(zip_path).read_bytes()).hexdigest()
        zf = zipfile.ZipFile(zip_path)
    except (OSError, zipfile.BadZipFile) as exc:
        res.problems = [f"zip: cannot be opened: {exc}"]
        return res
    pins = wer_pins_at(repo, expect_commit)
    if pins is None:
        res.problems = [f"expected: {WER_SETS_REL} or its suspect list cannot be read at {expect_commit[:12]} in {repo}"]
        return res
    if file_pins is not None and dict(file_pins) != pins["FILE_SHA256"]:
        res.problems = [f"expected: the file_pins given differ from the commit's {WER_SETS_REL} at {expect_commit[:12]}"]
        return res
    for name, ws in wer_sets.WER_SETS.items():
        theirs = pins["WER_SETS"].get(name)
        ours = {k: v for k, v in dataclasses.asdict(ws).items() if theirs is not None and k in theirs}
        if theirs is None or ours != {k: (tuple(v) if isinstance(v, list) else v) for k, v in theirs.items()}:
            res.problems = [(f"expected: the WER set {name} in this checkout differs from the commit's {WER_SETS_REL} "
                             f"at {expect_commit[:12]}; land from the code the run cloned")]
            return res
    file_pins = pins["FILE_SHA256"]
    try:
        suspect = wer_sets.load_suspect(pins["suspect_bytes"], sha256=pins["SUSPECT_SHA256"])
    except wer_sets.WerSetError as exc:
        res.problems = [f"expected: the suspect list at {expect_commit[:12]} cannot be read: {exc}"]
        return res
    expected = {rel: _git_show(repo, expect_commit, rel) for rel in (QUESTIONS_REL, SPOKEN_REL, PREREG_REL)}
    try:
        from vrag.evaluate import load_questions

        with tempfile.TemporaryDirectory(prefix="vrag-land-voice-") as tmp:
            qpath, spath = Path(tmp) / "q.jsonl", Path(tmp) / "s.jsonl"
            qpath.write_bytes(expected[QUESTIONS_REL] or b"")
            spath.write_bytes(expected[SPOKEN_REL] or b"")
            questions = load_questions(qpath)
            spoken = voice_eval.load_spoken(spath, questions)
    except (ValueError, OSError, KeyError) as exc:
        res.problems = [f"expected: the question set or spoken set at {expect_commit[:12]} cannot be read: {exc}"]
        return res
    if expected[PREREG_REL] is None:
        rep.notes.append(f"{PREREG_REL} is not readable in {repo}; prereg_sha256 not compared")
    with zf, tempfile.TemporaryDirectory(prefix="vrag-land-voice-") as tmp:
        infos, runs = inspect_members(zf, rep)
        if rep.problems or not runs:
            if not runs and not rep.problems:
                rep.bad("zip: no results/raw/n21-<run>- files")
            res.problems, res.notes = rep.problems, rep.notes
            return res
        run = next(iter(runs))
        res.run = run
        files = extract(zf, infos, Path(tmp), rep)
        check_text(files, rep)
        if rep.problems:
            res.problems = rep.problems
            return res
        check_secrets(files, rep)
        check_hosted(files, rep)
        if f"{run}-session.json" not in files:
            rep.bad(f"{run}-session.json: missing; every run writes it")
            res.problems = rep.problems
            return res
        session = _json(files[f"{run}-session.json"], rep, f"{run}-session.json")
        check_session(session, run, readings, expect_commit, expected[PREREG_REL], rep)
        if not isinstance(session, dict):
            res.problems = rep.problems
            return res
        failed = session.get("failed_step")
        wer_failed = wer_failed_steps(session)
        if f"{run}-audio-manifest.json" in files:
            expected["audio-manifest.json"] = files[f"{run}-audio-manifest.json"].read_bytes()
            check_manifest(_json(files[f"{run}-audio-manifest.json"], rep, "audio-manifest.json"), run, spoken, rep)
        records = {}
        for fname, name in WER_FILES.items():
            rel = f"{run}-{fname}"
            if rel in files:
                got = check_wer_record(_json(files[rel], rep, fname), rel, name, failed, file_pins, rep, wer_failed)
                if got is not None:
                    records[name] = got
        if f"{run}-speech-smoke.json" in files:
            check_speech_smoke(_json(files[f"{run}-speech-smoke.json"], rep, "speech-smoke.json"), run, failed, rep)
        summaries = {}
        for rep_name in REPEATS:
            if not any(k.startswith(f"{run}-{rep_name}/") for k in files):
                continue
            summary, complete = check_repeat(rep_name, run, files, session, questions, spoken, expected, rep)
            if summary is not None:
                summaries[rep_name] = summary
            elif not complete and f"{run}-{rep_name}/summary.json" not in files:
                res.incomplete.append(rep_name)
        if f"{run}-prereg.json" in files:
            got = _json(files[f"{run}-prereg.json"], rep, "prereg.json")
            try:
                again = voice_eval.voice_verdict(summaries, run, session.get("readings") or {}, records,
                                                 file_pins=file_pins, suspect=suspect,
                                                 suspect_sha256=pins["SUSPECT_SHA256"])
            except voice_eval.VerdictError as exc:
                rep.bad(f"{run}-prereg.json: present, but no verdict can be computed from the summaries: {exc}")
            else:
                if got != json.loads(json.dumps(again)):
                    rep.bad(f"{run}-prereg.json: differs from the verdict recomputed from the summaries and readings")
        if failed is None:
            # A WER set named in wer_failed may have no record; the verdict then judges no WER, and a run that
            # stopped there may have no prereg.json either. Everything else is still needed.
            excused = {f for f, name in WER_FILES.items() if f"wer-{wer_sets.WER_SETS[name].short}" in wer_failed}
            if wer_failed:
                excused.add("prereg.json")
            for f in COMPLETE_NEEDS:
                if f not in excused and f"{run}-{f}" not in files:
                    rep.bad(f"{run}-{f}: missing, and the session names no failed step")
            for rep_name in REPEATS:
                if rep_name not in summaries:
                    rep.bad(f"{run}-{rep_name}: no summary, and the session names no failed step")
        res.problems, res.notes = rep.problems, rep.notes
        if not res.problems:
            res.status = "complete" if failed is None and not wer_failed else "partial"
        res.files = {k: v.read_bytes() for k, v in files.items()} if not res.problems else {}
    return res


def notebook_tag(repo: Path) -> str | None:
    try:
        nb = json.loads((Path(repo) / NOTEBOOK).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    for cell in nb.get("cells", []):
        m = re.search(r'^REPO_TAG\s*=\s*"([^"]+)"', "".join(cell.get("source", [])), re.MULTILINE)
        if m:
            return m.group(1)
    return None


def tag_commit(repo: Path, tag: str | None) -> str | None:
    if not tag:
        return None
    try:
        out = subprocess.run(["git", "rev-parse", "--verify", "-q", f"refs/tags/{tag}^{{commit}}"], cwd=repo,
                             capture_output=True, text=True, check=False, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() or None


def land(zip_path: Path, repo: Path = REPO_ROOT, readings: Mapping | None = None, expect_commit: str | None = None,
         check_only: bool = False, file_pins: Mapping[str, str] | None = None) -> Landing:
    """Check, then copy the run into <repo>/results/raw/ with a <RUN>-landing.json record. Never overwrites."""
    res = check(zip_path, repo, readings=readings, expect_commit=expect_commit, file_pins=file_pins)
    files = res.files
    if res.problems or check_only:
        return res
    raw = Path(repo) / "results" / "raw"
    targets = {rel: raw / rel for rel in files}
    record_path = raw / f"{res.run}-landing.json"
    clash = [str(p) for p in [*targets.values(), record_path] if p.exists()]
    if clash or any((raw / f"{res.run}-{r}").exists() for r in REPEATS if f"{res.run}-{r}/config.json" in files):
        res.problems.append(f"already landed: {clash[0] if clash else res.run}; nothing is overwritten")
        res.status = None
        return res
    for rel, data in sorted(files.items()):
        targets[rel].parent.mkdir(parents=True, exist_ok=True)
        with open(targets[rel], "xb") as f:
            f.write(data)
        res.landed.append(targets[rel])
    record = {"run": res.run, "status": res.status, "zip_sha256": res.zip_sha256, "incomplete": res.incomplete,
              "files": sorted(files), "notes": res.notes,
              "landed_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds")}
    record_path.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    res.landed.append(record_path)
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("zip", type=Path)
    ap.add_argument("--check", action="store_true", help="check only; write nothing")
    ap.add_argument("--expect-commit", help="the commit the run must have cloned (default: the notebook's tag)")
    ap.add_argument("--tag", help="the tag whose commit the run must have cloned")
    ap.add_argument("--repo", type=Path, default=REPO_ROOT)
    args = ap.parse_args(argv)
    commit = args.expect_commit or (tag_commit(args.repo, args.tag) if args.tag else None)
    res = land(args.zip, args.repo, expect_commit=commit, check_only=args.check)
    for p in res.problems:
        print(f"  - {p}")
    for n in res.notes:
        print(f"  note: {n}")
    if res.problems:
        print(f"land_voice: REFUSED ({len(res.problems)} problems); nothing was written")
        return 1
    what = "checked" if args.check else f"landed {len(res.landed)} files"
    print(f"land_voice: {res.run} {res.status}{' (incomplete: ' + ', '.join(res.incomplete) + ')' if res.incomplete else ''}"
          f"; {what}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
