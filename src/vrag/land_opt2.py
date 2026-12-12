"""Check and land the N3.2 Kaggle results zip into results/raw/ (N3.1's checks, vrag.land_opt, plus N3.2's).

    python -m vrag.land_opt2 path/to/n32_results.zip [--check] [--expect-commit <40 hex> | --tag n32-measured-v1]

The zip is untrusted. It is read, never run: every member name, type and size is checked before anything is written,
the files are extracted into a fresh temporary folder that is deleted at the end, and nothing is overwritten. Hosted
output (D-2), model weights and audio are refused. Nothing is committed and no catalog row changes.

The contract is N3.1's (notebooks/kaggle/n31_optimisations.ipynb; vrag.land_opt) with N3.2's additions
(notebooks/kaggle/n32_optimisations_same_audio.ipynb; D-36):

    results/raw/<RUN>-session.json        readings {n32, n31, voice}: the owner's N3.2 readings and the two it runs on
    results/raw/<RUN>-seed-check.json     two fresh loads of Piper with the fixed seed said the first questions the same
    results/raw/<RUN>-audio-manifest.json the question audio, made once with the fixed seed (recorded as `seed`)
    results/raw/<RUN>-verdict.json        the N3.2 verdict (vrag.n32), recomputed here from the summaries, the turns,
                                          the manifest and the readings
    every turn                            `question_audio_sha256`, the sha256 of the question audio it heard
"""
from __future__ import annotations

import argparse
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

from vrag import backends, n32, n32_prereg, optim, optim_prereg, voice_eval, voice_prereg
from vrag.asr import ASR_MODEL, ASR_REVISION, word_errors
from vrag.evaluate import REPO_ROOT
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
from vrag.land_voice import (
    MODEL_LICENCES,
    MODEL_REVISIONS,
    QUESTION_TTS_PINS,
    check_hosted,
    check_manifest,
    check_speech_smoke,
    extract,
    fallback_problems,
)
from vrag.llm import OPEN_WEIGHTS_LABEL, is_hosted_url
from vrag.tts import TTS_MODEL, TTS_REVISION
from vrag.tts_questions import AUDIO_SEED, PIPER_NAME, SEED_CHECK_N
from vrag.voice import FALLBACK_TEXT, STAGES

NOTEBOOK = Path("notebooks/kaggle/n32_optimisations_same_audio.ipynb")
QUESTIONS_REL = voice_eval.TEXT_REL
SPOKEN_REL = voice_eval.SPOKEN_REL
PREREG_REL = "docs/prereg.md"
REPEATS = voice_eval.REPEATS
GROUPS = tuple(optim.ENGINE_GROUPS)
SETUP_STEPS = ("gpu-check", "clone", "owner-set", "install", "venv-check", "backend-smoke", "speech-smoke", "prereg",
               "seed-check", "question-audio", "seed-match", "snapshot", "verify-questions")
GROUP_STEPS = tuple(s for g, names in optim.ENGINE_GROUPS.items()
                    for s in (f"vllm-start-{g}", f"llm-smoke-{g}", *(f"eval-{n}-{r}" for n in names for r in REPEATS)))
STEPS = (*SETUP_STEPS, *GROUP_STEPS, "verdict")
STEP_GROUP = {s: g for g, names in optim.ENGINE_GROUPS.items()
              for s in (f"vllm-start-{g}", f"llm-smoke-{g}", *(f"eval-{n}-{r}" for n in names for r in REPEATS))}
NO_COMMIT_STEPS = ("gpu-check", "clone")
SERVE_ARGS = {g: optim.serve_args(optim.CONFIGS[names[0]]) for g, names in optim.ENGINE_GROUPS.items()}
SERVE_ENV = {g: optim.serve_env(optim.CONFIGS[names[0]]) for g, names in optim.ENGINE_GROUPS.items()}
TOP_FILES = ("session.json", "pip-freeze.txt", "backend-smoke.json", "speech-smoke.json", "audio-manifest.json",
             "seed-check.json", "verdict.json", *(f"llm-smoke-{g}.json" for g in GROUPS), *(f"vllm-{g}.log" for g in GROUPS))
COMPLETE_NEEDS = ("session.json", "backend-smoke.json", "speech-smoke.json", "audio-manifest.json", "seed-check.json",
                  "verdict.json",
                  *(f"llm-smoke-{g}.json" for g in GROUPS))
RUN_FILES = ("config.json", "summary.json", "turns.jsonl", "spans.jsonl", "engine.json")
# What each repeat's config.json must say (the value a key must have is in `config_wants`); one test case per key.
CONFIG_KEYS = ("repeat", "simulated", "backend", "label", "asr_model", "asr_revision", "tts_model", "tts_revision",
               "audio_synthesiser", "llm_revision", "embed_revision", "rerank_revision", "readings", "n31_readings",
               "opt_config", "opt_flags", "speak_mode", "max_tokens", "k_search", "k_final", "rerank_candidates",
               "rerank_batch", "system_prompt_sha256", "serve_args", "prefix_caching", "spec_decode", "record_audio_sha")
AUDIO_SUFFIXES = (".wav", ".flac", ".mp3", ".ogg", ".opus", ".m4a", ".webm", ".aac")
MAX_MEMBER_BYTES = 32 * 1024 * 1024
MAX_TOTAL_BYTES = 96 * 1024 * 1024
MAX_MEMBERS = 200
RUN_ID = r"n32-\d{8}T\d{6}Z"
_DIRS = "|".join(re.escape(f"{n}-{r}") for n in optim.CONFIGS for r in REPEATS)
_NAME = re.compile(rf"^results/raw/({RUN_ID})-(?:(?:{'|'.join(re.escape(f) for f in TOP_FILES)})"
                   rf"|(?:{_DIRS})/(?:{'|'.join(re.escape(f) for f in RUN_FILES)}))$")
_DIR = re.compile(rf"^(?:results/?|results/raw/?|results/raw/{RUN_ID}-(?:{_DIRS})/?)$")
_HEX40 = re.compile(r"^[0-9a-f]{40}$")


@dataclass
class Landing:
    problems: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    status: str | None = None  # "complete" or "partial"; None when the zip was refused
    run: str | None = None
    incomplete: list[str] = field(default_factory=list)  # <config>-<repeat> stopped before its summary
    landed: list[Path] = field(default_factory=list)
    zip_sha256: str = ""
    files: dict[str, bytes] = field(default_factory=dict, repr=False)


def _git_show(repo: Path, commit: str, rel: str) -> bytes | None:
    """The file at the commit, never the working tree; None when it cannot be read there."""
    try:
        out = subprocess.run(["git", "show", f"{commit}:{rel}"], cwd=repo, capture_output=True, check=False, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout if out.returncode == 0 else None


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
                if re.match(rf"^results/raw/({RUN_ID})-", name):
                    runs.add(re.match(rf"^results/raw/({RUN_ID})-", name).group(1))
                bad.append(f"{name!r}: unexpected layout (expected results/raw/n32-<run>-... files only)")
            else:
                files.append(i)
                runs.add(m.group(1))
        for b in bad:
            rep.bad(f"zip: {b}")
    if len(runs) > 1:
        rep.bad(f"zip: files from more than one run: {sorted(runs)}")
    return files, runs


# ---------- the session ----------


def group_failed(session) -> dict:
    gf = session.get("group_failed") if isinstance(session, dict) else None
    return gf if isinstance(gf, dict) else {}


def check_session(s, run: str, readings: Mapping, expect_commit: str, prereg: bytes | None, rep: Report) -> None:
    w = f"{run}-session.json"
    if not isinstance(s, dict):
        rep.bad(f"{w}: not an object")
        return
    failed = s.get("failed_step")
    if failed is not None and failed not in (*SETUP_STEPS, "verdict"):
        rep.bad(f"{w}: failed_step {failed!r} is not a setup step or the verdict ({', '.join(SETUP_STEPS)}, verdict)")
    if s.get("run") != run or not isinstance(s.get("repo_tag"), str):
        rep.bad(f"{w}: run or repo_tag is wrong")
    if s.get("provider") != "kaggle":
        rep.bad(f"{w}: provider {s.get('provider')!r} must be kaggle")
    early = failed in NO_COMMIT_STEPS
    commit = s.get("commit")
    if not (commit is None and early) and commit != expect_commit:
        rep.bad(f"{w}: commit {commit!r}, expected {expect_commit}")
    want = {"n32": dict(readings), "n31": dict(optim_prereg.READINGS), "voice": dict(voice_prereg.READINGS)}
    got = s.get("readings")
    if not (got is None and early) and got != want:
        rep.bad(f"{w}: readings {got!r} are not the owner's readings {want!r}")
    for key, value in (("model_revisions", MODEL_REVISIONS), ("model_licences", MODEL_LICENCES),
                       ("question_tts", QUESTION_TTS_PINS), ("serve_args", SERVE_ARGS), ("serve_env", SERVE_ENV),
                       ("engine_groups", {g: list(v) for g, v in optim.ENGINE_GROUPS.items()}),
                       ("repeats", list(REPEATS)), ("warmup", 2)):
        if s.get(key) != value:
            rep.bad(f"{w}: {key} {s.get(key)!r} is not the code's ({value!r})")
    sha = s.get("prereg_sha256")
    if sha is not None and prereg is not None and sha != hashlib.sha256(prereg).hexdigest():
        rep.bad(f"{w}: prereg_sha256 is not the sha256 of {PREREG_REL} at the commit")
    if failed is None and (sha is None or s.get("error") is not None):
        rep.bad(f"{w}: a run with no failed step needs prereg_sha256 and no error")
    if failed is not None and not s.get("error"):
        rep.bad(f"{w}: failed_step {failed!r} without an error")
    gf = s.get("group_failed", {})
    if not (isinstance(gf, dict) and all(k in GROUP_STEPS and isinstance(v, str) and v for k, v in gf.items())):
        rep.bad(f"{w}: group_failed {gf!r} must map engine-group steps to why each failed")


# ---------- each repeat ----------


def config_wants(name: str, rep_name: str, session: dict) -> dict:
    cfg = optim.CONFIGS[name]
    readings = session.get("readings") or {}
    return {"repeat": rep_name, "simulated": False, "backend": "local", "label": OPEN_WEIGHTS_LABEL,
            "asr_model": ASR_MODEL, "asr_revision": ASR_REVISION, "tts_model": TTS_MODEL, "tts_revision": TTS_REVISION,
            "audio_synthesiser": PIPER_NAME, "llm_revision": MODEL_REVISIONS[backends.LLM_MODEL],
            "embed_revision": MODEL_REVISIONS[backends.EMBED_MODEL],
            "rerank_revision": MODEL_REVISIONS[backends.RERANK_MODEL], "readings": readings.get("voice"),
            "n31_readings": readings.get("n31"), "opt_config": name, "opt_flags": list(cfg.flags),
            "speak_mode": cfg.speak_mode, "max_tokens": cfg.max_tokens, "k_search": cfg.k_search, "k_final": cfg.k_final,
            "rerank_candidates": cfg.rerank_candidates, "rerank_batch": cfg.rerank_batch,
            "system_prompt_sha256": optim.prompt_sha256(cfg.prompt), "serve_args": optim.serve_args(cfg),
            "prefix_caching": cfg.prefix_caching, "spec_decode": cfg.spec_decode, "record_audio_sha": True}


def opt_fallback_problems(turn: Mapping, per_sentence: bool) -> list[str]:
    """D-20 for the after-check configurations (vrag.land_voice.fallback_problems), and D-27 for per-sentence ones: a
    failed answer may have had its passing claims said first, then the fixed line; the turn still scores as failed, and
    `partial_spoken` says whether anything came before the line."""
    if turn.get("asr_error") or turn.get("error"):
        return []
    partial = turn.get("partial_spoken")
    if not per_sentence:
        out = fallback_problems(turn)
        if partial is not False:
            out.append(f"partial_spoken {partial!r} on a configuration that speaks only after the check")
        return out
    out = []
    passed, fb, said = turn.get("citation_check_ok") is True, turn.get("fallback") is True, turn.get("spoken_text")
    if not passed and not fb:
        out.append("the answer failed the citation check but was spoken (no fallback, D-20)")
    if fb and passed:
        out.append("a fallback on an answer that passed the citation check")
    if fb and not (isinstance(said, str) and said.endswith(FALLBACK_TEXT)):
        out.append(f"a fallback turn's spoken text {said!r} does not end with the fixed fallback line")
    if fb and any(turn.get(k) for k in ("correct", "grounded_correct", "evidence_match", "citation_ok")):
        out.append("a fallback turn is scored as correct; it must score as failed (D-20)")
    if partial is not (fb and said != FALLBACK_TEXT):
        out.append(f"partial_spoken {partial!r} does not match what was said before the fallback line")
    return out


def search_problems(turn: Mapping, name: str) -> list[str]:
    """The 20 search ids and their rerank scores must fit the configuration: the final passages come from the reranked
    candidates, at most k_final of them, and exactly the first `rerank_candidates` are scored."""
    if turn.get("asr_error"):
        return []
    cfg = optim.CONFIGS[name]
    ids, scores, final = turn.get("search_ids"), turn.get("rerank_scores"), turn.get("retrieved_ids")
    if not (isinstance(ids, list) and ids and all(isinstance(x, str) for x in ids) and len(set(ids)) == len(ids)
            and len(ids) <= cfg.k_search):
        return [f"search_ids must be 1 to {cfg.k_search} distinct ids"]
    out = []
    pool = len(ids) if cfg.rerank_candidates is None else min(cfg.rerank_candidates, len(ids))
    if not (isinstance(scores, list) and len(scores) == len(ids)):
        out.append(f"rerank_scores has {len(scores) if isinstance(scores, list) else scores!r} entries, search_ids "
                   f"{len(ids)}")
    elif [x is not None for x in scores] != [True] * pool + [False] * (len(ids) - pool):
        out.append(f"rerank_scores must score exactly the first {pool} candidates")
    if not (isinstance(final, list) and len(final) <= cfg.k_final and set(final) <= set(ids[:pool])):
        out.append(f"retrieved_ids must be at most {cfg.k_final} of the first {pool} search candidates")
    return out


def engine_problems(rec) -> list[str]:
    if not isinstance(rec, dict) or set(rec) != {"counters", "why"}:
        return ["engine.json must be {counters, why}"]
    c, why = rec["counters"], rec["why"]
    if c is None:
        return [] if isinstance(why, str) and why else ["engine.json: null counters need a why"]
    if not (isinstance(c, dict) and set(c) == set(optim.ENGINE_COUNTERS)
            and all(v is None or (isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0) for v in c.values())):
        return [f"engine.json: counters must be {list(optim.ENGINE_COUNTERS)}, each a count of 0 or more, or null"]
    return []


def check_repeat(name: str, rep_name: str, run: str, files: dict[str, Path], session: dict, questions: list[dict],
                 spoken: list[dict], expected: dict[str, bytes], rep: Report) -> tuple[dict | None, bool]:
    """(summary or None, complete)."""
    w = f"{run}-{name}-{rep_name}"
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
    wants = config_wants(name, rep_name, session)
    for key in CONFIG_KEYS:
        if config.get(key) != wants[key]:
            rep.bad(f"{c}: {key} is {config.get(key)!r}, expected {wants[key]!r}")
    if is_hosted_url(str(config.get("llm_base_url"))):
        rep.bad(f"{c}: llm_base_url {config.get('llm_base_url')!r} is hosted; the voice loop is self-run (D-2, D-3)")
    for key, rel in (("questions_sha256", QUESTIONS_REL), ("spoken_sha256", SPOKEN_REL),
                     ("audio_manifest_sha256", "audio-manifest.json")):
        data = expected.get(rel)
        if data is not None and config.get(key) != hashlib.sha256(data).hexdigest():
            rep.bad(f"{c}: {key} does not match {rel}")
    t = f"{w}/turns.jsonl"
    ids, want = [x.get("question_id") for x in turns], [q["id"] for q in questions]
    if (has_summary and ids != want) or (not has_summary and ids != want[:len(ids)]):
        rep.bad(f"{t}: the question ids are not the question set's, in order")
        return None, False
    by_id = {r["id"]: r for r in spoken}
    per_sentence = optim.CONFIGS[name].speak_mode == "per-sentence-pass"
    for x in turns:
        qid = x["question_id"]
        if x.get("spoken") != by_id[qid]["spoken"] or not isinstance(x.get("transcript"), str):
            rep.bad(f"{t}: {qid}: the spoken form or the transcript is wrong")
            continue
        counts = word_errors(x["spoken"], x["transcript"])
        if x.get("wer_counts") != counts or x.get("wer") != counts["errors"] / counts["ref_words"]:
            rep.bad(f"{t}: {qid}: wer {x.get('wer')!r} is not the WER of its transcript against its spoken form")
        sha = x.get("question_audio_sha256")
        if not (isinstance(sha, str) and re.fullmatch(r"[0-9a-f]{64}", sha)):
            rep.bad(f"{t}: {qid}: question_audio_sha256 {sha!r} is not the sha256 of the audio it heard (D-36, OD-8)")
        if x.get("label") != OPEN_WEIGHTS_LABEL or x.get("config_id") != config.get("config_id"):
            rep.bad(f"{t}: {qid}: label or config_id differs from the config")
        for p in opt_fallback_problems(x, per_sentence) + search_problems(x, name):
            rep.bad(f"{t}: {qid}: {p}")
    traces = {x.get("trace_id") for x in turns}
    for n, sp in enumerate(spans, start=1):
        if sp.get("stage") not in STAGES:
            rep.bad(f"{w}/spans.jsonl: line {n}: stage {sp.get('stage')!r} is not one of {STAGES}")
        elif sp.get("trace_id") not in traces:
            rep.bad(f"{w}/spans.jsonl: line {n}: trace_id {sp.get('trace_id')!r} is not a turn's")
    if not has_summary:
        return None, False
    if f"{w}/engine.json" not in files:
        rep.bad(f"{w}/engine.json: missing (written before the summary)")
    else:
        for p in engine_problems(_json(files[f"{w}/engine.json"], rep, f"{w}/engine.json")):
            rep.bad(f"{w}/{p}")
    summary = _json(files[f"{w}/summary.json"], rep, f"{w}/summary.json")
    if not isinstance(summary, dict):
        return None, False
    try:
        again = optim.summarize_opt(turns, spans, config)
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
        rep.bad(f"{w}/summary.json: cannot be recomputed from the turns: {exc!r}")
        return None, False
    for k in sorted(set(again) | set(summary)):
        if summary.get(k) != again.get(k):
            rep.bad(f"{w}/summary.json: summary field {k!r} differs from the one recomputed from the turns and spans")
    bad = optim.opt_failures(summary)
    if bad and f"eval-{name}-{rep_name}" not in group_failed(session):
        rep.bad(f"{w}/summary.json: failure counts {bad} but the session names no failed eval-{name}-{rep_name}")
    return summary, True


def seed_check_problems(rec, man, failed: str | None) -> list[str]:
    """The seed check (D-36): it passed unless the session names it failed; its seed is the fixed one; it said exactly
    SEED_CHECK_N questions (0 would prove nothing), each load holding n files and the record n question ids; its two
    loads agree; and what it heard is the run manifest's first files and ids, so the run's audio is the seed's. A run
    whose notebook seed match failed (`failed_step` seed-match) is partial, and that mismatch is its published reason."""
    if not isinstance(rec, dict) or not isinstance(rec.get("loads"), list) or len(rec["loads"]) != 2:
        return ["not a seed check record (two loads)"]
    out = []
    if rec.get("ok") is not True and failed != "seed-check":
        out.append("the seed check did not pass and the session names no failed seed-check")
    if rec.get("seed") != AUDIO_SEED:
        out.append(f"seed {rec.get('seed')!r}, expected the fixed {AUDIO_SEED}")
    n = rec.get("n")
    if n != SEED_CHECK_N:
        out.append(f"n {n!r}, expected the fixed {SEED_CHECK_N} (D-36)")
    a, b = rec["loads"]
    if not (isinstance(a, list) and isinstance(b, list) and len(a) == len(b) == n):
        out.append("each load holds n files: it does not")
    ids = rec.get("ids")
    if not (isinstance(ids, list) and len(ids) == n):
        out.append("the record holds n question ids: it does not")
    if rec.get("ok") is True and a != b:
        out.append("ok, but the two loads differ")
    if rec.get("ok") is True and isinstance(man, dict) and failed != "seed-match":
        rows = (man.get("rows") or [])[:SEED_CHECK_N]
        if ids != [r.get("id") for r in rows]:
            out.append("the seed check's question ids are not the manifest's first")
        if a != [r.get("sha256") for r in rows]:
            out.append("what the seed check heard is not the manifest's first files: the run's audio is not the seed's")
    return out


def _group_of(name: str) -> str:
    return optim.engine_group(optim.CONFIGS[name])


def check(zip_path: Path, repo: Path = REPO_ROOT, readings: Mapping | None = None,
          expect_commit: str | None = None) -> Landing:
    """Check the zip against the contract. `readings`: the owner's N3.2 readings the run must carry (default: the
    module's); `expect_commit`: the commit the run must have cloned (the notebook's tag in `repo` when not given)."""
    readings = dict(n32_prereg.READINGS if readings is None else readings)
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
    expected = {rel: _git_show(repo, expect_commit, rel) for rel in (QUESTIONS_REL, SPOKEN_REL, PREREG_REL)}
    try:
        from vrag.evaluate import load_questions

        with tempfile.TemporaryDirectory(prefix="vrag-land-opt2-") as tmp:
            qpath, spath = Path(tmp) / "q.jsonl", Path(tmp) / "s.jsonl"
            qpath.write_bytes(expected[QUESTIONS_REL] or b"")
            spath.write_bytes(expected[SPOKEN_REL] or b"")
            questions = load_questions(qpath)
            spoken = voice_eval.load_spoken(spath, questions)
    except (ValueError, OSError, KeyError) as exc:
        res.problems = [f"expected: the question set or spoken set at {expect_commit[:12]} cannot be read: {exc}"]
        return res
    if expected[PREREG_REL] is None:
        rep.notes.append(f"{PREREG_REL} is not readable at the commit; prereg_sha256 not compared")
    with zf, tempfile.TemporaryDirectory(prefix="vrag-land-opt2-") as tmp:
        infos, runs = inspect_members(zf, rep)
        if rep.problems or not runs:
            if not runs and not rep.problems:
                rep.bad("zip: no results/raw/n32-<run>- files")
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
        failed, gf = session.get("failed_step"), group_failed(session)
        if f"{run}-audio-manifest.json" in files:
            expected["audio-manifest.json"] = files[f"{run}-audio-manifest.json"].read_bytes()
            man = _json(files[f"{run}-audio-manifest.json"], rep, "audio-manifest.json")
            check_manifest(man, run, spoken, rep)
            if isinstance(man, dict) and man.get("seed") != AUDIO_SEED:
                rep.bad(f"{run}-audio-manifest.json: manifest: seed {man.get('seed')!r}, expected the fixed {AUDIO_SEED} "
                        "(D-36, OD-2)")
        failed_now = session.get("failed_step")
        if f"{run}-seed-check.json" in files:
            for p in seed_check_problems(_json(files[f"{run}-seed-check.json"], rep, "seed-check.json"),
                                         _json(files[f"{run}-audio-manifest.json"], rep, "audio-manifest.json")
                                         if f"{run}-audio-manifest.json" in files else None, failed_now):
                rep.bad(f"{run}-seed-check.json: {p}")
        if f"{run}-speech-smoke.json" in files:
            check_speech_smoke(_json(files[f"{run}-speech-smoke.json"], rep, "speech-smoke.json"), run, failed, rep)
        for g in GROUPS:
            rel = f"{run}-llm-smoke-{g}.json"
            if rel in files:
                rec = _json(files[rel], rep, rel)
                if not isinstance(rec, dict) or (rec.get("ok") is not True and f"llm-smoke-{g}" not in gf):
                    rep.bad(f"{rel}: the LLM smoke did not pass and the session names no failed llm-smoke-{g}")
        summaries: dict = {}
        for name in optim.CONFIGS:
            for rep_name in REPEATS:
                if not any(k.startswith(f"{run}-{name}-{rep_name}/") for k in files):
                    continue
                summary, complete = check_repeat(name, rep_name, run, files, session, questions, spoken, expected, rep)
                if summary is not None:
                    summaries.setdefault(name, {})[rep_name] = summary
                elif not complete and f"{run}-{name}-{rep_name}/summary.json" not in files:
                    res.incomplete.append(f"{name}-{rep_name}")
        if f"{run}-verdict.json" in files:
            got = _json(files[f"{run}-verdict.json"], rep, "verdict.json")
            try:
                turns = {}
                for name in optim.CONFIGS:
                    for rep_name in REPEATS:
                        k = f"{run}-{name}-{rep_name}/turns.jsonl"
                        if k in files:
                            turns[f"{name}-{rep_name}"] = _jsonl(files[k], rep, k, cut_ok=True) or []
                rows = (_json(files[f"{run}-audio-manifest.json"], rep, "audio-manifest.json") or {}).get("rows") or [] \
                    if f"{run}-audio-manifest.json" in files else []
                again = n32.verdict(summaries, run, (session.get("readings") or {}).get("n32") or {}, rows, turns)
            except (optim.VerdictError, TypeError, KeyError) as exc:
                rep.bad(f"{run}-verdict.json: present, but no verdict can be computed: {exc}")
            else:
                if got != json.loads(json.dumps(again)):
                    rep.bad(f"{run}-verdict.json: differs from the verdict recomputed from the summaries and readings")
        if failed is None:
            # A group named in group_failed may lack repeats (and its smoke, when its engine never started); the
            # verdict of such a run may be missing too, as N2.1 allowed for a failed WER set. Everything else is needed.
            failed_groups = {STEP_GROUP[s] for s in gf if s in STEP_GROUP}
            for f in COMPLETE_NEEDS:
                g = f.removeprefix("llm-smoke-").removesuffix(".json") if f.startswith("llm-smoke-") else None
                if (g and f"vllm-start-{g}" in gf) or (f == "verdict.json" and gf):
                    continue
                if f"{run}-{f}" not in files:
                    rep.bad(f"{run}-{f}: missing, and the session names no failed step")
            for name in optim.CONFIGS:
                if _group_of(name) in failed_groups:
                    continue
                for rep_name in REPEATS:
                    if rep_name not in summaries.get(name, {}):
                        rep.bad(f"{run}-{name}-{rep_name}: no summary, and the session names no failed step")
        res.problems, res.notes = rep.problems, rep.notes
        if not res.problems:
            res.status = "complete" if failed is None and not gf else "partial"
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
         check_only: bool = False) -> Landing:
    """Check, then copy the run into <repo>/results/raw/ with a <RUN>-landing.json record. Never overwrites."""
    res = check(zip_path, repo, readings=readings, expect_commit=expect_commit)
    files = res.files
    if res.problems or check_only:
        return res
    raw = Path(repo) / "results" / "raw"
    targets = {rel: raw / rel for rel in files}
    record_path = raw / f"{res.run}-landing.json"
    clash = [str(p) for p in [*targets.values(), record_path] if p.exists()]
    if clash:
        res.problems.append(f"already landed: {clash[0]}; nothing is overwritten")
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
        print(f"land_opt2: REFUSED ({len(res.problems)} problems); nothing was written")
        return 1
    what = "checked" if args.check else f"landed {len(res.landed)} files"
    inc = f" (incomplete: {', '.join(res.incomplete)})" if res.incomplete else ""
    print(f"land_opt2: {res.run} {res.status}{inc}; {what}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
