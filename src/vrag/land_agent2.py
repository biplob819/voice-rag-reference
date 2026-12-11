"""Check and land the N4.2 Kaggle results zip into results/raw/.

    python -m vrag.land_agent2 path/to/n42_results.zip [--check] [--expect-commit <40 hex> | --tag n42-measured-v1]

The zip is untrusted. It is read, never run: every member name, type and size is checked before anything is written,
the files are extracted into a fresh temporary folder that is deleted at the end, and nothing is overwritten. Hosted
output (D-2), model weights and audio are refused. Nothing is committed and no catalog row changes.

The contract (notebooks/kaggle/n42_agent_step_v2.ipynb writes it; vrag.agent2_eval defines the files):

    results/raw/<RUN>-session.json        commit, the N4.2 readings, N1.1's engine flags, the runs, the model pins,
                                          failed_step (any notebook step) with its error
    results/raw/<RUN>-pip-freeze.txt, -backend-smoke.json, -llm-smoke.json, -vllm.log
    results/raw/<RUN>-action-smoke.json   the router alone on the first 8 clarify rows (L-21), with its bar
    results/raw/<RUN>-verdict.json        the N4.2 verdict, recomputed here from the summaries and the readings
    results/raw/<RUN>-nostep-r0|step-r0|step-r1/   config.json, turns.jsonl, spans.jsonl, summary.json (last)

Every config must be its run's; every turn must be a question of the sets at the commit, in order, within the caps (two
calls: the router and the answer; at most one action), its action the one its router reply decides (vrag.agent2), with a
scripted reply on every clarification; its correctness is rescored from its answer; every summary is recomputed from
its turns. A run with `failed_step` lands as partial (a failed action smoke stops the run before the measured runs); a
complete run needs every file above.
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

from vrag import agent, agent2, agent2_eval, agent2_prereg, agent_eval, backends
from vrag import evaluate as ev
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

NOTEBOOK = Path("notebooks/kaggle/n42_agent_step_v2.ipynb")
TEXT_REL, TRIGGER_REL, PREREG_REL = agent2_eval.TEXT_REL, agent2_eval.TRIGGER_REL, "docs/prereg.md"
LLM_MODEL = "Qwen/Qwen3-4B-Instruct-2507"  # D-8
MODEL_REVISIONS = {m: backends.MODEL_REVISIONS[m] for m in (LLM_MODEL, backends.EMBED_MODEL, backends.RERANK_MODEL)}
MODEL_LICENCES = {LLM_MODEL: "Apache-2.0", backends.EMBED_MODEL: "NVIDIA Open Model License + Llama 3.2 Community Licence",
                  backends.RERANK_MODEL: 'OpenMDW-1.1 + "Built with Llama"'}
_REV = MODEL_REVISIONS[LLM_MODEL]
SERVE_ARGS = (f"--revision {_REV} --tokenizer-revision {_REV} --dtype half --max-model-len 8192 "  # N1.1's, word for word
              "--gpu-memory-utilization 0.85 --no-enable-prefix-caching --generation-config vllm "
              "--attention-backend TRITON_ATTN --seed 0")
RUNS = dict(agent2_eval.RUNS)
STEPS = ("gpu-check", "clone", "owner-set", "install", "venv-check", "backend-smoke", "prereg", "snapshot",
         "verify-questions", "vllm-start", "llm-smoke", "action-smoke", *(f"eval-{n}" for n in RUNS), "verdict")
NO_COMMIT_STEPS = ("gpu-check", "clone")
TOP_FILES = ("session.json", "pip-freeze.txt", "backend-smoke.json", "llm-smoke.json", "action-smoke.json",
             "verdict.json", "vllm.log")
COMPLETE_NEEDS = TOP_FILES
RUN_FILES = ("config.json", "summary.json", "turns.jsonl", "spans.jsonl")
AUDIO_SUFFIXES = (".wav", ".flac", ".mp3", ".ogg", ".opus", ".m4a", ".webm", ".aac")
MAX_MEMBER_BYTES = 32 * 1024 * 1024
MAX_TOTAL_BYTES = 64 * 1024 * 1024
MAX_MEMBERS = 64
RUN_ID = r"n42-\d{8}T\d{6}Z"
_DIRS = "|".join(re.escape(n) for n in RUNS)
_NAME = re.compile(rf"^results/raw/({RUN_ID})-(?:(?:{'|'.join(re.escape(f) for f in TOP_FILES)})"
                   rf"|(?:{_DIRS})/(?:{'|'.join(re.escape(f) for f in RUN_FILES)}))$")
_DIR = re.compile(rf"^(?:results/?|results/raw/?|results/raw/{RUN_ID}-(?:{_DIRS})/?)$")
_HEX40 = re.compile(r"^[0-9a-f]{40}$")
INSTALL = {"cuda13-pypi": "vllm==0.34.0"}


@dataclass
class Landing:
    problems: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    status: str | None = None  # "complete" or "partial"; None when the zip was refused
    run: str | None = None
    incomplete: list[str] = field(default_factory=list)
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
            bad.append(f"{name!r}: audio is never landed")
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
                bad.append(f"{name!r}: unexpected layout (expected results/raw/n42-<run>-... files only)")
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


# ---------- the session ----------


def check_session(s, run: str, readings: Mapping, expect_commit: str, prereg: bytes | None, rep: Report) -> None:
    w = f"{run}-session.json"
    if not isinstance(s, dict):
        rep.bad(f"{w}: not an object")
        return
    failed = s.get("failed_step")
    if failed is not None and failed not in STEPS:
        rep.bad(f"{w}: failed_step {failed!r} is not a notebook step ({', '.join(STEPS)})")
    if s.get("run") != run or not isinstance(s.get("repo_tag"), str):
        rep.bad(f"{w}: run or repo_tag is wrong")
    if s.get("provider") != "kaggle":
        rep.bad(f"{w}: provider {s.get('provider')!r} must be kaggle")
    early = failed in NO_COMMIT_STEPS
    if not (s.get("commit") is None and early) and s.get("commit") != expect_commit:
        rep.bad(f"{w}: commit {s.get('commit')!r}, expected {expect_commit}")
    got = s.get("readings")
    if not (got is None and early) and got != dict(readings):
        rep.bad(f"{w}: readings {got!r} are not the owner's readings {dict(readings)!r}")
    for key, value in (("llm_serve_args", SERVE_ARGS), ("model_revisions", MODEL_REVISIONS),
                       ("model_licences", MODEL_LICENCES), ("runs", RUNS), ("llm_model", LLM_MODEL),
                       ("cuda_device_order", "PCI_BUS_ID")):
        if s.get(key) != value:
            rep.bad(f"{w}: {key} {s.get(key)!r} is not the code's ({value!r})")
    branch = s.get("install_branch")
    if branch is not None and (branch not in INSTALL or s.get("vllm_spec") != INSTALL[branch]):
        rep.bad(f"{w}: install_branch {branch!r} with vllm_spec {s.get('vllm_spec')!r}; only {INSTALL} is locked")
    sha = s.get("prereg_sha256")
    if sha is not None and prereg is not None and sha != hashlib.sha256(prereg).hexdigest():
        rep.bad(f"{w}: prereg_sha256 is not the sha256 of {PREREG_REL} at the commit")
    if failed is None and (sha is None or s.get("error") is not None):
        rep.bad(f"{w}: a run with no failed step needs prereg_sha256 and no error")
    if failed is not None and not s.get("error"):
        rep.bad(f"{w}: failed_step {failed!r} without an error")


# ---------- each run ----------


def config_wants(name: str, run: str, commit: str, shas: Mapping[str, str]) -> dict:
    step = RUNS[name] == "on"
    return {
        "run_id": f"{run}-{name}", "config_id": name, "backend": "local", "label": OPEN_WEIGHTS_LABEL,
        "simulated": False, "retrieval": "open-weights", "step": step, "design": "router-call" if step else None,
        "agent_prompt_id": None, "router_prompt_id": agent2.ROUTER_PROMPT_ID if step else None,
        "router_prompt_sha256": agent2.router_prompt_sha256() if step else None,
        "router_schema_sha256": agent2.schema_sha256() if step else None,
        "router_max_tokens": agent2.ROUTER_MAX_TOKENS if step else None,
        "agent_caps": dict(agent2.CAPS) if step else None, "no_clarify_reply": agent.NO_CLARIFY_REPLY if step else None,
        "user_simulated": True, "llm_model": LLM_MODEL, "llm_revision": MODEL_REVISIONS[LLM_MODEL],
        "embed_model": backends.EMBED_MODEL, "embed_revision": MODEL_REVISIONS[backends.EMBED_MODEL],
        "rerank_model": backends.RERANK_MODEL, "rerank_revision": MODEL_REVISIONS[backends.RERANK_MODEL],
        "max_tokens": 512, "k_search": 20, "k_final": 5, "max_chars": 1500, "seed": 0, "temperature": 0.0,
        "llm_extra_body": None, "rubric_version": ev.RUBRIC_VERSION, "git_sha": commit,
        "questions_sha256": shas[TEXT_REL], "trigger_questions_sha256": shas[TRIGGER_REL],
    }


def _scripted(q: dict) -> str:
    return q["clarify_reply"] if q.get("expected_action") == "clarify" else agent.NO_CLARIFY_REPLY


def _say(kind: str, reason: str | None) -> str:
    return f"fallback ({reason})" if kind == "fallback" else kind


def router_problems(t: dict) -> list[str]:
    """The turn's action is the one its router reply decides (vrag.agent2.parse_router); a page the router names may be
    unknown to the corpus (a fallback, UNKNOWN_PAGE), which the record cannot show, so both are accepted for a lookup."""
    reply, action, reason = t.get("router_reply"), t.get("action"), t.get("fallback_reason")
    if not isinstance(reply, str):
        return [f"router_reply {reply!r} is missing on a turn whose router call answered"]
    a = agent2.parse_router(reply)
    allowed = {"answer": [("answer", None)], "clarify": [("clarify", None)],
               "lookup": [("lookup", None), ("fallback", "UNKNOWN_PAGE")]}.get(a.kind, [("fallback", a.reason)])
    out = []
    if (action, reason) not in allowed:
        out.append(f"router_reply decides {_say(*allowed[0])}, the turn says {_say(action, reason)}")
    if t.get("router_action") != agent2.router_action(reply):
        out.append(f"router_action {t.get('router_action')!r} is not the router_reply's ({agent2.router_action(reply)!r})")
    if action == "clarify" and a.kind == "clarify" and t.get("clarify_question") != a.arg:
        out.append(f"clarify_question {t.get('clarify_question')!r} is not the router's question {a.arg!r}")
    return out


def turn_problems(t: dict, q: dict, step: bool) -> list[str]:
    """One turn against its question, the caps and its router reply; an empty list when it holds."""
    out = []
    if t.get("label") != OPEN_WEIGHTS_LABEL:
        out.append(f"label {t.get('label')!r} is not {OPEN_WEIGHTS_LABEL!r}")
    if t.get("set") != q["set"]:
        out.append(f"set {t.get('set')!r}, the question's is {q['set']!r}")
    if t.get("expected_action") != q["expected_action"]:
        out.append(f"expected_action {t.get('expected_action')!r}, the question's is {q['expected_action']!r}")
    if t.get("step") is not step:
        out.append(f"step {t.get('step')!r} in a run whose step is {step}")
    action, calls, acts, error = t.get("action"), t.get("n_llm_calls"), t.get("n_actions"), t.get("error")
    if not step:
        if action != "answer" or calls != 1 or acts != 0 or t.get("router_reply") is not None:
            out.append(f"a step off turn acted (action {action!r}, {calls!r} calls, {acts!r} actions)")
            return out
    else:
        if action not in agent2.ACTIONS:
            out.append(f"action {action!r} is not one of {agent2.ACTIONS}")
            return out
        router_failed = bool(error) and calls == 1 and t.get("router_reply") is None
        if calls != agent2.MAX_LLM_CALLS and not router_failed:
            out.append(f"n_llm_calls {calls!r}: a step turn makes 2 calls (the router and the answer)")
        if not isinstance(acts, int) or isinstance(acts, bool) or not 0 <= acts <= agent2.MAX_ACTIONS:
            out.append(f"n_actions {acts!r}: at most {agent2.MAX_ACTIONS} (the cap)")
        elif action in ("clarify", "lookup") and acts != 1:
            out.append(f"n_actions {acts!r}: a {action} turn takes one action")
        elif action in ("answer", "fallback") and acts != 0:
            out.append(f"n_actions {acts!r}: an {action} turn takes no action")
        if router_failed and (action != "answer" or acts != 0):
            out.append(f"a turn whose router call errored takes no action (action {action!r}, {acts!r} actions)")
        if not router_failed:
            out += router_problems(t)
    if action == "clarify":
        cq = t.get("clarify_question")
        if not isinstance(cq, str) or agent.parse_action(f"CLARIFY: {cq}").kind != "clarify":
            out.append(f"clarify_question {cq!r} is not a clarifying question the step would ask")
        if t.get("user_simulated") is not True:
            out.append(f"user_simulated {t.get('user_simulated')!r}: the scripted user is simulated")
        if t.get("user_reply") != _scripted(q):
            out.append(f"user_reply {t.get('user_reply')!r} is not the scripted reply {_scripted(q)!r}")
    elif t.get("user_reply") is not None or t.get("clarify_question") is not None:
        out.append(f"user_reply or clarify_question on a {action} turn")
    if action == "lookup":
        page = agent.page_key(t.get("action_arg") or "")
        ids = t.get("lookup_ids")
        if page is None or t.get("lookup_page") != page:
            out.append(f"lookup_page {t.get('lookup_page')!r} is not the page asked for")
        elif not isinstance(ids, list) or not 1 <= len(ids) <= agent.MAX_LOOKUP_PASSAGES or \
                not all(isinstance(i, str) and agent.page_key(i.split("#", 1)[0]) == page for i in ids):
            out.append(f"lookup_ids {ids!r}: 1 to {agent.MAX_LOOKUP_PASSAGES} chunks of {page}")
        elif not set(ids) <= set(t.get("retrieved_ids") or []):
            out.append("lookup_ids are not among the passages the answer was given")
    elif t.get("lookup_ids"):
        out.append(f"lookup_ids on a {action} turn")
    if action == "fallback" and t.get("fallback_reason") not in agent2.FALLBACK_REASONS:
        out.append(f"fallback_reason {t.get('fallback_reason')!r} is not one of {agent2.FALLBACK_REASONS}")
    if action != "fallback" and t.get("fallback_reason") is not None:
        out.append(f"fallback_reason on a {action} turn")
    ms = t.get("turn_ms")
    if not isinstance(ms, (int, float)) or isinstance(ms, bool) or not ms > 0:
        out.append(f"turn_ms {ms!r} is not a positive time")
    answer = t.get("answer") if isinstance(t.get("answer"), str) else ""
    correct = not error and not t.get("abstained") and ev.answer_correct(answer, q["key_facts"], q["distractors"])
    if t.get("correct") is not correct:
        out.append(f"correct {t.get('correct')!r}, but its answer rescored against the question is {correct}")
    if t.get("grounded_correct") and not (t.get("correct") and t.get("evidence_match") and t.get("citation_check_ok")):
        out.append("grounded_correct without correct, evidence_match and citation_check_ok: rescored, it cannot hold")
    return out


def smoke_problems(rec, rel: str, readings: Mapping, failed: str | None) -> list[str]:
    """The action smoke's record: its counts are its rows', its bar the owner's, and it passed unless the session names
    the failed step."""
    if not isinstance(rec, dict) or not isinstance(rec.get("rows"), list):
        return [f"{rel}: not an action smoke record"]
    out = []
    rows = rec["rows"]
    n = sum(1 for r in rows if isinstance(r, dict) and r.get("executable") is True)
    if rec.get("n_actions") != n:
        out.append(f"{rel}: n_actions {rec.get('n_actions')!r} is not the count of its executable rows ({n})")
    for r in rows:
        if not isinstance(r, dict):
            out.append(f"{rel}: a row is not an object")
            continue
        reply = r.get("router_reply")
        if r.get("executable") and not (isinstance(reply, str) and agent2.parse_router(reply).kind in ("clarify", "lookup")):
            out.append(f"{rel}: {r.get('question_id')}: executable, but its router_reply decides no action")
    want = readings.get("smoke_min_actions")
    if not (isinstance(want, str) and want.isdigit()) or rec.get("min_actions") != int(want):
        out.append(f"{rel}: min_actions {rec.get('min_actions')!r} is not the owner's smoke_min_actions ({want!r})")
    if rec.get("ok") is not True and failed != "action-smoke":
        out.append(f"{rel}: the action-smoke did not pass and the session names no failed action-smoke")
    if rec.get("ok") is True and (n < (rec.get("min_actions") or 0) or any(isinstance(r, dict) and r.get("error")
                                                                          for r in rows)):
        out.append(f"{rel}: ok, but {n} rows acted against min_actions {rec.get('min_actions')!r}, or a row errored")
    return out


def check_run(name: str, run: str, files: dict[str, Path], questions: list[dict], commit: str, shas: Mapping[str, str],
              rep: Report) -> dict | None:
    """The run's config, turns, spans and summary; returns the summary when it holds."""
    d = f"{run}-{name}"
    for f in ("config.json", "turns.jsonl", "spans.jsonl"):
        if f"{d}/{f}" not in files:
            rep.bad(f"{d}/{f}: missing")
            return None
    config = _json(files[f"{d}/config.json"], rep, f"{d}/config.json")
    if not isinstance(config, dict):
        return None
    url = config.get("llm_base_url")
    if not isinstance(url, str) or is_hosted_url(url):
        rep.bad(f"{d}/config.json: llm_base_url {url!r} is not a local engine; hosted output is never landed (D-2)")
    for key, want in config_wants(name, run, commit, shas).items():
        if config.get(key) != want:
            rep.bad(f"{d}/config.json: {key} {config.get(key)!r}, expected {want!r}")
    step = RUNS[name] == "on"
    turns = _jsonl(files[f"{d}/turns.jsonl"], rep, f"{d}/turns.jsonl", cut_ok=True)
    spans = _jsonl(files[f"{d}/spans.jsonl"], rep, f"{d}/spans.jsonl", cut_ok=True)
    if turns is None or spans is None:
        return None
    ids = [t.get("question_id") for t in turns]
    want_ids = [q["id"] for q in questions]
    has_summary = f"{d}/summary.json" in files
    if ids != (want_ids if has_summary else want_ids[:len(ids)]):
        rep.bad(f"{d}/turns.jsonl: the question ids are not the sets' at the commit, in order")
        return None
    for t, q in zip(turns, questions, strict=False):
        for p in turn_problems(t, q, step):
            rep.bad(f"{d}/turns.jsonl {q['id']}: {p}")
    traces = {t.get("trace_id") for t in turns}
    if any(s.get("trace_id") not in traces for s in spans):
        rep.bad(f"{d}/spans.jsonl: a span of no turn in this run")
    if not has_summary:
        return None
    summary = _json(files[f"{d}/summary.json"], rep, f"{d}/summary.json")
    try:
        again = json.loads(json.dumps(agent2_eval.summarize(turns, config)))
    except (KeyError, TypeError, ValueError) as exc:
        rep.bad(f"{d}/summary.json: its turns cannot be summarised: {exc!r}")
        return None
    if summary != again:
        diff = sorted(k for k in set(again) | set(summary or {}) if (summary or {}).get(k) != again.get(k))
        rep.bad(f"{d}/summary.json: differs from the summary its turns give ({', '.join(diff[:6])})")
        return None
    return summary


def check(zip_path: Path, repo: Path = agent_eval.ev.REPO_ROOT, readings: Mapping | None = None,
          expect_commit: str | None = None) -> Landing:
    """Check the zip against the contract. `readings`: the owner's N4.2 readings the run must carry (default: the
    module's); `expect_commit`: the commit the run must have cloned (the notebook's tag in `repo` when not given)."""
    readings = dict(agent2_prereg.READINGS if readings is None else readings)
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
    at = {rel: _git_show(repo, expect_commit, rel) for rel in (TEXT_REL, TRIGGER_REL, PREREG_REL)}
    try:
        with tempfile.TemporaryDirectory(prefix="vrag-land-agent2-") as tmp:
            tp, gp = Path(tmp) / "t.jsonl", Path(tmp) / "g.jsonl"
            tp.write_bytes(at[TEXT_REL] or b"")
            gp.write_bytes(at[TRIGGER_REL] or b"")
            questions = agent_eval.load_sets(tp, gp)
    except (ValueError, OSError, KeyError) as exc:
        res.problems = [f"expected: the question sets at {expect_commit[:12]} cannot be read: {exc}"]
        return res
    shas = {rel: hashlib.sha256(at[rel]).hexdigest() for rel in (TEXT_REL, TRIGGER_REL)}
    if at[PREREG_REL] is None:  # the run's prereg_sha256 is what ties it to the owner's thresholds: refuse, never skip
        why = f"expected: {PREREG_REL} is not readable at {expect_commit[:12]}; the run's prereg_sha256 cannot be checked"
        res.problems = [why]
        return res
    with zf, tempfile.TemporaryDirectory(prefix="vrag-land-agent2-") as tmp:
        infos, runs = inspect_members(zf, rep)
        if rep.problems or not runs:
            if not runs and not rep.problems:
                rep.bad("zip: no results/raw/n42-<run>- files")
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
        check_session(session, run, readings, expect_commit, at[PREREG_REL], rep)
        if not isinstance(session, dict):
            res.problems = rep.problems
            return res
        failed = session.get("failed_step")
        for f, step in (("backend-smoke.json", "backend-smoke"), ("llm-smoke.json", "llm-smoke")):
            rel = f"{run}-{f}"
            if rel in files:
                rec = _json(files[rel], rep, rel)
                if not isinstance(rec, dict) or (rec.get("ok") is not True and failed != step):
                    rep.bad(f"{rel}: the {step} did not pass and the session names no failed {step}")
        if f"{run}-action-smoke.json" in files:
            rel = f"{run}-action-smoke.json"
            for p in smoke_problems(_json(files[rel], rep, rel), rel, session.get("readings") or {}, failed):
                rep.bad(p)
        summaries: dict = {}
        for name in RUNS:
            if not any(k.startswith(f"{run}-{name}/") for k in files):
                continue
            s = check_run(name, run, files, questions, expect_commit, shas, rep)
            if s is not None:
                summaries[name] = s
            elif f"{run}-{name}/summary.json" not in files:
                res.incomplete.append(name)
        if f"{run}-verdict.json" in files:
            got = _json(files[f"{run}-verdict.json"], rep, f"{run}-verdict.json")
            try:
                again = agent2_eval.verdict(summaries, run, session.get("readings") or {})
            except agent2_eval.VerdictError as exc:
                rep.bad(f"{run}-verdict.json: present, but no verdict can be computed: {exc}")
            else:
                if got != json.loads(json.dumps(again)):
                    rep.bad(f"{run}-verdict.json: differs from the verdict recomputed from the summaries and readings")
        if failed is None:
            for f in COMPLETE_NEEDS:
                if f"{run}-{f}" not in files:
                    rep.bad(f"{run}-{f}: missing, and the session names no failed step")
            for name in RUNS:
                if name not in summaries and f"{run}-{name}/summary.json" not in files:
                    rep.bad(f"{run}-{name}: no summary, and the session names no failed step")
        res.problems, res.notes = rep.problems, rep.notes
        if not res.problems:
            res.status = "complete" if failed is None else "partial"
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


def land(zip_path: Path, repo: Path = agent_eval.ev.REPO_ROOT, readings: Mapping | None = None,
         expect_commit: str | None = None, check_only: bool = False) -> Landing:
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
    ap.add_argument("--repo", type=Path, default=agent_eval.ev.REPO_ROOT)
    args = ap.parse_args(argv)
    commit = args.expect_commit or (tag_commit(args.repo, args.tag) if args.tag else None)
    res = land(args.zip, args.repo, expect_commit=commit, check_only=args.check)
    for p in res.problems:
        print(f"  - {p}")
    for n in res.notes:
        print(f"  note: {n}")
    if res.problems:
        print(f"land_agent2: REFUSED ({len(res.problems)} problems); nothing was written")
        return 1
    what = "checked" if args.check else f"landed {len(res.landed)} files"
    inc = f" (incomplete: {', '.join(res.incomplete)})" if res.incomplete else ""
    print(f"land_agent2: {res.run} {res.status}{inc}; {what}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
