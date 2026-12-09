"""Land the N1.1 Kaggle results zip into results/raw/, after checking it against the contract.

    python -m vrag.land path/to/n11_results.zip [--tag n11-measured-v2 | --expect-sha <40 hex>] [--check]
    make land ZIP=path/to/n11_results.zip [TAG=...|SHA=...]

The zip is untrusted. It is read, never run: every member name and type is checked before anything is written,
and the files are extracted into a fresh temporary folder that is deleted at the end. Nothing is committed,
no catalog row changes, and no existing run is overwritten.

The contract the zip must meet (notebooks/kaggle/n11_text_rag_baseline.ipynb writes it; evaluate.py defines it):

    results/raw/<RUN>-session.json          provider, repo_tag, commit, run, llm_model, llm_serve_args (every engine
                                            setting explicit: REQUIRED_SERVE_ARGS), vllm_spec, driver_cuda, gpus
                                            ("name, driver, memory"), torch/vllm/transformers/sentence_transformers
                                            versions, steps_min, session_hours, finished_at, plus
                                              failed_step      null, or the notebook step that failed (STEPS), with
                                                               `error` and `error_tail` (both null when nothing failed)
                                              prereg_sha256    sha256 of docs/prereg.md as cloned
                                              model_revisions  {model: pinned 40-hex HF commit} (vrag.backends)
                                              model_licences   {model: licence} (DATA_CARD)
                                            In a failed run the fields a failed setup cannot know (PARTIAL_MAY_BE_NULL)
                                            may be null.
    results/raw/<RUN>-pip-freeze.txt        `uv pip freeze` of the run's venv (may be empty if the venv never existed)
    results/raw/<RUN>-llm-smoke.json        `vrag.evaluate llm-smoke`; required, and passing, unless the run failed at
                                            or before the smoke
    results/raw/<RUN>-prereg.json           `vrag.evaluate verdict`; required when nothing failed, and always equal to
                                            what the three summaries give (D-12)
    results/raw/<RUN>-vllm.log              optional
    results/raw/<RUN>-{r0,r1,norerank}/     config.json, summary.json, turns.jsonl, spans.jsonl (written by `vrag.evaluate run`)

with <RUN> like n11-20261207T101500Z. A run with failed_step set lands as `partial`: the run folders that exist are
still checked in full, the missing ones are allowed. A run folder with an LLM error exists only in a partial run,
and its summary carries no prereg block (D-13). Anything that came from a hosted endpoint is refused (D-2).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import stat
import subprocess
import sys
import tempfile
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from vrag import evaluate
from vrag.backends import (
    EMBED_MIN_COSINE,
    MODEL_LICENCES,
    MODEL_REVISIONS,
    PRECISION_CHECK_KEYS,
    RERANK_MIN_PEARSON,
)
from vrag.corpus import PINNED_COMMIT
from vrag.hosted import HOSTED_LABEL, REPO_ROOT, hosted_requests, nvidia_hosted_hosts
from vrag.llm import NEUTRAL_SAMPLING, OPEN_WEIGHTS_LABEL, is_hosted_url

NOTEBOOK = Path("notebooks/kaggle/n11_text_rag_baseline.ipynb")
QUESTIONS_REL = "data/questions/k8s_text_v1.jsonl"
PREREG_REL = "docs/prereg.md"
N_QUESTIONS = 100  # D-8
EXPECTED_LLM = "Qwen/Qwen3-4B-Instruct-2507"  # D-8
EXPECTED_EMBED = "nvidia/llama-nemotron-embed-1b-v2"
EXPECTED_RERANK = "nvidia/llama-nemotron-rerank-1b-v2"
REPS = {"r0": "baseline", "r1": "baseline", "norerank": "no-rerank"}
RUN_FILES = ("config.json", "summary.json", "turns.jsonl", "spans.jsonl")
WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".gguf")  # plus the other common weight formats below
OTHER_WEIGHT_SUFFIXES = (".pth", ".ckpt", ".onnx", ".h5", ".npz")
MAX_MEMBER_BYTES = 32 * 1024 * 1024
MAX_TOTAL_BYTES = 64 * 1024 * 1024
MAX_ARCHIVE_BYTES = 64 * 1024 * 1024
MAX_MEMBERS = 64
RUN_ID = r"n11-\d{8}T\d{6}Z"
_NAME = re.compile(rf"^results/raw/(?:{RUN_ID}-(?:r0|r1|norerank)/(?:config|summary)\.json"
                   rf"|{RUN_ID}-(?:r0|r1|norerank)/(?:turns|spans)\.jsonl|{RUN_ID}-session\.json|{RUN_ID}-vllm\.log"
                   rf"|{RUN_ID}-(?:prereg|llm-smoke|backend-smoke)\.json|{RUN_ID}-pip-freeze\.txt)$")
_DIR = re.compile(rf"^(?:results/?|results/raw/?|results/raw/{RUN_ID}-(?:r0|r1|norerank)/?)$")
HEX40 = re.compile(r"^[0-9a-f]{40}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
SECRETS = {
    "anthropic key": re.compile(r"sk-ant-[A-Za-z0-9_\-]{20,}"),
    "openai-style key": re.compile(r"\bsk-(?!ant-)(?:proj-|svcacct-|admin-)?[A-Za-z0-9_\-]{32,}"),
    "NVIDIA API key": re.compile(r"\bnvapi-[A-Za-z0-9_\-]{20,}"),
    "Hugging Face token": re.compile(r"\bhf_[A-Za-z0-9]{30,}"),
    "aws access key": re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    "github token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b"),
    "private key": re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |ENCRYPTED )?PRIVATE KEY-----"),
}
# D-2 in the records: a record of model output (the LLM smoke) is refused for any nvidia.com host that is not a text host
# (vrag.hosted.nvidia_hosted_hosts). The session record holds error text and output tails, so there only a request to a
# hosted inference endpoint refuses the zip (vrag.hosted.hosted_requests; pre-run review 2, D-15): pip and CUDA errors
# cite package indexes, forums and download pages.
T4 = re.compile(r"^(?:Tesla |NVIDIA )?T4$")
SESSION_TYPES = {"provider": str, "repo_tag": str, "run": str, "llm_model": str, "llm_serve_args": str,
                 "vllm_spec": str, "vllm": str, "torch": str, "torch_cuda": str, "transformers": str,
                 "sentence_transformers": str, "kernel_python": str, "finished_at": str, "install_branch": str}
# The notebook's steps, in order (its BUDGET_MIN). failed_step and steps_min name these.
STEPS = ("gpu-check", "clone", "install", "venv-check", "backend-smoke", "prereg", "snapshot", "verify-questions", "vllm-start",
         "llm-smoke", "eval-r0", "eval-r1", "eval-norerank", "verdict")
# What a failed setup cannot know: in a partial run these may be null (present, but null).
PARTIAL_MAY_BE_NULL = {"commit", "prereg_sha256", "driver_cuda", "gpus", "vllm_spec", "vllm", "torch", "torch_cuda",
                       "transformers", "sentence_transformers", "install_branch"}
# The notebook's install branches (its vllm_choice; D-15) and the vLLM each one installs. cuda13-pypi is the branch
# inference-bench's Kaggle sessions ran; cu129-untried has never run.
INSTALL_BRANCHES = {"cuda13-pypi": "vllm==0.34.0", "cu129-untried": "vllm==0.32.0"}
CUDA13 = 13.0
PRECISIONS = ("float16", "float32")
LLM_REVISION = MODEL_REVISIONS[EXPECTED_LLM]
# Every engine setting the run depends on is explicit in `vllm serve`, never left to a default (L-9, D-13).
REQUIRED_SERVE_ARGS = {
    "--no-enable-prefix-caching": "prefix caching off explicitly (L-9)",
    "--generation-config vllm": "vLLM's neutral sampling defaults, not the model's generation_config.json",
    "--attention-backend TRITON_ATTN": "the attention backend chosen, not auto-selected",
    "--dtype half": "float16 on the T4",
    "--seed 0": "the engine seed",
    f"--revision {LLM_REVISION}": "the pinned model commit",
    f"--tokenizer-revision {LLM_REVISION}": "the pinned tokenizer commit",
}
SAMPLING_KEYS = (*NEUTRAL_SAMPLING, "seed")
MAX_TOKENS = 512
TURN_STR = ("trace_id", "question_id", "question", "transcript", "answer", "config_id", "label")
TURN_LIST = ("retrieved_ids", "cited_ids", "citation_problems")
TURN_BOOL = ("correct", "citation_ok", "evidence_match", "grounded_correct", "citation_check_ok", "evidence_cited",
             "abstained", "evidence_retrieved", "evidence_in_search")
NUMERICS_COUNTS = {"n_degenerate": lambda t: bool(t.get("degenerate")), "n_bad_logprob": lambda t: t.get("logprob_ok") is False}
SUMMARY_RATES = {"answer_correctness": "correct", "citation_accuracy": "citation_ok",
                 "exact_evidence_match": "evidence_match", "grounded_correct": "grounded_correct",
                 "citation_check_pass_rate": "citation_check_ok", "retrieval_hit_at_k": "evidence_retrieved",
                 "retrieval_hit_at_search_k": "evidence_in_search"}
SPAN_STAGES = ("embed", "search", "llm", "cite")
# The keys config.json pins to one value are checked against that value in every run. These are the free ones, which
# must still agree between the baseline and the seeded rerun, and with the no-rerank run.
CONFIG_SAME_ACROSS_RERUN = ("embed_precision", "rerank_precision", "seed", "k_search", "k_final", "max_chars", "n_chunks",
                            "llm_base_url")
CONFIG_SAME_FOR_NORERANK = ("embed_precision", "seed", "k_search", "k_final", "max_chars", "n_chunks", "llm_base_url")
PRECISION_MINIMUM = {"embed": EMBED_MIN_COSINE, "rerank": RERANK_MIN_PEARSON}


@dataclass
class Report:
    problems: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def bad(self, msg: str) -> None:
        self.problems.append(msg)


@dataclass
class Expected:
    sha: str
    tag: str | None
    questions: bytes
    prereg: bytes
    source: str


@dataclass
class Landing:
    report: Report
    status: str | None = None  # "complete" or "partial"; None when the zip was refused
    run: str | None = None
    landed: list[Path] = field(default_factory=list)
    session: dict = field(default_factory=dict)
    summaries: dict[str, dict] = field(default_factory=dict)
    zip_sha256: str = ""
    expected: Expected | None = None
    incomplete: list[str] = field(default_factory=list)  # run folders a budget kill left without a summary


# ---------- step 1: what the zip must match ----------


def _git(repo: Path, *args: str) -> bytes | None:
    try:
        out = subprocess.run(["git", *args], cwd=repo, capture_output=True, check=False, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout if out.returncode == 0 else None


def notebook_tag(repo: Path) -> str | None:
    """The tag the notebook clones (its REPO_TAG), read as text; the notebook is never run."""
    try:
        nb = json.loads((repo / NOTEBOOK).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    for cell in nb.get("cells", []):
        m = re.search(r'^REPO_TAG\s*=\s*"([^"]+)"', "".join(cell.get("source", [])), re.MULTILINE)
        if m:
            return m.group(1)
    return None


def resolve_expected(repo: Path, expect_sha: str | None, tag: str | None, rep: Report) -> Expected | None:
    """The commit the run must have cloned, and the question set and prereg at that commit."""
    if not expect_sha and not tag:
        tag = notebook_tag(repo)
        if not tag:
            rep.bad("expected: no --tag or --expect-sha given and no REPO_TAG found in the notebook")
            return None
    sha = expect_sha
    if tag:
        out = _git(repo, "rev-parse", "--verify", "-q", f"refs/tags/{tag}^{{commit}}")
        tag_sha = out.decode().strip() if out else None
        if not tag_sha:
            if not expect_sha:
                rep.bad(f"expected: tag {tag!r} does not exist in {repo} (cut it after the review, or pass --expect-sha)")
                return None
        elif expect_sha and tag_sha != expect_sha:
            rep.bad(f"expected: tag {tag!r} is {tag_sha} but --expect-sha is {expect_sha}")
            return None
        else:
            sha = tag_sha
    if not sha or not HEX40.match(sha):
        rep.bad(f"expected: {sha!r} is not a 40-hex git sha")
        return None
    q, p = (_git(repo, "show", f"{sha}:{rel}") for rel in (QUESTIONS_REL, PREREG_REL))
    source = f"git {sha[:12]}"
    if q is None or p is None:  # the sha is not in this clone: the hashes recorded in the run still must match
        try:
            q, p = (repo / QUESTIONS_REL).read_bytes(), (repo / PREREG_REL).read_bytes()
        except OSError as exc:
            rep.bad(f"expected: cannot read the question set or prereg: {exc}")
            return None
        source = "working tree (the sha is not in this clone; hash equality shows the files are the same)"
    return Expected(sha, tag, q, p, source)


# ---------- step 2: read the zip as untrusted ----------


def _name_problems(name: str) -> list[str]:
    out = []
    if not name or "\x00" in name or "\\" in name:
        return [f"{name!r}: empty name, NUL or backslash"]
    if re.match(r"^[A-Za-z]:", name) or PurePosixPath(name).is_absolute():
        out.append(f"{name!r}: absolute path")
    parts = name.split("/")  # not PurePosixPath.parts: that quietly drops "."
    if ".." in parts or "." in parts:
        out.append(f"{name!r}: path traversal (. or ..)")
    return out


def inspect_members(zf: zipfile.ZipFile, rep: Report) -> list[zipfile.ZipInfo]:
    """Refuse bad members by name, type, size and layout. Returns the file members when all are fine."""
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
        mode = i.external_attr >> 16
        kind = stat.S_IFMT(mode)
        if kind == stat.S_IFLNK:
            bad.append(f"{name!r}: symlink")
        elif kind not in (0, stat.S_IFREG, stat.S_IFDIR):
            bad.append(f"{name!r}: special file (not a regular file or folder)")
        if i.flag_bits & 0x1:
            bad.append(f"{name!r}: encrypted member")
        if name.lower().endswith(WEIGHT_SUFFIXES + OTHER_WEIGHT_SUFFIXES):
            bad.append(f"{name!r}: model weights are never landed")
        if "cache/hosted" in name:
            bad.append(f"{name!r}: hosted cache content (D-2)")
        if i.file_size > MAX_MEMBER_BYTES:
            bad.append(f"{name!r}: {i.file_size} bytes, at most {MAX_MEMBER_BYTES} per file")
        key = name.lower().rstrip("/")
        if key in seen:
            bad.append(f"{name!r}: duplicate member")
        seen.add(key)
        if not bad:
            is_dir = name.endswith("/") or kind == stat.S_IFDIR
            if is_dir:
                if not _DIR.match(name):
                    bad.append(f"{name!r}: unexpected folder")
            elif not _NAME.match(name):
                bad.append(f"{name!r}: unexpected layout (expected results/raw/<run>-... files only)")
            else:
                files.append(i)
                runs.add(re.match(rf"^results/raw/({RUN_ID})-", name).group(1))
        for b in bad:
            rep.bad(f"zip: {b}")
    if len(runs) > 1:
        rep.bad(f"zip: files from more than one run: {sorted(runs)}")
    return files


def extract(zf: zipfile.ZipFile, infos: list[zipfile.ZipInfo], dest: Path, rep: Report) -> dict[str, Path]:
    """Copy the checked members into `dest` (a fresh folder), as plain files, with a byte cap."""
    out: dict[str, Path] = {}
    root = dest.resolve()
    for i in infos:
        rel = i.filename.removeprefix("results/raw/")
        target = (dest / rel).resolve()
        if not target.is_relative_to(root):  # cannot happen after the name checks; kept as the last line of defence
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


# ---------- step 3: the contract ----------


def question_rows(raw: bytes, rep: Report) -> list[dict]:
    """The ids and texts of the question set at the expected commit. The set itself is validated by evaluate.py's
    own tests; here the zip must match it, and questions_sha256 in each config ties it to these exact bytes."""
    try:
        rows = [json.loads(ln) for ln in raw.decode("utf-8").splitlines() if ln.strip()]
        ids = [r["id"] for r in rows]
        [r["question"] for r in rows]
    except (ValueError, KeyError, TypeError) as exc:
        rep.bad(f"expected: the question set cannot be read: {exc!r}")
        return []
    if len(rows) != N_QUESTIONS or len(set(ids)) != len(ids):
        rep.bad(f"expected: the question set has {len(rows)} rows and {len(set(ids))} distinct ids, not {N_QUESTIONS}")
    return rows


def _json(path: Path, rep: Report, what: str):
    def no_const(c):
        raise ValueError(f"{c} is not valid JSON")

    try:
        return json.loads(path.read_text(encoding="utf-8"), parse_constant=no_const)
    except (OSError, ValueError) as exc:
        rep.bad(f"{what}: not valid JSON: {exc}")
        return None


def _jsonl(path: Path, rep: Report, what: str, cut_ok: bool = False) -> list[dict] | None:
    """`cut_ok`: a run stopped mid-write may end in a half-written last line, which is dropped with a note."""
    rows = []
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, ValueError) as exc:
        rep.bad(f"{what}: unreadable: {exc}")
        return None
    lines = text.splitlines()
    for n, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
        except ValueError as exc:
            if cut_ok and n == len(lines) and not text.endswith("\n"):
                rep.notes.append(f"{what}: dropped a half-written last line (the step was stopped while writing)")
                break
            rep.bad(f"{what}: line {n} is not valid JSON: {exc}")
            return None
        if not isinstance(row, dict):
            rep.bad(f"{what}: line {n} is not an object")
            return None
        rows.append(row)
    return rows


def _is_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def check_text(files: dict[str, Path], rep: Report) -> None:
    """Every landed file is text. A weights file hiding under an allowed name (the log, say) is not."""
    for rel, path in sorted(files.items()):
        data = path.read_bytes()
        try:
            data.decode("utf-8")
        except UnicodeDecodeError:
            rep.bad(f"{rel}: not UTF-8 text; binary content such as model weights is never landed")
            continue
        if b"\x00" in data:
            rep.bad(f"{rel}: contains NUL bytes; binary content such as model weights is never landed")


def check_secrets(files: dict[str, Path], rep: Report) -> None:
    for rel, path in sorted(files.items()):
        text = path.read_text(encoding="utf-8", errors="replace")
        for what, pat in SECRETS.items():
            if pat.search(text):
                rep.bad(f"{rel}: looks like it holds a {what}; never landed")


def _failed(session) -> bool:
    return isinstance(session, dict) and isinstance(session.get("failed_step"), str) and bool(session["failed_step"].strip())


def check_session(session, run: str, exp: Expected, tag: str | None, rep: Report) -> None:
    w = f"{run}-session.json"
    if not isinstance(session, dict):
        rep.bad(f"{w}: not an object")
        return
    failed = _failed(session)

    def null_ok(key: str) -> bool:  # a failed setup step may leave what it could not know as null
        return failed and key in PARTIAL_MAY_BE_NULL and key in session and session[key] is None

    for key, typ in SESSION_TYPES.items():
        if null_ok(key):
            continue
        if not isinstance(session.get(key), typ) or not session.get(key).strip():
            rep.bad(f"{w}: {key} must be a non-empty {typ.__name__}")
    if session.get("llm_model") != EXPECTED_LLM:
        rep.bad(f"{w}: llm_model is {session.get('llm_model')!r}, D-8 says {EXPECTED_LLM!r}")
    if session.get("provider") != "kaggle":
        rep.bad(f"{w}: provider must be 'kaggle', not {session.get('provider')!r}")
    if session.get("run") != run:
        rep.bad(f"{w}: run is {session.get('run')!r}, the files are for {run!r}")
    if tag and session.get("repo_tag") != tag:
        rep.bad(f"{w}: repo_tag is {session.get('repo_tag')!r}, expected {tag!r}")
    if not null_ok("commit") and session.get("commit") != exp.sha:
        rep.bad(f"{w}: commit {session.get('commit')!r} is not the expected {exp.sha}")
    args = session.get("llm_serve_args")
    if isinstance(args, str):
        for flag, why in REQUIRED_SERVE_ARGS.items():
            if not re.search(rf"(?:^|\s){re.escape(flag)}(?:\s|$)", args):
                rep.bad(f"{w}: llm_serve_args lacks {flag!r} ({why})")
    if not null_ok("driver_cuda") and not _is_num(session.get("driver_cuda")):
        rep.bad(f"{w}: driver_cuda must be a number")
    check_install(session, w, rep)
    if session.get("cuda_device_order") != "PCI_BUS_ID":
        rep.bad(f"{w}: cuda_device_order is {session.get('cuda_device_order')!r}; the notebook sets PCI_BUS_ID, so CUDA's "
                "GPU numbers are nvidia-smi's")
    if not isinstance(session.get("hf_token_set"), bool):
        rep.bad(f"{w}: hf_token_set must be true or false (whether the optional HF_TOKEN secret was attached)")
    hours = session.get("session_hours")
    if not _is_num(hours) or not 0 <= hours <= 12.5:
        rep.bad(f"{w}: session_hours must be a number from 0 to 12.5 (Kaggle's session limit)")
    if isinstance(session.get("finished_at"), str) and not re.match(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$", session["finished_at"]):
        rep.bad(f"{w}: finished_at must look like 2026-12-07T10:15:00Z")
    gpus = session.get("gpus")
    if null_ok("gpus"):
        pass
    elif not isinstance(gpus, list) or not gpus:
        rep.bad(f"{w}: gpus must be a non-empty list of 'name, driver, memory' lines")
    else:
        names = []
        for g in gpus:
            parts = [p.strip() for p in g.split(",")] if isinstance(g, str) else []
            if len(parts) != 3 or not parts[0] or not re.match(r"^\d+(\.\d+)+$", parts[1]) or not re.match(r"^\d+ MiB$", parts[2]):
                rep.bad(f"{w}: gpu entry {g!r} is not 'name, driver version, N MiB'")
            else:
                names.append(parts[0])
        if not failed and len(names) == len(gpus) and (len(names) != 2 or not all(T4.match(n) for n in names)):
            rep.bad(f"{w}: gpus must be 2 x T4 (Tesla T4 or NVIDIA T4), not {names}")
    if "failed_step" not in session:
        rep.bad(f"{w}: failed_step is missing (null when nothing failed)")
    elif session["failed_step"] is not None:
        if not isinstance(session["failed_step"], str) or not session["failed_step"].strip():
            rep.bad(f"{w}: failed_step must be null or a step name")
        elif session["failed_step"] not in STEPS:
            rep.bad(f"{w}: failed_step {session['failed_step']!r} is not a step of the notebook ({', '.join(STEPS)})")
        if not isinstance(session.get("error"), str) or not session["error"].strip():
            rep.bad(f"{w}: failed_step is set, so error must say what failed")
        tail = session.get("error_tail")
        if not isinstance(tail, list) or not all(isinstance(x, str) for x in tail):
            rep.bad(f"{w}: error_tail must be a list of text lines (the output before the failure)")
    for key in ("error", "error_tail"):
        if key not in session:
            rep.bad(f"{w}: {key} is missing (null when nothing failed)")
        elif not failed and session[key] is not None:
            rep.bad(f"{w}: {key} must be null when nothing failed")
    steps = session.get("steps_min")
    if not isinstance(steps, dict) or not all(isinstance(k, str) and _is_num(v) and v >= 0 for k, v in steps.items()):
        rep.bad(f"{w}: steps_min must map each step that ran to its minutes")
    else:
        for k in steps:
            if k not in STEPS:
                rep.bad(f"{w}: steps_min names {k!r}, not a step of the notebook")
    sha = session.get("prereg_sha256")
    want = hashlib.sha256(exp.prereg).hexdigest()
    if null_ok("prereg_sha256"):
        pass
    elif not isinstance(sha, str) or not HEX64.match(sha):
        rep.bad(f"{w}: prereg_sha256 must be the sha256 of docs/prereg.md as cloned")
    elif sha != want:
        rep.bad(f"{w}: prereg_sha256 {sha} is not the prereg at the expected commit ({want})")
    for key, pinned, what in (("model_revisions", MODEL_REVISIONS, "the pinned commit"),
                              ("model_licences", MODEL_LICENCES, "the DATA_CARD licence")):
        got = session.get(key)
        if not isinstance(got, dict):
            rep.bad(f"{w}: {key} must map each model name to {what}")
            continue
        for name, val in pinned.items():
            if got.get(name) != val:
                rep.bad(f"{w}: {key}[{name!r}] is {got.get(name)!r}, {what} is {val!r}")
        extra = sorted(set(got) - set(pinned), key=str)
        if extra:
            rep.bad(f"{w}: {key} names models this run does not use: {extra}")


def check_install(session: dict, w: str, rep: Report) -> None:
    """install_branch names one of the notebook's branches and fits the driver and the vLLM spec (D-15)."""
    branch, cuda, spec = session.get("install_branch"), session.get("driver_cuda"), session.get("vllm_spec")
    if branch is None:
        return  # null is allowed only in a partial run; SESSION_TYPES reports it otherwise
    if branch not in INSTALL_BRANCHES:
        rep.bad(f"{w}: install_branch {branch!r} is not one of the notebook's ({', '.join(INSTALL_BRANCHES)})")
        return
    if _is_num(cuda) and (branch == "cuda13-pypi") != (cuda >= CUDA13):
        rep.bad(f"{w}: install_branch {branch!r} does not fit driver_cuda {cuda} (CUDA {CUDA13} or later takes cuda13-pypi)")
    if isinstance(spec, str) and spec != INSTALL_BRANCHES[branch]:
        rep.bad(f"{w}: vllm_spec {spec!r} is not {INSTALL_BRANCHES[branch]!r}, which install_branch {branch!r} installs")


def check_hosted(label: str, config, summary, turns: list[dict] | None, rep: Report) -> None:
    """D-2: a hosted label or a non-local endpoint means the answer text may not be published."""
    c = config if isinstance(config, dict) else {}
    s = summary if isinstance(summary, dict) else {}
    where = []
    if c.get("label") == HOSTED_LABEL:
        where.append("config.label")
    if s.get("label") == HOSTED_LABEL:
        where.append("summary.label")
    hosted_turns = sum(1 for t in turns or [] if t.get("label") == HOSTED_LABEL)
    if hosted_turns:
        where.append(f"{hosted_turns} turn label(s)")
    if c.get("backend") == "hosted":
        where.append("config.backend")
    url = c.get("llm_base_url")
    if isinstance(url, str) and is_hosted_url(url):
        where.append(f"config.llm_base_url {url!r}")
    if where:
        rep.bad(f"{label}: D-2: output from a hosted endpoint ({', '.join(where)}); never published, so the zip is refused")


def check_run(rep_name: str, run: str, d: Path, exp: Expected, questions: list[dict], tag_sha: str,
              session: dict, rep: Report, failed: bool = False, incomplete: bool = False) -> tuple[dict | None, dict | None]:
    """`incomplete`: the run's own step was stopped (a budget kill), so there is no summary and fewer turns."""
    label = f"{run}-{rep_name}"
    config = _json(d / "config.json", rep, f"{label}/config.json")
    summary = None if incomplete else _json(d / "summary.json", rep, f"{label}/summary.json")
    turns = _jsonl(d / "turns.jsonl", rep, f"{label}/turns.jsonl", cut_ok=incomplete)
    spans = _jsonl(d / "spans.jsonl", rep, f"{label}/spans.jsonl", cut_ok=incomplete)
    check_hosted(label, config, summary, turns, rep)
    if not isinstance(config, dict) or not (incomplete or isinstance(summary, dict)):
        rep.bad(f"{label}: config.json and summary.json must be objects")
        return None, None
    c = config
    want = {"run_id": label, "config_id": REPS[rep_name], "backend": "local", "label": OPEN_WEIGHTS_LABEL,
            "simulated": False, "retrieval": "open-weights", "embed_model": EXPECTED_EMBED,
            "corpus_commit": PINNED_COMMIT, "questions_sha256": hashlib.sha256(exp.questions).hexdigest(),
            "rubric_version": evaluate.RUBRIC_VERSION, "git_sha": tag_sha, "temperature": 0.0,
            "llm_model": EXPECTED_LLM, "embed_revision": MODEL_REVISIONS[EXPECTED_EMBED], "llm_revision": LLM_REVISION,
            "max_tokens": MAX_TOKENS}
    for key, val in want.items():
        if c.get(key) != val:
            rep.bad(f"{label}/config.json: {key} is {c.get(key)!r}, expected {val!r}")
    if c.get("rerank_model") != (EXPECTED_RERANK if rep_name != "norerank" else None):
        rep.bad(f"{label}/config.json: rerank_model is {c.get('rerank_model')!r}")
    if c.get("rerank_revision") != (MODEL_REVISIONS[EXPECTED_RERANK] if rep_name != "norerank" else None):
        rep.bad(f"{label}/config.json: rerank_revision is {c.get('rerank_revision')!r}")
    sampling = {**NEUTRAL_SAMPLING, "seed": c.get("seed")}
    if c.get("sampling") != sampling:
        rep.bad(f"{label}/config.json: sampling is {c.get('sampling')!r}, expected {sampling!r} (neutral, seeded)")
    for which in ("embed", "rerank"):
        check_precision(label, which, c, rep_name, rep)
    if (c.get("rerank_precision") is None) != (rep_name == "norerank"):
        rep.bad(f"{label}/config.json: rerank_precision {c.get('rerank_precision')!r} does not fit this run")
    for key in ("embed_precision", "rerank_precision"):
        if c.get(key) not in ("float16", "float32", None):
            rep.bad(f"{label}/config.json: {key} {c.get(key)!r} is not float16 or float32")
    if c.get("embed_precision") is None:
        rep.bad(f"{label}/config.json: embed_precision missing")
    for key in ("seed", "k_search", "k_final", "max_chars", "n_chunks"):
        if not isinstance(c.get(key), int) or isinstance(c.get(key), bool) or c[key] < 0:
            rep.bad(f"{label}/config.json: {key} must be a non-negative integer")
    if not isinstance(c.get("llm_base_url"), str):
        rep.bad(f"{label}/config.json: llm_base_url missing")
    if isinstance(c.get("llm_extra_body"), (str, list)) or "llm_extra_body" not in c:
        rep.bad(f"{label}/config.json: llm_extra_body must be null or an object")
    if turns is None or spans is None:
        return config, summary
    check_turns(label, turns, spans, c, questions, rep, incomplete)
    if incomplete:
        rep.notes.append(f"{label}: incomplete, {len(turns)} of {len(questions)} questions answered before its step "
                         "was stopped; no summary, never judged")
        return config, None
    check_summary(label, summary, turns, c, rep, failed)
    return config, summary


def check_precision(label: str, which: str, c: dict, rep_name: str, rep: Report) -> None:
    """`<which>_precision` is the name used; `<which>_precision_check` the T4 check behind it (D-9, D-13)."""
    w = f"{label}/config.json: {which}_precision_check"
    chk = c.get(f"{which}_precision_check")
    if which == "rerank" and rep_name == "norerank":
        if chk is not None:
            rep.bad(f"{w} must be null without a reranker")
        return
    if not isinstance(chk, dict):
        rep.bad(f"{w} must be the T4 precision check record ({', '.join(PRECISION_CHECK_KEYS)})")
        return
    missing = [k for k in PRECISION_CHECK_KEYS if k not in chk]
    if missing:
        rep.bad(f"{w} lacks {', '.join(missing)}")
        return
    used, req = chk["used"], chk["requested"]
    if req != "float16":
        rep.bad(f"{w}: requested is {req!r}, the run asks for float16 on the T4")
    if used != c.get(f"{which}_precision"):
        rep.bad(f"{w}: used is {used!r} but {which}_precision is {c.get(f'{which}_precision')!r}")
    if not isinstance(chk["finite"], bool):
        rep.bad(f"{w}: finite must be true or false")
    if chk["agreement"] is not None and not _is_num(chk["agreement"]):
        rep.bad(f"{w}: agreement must be a number or null")
    if chk["minimum"] != PRECISION_MINIMUM[which]:
        rep.bad(f"{w}: minimum is {chk['minimum']!r}, expected {PRECISION_MINIMUM[which]}")
    if chk["fallback"] is not (used != req):
        rep.bad(f"{w}: fallback is {chk['fallback']!r} but used is {used!r} and requested {req!r}")
    if used == "float16" and not (chk["finite"] is True and _is_num(chk["agreement"]) and chk["agreement"] >= chk["minimum"]):
        rep.bad(f"{w}: float16 kept although the probe was not finite or agreed less than the minimum")


def check_turns(label: str, turns: list[dict], spans: list[dict], config: dict, questions: list[dict],
                rep: Report, incomplete: bool = False) -> None:
    w = f"{label}/turns.jsonl"
    ids = [t.get("question_id") for t in turns]
    want = [q["id"] for q in questions]
    dup = sorted((i for i, n in Counter(ids).items() if n > 1), key=str)
    missing = [] if incomplete else sorted(set(want) - set(ids))
    extra = sorted(set(ids) - set(want), key=str)
    if missing:
        rep.bad(f"{w}: {len(missing)} question(s) missing: {', '.join(missing[:8])}{' ...' if len(missing) > 8 else ''}")
    if extra:
        rep.bad(f"{w}: {len(extra)} id(s) not in the question set: {', '.join(map(str, extra[:8]))}")
    if dup:
        rep.bad(f"{w}: duplicate question id(s): {', '.join(map(str, dup[:8]))}")
    if len(turns) != len(questions) and not incomplete:
        rep.bad(f"{w}: {len(turns)} turns, the question set has {len(questions)}")
    qtext = {q["id"]: q["question"] for q in questions}
    k_final = config.get("k_final") if isinstance(config.get("k_final"), int) else 5
    for t in turns:
        qid = t.get("question_id")
        tag = f"{w} {qid}"
        for key in TURN_STR:
            if not isinstance(t.get(key), str):
                rep.bad(f"{tag}: {key} must be a string")
        for key in TURN_LIST:
            if not isinstance(t.get(key), list) or not all(isinstance(x, str) for x in t[key]):
                rep.bad(f"{tag}: {key} must be a list of strings")
        for key in TURN_BOOL:
            if not isinstance(t.get(key), bool):
                rep.bad(f"{tag}: {key} must be true or false")
        if "wer" not in t or t["wer"] is not None:
            rep.bad(f"{tag}: wer must be null in text mode")
        if "error" not in t or not (t["error"] is None or isinstance(t["error"], str)):
            rep.bad(f"{tag}: error must be null or text")
        fr = t.get("finish_reason")
        if t.get("error"):
            if fr is not None:
                rep.bad(f"{tag}: finish_reason must be null on an LLM error")
        elif not isinstance(fr, str) or not fr.strip():
            rep.bad(f"{tag}: finish_reason must be the engine's finish reason (text) on an answered turn")
        check_numerics(tag, t, rep)
        if qid in qtext and t.get("question") != qtext[qid]:
            rep.bad(f"{tag}: question text is not the one in the question set")
        if t.get("transcript") != t.get("question"):
            rep.bad(f"{tag}: transcript must equal the question in text mode")
        if t.get("config_id") != config.get("config_id") or t.get("label") != config.get("label"):
            rep.bad(f"{tag}: config_id or label differs from config.json")
        ret = t.get("retrieved_ids")
        if isinstance(ret, list) and not 1 <= len(ret) <= k_final:
            rep.bad(f"{tag}: {len(ret)} retrieved ids, expected 1 to {k_final}")
        if all(isinstance(t.get(k), bool) for k in TURN_BOOL):
            if t["grounded_correct"] and not (t["correct"] and t["evidence_match"] and t["citation_check_ok"]):
                rep.bad(f"{tag}: grounded_correct without correct, evidence_match and citation_check_ok")
            if t["correct"] and t["abstained"]:
                rep.bad(f"{tag}: correct although abstained")
            if t["citation_ok"] and (not t["citation_check_ok"] or t["abstained"]):
                rep.bad(f"{tag}: citation_ok without a passing citation check, or after an abstention")
            if t.get("error") and (t["correct"] or t["grounded_correct"] or t["citation_ok"] or t["citation_check_ok"]):
                rep.bad(f"{tag}: an LLM error turn is scored as a success")
    errors = sum(1 for t in turns if t.get("error"))
    if errors:  # no retry, no dropping: an LLM error is a failed turn in every rate (spec: metrics on errors)
        rep.notes.append(f"{label}: {errors} of {len(turns)} turn(s) ended in an LLM error"
                         + (" (every turn: was the model server down?)" if errors == len(turns) else ""))
    truncated = sum(1 for t in turns if t.get("finish_reason") == "length")
    if truncated:
        rep.notes.append(f"{label}: {truncated} of {len(turns)} answer(s) hit the {config.get('max_tokens')}-token cap "
                         "(finish_reason length); they are scored as written")
    trace = {t.get("trace_id") for t in turns}
    by_trace: dict[str, set[str]] = {}
    spans_ok = True
    for s in spans:
        ok = (isinstance(s.get("trace_id"), str) and isinstance(s.get("stage"), str) and _is_num(s.get("start_ms"))
              and _is_num(s.get("dur_ms")) and isinstance(s.get("ok"), bool) and s.get("config_id") == config.get("config_id"))
        if not ok:
            rep.bad(f"{label}/spans.jsonl: a span lacks trace_id, stage, start_ms, dur_ms, ok or the right config_id: {s}")
            spans_ok = False
            break
        by_trace.setdefault(s["trace_id"], set()).add(s["stage"])
    if incomplete and spans_ok:  # spans are written before their turn: one question may be in flight when stopped
        orphans = set(by_trace) - trace
        if len(orphans) > 1:
            rep.bad(f"{label}/spans.jsonl: spans of {len(orphans)} question(s) with no turn (at most the one in flight)")
        if trace - set(by_trace):
            rep.bad(f"{label}/spans.jsonl: {len(trace - set(by_trace))} turn(s) with no spans")
    elif set(by_trace) != trace:
        rep.bad(f"{label}/spans.jsonl: spans cover {len(by_trace)} trace ids, turns have {len(trace)}")
    for tid, stages in by_trace.items():
        if tid in trace and not set(SPAN_STAGES) <= stages:
            rep.bad(f"{label}/spans.jsonl: {tid} lacks stage(s) {sorted(set(SPAN_STAGES) - stages)}")
            break


def check_numerics(tag: str, t: dict, rep: Report) -> None:
    """The fp16 guard's verdict on one turn (re-review item 1): degenerate, min_logprob, logprob_ok."""
    deg, low, ok = t.get("degenerate"), t.get("min_logprob"), t.get("logprob_ok")
    for key in ("degenerate", "min_logprob", "logprob_ok"):
        if key not in t:
            rep.bad(f"{tag}: {key} is missing")
    if not (deg is None or isinstance(deg, str)):
        rep.bad(f"{tag}: degenerate must be null or text (why the answer looks degenerate)")
    if not (low is None or _is_num(low)):
        rep.bad(f"{tag}: min_logprob must be a number or null")
    if ok not in (True, False, None):
        rep.bad(f"{tag}: logprob_ok must be true, false or null")
    if t.get("error"):
        if ok is not None:
            rep.bad(f"{tag}: logprob_ok must be null on an LLM error")
        if deg is not None:
            rep.bad(f"{tag}: degenerate must be null on an LLM error")
        return
    if ok is None:
        rep.bad(f"{tag}: logprob_ok must be true or false on an answered turn (the run asks for log-probabilities)")
    if ok is True and not (_is_num(low) and low >= evaluate.NUMERICS_MIN_LOGPROB):
        rep.bad(f"{tag}: logprob_ok is true but min_logprob is {low!r} (at least {evaluate.NUMERICS_MIN_LOGPROB})")
    if ok is False and low is not None and not (_is_num(low) and low < evaluate.NUMERICS_MIN_LOGPROB):
        rep.bad(f"{tag}: logprob_ok is false but min_logprob is {low!r} (false means below "
                f"{evaluate.NUMERICS_MIN_LOGPROB}, or not finite and so null)")
    # The answer alone can only flag more than the answer with its passages (a copied run is excused), so a set
    # `degenerate` must also hold without them. The passages are not in the zip, so the other direction is not checked.
    if isinstance(deg, str) and isinstance(t.get("answer"), str) and evaluate.degenerate(t["answer"]) is None:
        rep.bad(f"{tag}: degenerate is set, but the answer is not degenerate even without its passages")


def check_summary(label: str, s: dict, turns: list[dict], config: dict, rep: Report, failed: bool = False) -> None:
    w = f"{label}/summary.json"
    for key, want in (("config_id", config.get("config_id")), ("label", config.get("label")), ("simulated", False),
                      ("rubric_version", evaluate.RUBRIC_VERSION), ("n_questions", len(turns))):
        if s.get(key) != want:
            rep.bad(f"{w}: {key} is {s.get(key)!r}, expected {want!r}")
    n = len(turns) or 1
    for key, field_ in SUMMARY_RATES.items():
        got = s.get(key)
        calc = sum(t.get(field_) is True for t in turns) / n
        if not _is_num(got) or abs(got - calc) > 1e-9:
            rep.bad(f"{w}: {key} is {got!r} but the turns give {calc}")
    counts = s.get("counts")
    if not isinstance(counts, dict):
        rep.bad(f"{w}: counts must be an object (the integer count behind each rate)")
        counts = {}
    else:
        for field_ in SUMMARY_RATES.values():
            calc = sum(t.get(field_) is True for t in turns)
            got = counts.get(field_)
            if not isinstance(got, int) or isinstance(got, bool) or got != calc:
                rep.bad(f"{w}: counts.{field_} is {got!r} but the turns give {calc}")
    if s.get("abstained") != sum(t.get("abstained") is True for t in turns):
        rep.bad(f"{w}: abstained does not match the turns")
    errors = sum(1 for t in turns if t.get("error"))
    for key, calc in (("n_llm_errors", errors), ("n_truncated", sum(1 for t in turns if t.get("finish_reason") == "length"))):
        got = s.get(key)
        if not isinstance(got, int) or isinstance(got, bool) or got != calc:
            rep.bad(f"{w}: {key} is {got!r} but the turns give {calc}")
    numerics = 0
    for key, bad in NUMERICS_COUNTS.items():
        calc = sum(1 for t in turns if bad(t))
        numerics += calc
        got = s.get(key)
        if not isinstance(got, int) or isinstance(got, bool) or got != calc:
            rep.bad(f"{w}: {key} is {got!r} but the turns give {calc}")
    pre = s.get("prereg")
    if errors:  # an infrastructure failure: the step failed, and the run is never judged (D-13)
        if pre is not None:
            rep.bad(f"{w}: a prereg block over a run with {errors} LLM error(s); such a run is never judged")
        if not failed:
            rep.bad(f"{w}: {errors} LLM error(s) but failed_step is null (evaluate run exits non-zero on any LLM error)")
    if numerics:  # a numerics failure (fp16 guard): the same, never published as a prereg FAIL
        if pre is not None:
            rep.bad(f"{w}: a prereg block over a run with {numerics} numerics failure(s); such a run is never judged")
        if not failed:
            rep.bad(f"{w}: {numerics} numerics failure(s) (degenerate answers or bad token log-probabilities) but "
                    "failed_step is null (evaluate run exits non-zero on them)")
    if errors or numerics:
        return
    if not isinstance(pre, dict):
        rep.bad(f"{w}: prereg block missing (a real run is compared with the thresholds)")
        return
    for k, v in evaluate.PREREG.items():
        if pre.get(f"{k}_min") != v:
            rep.bad(f"{w}: prereg.{k}_min is {pre.get(f'{k}_min')!r}, docs/prereg.md says {v}")
        got = counts.get(SUMMARY_RATES[k])
        if isinstance(got, int) and pre.get(f"{k}_pass") != (got * 100 >= evaluate.PREREG_PCT[k] * len(turns)):
            rep.bad(f"{w}: prereg.{k}_pass is {pre.get(f'{k}_pass')!r} but {k} is {got} of {len(turns)}")


def check_verdict(run: str, files: dict[str, Path], summaries: dict[str, dict], failed: bool, rep: Report,
                  failed_step: str | None = None) -> None:
    """<RUN>-prereg.json must be what `vrag.evaluate verdict` gives for the summaries (D-12); required unless failed."""
    rel = f"{run}-prereg.json"
    if rel not in files:
        # r0 and r1 decide the verdict (D-14), so it still runs when only the no-rerank run failed
        if not failed or (failed_step == "eval-norerank" and "r0" in summaries and "r1" in summaries):
            rep.bad(f"zip: {rel} is missing (the verdict step writes it when r0 and r1 finished)")
        return
    got = _json(files[rel], rep, rel)
    if got is None:
        return
    try:
        want = evaluate.prereg_verdict(summaries, run)
    except (evaluate.VerdictError, KeyError, TypeError, ValueError) as exc:
        rep.bad(f"{rel}: there is a verdict file, but no verdict can be computed from the summaries: {exc}")
        return
    if not isinstance(got, dict):
        rep.bad(f"{rel}: not an object")
        return
    for key in sorted(set(want) | set(got)):
        if got.get(key) != want.get(key):
            rep.bad(f"{rel}: {key} does not match the summaries")


def check_smoke(run: str, files: dict[str, Path], session: dict, rep: Report) -> None:
    """<RUN>-llm-smoke.json: required and passing unless the run failed at or before the smoke (D-13)."""
    rel = f"{run}-llm-smoke.json"
    step = session.get("failed_step") if _failed(session) else None
    if rel not in files:
        if step is None or (step in STEPS and STEPS.index(step) > STEPS.index("llm-smoke")):
            rep.bad(f"zip: {rel} is missing (the smoke runs before the baseline)")
        return
    sm = _json(files[rel], rep, rel)
    if sm is None:
        return
    if not isinstance(sm, dict):
        rep.bad(f"{rel}: not an object")
        return
    url = sm.get("llm_base_url")
    if sm.get("label") == HOSTED_LABEL or not isinstance(url, str) or is_hosted_url(url) or \
            any(nvidia_hosted_hosts(v) for _, v in _walk_strings(sm)):
        rep.bad(f"{rel}: D-2: the smoke did not run on a local open-weights engine ({url!r}); the zip is refused")
    if sm.get("llm_model") != EXPECTED_LLM:
        rep.bad(f"{rel}: llm_model is {sm.get('llm_model')!r}, D-8 says {EXPECTED_LLM!r}")
    if sm.get("llm_revision") != LLM_REVISION:
        rep.bad(f"{rel}: llm_revision is {sm.get('llm_revision')!r}, the pinned commit is {LLM_REVISION}")
    if not isinstance(sm.get("ok"), bool):
        rep.bad(f"{rel}: ok must be true or false")
    elif sm["ok"] is False and step != "llm-smoke":
        rep.bad(f"{rel}: the smoke failed, so failed_step must be 'llm-smoke', not {step!r}")
    if not isinstance(sm.get("results"), list):
        rep.bad(f"{rel}: results must be a list")


def check_backend_smoke(run: str, files: dict[str, Path], session: dict, rep: Report) -> None:
    """<RUN>-backend-smoke.json: required once the backend-smoke step has run, and passing unless that step failed (D-15)."""
    rel = f"{run}-backend-smoke.json"
    step = session.get("failed_step") if _failed(session) else None
    if rel not in files:
        if step is None or (step in STEPS and STEPS.index(step) > STEPS.index("backend-smoke")):
            rep.bad(f"zip: {rel} is missing (the backend smoke runs before the engine)")
        return
    sm = _json(files[rel], rep, rel)
    if sm is None:
        return
    if not isinstance(sm, dict):
        rep.bad(f"{rel}: not an object")
        return
    ok = sm.get("ok")
    if not isinstance(ok, bool):
        rep.bad(f"{rel}: ok must be true or false")
    elif ok is False and step != "backend-smoke":
        rep.bad(f"{rel}: the backend smoke failed, so failed_step must be 'backend-smoke', not {step!r}")
    for key, model in (("embed_revision", EXPECTED_EMBED), ("rerank_revision", EXPECTED_RERANK)):
        if sm.get(key) != MODEL_REVISIONS[model]:
            rep.bad(f"{rel}: {key} is {sm.get(key)!r}, the pinned commit is {MODEL_REVISIONS[model]}")
    if ok is True:
        for key in ("embed_precision", "rerank_precision"):
            if sm.get(key) not in PRECISIONS:
                rep.bad(f"{rel}: {key} is {sm.get(key)!r}, not one of {PRECISIONS}")


def validate(files: dict[str, Path], exp: Expected, tag: str | None, rep: Report, questions: list[dict]) -> Landing:
    run = re.match(rf"^({RUN_ID})-", min(files)).group(1) if files else None
    land = Landing(rep, run=run)
    if run is None:
        rep.bad("zip: no run files")
        return land
    check_text(files, rep)
    check_secrets(files, rep)
    session = {}
    if f"{run}-session.json" not in files:
        rep.bad(f"zip: {run}-session.json is missing (it carries failed_step and the provenance)")
    else:
        session = _json(files[f"{run}-session.json"], rep, f"{run}-session.json")
        if session is not None:
            check_session(session, run, exp, tag, rep)
            for key, val in _walk_strings(session):
                for host in hosted_requests(val):
                    rep.bad(f"{run}-session.json: D-2: {key} names a request to the hosted endpoint {host}")
        session = session if isinstance(session, dict) else {}
    land.session = session
    failed = _failed(session)
    land.status = "partial" if failed else "complete"
    if f"{run}-pip-freeze.txt" not in files:
        rep.bad(f"zip: {run}-pip-freeze.txt is missing (the venv's packages, written by the session cell)")
    check_backend_smoke(run, files, session, rep)
    check_smoke(run, files, session, rep)
    configs = {}
    for rep_name in REPS:
        rels = {f: f"{run}-{rep_name}/{f}" for f in RUN_FILES}
        present = [f for f, r in rels.items() if r in files]
        if not present:
            if not failed:
                rep.bad(f"zip: run {run}-{rep_name} is missing, and failed_step does not explain it")
            continue
        absent = [f for f in RUN_FILES if f not in present]
        # A budget kill of this run's own step leaves config, turns and spans but no summary (re-review item 11).
        incomplete = absent == ["summary.json"] and failed and session.get("failed_step") == f"eval-{rep_name}"
        if absent and not incomplete:
            rep.bad(f"zip: {run}-{rep_name} lacks {', '.join(absent)}")
            continue
        if incomplete:
            land.incomplete.append(rep_name)
        cfg, summ = check_run(rep_name, run, files[rels["config.json"]].parent, exp, questions, exp.sha, session, rep,
                              failed, incomplete)
        configs[rep_name] = cfg
        if summ:
            land.summaries[rep_name] = summ
    if "r0" in configs and "r1" in configs and configs["r0"] and configs["r1"]:
        for key in CONFIG_SAME_ACROSS_RERUN:
            if configs["r0"].get(key) != configs["r1"].get(key):
                rep.bad(f"{run}: the seeded rerun differs from the baseline in config.{key}")
    if "norerank" in configs and "r0" in configs and configs["norerank"] and configs["r0"]:
        for key in CONFIG_SAME_FOR_NORERANK:
            if configs["norerank"].get(key) != configs["r0"].get(key):
                rep.bad(f"{run}: the no-rerank run differs from the baseline in config.{key}")
    check_verdict(run, files, land.summaries, failed, rep, session.get("failed_step"))
    return land


def _walk_strings(obj, path=""):
    if isinstance(obj, str):
        yield path or "value", obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from _walk_strings(v, f"{path}.{k}" if path else str(k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _walk_strings(v, f"{path}[{i}]")


# ---------- step 4: land ----------


def copy_into(raw: Path, files: dict[str, Path], run: str, record: dict, rep: Report, root: Path) -> list[Path]:
    """Copy the checked files into `raw`, refusing to touch an existing run. All or nothing."""
    if raw.is_symlink() or (raw.exists() and not raw.resolve().is_relative_to(root.resolve())):
        rep.bad(f"land: {raw} is a link or resolves outside the repo")
        return []
    existing = sorted(p.name for p in raw.glob(f"{run}-*")) if raw.is_dir() else []
    if existing:
        rep.bad(f"land: refusing to overwrite run {run}: results/raw already has {', '.join(existing)}")
        return []
    targets = {raw / rel: src for rel, src in files.items()}
    targets[raw / f"{run}-landing.json"] = None
    created: list[Path] = []
    try:
        for target, src in sorted(targets.items()):
            target.parent.mkdir(parents=True, exist_ok=True)
            with open(target, "xb") as dst:
                created.append(target)
                dst.write(src.read_bytes() if src is not None else (json.dumps(record, indent=1, sort_keys=True) + "\n").encode())
    except OSError as exc:
        for p in created:
            p.unlink(missing_ok=True)
        rep.bad(f"land: copy failed and was undone: {exc}")
        return []
    return created


def land(zip_path: Path, repo: Path = REPO_ROOT, expect_sha: str | None = None, tag: str | None = None,
         check_only: bool = False, raw: Path | None = None) -> Landing:
    """`raw` is where the run folders go; the default is <repo>/results/raw, where the contract tests look."""
    rep = Report()
    zip_path = Path(zip_path)
    land_ = Landing(rep)
    exp = resolve_expected(repo, expect_sha, tag, rep)
    land_.expected = exp
    if exp is None:
        return land_
    tag_name = tag or (notebook_tag(repo) if not expect_sha else None)
    try:
        if zip_path.stat().st_size > MAX_ARCHIVE_BYTES:
            rep.bad(f"zip: {zip_path.stat().st_size} bytes, at most {MAX_ARCHIVE_BYTES}")
            return land_
        land_.zip_sha256 = hashlib.sha256(zip_path.read_bytes()).hexdigest()
        zf = zipfile.ZipFile(zip_path)
    except (OSError, zipfile.BadZipFile) as exc:
        rep.bad(f"zip: cannot be read as a zip: {exc}")
        return land_
    with zf, tempfile.TemporaryDirectory(prefix="vrag-land-") as tmp:
        infos = inspect_members(zf, rep)
        if rep.problems:
            return land_
        files = extract(zf, infos, Path(tmp), rep)
        if rep.problems:
            return land_
        questions = question_rows(exp.questions, rep)
        if rep.problems:
            return land_
        res = validate(files, exp, tag_name, rep, questions)
        res.zip_sha256, res.expected = land_.zip_sha256, exp
        if rep.problems:
            return res
        if not check_only:
            record = {"status": res.status, "run": res.run, "failed_step": res.session.get("failed_step"),
                      "error": res.session.get("error"), "zip_sha256": res.zip_sha256, "expected_git_sha": exp.sha,
                      "expected_tag": exp.tag, "prereg_sha256": res.session.get("prereg_sha256"),
                      "files": sorted(files), "incomplete_runs": res.incomplete, "landed_by": "vrag.land"}
            dest = Path(raw) if raw is not None else Path(repo) / "results" / "raw"
            res.landed = copy_into(dest, files, res.run, record, rep, Path(repo) if raw is None else dest.parent)
        return res


def check_landed(repo: Path = REPO_ROOT) -> dict[str, Report]:
    """Re-check every run committed under results/raw against the same contract `land` used: the files on disk are
    the ones that landed (hosted output never in them, 100 questions, provenance). One Report per run id."""
    raw = Path(repo) / "results" / "raw"
    out: dict[str, Report] = {}
    for rec in sorted(raw.glob("n11-*-landing.json")):
        rep = Report()
        try:
            record = json.loads(rec.read_text(encoding="utf-8"))
            run = record["run"]
            sha = record["expected_git_sha"]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            rep.bad(f"{rec.name}: unreadable landing record: {exc!r}")
            out[rec.name] = rep
            continue
        out[run] = rep
        files = {p.relative_to(raw).as_posix(): p for p in raw.rglob("*")
                 if p.is_file() and p.relative_to(raw).as_posix().startswith(f"{run}-") and p != rec}
        exp = resolve_expected(Path(repo), sha, record.get("expected_tag"), rep)
        if exp is None:
            continue
        res = validate(files, exp, record.get("expected_tag"), rep, question_rows(exp.questions, rep))
        if res.status != record.get("status"):
            rep.bad(f"{rec.name}: status is {record.get('status')!r} but the files say {res.status!r}")
        if sorted(files) != record.get("files"):
            rep.bad(f"{rec.name}: the files on disk are not the ones that landed")
        if res.incomplete != record.get("incomplete_runs"):
            rep.bad(f"{rec.name}: incomplete_runs is {record.get('incomplete_runs')!r} but the files say {res.incomplete!r}")
    for p in sorted(raw.rglob("*")) if raw.is_dir() else []:
        m = re.match(rf"^({RUN_ID})-", p.relative_to(raw).as_posix())
        if p.is_file() and m and m.group(1) not in out:
            out.setdefault(m.group(1), Report()).bad(
                f"results/raw holds files of run {m.group(1)} without a landing record: not landed with vrag.land")
    return out


# ---------- step 5: what to tell the owner ----------


def gates_test_command(repo: Path) -> str:
    for line in (repo / "harness" / "gates.tsv").read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) == 3 and parts[0] == "tests":
            return parts[2]
    return "<tests gate not found in harness/gates.tsv>"


def proof_tests(repo: Path, cap: str = "VR-01") -> list[str]:
    for line in (repo / "docs" / "graph" / "catalog.tsv").read_text(encoding="utf-8").splitlines():
        cols = line.split("\t")
        if cols and cols[0] == cap and len(cols) > 3:
            return [f"{m.group(1)}::{m.group(2)}" for m in re.finditer(r'\w+=(\S+?\.py)›"([^"]+)"', cols[3])]
    return []


def compute_log_row(res: Landing) -> str:
    s = res.session
    gpus = Counter(g.split(",")[0].strip() for g in s.get("gpus", []))
    drivers = sorted({g.split(",")[1].strip() for g in s.get("gpus", [])})
    gpu = " + ".join(f"{n} x {name}" for name, n in gpus.items()) + f" (driver {', '.join(drivers)})"
    what = (f"N1.1 text RAG baseline on {s.get('llm_model')}: baseline, seeded rerun, no-rerank run; tag {s.get('repo_tag')}"
            + (f"; PARTIAL, failed at {s['failed_step']}" if res.status == "partial" else ""))
    runs = ", ".join(f"{res.run}-{r}" for r in REPS if r in res.summaries)
    cells = [str(s.get("finished_at", "")[:10]), "Kaggle", gpu, str(s.get("session_hours")), "0", what, runs]
    return "| " + " | ".join(c.replace("|", "/") for c in cells) + " |"


def results_table(res: Landing) -> list[str]:
    out = []
    for r, s in res.summaries.items():
        pre = s.get("prereg", {})
        out.append(f"  {r:9} answer_correctness {s['answer_correctness']:.3f} (prereg {'pass' if pre.get('answer_correctness_pass') else 'FAIL'}), "
                   f"grounded_correct {s['grounded_correct']:.3f} (prereg {'pass' if pre.get('grounded_correct_pass') else 'FAIL'}), "
                   f"citation_accuracy {s['citation_accuracy']:.3f}, abstained {s['abstained']}")
    a, b = res.summaries.get("r0"), res.summaries.get("r1")
    if a and b:
        n = a["n_questions"]
        for k in ("answer_correctness", "grounded_correct"):
            diff = abs(a["counts"][SUMMARY_RATES[k]] - b["counts"][SUMMARY_RATES[k]])  # counts, never floats (D-12)
            ok = diff * 100 <= evaluate.RERUN_MAX_PP * n
            out.append(f"  seeded rerun {k}: {diff * 100 / n:.1f} pp apart (prereg bound 2 pp: {'ok' if ok else 'FAIL'})")
    return out


def next_commands(res: Landing, repo: Path) -> list[str]:
    test = gates_test_command(repo)
    proofs = " ".join(proof_tests(repo))
    status = "partial" if res.status == "partial" else "measured"
    cmds = [
        f"cd {repo}",
        "# 1. add the compute-log row above to docs/compute-log.md (this tool does not edit it)",
        f"{test} {proofs}".rstrip() + "   # VR-01 contract tests, now with results present",
        test + "   # the whole suite",
        "uv run ruff check .",
        "python3 harness/node_converge.py N1.1",
        f"git add results/raw/{res.run}-* docs/compute-log.md",
        f'git commit -m "N1.1: {status} baseline results ({res.run})"',
        "# hand off to the verifier; only the verifier flips VR-01. Do not push without the owner's go.",
    ]
    return cmds


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("zip", type=Path, help="n11_results.zip from the Kaggle notebook's Output panel")
    ap.add_argument("--tag", help="the tag the notebook cloned (default: its REPO_TAG)")
    ap.add_argument("--expect-sha", help="the 40-hex commit the run must have cloned (instead of reading the tag)")
    ap.add_argument("--repo", type=Path, default=REPO_ROOT, help=argparse.SUPPRESS)
    ap.add_argument("--check", action="store_true", help="validate only; copy nothing")
    args = ap.parse_args(argv)
    res = land(args.zip, args.repo, args.expect_sha, args.tag, check_only=args.check)
    exp = res.expected
    print(f"zip: {args.zip} (sha256 {res.zip_sha256 or 'n/a'})")
    if exp:
        print(f"expected: sha {exp.sha}" + (f" (tag {exp.tag})" if exp.tag else "") + f"; questions and prereg from {exp.source}")
    if res.report.problems:
        print(f"FAIL: {len(res.report.problems)} problem(s); nothing landed")
        for p in res.report.problems:
            print(f"  - {p}")
        return 1
    label = "partial: failed_step=" + str(res.session.get("failed_step")) if res.status == "partial" else "complete"
    print(f"PASS ({label}); run {res.run}")
    for line in results_table(res):
        print(line)
    for note in res.report.notes:
        print(f"NOTE: {note}")
    if args.check:
        print("checked only (--check): nothing was copied")
        return 0
    print("landed:")
    for p in res.landed:
        print(f"  {p.relative_to(args.repo)}")
    print("\ncompute-log row (docs/compute-log.md):")
    print(compute_log_row(res))
    print("\nnext commands:")
    for c in next_commands(res, Path(args.repo)):
        print(f"  {c}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

