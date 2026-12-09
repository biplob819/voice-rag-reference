"""Made-up results zips for tests/test_n11_land.py.

Every run folder is written by the real `vrag.evaluate run` command (the real backends classes over the fake GPU
stack in tests/n11_fakes.py, the real OpenAI-compatible client against a fake LLM server, the real 100 questions over
the small fixture docs), and so are the LLM smoke record (`llm-smoke`) and the verdict file (`verdict`). Only the
fields that differ on Kaggle are then relabelled: the commit, the corpus commit (the fixture docs have no
manifest), the server URL (the fake server's port) and the time. Precision, revisions, sampling and every score
come from the real writer (L-5). The session file is written here, as the notebook writes it; the notebook's own
session file is checked against the same contract in tests/test_n11_notebook.py. Nothing here is a result.
"""
from __future__ import annotations

import functools
import hashlib
import json
import stat
import subprocess
import tempfile
import zipfile
from pathlib import Path

from n11_fakes import LLMServer, fake_gpu_stack

from vrag import evaluate
from vrag.backends import MODEL_LICENCES, MODEL_REVISIONS
from vrag.corpus import PINNED_COMMIT
from vrag.land import EXPECTED_LLM

ROOT = Path(__file__).resolve().parents[1]
DOCS = Path(__file__).parent / "fixtures" / "k8s_docs"
QUESTIONS = ROOT / "data" / "questions" / "k8s_text_v1.jsonl"
RUN = "n11-20261207T101500Z"
TAG = "n11-measured-v2"
REVISION = dict(MODEL_REVISIONS)
KAGGLE_URL = "http://127.0.0.1:8000/v1"
SERVE_ARGS = (f"--revision {MODEL_REVISIONS[EXPECTED_LLM]} --tokenizer-revision {MODEL_REVISIONS[EXPECTED_LLM]} "
              "--dtype half --max-model-len 8192 --gpu-memory-utilization 0.85 --no-enable-prefix-caching "
              "--generation-config vllm --attention-backend TRITON_ATTN --seed 0")


@functools.cache
def questions() -> list[dict]:
    return evaluate.load_questions(QUESTIONS)


def make_repo(tmp: Path) -> tuple[Path, str]:
    """A throwaway git repo holding what the landing tool reads at the tag: questions, prereg, gates, catalog."""
    repo = tmp / "repo"
    for rel in ("data/questions/k8s_text_v1.jsonl", "docs/prereg.md", "harness/gates.tsv", "docs/graph/catalog.tsv",
                "notebooks/kaggle/n11_text_rag_baseline.ipynb"):
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_bytes((ROOT / rel).read_bytes())
    env = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@example.invalid", "HOME": str(tmp), "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin"}
    for cmd in (["init", "-q"], ["add", "."], ["commit", "-q", "-m", "fixture"], ["tag", TAG]):
        subprocess.run(["git", *cmd], cwd=repo, env=env, check=True, capture_output=True)
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, env=env, check=True, capture_output=True, text=True).stdout.strip()
    return repo, sha


@functools.cache
def _written() -> dict[str, bytes]:
    """The real writer's files for r0, r1, norerank and the smoke, as the fake stack produces them (before relabelling)."""
    files: dict[str, bytes] = {}
    with tempfile.TemporaryDirectory() as tmp, fake_gpu_stack(), LLMServer(model=EXPECTED_LLM) as srv:
        for rep in ("r0", "r1", "norerank"):
            out = Path(tmp) / "raw" / f"{RUN}-{rep}"
            args = ["run", "--backend", "local", "--docs", str(DOCS), "--questions", str(QUESTIONS), "--out", str(out),
                    "--root", tmp, "--run-id", f"{RUN}-{rep}", "--config-id", "no-rerank" if rep == "norerank" else "baseline",
                    "--llm-model", EXPECTED_LLM, "--llm-base-url", srv.url, "--seed", "0", "--embed-device", "cuda:0",
                    "--rerank-device", "cuda:0", "--dtype", "float16"]
            code = evaluate.main([*args, "--no-rerank"] if rep == "norerank" else args)
            assert code == 0, f"the real writer failed for {rep} ({code})"
            for name in ("config.json", "summary.json", "turns.jsonl", "spans.jsonl"):
                files[f"{RUN}-{rep}/{name}"] = (out / name).read_bytes()
        backend = Path(tmp) / "backend-smoke.json"
        assert evaluate.main(["backend-smoke", "--embed-device", "cuda:0", "--rerank-device", "cuda:0", "--dtype", "float16",
                              "--out", str(backend)]) == 0
        files[f"{RUN}-backend-smoke.json"] = backend.read_bytes()
        smoke = Path(tmp) / "smoke.json"
        assert evaluate.main(["llm-smoke", "--questions", str(QUESTIONS), "--llm-base-url", srv.url, "--llm-model",
                              EXPECTED_LLM, "--seed", "0", "--out", str(smoke)]) == 0
        files[f"{RUN}-llm-smoke.json"] = smoke.read_bytes()
    return files


def _relabel(sha: str) -> dict[str, bytes]:
    files = dict(_written())
    for rel in [r for r in files if r.endswith("/config.json")]:
        cfg = json.loads(files[rel])
        cfg.update(git_sha=sha, corpus_commit=PINNED_COMMIT, llm_base_url=KAGGLE_URL, created_utc="2026-12-07T10:15:00+00:00")
        files[rel] = (json.dumps(cfg, indent=1, sort_keys=True) + "\n").encode()
    smoke = json.loads(files[f"{RUN}-llm-smoke.json"])
    smoke.update(llm_base_url=KAGGLE_URL)
    files[f"{RUN}-llm-smoke.json"] = (json.dumps(smoke, indent=1, sort_keys=True) + "\n").encode()
    return files


def verdict_bytes(files: dict[str, bytes]) -> bytes:
    """<RUN>-prereg.json as `vrag.evaluate verdict` writes it for these summaries (norerank may be missing)."""
    with tempfile.TemporaryDirectory() as tmp:
        for rep in ("r0", "r1", "norerank"):
            if f"{RUN}-{rep}/summary.json" in files:
                (Path(tmp) / f"{RUN}-{rep}").mkdir()
                (Path(tmp) / f"{RUN}-{rep}" / "summary.json").write_bytes(files[f"{RUN}-{rep}/summary.json"])
        assert evaluate.main(["verdict", "--raw", tmp, "--run", RUN]) == 0
        return (Path(tmp) / f"{RUN}-prereg.json").read_bytes()


def session(sha: str, failed_step: str | None = None) -> dict:
    prereg = (ROOT / "docs" / "prereg.md").read_bytes()
    s = {
        "provider": "kaggle", "repo_tag": TAG, "commit": sha, "llm_model": EXPECTED_LLM, "llm_serve_args": SERVE_ARGS,
        "llm_extra_body": "", "vllm_spec": "vllm==0.34.0", "vllm_extra": "-c notebooks/kaggle/venv-cuda13.txt",
        "install_branch": "cuda13-pypi", "driver_cuda": 13.0, "run": RUN, "cuda_device_order": "PCI_BUS_ID",
        "hf_token_set": False,
        "gpus": ["Tesla T4, 580.178.04, 15360 MiB", "Tesla T4, 580.178.04, 15360 MiB"], "kernel_python": "3.11.13",
        "vllm": "0.34.0", "torch": "2.14.0+cu130", "torch_cuda": "13.0", "transformers": "5.22.2",
        "sentence_transformers": "6.3.0",
        "steps_min": {"clone": 0.2, "install": 6.1, "eval-r0": 21.0}, "deadline_h": 9.0,
        "session_hours": 1.234, "finished_at": "2026-12-07T11:30:00Z", "failed_step": failed_step, "error": None,
        "error_tail": None, "prereg_sha256": hashlib.sha256(prereg).hexdigest(), "model_revisions": dict(MODEL_REVISIONS),
        "model_licences": dict(MODEL_LICENCES),
    }
    if failed_step:
        s.update(error=f"step {failed_step} failed (exit 1) after 3.0 min", error_tail=["Traceback ...", "RuntimeError: x"])
    return s


@functools.cache
def _files(sha: str, failed_step: str | None, reps: tuple[str, ...]) -> dict[str, bytes]:
    written = _relabel(sha)
    files = {rel: data for rel, data in written.items() if rel.split("/")[0].removeprefix(f"{RUN}-") in reps}
    if failed_step != "llm-smoke":
        files[f"{RUN}-llm-smoke.json"] = written[f"{RUN}-llm-smoke.json"]
    files[f"{RUN}-backend-smoke.json"] = written[f"{RUN}-backend-smoke.json"]
    if {"r0", "r1"} <= set(reps) and failed_step in (None, "eval-norerank"):  # the verdict step runs after both
        files[f"{RUN}-prereg.json"] = verdict_bytes(files)
    files[f"{RUN}-session.json"] = (json.dumps(session(sha, failed_step), indent=1, sort_keys=True) + "\n").encode()
    files[f"{RUN}-vllm.log"] = b"INFO vllm started\nINFO served 303 requests\n"
    files[f"{RUN}-pip-freeze.txt"] = b"vllm==0.34.0\ntorch==2.14.0\n"
    return files


class Bundle:
    """The files of one results zip, as {path under results/raw/: bytes}; tests edit them, then write the zip."""

    def __init__(self, sha: str, failed_step: str | None = None, reps: tuple[str, ...] = ("r0", "r1", "norerank")):
        self.sha = sha
        self.files = dict(_files(sha, failed_step, reps))

    def json(self, rel: str):
        return json.loads(self.files[rel])

    def set_json(self, rel: str, obj) -> None:
        self.files[rel] = (json.dumps(obj, indent=1, sort_keys=True) + "\n").encode()

    def edit(self, rel: str, fn) -> None:
        obj = self.json(rel)
        fn(obj)
        self.set_json(rel, obj)

    def turns(self, rep: str) -> list[dict]:
        return [json.loads(x) for x in self.files[f"{RUN}-{rep}/turns.jsonl"].decode().splitlines()]

    def set_turns(self, rep: str, rows: list[dict]) -> None:
        self.files[f"{RUN}-{rep}/turns.jsonl"] = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode()

    def edit_turns(self, rep: str, fn) -> None:
        rows = self.turns(rep)
        fn(rows)
        self.set_turns(rep, rows)

    def refresh_verdict(self) -> None:
        """Rewrite <RUN>-prereg.json from the current summaries, as the notebook's verdict step would. When no verdict
        can be computed (a run with an LLM error), the old file is left, as a stale or tampered one would be."""
        try:
            evaluate.prereg_verdict({r: self.json(f"{RUN}-{r}/summary.json") for r in ("r0", "r1", "norerank")
                                     if f"{RUN}-{r}/summary.json" in self.files}, RUN)
        except evaluate.VerdictError:
            return
        self.files[f"{RUN}-prereg.json"] = verdict_bytes(self.files)

    def resummarize(self, rep: str) -> None:
        """Rewrite a run's summary from its edited turns with the real summarizer, then the verdict file."""
        self.set_json(f"{RUN}-{rep}/summary.json", evaluate.summarize(self.turns(rep), self.json(f"{RUN}-{rep}/config.json")))
        if f"{RUN}-prereg.json" in self.files:
            self.refresh_verdict()

    def make_incomplete(self, rep: str, keep: int) -> None:
        """What a budget kill leaves: config.json, the first `keep` turns and their spans, no summary.json."""
        del self.files[f"{RUN}-{rep}/summary.json"]
        rows = self.turns(rep)[:keep]
        self.set_turns(rep, rows)
        traces = {r["trace_id"] for r in rows}
        spans = [ln for ln in self.files[f"{RUN}-{rep}/spans.jsonl"].decode().splitlines()
                 if json.loads(ln)["trace_id"] in traces]
        self.files[f"{RUN}-{rep}/spans.jsonl"] = "".join(ln + "\n" for ln in spans).encode()

    def entries(self) -> dict[str, bytes]:
        return {f"results/raw/{rel}": data for rel, data in self.files.items()}

    def write_zip(self, dest: Path, extra: dict[str, bytes] | None = None, dirs: bool = True) -> Path:
        write_zip(dest, {**self.entries(), **(extra or {})}, dirs=dirs)
        return dest


def write_zip(dest: Path, entries: dict[str, bytes], symlinks: dict[str, str] | None = None, dirs: bool = True) -> None:
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as zf:
        if dirs:  # `zip -r` writes folder entries too
            for d in ("results/", "results/raw/"):
                zf.writestr(zipfile.ZipInfo(d), b"")
        for name, data in entries.items():
            zf.writestr(name, data)  # writestr keeps odd names as given: ../x, /abs, ...
        for name, target in (symlinks or {}).items():
            info = zipfile.ZipInfo(name)
            info.create_system = 3
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            zf.writestr(info, target)
