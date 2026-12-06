"""Made-up results zips for tests/test_n11_land.py.

The run folders are written by the real evaluate.py (fake LLM, small fixture docs, the real 100 questions), then
relabelled as the Kaggle run, so the field names are the ones the scorer really writes. Nothing here is a result.
"""
from __future__ import annotations

import copy
import functools
import hashlib
import json
import stat
import subprocess
import tempfile
import zipfile
from pathlib import Path

from vrag import evaluate
from vrag.corpus import PINNED_COMMIT
from vrag.ingest import chunk_corpus
from vrag.land import EXPECTED_EMBED, EXPECTED_LLM, EXPECTED_RERANK
from vrag.llm import OPEN_WEIGHTS_LABEL, ExtractiveFakeLLM
from vrag.rag import TextRAG
from vrag.retrieve import HashingEmbedder, InMemoryStore, OverlapReranker, Retriever

ROOT = Path(__file__).resolve().parents[1]
DOCS = Path(__file__).parent / "fixtures" / "k8s_docs"
RUN = "n11-20261207T101500Z"
TAG = "n11-measured-v1"
REVISION = {EXPECTED_LLM: "1" * 40, EXPECTED_EMBED: "2" * 40, EXPECTED_RERANK: "3" * 40}


@functools.cache
def questions() -> list[dict]:
    return evaluate.load_questions(ROOT / "data" / "questions" / "k8s_text_v1.jsonl")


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
def _scored(config_id: str, rerank: bool) -> tuple[list[dict], list[dict]]:
    retriever = Retriever(chunk_corpus(DOCS), HashingEmbedder(), InMemoryStore(), OverlapReranker() if rerank else None,
                          k_search=20, k_final=5)
    retriever.index()
    cfg = {"config_id": config_id, "label": OPEN_WEIGHTS_LABEL, "simulated": False}
    return evaluate.run_eval(questions(), TextRAG(retriever, ExtractiveFakeLLM()), cfg)


def run_config(rep: str, sha: str) -> dict:
    qbytes = (ROOT / "data" / "questions" / "k8s_text_v1.jsonl").read_bytes()
    return {
        "run_id": f"{RUN}-{rep}", "config_id": "no-rerank" if rep == "norerank" else "baseline", "backend": "local",
        "label": OPEN_WEIGHTS_LABEL, "simulated": False, "retrieval": "open-weights", "embed_model": EXPECTED_EMBED,
        "embed_precision": "float16", "rerank_model": None if rep == "norerank" else EXPECTED_RERANK,
        "rerank_precision": None if rep == "norerank" else "float16", "llm_model": EXPECTED_LLM,
        "llm_base_url": "http://127.0.0.1:8000/v1", "llm_extra_body": None, "seed": 0, "temperature": 0.0, "k_search": 20,
        "k_final": 5, "max_chars": 1500, "n_chunks": 5323, "corpus_commit": PINNED_COMMIT,
        "questions_sha256": hashlib.sha256(qbytes).hexdigest(), "rubric_version": evaluate.RUBRIC_VERSION, "git_sha": sha,
        "created_utc": "2026-12-07T10:15:00+00:00",
    }


def session(sha: str, failed_step: str | None = None) -> dict:
    prereg = (ROOT / "docs" / "prereg.md").read_bytes()
    s = {
        "provider": "kaggle", "repo_tag": TAG, "llm_model": EXPECTED_LLM,
        "llm_serve_args": "--dtype half --max-model-len 8192 --gpu-memory-utilization 0.85 --no-enable-prefix-caching --seed 0",
        "llm_extra_body": "", "vllm_spec": "vllm==0.32.0", "driver_cuda": 12.4, "run": RUN,
        "gpus": ["Tesla T4, 550.54.15, 15360 MiB", "Tesla T4, 550.54.15, 15360 MiB"], "kernel_python": "3.11.13",
        "vllm": "0.32.0", "torch": "2.9.0", "torch_cuda": "12.9", "transformers": "4.57.0", "sentence_transformers": "5.1.0",
        "session_hours": 1.234, "finished_at": "2026-12-07T11:30:00Z", "failed_step": failed_step,
        "prereg_sha256": hashlib.sha256(prereg).hexdigest(), "model_revisions": dict(REVISION),
    }
    if failed_step:
        s["error"] = "vLLM exited; see the log"
    return s


@functools.cache
def _files(sha: str, failed_step: str | None, reps: tuple[str, ...]) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    for rep in reps:
        cid = "no-rerank" if rep == "norerank" else "baseline"
        turns, spans = _scored(cid, rep != "norerank")
        turns, spans = copy.deepcopy(turns), copy.deepcopy(spans)
        cfg = run_config(rep, sha)
        with tempfile.TemporaryDirectory() as tmp:  # the real writer: same bytes, same names
            evaluate.write_run(Path(tmp) / "x", turns, spans, evaluate.summarize(turns, cfg), cfg)
            for name in ("config.json", "summary.json", "turns.jsonl", "spans.jsonl"):
                files[f"{RUN}-{rep}/{name}"] = (Path(tmp) / "x" / name).read_bytes()
    files[f"{RUN}-session.json"] = (json.dumps(session(sha, failed_step), indent=1, sort_keys=True) + "\n").encode()
    files[f"{RUN}-vllm.log"] = b"INFO vllm started\nINFO served 300 requests\n"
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
