"""Runs the N4.2 Kaggle notebook itself on CPU, cell by cell, with the stand-ins of tests/n11_fakes.py (git, nvidia-smi,
pip, uv, the venv's python with the fake heavy modules, vllm, whose fake engine routes as vrag.agent2.RouterFakeLLM
when a request carries `structured_outputs`, and otherwise answers as N1.1's extractive fake).
Nothing here is a result.

The remote the notebook clones is this working tree's code and data, committed and tagged, with the owner's N4.2
readings filled in by the test (`readings`; OWNER TO SET in the real src/vrag/agent2_prereg.py until the owner answers).
"""
from __future__ import annotations

import contextlib
import json
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path

from n11_fakes import free_port, install_tools
from n21_fakes import Run, _secrets_module, _Tee

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "kaggle" / "n42_agent_step_v2.ipynb"
TAG = "n42-measured-v1"
READINGS = {"design": "router-call", "max_drop": "2", "guard_metrics": "correct+grounded+citation-check", "guard_reference": "in-session",
            "guard_set": "original-100", "trigger_reading": "report", "rerun_scope": "step",
            "unneeded_actions": "report", "voice_measure": "text-only", "smoke_min_actions": "1"}
UNSET = dict.fromkeys(READINGS, "OWNER TO SET")
REMOTE_FILES = ("data/questions/k8s_text_v1.jsonl", "data/questions/k8s_agent_v1.jsonl", "docs/prereg.md",
                "notebooks/kaggle/n42_agent_step_v2.ipynb", "notebooks/kaggle/venv-cuda13.txt", "pyproject.toml")


def notebook() -> dict:
    return json.loads(NB.read_text())


def code_cells() -> list[str]:
    return ["".join(c["source"]) for c in notebook()["cells"] if c["cell_type"] == "code"]


def text() -> str:
    return "\n".join("".join(c["source"]) for c in notebook()["cells"])


def helpers(**replace) -> dict:
    """Cell 1 (settings and helpers) executed on its own, with some settings replaced line by line."""
    src = code_cells()[0]
    for name, value in replace.items():
        lines = [ln for ln in src.splitlines() if ln.startswith(f"{name} = ")]
        assert len(lines) == 1, f"cell 1 must set {name} on exactly one line"
        src = src.replace(lines[0], f"{name} = {value!r}")
    ns: dict = {}
    exec(compile(src, "cell1", "exec"), ns)  # noqa: S102 - our own notebook, read from this repo
    return ns


def _replace_readings(path: Path, readings: dict) -> None:
    src = path.read_text()
    start = src.index("READINGS = ")
    end = src.index("\n", src.index(")", start)) if src[start:].startswith("READINGS = dict.fromkeys") else \
        src.index("}", start) + 1
    path.write_text(src[:start] + f"READINGS = {readings!r}" + src[end:])


def make_remote(base: Path, readings: dict | None, tag: str = TAG) -> tuple[Path, str]:
    """What `git clone --branch <tag>` gets: this tree's vrag and data, with the readings given (None: the tree's)."""
    repo = base / "voice-rag-reference"
    shutil.copytree(ROOT / "src" / "vrag", repo / "src" / "vrag", ignore=shutil.ignore_patterns("__pycache__"))
    for rel in REMOTE_FILES:
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, repo / rel)
    if readings is not None:
        _replace_readings(repo / "src" / "vrag" / "agent2_prereg.py", readings)
    env = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@example.invalid", "HOME": str(base), "PATH": os.environ["PATH"]}
    for cmd in (["init", "-q"], ["add", "."], ["commit", "-q", "-m", "tagged"], ["tag", tag]):
        subprocess.run(["git", *cmd], cwd=repo, env=env, check=True, capture_output=True)
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()
    return repo, sha


def run_notebook(tmp: Path, mp, remote: tuple[Path, str], fail: str = "", llm: str = "ok", budgets=None,
                 settings=None, keep_work: bool = False, **env) -> Run:
    """Every code cell after cell 1, in order, as Run All would. No cell may raise."""
    real_git = shutil.which("git")
    bin_dir, venv, work, clone = tmp / "bin", tmp / "venv", tmp / "work", tmp / "clone"
    work.mkdir(exist_ok=keep_work)
    mp.setitem(sys.modules, "kaggle_secrets", _secrets_module())
    mp.delenv("HF_TOKEN", raising=False)
    mp.setenv("CUDA_DEVICE_ORDER", "")
    install_tools(bin_dir, venv)
    mp.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    for key, value in {"FAKE_REAL_GIT": real_git, "FAKE_REMOTE": str(remote[0]), "FAKE_CALLS": str(tmp / "calls.jsonl"),
                       "FAKE_REPO_SRC": str(clone / "voice-rag-reference" / "src"), "FAKE_FAIL": fail, "FAKE_LLM": llm,
                       **env}.items():
        mp.setenv(key, value)
    out = _Tee()
    ns: dict = {}
    replace = {"WORK_DIR": str(work), "VENV": str(venv), "CLONE_DIR": str(clone), "LLM_PORT": free_port(),
               **(settings or {})}
    try:
        with contextlib.redirect_stdout(out):
            ns = helpers(**replace)
            ns["BUDGET_MIN"].update(budgets or {})
            for n, src in enumerate(code_cells()[1:], start=2):
                exec(compile(src, f"cell {n}", "exec"), ns)  # noqa: S102 - our own notebook; no cell may raise
    finally:
        server = ns.get("SERVER")
        if server is not None and server.poll() is None:
            os.killpg(server.pid, signal.SIGKILL)
    return Run(ns, out.getvalue(), tmp)
