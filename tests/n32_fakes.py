"""Runs the N3.2 Kaggle notebook itself on CPU, cell by cell, with the stand-ins of tests/n11_fakes.py and
tests/n21_fakes.py (git, nvidia-smi, pip, uv, the venv's python with the fake heavy modules, vllm). Nothing here is a
result.

The remote the notebook clones is this working tree's code and data, committed and tagged, with the owner's readings
filled in by the test: the N2.1 voice readings (D-19 to D-24, as the real file holds them) and the N3.1 readings
(OD-1 to OD-5, OWNER TO SET in the real file; `n31_readings`). Piper's voice files come from a fake Hugging Face Hub
(`make_piper_hub`), whose sha256 values are written into the clone's pins, as tests/n21_fakes.py does.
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
from n21_fakes import READINGS_OK, SUSPECT_REL, Run, _replace_literal, _secrets_module, _sha, _Tee

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "kaggle" / "n32_optimisations_same_audio.ipynb"
TAG = "n32-measured-v1"
N31_READINGS = {"guard_metrics": "correct+grounded+citation-check", "guard_reference": "n21-published",
                "guard_repeats": "v0", "overall_guard": "required", "rerun_scope": "combined"}
N31_UNSET = dict.fromkeys(N31_READINGS, "OWNER TO SET")
N32_READINGS = {"guard_reference": "in-session", "seeded_audio": "seed", "max_drop": "2",
                "guard_metrics": "correct+grounded+citation-check", "configs": "all-seven", "latency_bar": "under-2500",
                "rerun_scope": "combined", "same_audio_proof": "per-turn", "guard_repeats": "v0",
                "published": "side-by-side"}
N32_UNSET = dict.fromkeys(N32_READINGS, "OWNER TO SET")
REMOTE_FILES = ("data/questions/k8s_text_v1.jsonl", "data/questions/k8s_voice_v1.jsonl", "docs/prereg.md",
                "notebooks/kaggle/n32_optimisations_same_audio.ipynb", "notebooks/kaggle/venv-n21-cuda13.txt", "pyproject.toml",
                SUSPECT_REL)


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


def make_piper_hub(dest: Path) -> tuple[Path, dict]:
    """The fake Hub's Piper voice files (FAKE_HF_FILES) and the pins that match them."""
    if str(ROOT / "src") not in sys.path:
        sys.path.insert(0, str(ROOT / "src"))
    from vrag.tts_questions import PIPER_VOICE_FILES, PIPER_VOICES_REPO

    voice_sha = {}
    for fn in PIPER_VOICE_FILES:
        path = dest / PIPER_VOICES_REPO.replace("/", "--") / fn
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"audio": {"sample_rate": 22050}}' if fn.endswith(".json") else f"stand-in for {fn}\n")
        voice_sha[fn] = _sha(path)
    return dest, {"PIPER_VOICE_FILES": voice_sha}


def _replace_readings(path: Path, readings: dict) -> None:
    src = path.read_text()
    start = src.index("READINGS = {")
    end = src.index("}", start) + 1
    path.write_text(src[:start] + f"READINGS = {readings!r}" + src[end:])


def make_remote(base: Path, n32_readings: dict | None, pins: dict, tag: str = TAG,
                voice_readings: dict | None = READINGS_OK, n31_readings: dict | None = N31_READINGS) -> tuple[Path, str]:
    """What `git clone --branch <tag>` gets: this tree's vrag and data, the readings given, the stand-in voice pins."""
    repo = base / "voice-rag-reference"
    shutil.copytree(ROOT / "src" / "vrag", repo / "src" / "vrag", ignore=shutil.ignore_patterns("__pycache__"))
    for rel in REMOTE_FILES:
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, repo / rel)
    if voice_readings is not None:
        _replace_readings(repo / "src" / "vrag" / "voice_prereg.py", voice_readings)
    if n31_readings is not None:
        _replace_readings(repo / "src" / "vrag" / "optim_prereg.py", n31_readings)
    if n32_readings is not None:
        _replace_readings(repo / "src" / "vrag" / "n32_prereg.py", n32_readings)
    p = repo / "src" / "vrag" / "tts_questions.py"
    p.write_text(_replace_literal(p.read_text(), "PIPER_VOICE_FILES", pins["PIPER_VOICE_FILES"]))
    env = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@example.invalid", "HOME": str(base), "PATH": os.environ["PATH"]}
    for cmd in (["init", "-q"], ["add", "."], ["commit", "-q", "-m", "tagged"], ["tag", tag]):
        subprocess.run(["git", *cmd], cwd=repo, env=env, check=True, capture_output=True)
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()
    return repo, sha


def run_notebook(tmp: Path, mp, remote: tuple[Path, str], hub: Path, fail: str = "", llm: str = "ok", budgets=None,
                 settings=None, keep_work: bool = False, **env) -> Run:
    """Every code cell after cell 1, in order, as Run All would. No cell may raise."""
    real_git = shutil.which("git")
    bin_dir, venv, work, clone = tmp / "bin", tmp / "venv", tmp / "work", tmp / "clone"
    work.mkdir(exist_ok=keep_work)
    mp.setitem(sys.modules, "kaggle_secrets", _secrets_module())
    mp.delenv("HF_TOKEN", raising=False)
    mp.delenv("VLLM_SERVER_DEV_MODE", raising=False)
    mp.setenv("FAKE_PIPER_NOISE", env.pop("piper_noise", "1"))  # N3.2: seed-drawn noise, so the seed check means something
    mp.setenv("CUDA_DEVICE_ORDER", "")
    install_tools(bin_dir, venv)
    mp.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    for key, value in {"FAKE_REAL_GIT": real_git, "FAKE_REMOTE": str(remote[0]), "FAKE_CALLS": str(tmp / "calls.jsonl"),
                       "FAKE_REPO_SRC": str(clone / "voice-rag-reference" / "src"), "FAKE_FAIL": fail, "FAKE_LLM": llm,
                       "FAKE_HF_FILES": str(hub), **env}.items():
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
