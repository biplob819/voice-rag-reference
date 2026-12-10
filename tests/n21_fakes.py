"""Runs the N2.1 Kaggle notebook itself on CPU, cell by cell, with the stand-ins of tests/n11_fakes.py (git,
nvidia-smi, pip, uv, the venv's python with the fake heavy modules, vllm). Nothing here is a result.

The remote the notebook clones is this working tree's code and data, committed and tagged, with the owner's readings
filled in by the test (`readings`; the real vrag/voice_prereg.py holds the owner's answers, D-19). The recorded
question audio is vrag's simulated text audio (one WAV per question, saying its spoken form), in a folder that stands
for the owner's private Kaggle dataset; its manifest is committed in the remote, as the owner's commit will be.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import types
from pathlib import Path

from n11_fakes import free_port, install_tools

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "kaggle" / "n21_voice_loop.ipynb"
READINGS_OK = {"question_audio": "recorded", "wer_aggregate": "corpus", "latency_pooling": "pooled",
               "speak_mode": "after-check-pass", "voice_quality": "report", "speech_models": "confirmed"}
REMOTE_FILES = ("data/questions/k8s_text_v1.jsonl", "data/questions/k8s_voice_v1.jsonl", "docs/prereg.md",
                "notebooks/kaggle/n21_voice_loop.ipynb", "notebooks/kaggle/venv-n21-cuda13.txt", "pyproject.toml")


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


UNSET = dict.fromkeys(READINGS_OK, "OWNER TO SET")


def make_remote(base: Path, tag: str, readings: dict | None, audio_manifest: Path | None = None) -> tuple[Path, str]:
    """What `git clone --branch <tag>` gets. `readings` replaces the readings in the clone's voice_prereg (None keeps
    the repo's). `audio_manifest` is committed as the recordings' manifest, as the owner's commit will be (D-19)."""
    repo = base / "voice-rag-reference"
    shutil.copytree(ROOT / "src" / "vrag", repo / "src" / "vrag", ignore=shutil.ignore_patterns("__pycache__"))
    for rel in REMOTE_FILES:
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, repo / rel)
    if readings is not None:
        p = repo / "src" / "vrag" / "voice_prereg.py"
        src = p.read_text()
        start = src.index("READINGS = {")
        end = src.index("}", start) + 1
        p.write_text(src[:start] + f"READINGS = {readings!r}" + src[end:])
    if audio_manifest is not None:
        from vrag.voice_eval import AUDIO_MANIFEST_REL

        (repo / AUDIO_MANIFEST_REL).write_bytes(Path(audio_manifest).read_bytes())
    env = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@example.invalid", "HOME": str(base), "PATH": os.environ["PATH"]}
    for cmd in (["init", "-q"], ["add", "."], ["commit", "-q", "-m", "tagged"], ["tag", tag]):
        subprocess.run(["git", *cmd], cwd=repo, env=env, check=True, capture_output=True)
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()
    return repo, sha


def make_recorded_audio(dest: Path) -> Path:
    """100 WAVs of simulated speech, one per spoken question, and their manifest, labelled recorded."""
    if str(ROOT / "src") not in sys.path:
        sys.path.insert(0, str(ROOT / "src"))
    from vrag.audio import encode_text_audio, write_wav
    from vrag.voice_eval import MANIFEST, SPOKEN_REL

    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    for ln in (ROOT / SPOKEN_REL).read_text().splitlines():
        r = json.loads(ln)
        audio = encode_text_audio(r["spoken"], 16000)
        data = write_wav(audio)
        (dest / f"{r['id']}.wav").write_bytes(data)
        rows.append({"id": r["id"], "file": f"{r['id']}.wav", "sha256": hashlib.sha256(data).hexdigest(),
                     "sample_rate": 16000, "duration_s": audio.duration_s, "source": "recorded", "synthesiser": None})
    (dest / MANIFEST).write_text(json.dumps({"rows": rows, "simulated": False}, indent=1))
    return dest


class Run:
    def __init__(self, ns, out, tmp):
        self.ns, self.out, self.tmp = ns, out, tmp
        self.raw = Path(ns["RAW"])
        path = self.raw / f"{ns['RUN']}-session.json"
        self.session = json.loads(path.read_text()) if path.exists() else None

    def calls(self, kind):
        path = self.tmp / "calls.jsonl"
        rows = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
        return [r for r in rows if r.get("kind") == kind]

    @property
    def zip(self) -> Path:
        return Path(self.ns["ZIP"])


class _Tee(io.StringIO):
    def __init__(self):
        super().__init__()
        self._through = sys.stdout

    def write(self, s):
        self._through.write(s)
        return super().write(s)


def _secrets_module() -> types.ModuleType:
    mod = types.ModuleType("kaggle_secrets")

    class UserSecretsClient:
        def get_secret(self, name):
            raise KeyError(f"no secret {name} attached")

    mod.UserSecretsClient = UserSecretsClient
    return mod


def run_notebook(tmp: Path, mp, remote: tuple[Path, str], audio_dir: Path | None, fail: str = "", llm: str = "ok",
                 budgets=None, settings=None, keep_work: bool = False, **env) -> Run:
    """Every code cell after cell 1, in order, as Run All would. No cell may raise (pre-run review 2, MAJOR-2).
    `mp` is a pytest MonkeyPatch; `settings` replaces cell-1 settings (QUESTION_AUDIO_DIR is the audio folder)."""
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
               "QUESTION_AUDIO_DIR": str(audio_dir) if audio_dir else None, **(settings or {})}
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
