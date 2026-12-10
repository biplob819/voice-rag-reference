"""Runs the N2.1 Kaggle notebook itself on CPU, cell by cell, with the stand-ins of tests/n11_fakes.py (git,
nvidia-smi, pip, uv, the venv's python with the fake heavy modules, vllm). Nothing here is a result.

The remote the notebook clones is this working tree's code and data, committed and tagged, with the owner's readings
filled in by the test (`readings`; the real vrag/voice_prereg.py holds the owner's answers, D-19, D-20, D-22). The
datasets and the Piper voice (D-22) come from a fake Hugging Face Hub (`make_fake_hub`): the two WER sets as JSON-lines
stand-ins for their Parquet files, whose audio is vrag's simulated text audio, and stand-in voice files. Their sha256
values are not the real files', so the clone's pins are rewritten to the stand-ins' (`make_remote(pins=...)`), as the
readings are; the real pins stay in the working tree and are checked against the Hub in tests/test_n21_wer_sets.py.
"""
from __future__ import annotations

import base64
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
READINGS_OK = {"wer_set": "heysquad-human-validation", "wer_check": "librispeech-test-clean",
               "loop_audio": "piper-ljspeech-high", "wer_aggregate": "corpus", "latency_pooling": "pooled",
               "speak_mode": "after-check-pass", "voice_quality": "report", "speech_models": "confirmed",
               "wer_suspect_rows": "report", "wer_check_bound": "none"}
REMOTE_FILES = ("data/questions/k8s_text_v1.jsonl", "data/questions/k8s_voice_v1.jsonl", "docs/prereg.md",
                "notebooks/kaggle/n21_voice_loop.ipynb", "notebooks/kaggle/venv-n21-cuda13.txt", "pyproject.toml")
SUSPECT_REL = "data/wer/heysquad_suspect_rows_v1.json"
# The one HeySQuAD stand-in row whose audio says another question (as row 0 of the real validation split does).
MISMATCH_ID = "hsq00000"
MISMATCH_SAID = "an eighteen thirty sonnet was written about chopin by what men"
FAKE_RATE = 1000  # the stand-in rows' sample rate: small, so 6,778 rows are quick; the ASR resamples (a fake no-op)
# The stand-in suspect-row list (D-24): the mismatched row and two clean ones, in the committed list's shape.
SUSPECT_IDS = [MISMATCH_ID, "hsq00007", "hsq04157"]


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


def _replace_literal(src: str, name: str, value) -> str:
    """`NAME = {...}` (a dict literal closed by a line that is just "}") or `NAME = "..."` (one line) replaced by
    `NAME = <value!r>`."""
    if isinstance(value, str):
        lines = [ln for ln in src.splitlines() if ln.startswith(f"{name} = ")]
        assert len(lines) == 1, f"{name} must be set on exactly one line"
        return src.replace(lines[0], f"{name} = {value!r}")
    start = src.index(f"\n{name} = {{") + 1
    end = src.index("\n}\n", start) + 2
    return src[:start] + f"{name} = {value!r}" + src[end:]


def make_remote(base: Path, tag: str, readings: dict | None, pins: dict | None = None) -> tuple[Path, str]:
    """What `git clone --branch <tag>` gets. `readings` replaces the readings in the clone's voice_prereg (None keeps
    the repo's). `pins` ({"FILE_SHA256": ..., "PIPER_VOICE_FILES": ..., "SUSPECT": ...}, from make_fake_hub)
    replaces the clone's dataset and voice file pins, and its suspect-row list (D-24) with that list's pinned sha256,
    with the stand-ins' (None keeps the real ones, which the stand-ins do not match)."""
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
    for name, module in (("FILE_SHA256", "wer_sets.py"), ("PIPER_VOICE_FILES", "tts_questions.py")):
        if pins and name in pins:
            p = repo / "src" / "vrag" / module
            p.write_text(_replace_literal(p.read_text(), name, pins[name]))
    if pins and "SUSPECT" in pins:
        (repo / SUSPECT_REL).parent.mkdir(parents=True, exist_ok=True)
        (repo / SUSPECT_REL).write_bytes(pins["SUSPECT"])
        p = repo / "src" / "vrag" / "wer_sets.py"
        p.write_text(_replace_literal(p.read_text(), "SUSPECT_SHA256", hashlib.sha256(pins["SUSPECT"]).hexdigest()))
    elif (ROOT / SUSPECT_REL).is_file():
        (repo / SUSPECT_REL).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / SUSPECT_REL, repo / SUSPECT_REL)
    env = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@example.invalid", "HOME": str(base), "PATH": os.environ["PATH"]}
    for cmd in (["init", "-q"], ["add", "."], ["commit", "-q", "-m", "tagged"], ["tag", tag]):
        subprocess.run(["git", *cmd], cwd=repo, env=env, check=True, capture_output=True)
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()
    return repo, sha


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fake_set_rows(name: str) -> list[dict]:
    """The stand-in rows of one WER set: id, reference field, a distractor `transcription`, and audio bytes."""
    if str(ROOT / "src") not in sys.path:
        sys.path.insert(0, str(ROOT / "src"))
    from vrag.audio import encode_text_audio, write_wav
    from vrag.wer_sets import WER_SETS

    ws = WER_SETS[name]
    rows = []
    for i in range(ws.n_rows):
        if ws.short == "heysquad":
            rid, ref = f"hsq{i:05d}", f"What did fact number {i} of the set announce?"
            said = MISMATCH_SAID if rid == MISMATCH_ID else ref
            data = write_wav(encode_text_audio(said, FAKE_RATE))
        else:
            rid, ref = f"1089-134686-{i:04d}", "CONCORD RETURNED TO ITS PLACE AMIDST THE TENTS"
            data = b"fLaC" + write_wav(encode_text_audio(ref, FAKE_RATE))  # decoded by the fake soundfile
        rows.append({ws.id_field: rid, ws.reference_field: ref, "transcription": "NOT THE REFERENCE",
                     ws.audio_field: {"bytes_b64": base64.b64encode(data).decode(), "path": f"{rid}.wav"}})
    return rows


def fake_suspect_list() -> bytes:
    """The stand-in suspect-row list, in the committed list's shape (vrag.wer_sets.load_suspect), over the stand-in ids."""
    if str(ROOT / "src") not in sys.path:
        sys.path.insert(0, str(ROOT / "src"))
    from vrag import wer_sets

    real = json.loads((ROOT / SUSPECT_REL).read_text(encoding="utf-8"))
    fake = dict(real, ids=sorted(SUSPECT_IDS), n=len(SUSPECT_IDS), input_sha256="0" * 64,
                source="stand-in rows (tests/n21_fakes.py)")
    assert set(fake) == set(wer_sets.SUSPECT_FIELDS)
    return (json.dumps(fake, indent=1, sort_keys=True) + "\n").encode()


def make_fake_hub(dest: Path) -> tuple[Path, dict]:
    """The fake Hub's files (FAKE_HF_FILES) and the pins that match them: the WER sets split across their files, as
    the real ones are, and the three Piper voice files; also the stand-in suspect-row list (D-24)."""
    from vrag.tts_questions import PIPER_VOICE_FILES, PIPER_VOICES_REPO
    from vrag.wer_sets import WER_SETS

    file_sha, voice_sha = {}, {}
    for name, ws in WER_SETS.items():
        rows = fake_set_rows(name)
        per = -(-len(rows) // len(ws.files))
        for k, fn in enumerate(ws.files):
            path = dest / ws.repo_id.replace("/", "--") / fn
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("".join(json.dumps(r) + "\n" for r in rows[k * per:(k + 1) * per]), encoding="utf-8")
            file_sha[f"{ws.repo_id}/{fn}"] = _sha(path)
    for fn in PIPER_VOICE_FILES:
        path = dest / PIPER_VOICES_REPO.replace("/", "--") / fn
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"audio": {"sample_rate": 22050}}' if fn.endswith(".json") else f"stand-in for {fn}\n")
        voice_sha[fn] = _sha(path)
    return dest, {"FILE_SHA256": file_sha, "PIPER_VOICE_FILES": voice_sha, "SUSPECT": fake_suspect_list()}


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


def run_notebook(tmp: Path, mp, remote: tuple[Path, str], hub: Path | None, fail: str = "", llm: str = "ok",
                 budgets=None, settings=None, keep_work: bool = False, **env) -> Run:
    """Every code cell after cell 1, in order, as Run All would. No cell may raise (pre-run review 2, MAJOR-2).
    `mp` is a pytest MonkeyPatch; `hub` is the fake Hub's folder (make_fake_hub); `settings` replaces cell-1
    settings."""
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
                       "FAKE_HF_FILES": str(hub) if hub else "", **env}.items():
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
