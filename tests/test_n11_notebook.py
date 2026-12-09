"""N1.1 Kaggle notebook: drafted for the measured run on open weights (D-3), not run; the owner's LLM (D-8).

Pre-run review 1 (L-9, D-13): every step runs as its own process group with a time budget, a failed step is
recorded and never loses the session record or the zip, and the notebook's real output meets the landing contract.
The last part runs the notebook itself, cell by cell, on CPU with stand-ins for the GPU stack (tests/n11_fakes.py)
and lands its zip with `vrag.land --check`. Nothing here is a result.
"""
import ast
import contextlib
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import types
import zipfile
from pathlib import Path

import pytest
from n11_fakes import free_port, install_tools

from vrag import backends, land

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "kaggle" / "n11_text_rag_baseline.ipynb"
TAG = "n11-measured-v2"
# The branch for drivers older than CUDA 13: inference-bench's cu129 build of vllm 0.32.0 from the vLLM wheel index.
# It is untried: inference-bench's Kaggle sessions (driver CUDA 13.0) took its CUDA 13 branch (D-15).
IB_CUDA12_SPEC = "vllm==0.32.0"
IB_CUDA12_EXTRA = "--extra-index-url https://wheels.vllm.ai/0.32.0/cu129 --torch-backend=cu129"
IB_NOTEBOOK = ROOT.parent / "inference-bench" / "notebooks" / "kaggle" / "n21_first_gpu_run.ipynb"


def _nb():
    return json.loads(NB.read_text())


def _code() -> list[str]:
    return ["".join(c["source"]) for c in _nb()["cells"] if c["cell_type"] == "code"]


def _text() -> str:
    return "\n".join("".join(c["source"]) for c in _nb()["cells"])


def _helpers(**replace) -> dict:
    """Cell 1 (settings and helpers) executed on its own, with some settings replaced line by line."""
    src = _code()[0]
    for name, value in replace.items():
        lines = [ln for ln in src.splitlines() if ln.startswith(f"{name} = ")]
        assert len(lines) == 1, f"cell 1 must set {name} on exactly one line"
        src = src.replace(lines[0], f"{name} = {value!r}")
    ns: dict = {}
    exec(compile(src, "cell1", "exec"), ns)  # noqa: S102 - our own notebook, read from this repo
    return ns


# ---------- the notebook as written ----------


def test_kaggle_notebook_is_drafted_for_open_weights():
    nb = _nb()
    assert nb["nbformat"] == 4
    assert nb["metadata"]["kaggle"]["accelerator"] == "nvidiaTeslaT4"
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert code and all(not c.get("outputs") and c.get("execution_count") is None for c in code), "never run"
    src = _text()
    for needed in ("nvidia/llama-nemotron-embed-1b-v2", "nvidia/llama-nemotron-rerank-1b-v2", "-m vrag.corpus snapshot",
                   "--backend local", "--no-enable-prefix-caching", "docs/prereg.md",
                   'LLM_MODEL = "Qwen/Qwen3-4B-Instruct-2507"', "--seed", "--no-rerank", "reranker gain",
                   "embed_precision", "rerank_precision", "--branch {REPO_TAG}", "assert LLM_MODEL and REPO_TAG",
                   "-m vrag.evaluate llm-smoke", "-m vrag.evaluate verdict", "--generation-config vllm",
                   "--attention-backend TRITON_ATTN"):
        assert needed in src, needed
    for banned in ("integrate.api.nvidia.com", "NVIDIA_API_KEY", "--backend hosted", "nvcr.io", "git checkout",
                   '"main"'):
        assert banned not in src, f"{banned}: the measured run uses open weights only (D-3)"


def test_every_code_cell_is_plain_python():
    """No `!` or `%` magics: every command goes through run(), so its exit code, budget and output are kept."""
    for n, src in enumerate(_code(), start=1):
        ast.parse(src, f"cell {n}")
        assert not [ln for ln in src.splitlines() if ln.lstrip().startswith(("!", "%"))], f"cell {n} has a shell magic"


def test_the_notebook_clones_the_tag_cut_after_the_review():
    assert _helpers()["REPO_TAG"] == TAG == land.notebook_tag(ROOT)


def test_the_text_states_the_prereg_as_written_and_lands_with_make_land():
    src = _text()
    assert "citation accuracy at least 90%" not in src, "stale threshold text (pre-run review finding 7)"
    assert "grounded-correct" in src and "at least 90% of all 100 questions" in src and "D-12" in src
    assert "make land ZIP=" in src
    assert "Unzip into the repo's `results/raw/`" not in src, "unzipping into results/raw/ nests results/raw twice"


def test_the_pinned_revisions_and_licences_are_the_code_ones():
    ns = _helpers()
    assert ns["MODEL_REVISIONS"] == backends.MODEL_REVISIONS
    assert ns["MODEL_LICENCES"] == backends.MODEL_LICENCES
    assert (ns["LLM_MODEL"], ns["EMBED_MODEL"], ns["RERANK_MODEL"]) == \
        (backends.LLM_MODEL, backends.EMBED_MODEL, backends.RERANK_MODEL)
    # Passed explicitly, not left to the CLI defaults (which hold the same commits today).
    src = _text()
    for flag in ("--embed-revision {MODEL_REVISIONS[EMBED_MODEL]}", "--rerank-revision {MODEL_REVISIONS[RERANK_MODEL]}",
                 "--llm-revision {LLM_REV}"):
        assert src.count(flag) >= 1, flag
    assert src.count("--llm-revision {LLM_REV}") == 2, "the smoke and the evals both name the engine's commit"


def test_the_engine_settings_are_explicit():
    args = _helpers()["LLM_SERVE_ARGS"]
    for flag in land.REQUIRED_SERVE_ARGS:
        assert f" {flag} " in f" {args} ", flag


def test_the_steps_and_budgets_fit_well_inside_kaggles_12_hours():
    ns = _helpers()
    assert tuple(ns["BUDGET_MIN"]) == land.STEPS, "the landing tool knows the notebook's step names"
    assert ns["DEADLINE_H"] <= 10, "an overall deadline well inside Kaggle's 12-hour session"
    assert sum(ns["BUDGET_MIN"].values()) <= ns["DEADLINE_H"] * 60
    assert all(v > 0 for v in ns["BUDGET_MIN"].values())
    assert ns["MAX_CONSECUTIVE_LLM_ERRORS"] == 3


@pytest.mark.parametrize("cuda", [12.2, 12.4, 12.9])
def test_an_older_driver_takes_the_cu129_branch(cuda):
    """Pre-run review 2 (D-15): only drivers older than CUDA 13 take the cu129 build, labelled untried."""
    assert _helpers()["vllm_choice"](cuda) == (IB_CUDA12_SPEC, IB_CUDA12_EXTRA, "cu129-untried")


def test_uv_is_pinned_and_the_gpu_extras_have_upper_bounds():
    src = "\n".join(_code())
    assert "pip install -q uv==0.11.21 " in src
    extras = __import__("tomllib").loads((ROOT / "pyproject.toml").read_text())["project"]["optional-dependencies"]["gpu"]
    assert "sentence-transformers>=5,<7" in extras and "transformers>=4.51,<6" in extras


def test_the_gpu_check_wants_two_t4s():
    assert "--query-gpu=name" in _code()[1] and "Tesla T4" in _code()[1]


def test_the_cuda12_path_is_the_one_inference_bench_reviewed():
    src = "\n".join(_code())
    assert src.count(f'"{IB_CUDA12_SPEC}", "{IB_CUDA12_EXTRA}"') == 1 and '"vllm==0.32.0", ""' not in src
    if IB_NOTEBOOK.is_file():  # the sibling repo in this workspace; the constants above are the unconditional check
        ib = "".join("".join(c["source"]) for c in json.loads(IB_NOTEBOOK.read_text())["cells"])
        assert f'"{IB_CUDA12_SPEC}", "{IB_CUDA12_EXTRA}"' in ib


# ---------- run() and measured(), ported from train-to-serve N2.1 ----------


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:  # a zombie child of this process counts as gone
        return os.waitpid(pid, os.WNOHANG) == (0, 0)
    except ChildProcessError:
        return True


def test_a_step_over_its_budget_is_killed_with_every_child(tmp_path):
    ns = _helpers(WORK_DIR=str(tmp_path))
    ns["BUDGET_MIN"]["snapshot"] = 0.03  # about 2 seconds
    pidfile = tmp_path / "child.pid"
    start = time.time()
    with pytest.raises(RuntimeError, match="step snapshot was killed at its time budget"):
        ns["run"]("snapshot", f"sleep 60 & echo $! > '{pidfile}'; wait", cwd=str(tmp_path))
    assert time.time() - start < 20
    deadline = time.time() + 5
    while _alive(int(pidfile.read_text())) and time.time() < deadline:
        time.sleep(0.1)
    assert not _alive(int(pidfile.read_text())), "the child of the step outlived its process group"
    assert ns["STEPS"]["snapshot"] > 0


def test_a_child_left_behind_by_a_finished_step_is_killed(tmp_path):
    """A step that exits 0 but leaves a process running (an engine core, say) must not keep it, or the GPU."""
    ns = _helpers(WORK_DIR=str(tmp_path))
    pidfile = tmp_path / "child.pid"
    ns["run"]("snapshot", f"sleep 60 > /dev/null 2>&1 & echo $! > '{pidfile}'; exit 0", cwd=str(tmp_path))
    deadline = time.time() + 5
    while _alive(int(pidfile.read_text())) and time.time() < deadline:
        time.sleep(0.1)
    assert not _alive(int(pidfile.read_text())), "the step's leftover child is still running"


def test_the_overall_deadline_caps_every_step(tmp_path):
    ns = _helpers(WORK_DIR=str(tmp_path))
    ns["T0"] = time.time() - ns["DEADLINE_H"] * 3600 + 1  # one second of the session left
    start = time.time()
    with pytest.raises(RuntimeError):
        ns["run"]("eval-r0", "sleep 30", cwd=str(tmp_path))
    assert time.time() - start < 15
    assert ns["budget_left"]("eval-r0") < 1


def test_a_non_zero_exit_is_a_failure_and_names_the_meaning_of_the_eval_exit_codes(tmp_path):
    ns = _helpers(WORK_DIR=str(tmp_path))
    with pytest.raises(RuntimeError, match=r"step verify-questions failed \(exit 1\)"):
        ns["run"]("verify-questions", "echo checking; exit 1", cwd=str(tmp_path))
    with pytest.raises(RuntimeError, match="LLM error"):
        ns["run"]("eval-r0", "exit 3", cwd=str(tmp_path))
    with pytest.raises(RuntimeError, match="consecutive LLM errors"):
        ns["run"]("eval-r1", "exit 4", cwd=str(tmp_path))


def test_measured_records_the_first_failure_and_skips_the_rest(tmp_path):
    ns = _helpers(WORK_DIR=str(tmp_path))
    assert ns["measured"]("snapshot", "echo fine", cwd=str(tmp_path)) is True
    assert ns["measured"]("verify-questions", "echo 'evidence not found'; exit 1", cwd=str(tmp_path)) is False
    assert ns["measured"]("eval-r0", f"touch '{tmp_path / 'ran'}'", cwd=str(tmp_path)) is False
    assert not (tmp_path / "ran").exists(), "a later step ran after a failure"
    failed = ns["FAILED"]
    assert failed["step"] == "verify-questions" and "exit 1" in failed["error"]
    assert "evidence not found" in failed["tail"]


def test_a_step_may_run_after_a_named_failure_and_the_first_failure_stays_recorded(tmp_path):
    ns = _helpers(WORK_DIR=str(tmp_path))
    assert ns["measured"]("eval-norerank", "exit 3", cwd=str(tmp_path)) is False
    assert ns["measured"]("verdict", f"touch '{tmp_path / 'ran'}'; exit 1", cwd=str(tmp_path),
                          runs_after=("eval-norerank",)) is False
    assert (tmp_path / "ran").exists(), "the verdict runs after a failed no-rerank run"
    assert ns["FAILED"]["step"] == "eval-norerank", "the first failure is the one recorded"
    assert ns["measured"]("eval-r1", "true", cwd=str(tmp_path), runs_after=("eval-r0",)) is False


def test_measured_takes_a_function_and_records_its_exception(tmp_path):
    ns = _helpers(WORK_DIR=str(tmp_path))

    def boom():
        raise ValueError("no CUDA Version line")

    assert ns["measured"]("gpu-check", boom) is False
    assert ns["FAILED"]["step"] == "gpu-check" and "no CUDA Version line" in ns["FAILED"]["error"]
    assert any("ValueError" in ln for ln in ns["FAILED"]["tail"])


# ---------- the notebook end to end, on CPU, with stand-ins ----------


REMOTE_FILES = ("data/questions/k8s_text_v1.jsonl", "docs/prereg.md", "harness/gates.tsv", "docs/graph/catalog.tsv",
                "notebooks/kaggle/n11_text_rag_baseline.ipynb", "notebooks/kaggle/venv-cuda13.txt", "pyproject.toml")


@pytest.fixture(scope="module")
def remote(tmp_path_factory):
    """What `git clone --branch n11-measured-v2` gets: this working tree's code and data, committed and tagged."""
    repo = tmp_path_factory.mktemp("remote") / "voice-rag-reference"
    shutil.copytree(ROOT / "src" / "vrag", repo / "src" / "vrag", ignore=shutil.ignore_patterns("__pycache__"))
    for rel in REMOTE_FILES:
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, repo / rel)
    env = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@example.invalid", "HOME": str(repo.parent), "PATH": os.environ["PATH"]}
    for cmd in (["init", "-q"], ["add", "."], ["commit", "-q", "-m", "tagged"], ["tag", TAG]):
        subprocess.run(["git", *cmd], cwd=repo, env=env, check=True, capture_output=True)
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()
    return repo, sha


class Run:
    def __init__(self, ns, out, tmp):
        self.ns, self.out, self.tmp = ns, out, tmp
        self.raw = Path(ns["RAW"])
        self.session = json.loads((self.raw / f"{ns['RUN']}-session.json").read_text())

    def calls(self, kind):
        path = self.tmp / "calls.jsonl"
        rows = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
        return [r for r in rows if r.get("kind") == kind]

    def land(self, remote_repo):
        return land.land(Path(self.ns["ZIP"]), remote_repo, tag=TAG, check_only=True)


class _Tee(io.StringIO):
    """Keeps what the cells print and passes it on to the stream it replaces (pytest's capture)."""

    def __init__(self):
        super().__init__()
        self._through = sys.stdout

    def write(self, text):
        self._through.write(text)
        return super().write(text)


def _secrets_module(token: str | None) -> types.ModuleType:
    """Stand-in for Kaggle's kaggle_secrets: HF_TOKEN is attached when `token` is given."""
    mod = types.ModuleType("kaggle_secrets")

    class UserSecretsClient:
        def get_secret(self, name):
            if name != "HF_TOKEN" or token is None:
                raise KeyError(f"no secret {name} attached")
            return token

    mod.UserSecretsClient = UserSecretsClient
    return mod


def run_notebook(tmp: Path, monkeypatch, remote, fail: str = "", llm: str = "ok", budgets=None, keep_work: bool = False,
                 hf_secret: str | None = None, **env) -> Run:
    """Every code cell after cell 1, in order, as Run All would. No cell may raise: Kaggle may not keep a failed
    version's output (pre-run review 2, MAJOR-2). `keep_work`: the work dir already exists (a stale-run test)."""
    real_git = shutil.which("git")
    bin_dir, venv, work, clone = tmp / "bin", tmp / "venv", tmp / "work", tmp / "clone"
    work.mkdir(exist_ok=keep_work)
    monkeypatch.setitem(sys.modules, "kaggle_secrets", _secrets_module(hf_secret))
    monkeypatch.setenv("HF_TOKEN", "")  # recorded as unset, so the token a test attaches is removed afterwards
    monkeypatch.delenv("HF_TOKEN")
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "")
    install_tools(bin_dir, venv)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    for key, value in {"FAKE_REAL_GIT": real_git, "FAKE_REMOTE": str(remote[0]), "FAKE_CALLS": str(tmp / "calls.jsonl"),
                       "FAKE_REPO_SRC": str(clone / "voice-rag-reference" / "src"), "FAKE_FAIL": fail, "FAKE_LLM": llm,
                       **env}.items():
        monkeypatch.setenv(key, value)
    cells = _code()
    out = _Tee()
    ns = {}
    try:
        with contextlib.redirect_stdout(out):
            ns = _helpers(WORK_DIR=str(work), VENV=str(venv), CLONE_DIR=str(clone), LLM_PORT=free_port())
            ns["BUDGET_MIN"].update(budgets or {})
            for n, src in enumerate(cells[1:], start=2):
                exec(compile(src, f"cell {n}", "exec"), ns)  # noqa: S102 - our own notebook; no cell may raise
    finally:
        server = ns.get("SERVER")
        if server is not None and server.poll() is None:  # never leave a fake engine behind, even if a test fails
            os.killpg(server.pid, signal.SIGKILL)
    return Run(ns, out.getvalue(), tmp)


def _no_engine_left(run: Run) -> None:
    server = run.ns["SERVER"]
    assert server is not None and server.poll() is not None, "the engine was not stopped by the session cell"


def test_a_good_run_writes_a_zip_that_lands_complete(tmp_path, monkeypatch, remote):
    run = run_notebook(tmp_path, monkeypatch, remote)
    assert "!! FAILED" not in run.out and run.session["failed_step"] is None
    _no_engine_left(run)
    res = run.land(remote[0])
    assert res.report.problems == [] and res.status == "complete"
    s = run.session
    assert s["commit"] == remote[1] and s["model_revisions"] == backends.MODEL_REVISIONS
    assert s["model_licences"] == backends.MODEL_LICENCES and s["error"] is None and s["error_tail"] is None
    assert set(s["steps_min"]) == set(land.STEPS)
    names = set(zipfile.ZipFile(run.ns["ZIP"]).namelist())
    run_id = run.ns["RUN"]
    for name in ("session.json", "prereg.json", "llm-smoke.json", "backend-smoke.json", "pip-freeze.txt", "vllm.log"):
        assert f"results/raw/{run_id}-{name}" in names, name
    # The engine and every model load got the pinned revisions; the install got the pinned vLLM.
    vllm_args = " ".join(run.calls("vllm")[0]["args"])
    for flag in land.REQUIRED_SERVE_ARGS:
        assert flag in vllm_args, flag
    installs = [" ".join(c["args"]) for c in run.calls("uv") if c["args"][:2] == ["pip", "install"]]
    assert any('vllm==0.34.0' in i and "-c notebooks/kaggle/venv-cuda13.txt" in i for i in installs), installs
    loads = run.calls("SentenceTransformer") + run.calls("AutoTokenizer") + run.calls("AutoModelForSequenceClassification")
    assert loads and all(c["revision"] in backends.MODEL_REVISIONS.values() for c in loads)
    chats = run.calls("chat")
    assert chats and all(c["body"]["top_k"] == -1 and c["body"]["repetition_penalty"] == 1.0 for c in chats)
    assert "vllm==0.34.0" in (run.raw / f"{run_id}-pip-freeze.txt").read_text(), "the venv's packages are recorded"
    verdict = json.loads((run.raw / f"{run_id}-prereg.json").read_text())
    assert set(verdict["runs"]) == {"r0", "r1"} and verdict["reranker_gain_pp"] is not None  # D-14: r0 judged, r1 agrees


@pytest.mark.parametrize("fail, step", [("clone", "clone"), ("pip", "install"), ("install", "install"),
                                        ("snapshot", "snapshot"), ("verify-questions", "verify-questions")])
def test_a_failed_setup_step_still_writes_the_session_and_a_zip_that_lands_partial(tmp_path, monkeypatch, remote, fail, step):
    run = run_notebook(tmp_path, monkeypatch, remote, fail=fail)
    assert run.session["failed_step"] == step and run.session["error"] and isinstance(run.session["error_tail"], list)
    assert f"!! FAILED step {step}" in run.out, "the last cell prints the banner, after the zip"
    assert not list(run.raw.glob("*-r0")), "no eval ran after the failure"
    res = run.land(remote[0])
    assert res.report.problems == [] and res.status == "partial", res.report.problems


def test_a_venv_without_cuda_fails_the_venv_check(tmp_path, monkeypatch, remote):
    run = run_notebook(tmp_path, monkeypatch, remote, FAKE_NO_CUDA="1")
    assert run.session["failed_step"] == "venv-check"
    assert run.land(remote[0]).report.problems == []


def test_an_engine_that_never_comes_up_is_stopped_at_its_budget(tmp_path, monkeypatch, remote):
    run = run_notebook(tmp_path, monkeypatch, remote, llm="never-up", budgets={"vllm-start": 0.05})
    assert run.session["failed_step"] == "vllm-start" and "budget" in run.session["error"]
    _no_engine_left(run)
    assert run.land(remote[0]).report.problems == []


def test_the_engine_is_stopped_the_moment_its_start_budget_runs_out(tmp_path, monkeypatch):
    """Not only later by the session cell: a late engine must not hold GPU 1 while the session record is written."""
    venv, work, clone = tmp_path / "venv", tmp_path / "work", tmp_path / "clone"
    install_tools(tmp_path / "bin", venv)
    (clone / "voice-rag-reference").mkdir(parents=True)
    work.mkdir()  # the engine log goes here; the clone is outside it (L-18)
    monkeypatch.setenv("FAKE_LLM", "never-up")
    monkeypatch.setenv("FAKE_REPO_SRC", str(ROOT / "src"))
    ns = _helpers(WORK_DIR=str(work), VENV=str(venv), CLONE_DIR=str(clone), LLM_PORT=free_port())
    ns["BUDGET_MIN"]["vllm-start"] = 0.05
    try:
        with pytest.raises(RuntimeError, match="did not come up"):
            ns["start_server"]()
        deadline = time.time() + 5
        while ns["SERVER"].poll() is None and time.time() < deadline:
            time.sleep(0.1)
        assert ns["SERVER"].poll() is not None, "the engine outlived its start budget"
    finally:
        if ns["SERVER"].poll() is None:
            os.killpg(ns["SERVER"].pid, signal.SIGKILL)


def test_an_engine_that_exits_at_start_is_a_failed_step_with_its_log(tmp_path, monkeypatch, remote):
    run = run_notebook(tmp_path, monkeypatch, remote, llm="exit")
    assert run.session["failed_step"] == "vllm-start"
    assert any("engine core failed to start" in ln for ln in run.session["error_tail"])
    assert run.land(remote[0]).report.problems == []


def test_a_degenerate_engine_fails_the_smoke_before_any_eval(tmp_path, monkeypatch, remote):
    run = run_notebook(tmp_path, monkeypatch, remote, llm="degenerate")
    assert run.session["failed_step"] == "llm-smoke"
    smoke = json.loads((run.raw / f"{run.ns['RUN']}-llm-smoke.json").read_text())
    assert smoke["ok"] is False and not list(run.raw.glob("*-r0"))
    _no_engine_left(run)
    assert run.land(remote[0]).report.problems == []


def test_one_llm_error_in_the_baseline_is_a_failed_step_not_a_prereg_fail(tmp_path, monkeypatch, remote):
    run = run_notebook(tmp_path, monkeypatch, remote, llm="flaky:10")  # 3 smoke requests, then question 7 of r0
    assert run.session["failed_step"] == "eval-r0" and "LLM error" in run.session["error"]
    s = json.loads((run.raw / f"{run.ns['RUN']}-r0" / "summary.json").read_text())
    assert s["n_llm_errors"] == 1 and "prereg" not in s
    assert not (run.raw / f"{run.ns['RUN']}-prereg.json").exists(), "no prereg verdict over a run with an error"
    res = run.land(remote[0])
    assert res.report.problems == [] and res.status == "partial"


def test_an_engine_that_dies_mid_run_stops_the_eval_early(tmp_path, monkeypatch, remote):
    run = run_notebook(tmp_path, monkeypatch, remote, llm="die:20")
    assert run.session["failed_step"] == "eval-r0" and "consecutive LLM errors" in run.session["error"]
    r0 = run.raw / f"{run.ns['RUN']}-r0"
    assert not (r0 / "summary.json").exists(), "a stopped run writes no summary"
    assert len((r0 / "turns.jsonl").read_text().splitlines()) == 19, "16 answers and the 3 errors that stopped it are kept"
    assert run.ns["STEPS"]["eval-r0"] < 2, "it stopped after 3 errors, not after 100 timeouts"
    res = run.land(remote[0])
    assert res.report.problems == [] and res.status == "partial" and res.incomplete == ["r0"]


def test_an_older_driver_takes_the_cu129_install_and_lands_complete(tmp_path, monkeypatch, remote):
    run = run_notebook(tmp_path, monkeypatch, remote, FAKE_CUDA="12.4")
    assert run.session["failed_step"] is None and run.session["driver_cuda"] == 12.4
    installs = [" ".join(c["args"]) for c in run.calls("uv") if c["args"][:2] == ["pip", "install"]]
    assert any("vllm==0.32.0" in i and "--torch-backend=cu129" in i for i in installs), installs
    assert run.land(remote[0]).status == "complete"


@pytest.mark.parametrize("names", ["NVIDIA T4,NVIDIA T4", "T4,Tesla T4"])
def test_t4s_under_either_name_pass_the_gpu_check(tmp_path, monkeypatch, remote, names):
    run = run_notebook(tmp_path, monkeypatch, remote, fail="clone", FAKE_GPU_NAMES=names)  # stop right after the check
    assert run.session["failed_step"] == "clone"


def test_the_zip_leaves_out_hidden_temporary_files(tmp_path):
    ns = _helpers(WORK_DIR=str(tmp_path))
    raw = Path(ns["RAW"])
    (raw / f"{ns['RUN']}-r0").mkdir(parents=True)
    (raw / f"{ns['RUN']}-r0" / "turns.jsonl").write_text("{}\n")
    (raw / f".{ns['RUN']}-r0-summary.json.tmp").write_text("{")  # a summary write killed half-way
    exec(compile(_code()[-1], "the zip cell", "exec"), ns)  # noqa: S102 - our own notebook
    names = zipfile.ZipFile(ns["ZIP"]).namelist()
    assert names == [f"results/raw/{ns['RUN']}-r0/turns.jsonl"], names


@pytest.mark.parametrize("names", ["Tesla P100-PCIE-16GB,Tesla P100-PCIE-16GB", "Tesla T4", "Tesla T4X,Tesla T4X"])
def test_the_wrong_gpus_fail_the_first_step_in_seconds(tmp_path, monkeypatch, remote, names):
    run = run_notebook(tmp_path, monkeypatch, remote, FAKE_GPU_NAMES=names)
    assert run.session["failed_step"] == "gpu-check" and "2 x T4" in run.session["error"]
    assert run.ns["STEPS"]["gpu-check"] < 0.5 and not list(run.raw.glob("*-r0"))
    assert run.land(remote[0]).report.problems == []


@pytest.mark.parametrize("mode", ["nan-after:3", "degenerate-after:3"])
def test_numerics_failures_in_the_eval_fail_the_step_and_are_never_judged(tmp_path, monkeypatch, remote, mode):
    run = run_notebook(tmp_path, monkeypatch, remote, llm=mode)  # the smoke's 3 requests pass; every eval answer is bad
    assert run.session["failed_step"] == "eval-r0", run.session["error"]
    s = json.loads((run.raw / f"{run.ns['RUN']}-r0" / "summary.json").read_text())
    assert "prereg" not in s and (s["n_bad_logprob"] if mode.startswith("nan") else s["n_degenerate"]) == 100
    assert not (run.raw / f"{run.ns['RUN']}-prereg.json").exists()
    res = run.land(remote[0])
    assert res.report.problems == [] and res.status == "partial"


def test_a_failed_no_rerank_run_still_gets_the_verdict(tmp_path, monkeypatch, remote):
    run = run_notebook(tmp_path, monkeypatch, remote, llm="flaky:250")  # 3 smoke + 100 r0 + 100 r1, then norerank
    assert run.session["failed_step"] == "eval-norerank"
    v = json.loads((run.raw / f"{run.ns['RUN']}-prereg.json").read_text())
    assert v["reranker_gain_pp"] is None and "LLM error" in v["reranker_gain_unavailable"]
    res = run.land(remote[0])
    assert res.report.problems == [] and res.status == "partial"


def test_a_budget_kill_mid_run_keeps_the_answers_already_given(tmp_path, monkeypatch, remote):
    run = run_notebook(tmp_path, monkeypatch, remote, llm="slow:0.2", budgets={"eval-r0": 0.15})
    assert run.session["failed_step"] == "eval-r0" and "time budget" in run.session["error"]
    r0 = run.raw / f"{run.ns['RUN']}-r0"
    kept = len((r0 / "turns.jsonl").read_text().splitlines())
    assert 0 < kept < 100 and not (r0 / "summary.json").exists()
    res = run.land(remote[0])
    assert res.report.problems == [] and res.status == "partial" and res.incomplete == ["r0"]


def test_the_verdict_printout_never_stops_run_all(tmp_path):
    ns = _helpers(WORK_DIR=str(tmp_path))
    ns["measured"] = lambda *a, **k: False
    raw = Path(ns["RAW"])
    (raw / f"{ns['RUN']}-r0").mkdir(parents=True)
    (raw / f"{ns['RUN']}-prereg.json").write_text("{}")  # not what the printout expects
    (raw / f"{ns['RUN']}-r0" / "config.json").write_text("[1]")
    exec(compile(next(c for c in _code() if "verdict_path" in c), "the verdict cell", "exec"), ns)  # noqa: S102


def test_the_session_takes_the_versions_the_venv_check_recorded(tmp_path, monkeypatch, remote):
    run = run_notebook(tmp_path, monkeypatch, remote)
    rec = json.loads((Path(run.ns["WORK_DIR"]) / "venv-versions.json").read_text())
    assert rec == {"vllm": "0.34.0+fake", "torch": "2.14.0+fake", "torch_cuda": "13.0", "transformers": "5.22.2+fake",
                   "sentence_transformers": "6.3.0+fake"}
    assert {k: run.session[k] for k in rec} == rec
    session_cell = next(c for c in _code() if "session = {" in c)
    assert "VERSIONS_CODE" not in session_cell, "no second import in the session cell: a slow import cannot null them"


def test_a_missing_gpu_fails_the_first_step(tmp_path, monkeypatch, remote):
    run = run_notebook(tmp_path, monkeypatch, remote, fail="nvidia-smi")
    assert run.session["failed_step"] == "gpu-check" and run.session["driver_cuda"] is None
    assert run.land(remote[0]).report.problems == []


# ---------- L-18: the clone is never saved as the kernel's output ----------

SAVED_OK = {"n11_results.zip", "vllm.log", "venv-versions.json", "venv_check.py"}  # what a run may leave in /kaggle/working


def test_the_clone_is_made_outside_the_saved_working_dir():
    """Kaggle saves everything in /kaggle/working as the kernel's output. Run n11-20261209T131404Z cloned the repo
    there, so its saved output held a copy of the repo, .git included, and results/raw beside the zip (L-18)."""
    ns = _helpers()
    assert ns["WORK_DIR"] == "/kaggle/working"
    work, clone = os.path.realpath(ns["WORK_DIR"]), os.path.realpath(ns["CLONE_DIR"])
    assert os.path.commonpath([work, clone]) != work, "the clone must not be under /kaggle/working"
    assert ns["REPO"] == f"{ns['CLONE_DIR']}/voice-rag-reference" and ns["RAW"] == f"{ns['REPO']}/results/raw"
    assert "L-18" in _text()


@pytest.mark.parametrize("fail", ["", "verify-questions"])
def test_a_run_leaves_no_clone_and_no_git_in_the_saved_working_dir(tmp_path, monkeypatch, remote, fail):
    run = run_notebook(tmp_path, monkeypatch, remote, fail=fail)
    work = Path(run.ns["WORK_DIR"])
    saved = sorted(p.relative_to(work).as_posix() for p in work.rglob("*"))
    assert not [p for p in saved if ".git" in p.split("/") or "results" in p.split("/")], saved
    assert set(saved) <= SAVED_OK and "n11_results.zip" in saved, saved
    assert (Path(run.ns["REPO"]) / ".git").is_dir(), "the clone itself is still made, outside the saved folder"
    res = run.land(remote[0])
    assert res.report.problems == [] and res.status == ("partial" if fail else "complete")
