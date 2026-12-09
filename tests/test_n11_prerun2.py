"""N1.1 pre-run review 2 (NOT READY on n11-measured-v1): every finding has a test here, written before the fix (D-15).

MAJOR-1: CUDA 13 drivers install vllm 0.34.0 from PyPI, the path inference-bench's Kaggle runs took, with the venv
pinned by a lock; the cu129 build stays only for older drivers, labelled untried. MAJOR-2: no cell raises; the last
cell prints a FAILED banner. The minors: a backend smoke on the GPU before the engine, a locked and recorded venv, a
refused stale /kaggle/working, an optional HF_TOKEN secret, the hosted scan scoped to requests and model output,
CUDA_DEVICE_ORDER, the N1.1 wording, the diff-check scripts and the Kaggle kernel metadata. Nothing here is a result.
"""
import ast
import json
import re
import sys
import tomllib
import zipfile
from pathlib import Path

import pytest
from n11_fakes import fake_gpu_stack
from n11_land_fixtures import RUN, Bundle
from test_n11_land import (  # noqa: F401 - fixtures used by the landing tests below
    _resolve_the_shared_repo_once,
    attempt,
    base_repo,
    env,
    has,
    refused,
)
from test_n11_notebook import _code, _helpers, _text, remote, run_notebook  # noqa: F401 - remote is a fixture

from vrag import backends, evaluate, hosted, land

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks" / "kaggle"
LOCK = NB_DIR / "venv-cuda13.txt"
LOCK_REL = "notebooks/kaggle/venv-cuda13.txt"
IB = ROOT.parent / "inference-bench"
IB_NOTEBOOK = IB / "notebooks" / "kaggle" / "n21_first_gpu_run.ipynb"
IB_SESSION = IB / "results" / "n21-run2" / "session.json"
IB_FREEZE = IB / "results" / "n21-run2" / "pip-freeze.txt"
CUDA13 = ("vllm==0.34.0", f"-c {LOCK_REL}", "cuda13-pypi")
CU129 = ("vllm==0.32.0", "--extra-index-url https://wheels.vllm.ai/0.32.0/cu129 --torch-backend=cu129", "cu129-untried")
# vllm 0.34.0's own requirement (its wheel metadata), checked against the lock below.
VLLM_TRANSFORMERS = ((5, 16, 1), (5, 23, 0))


def _ver(v: str) -> tuple[int, ...]:
    return tuple(int(x) for x in re.match(r"^(\d+(?:\.\d+)*)", v).group(1).split("."))


def _pins(path: Path) -> dict[str, str]:
    out = {}
    for ln in path.read_text().splitlines():
        m = re.match(r"^([A-Za-z0-9_.\-]+)==([^\s;]+)", ln.strip())
        if m:
            out[m.group(1).lower().replace("_", "-")] = m.group(2)
    return out


# ---------- MAJOR-1: the install path ----------


@pytest.mark.parametrize("cuda", [13.0, 13.1, 13.2])
def test_a_cuda13_driver_takes_vllm_0_34_from_pypi_with_the_lock(cuda):
    assert _helpers()["vllm_choice"](cuda) == CUDA13


@pytest.mark.parametrize("cuda", [12.2, 12.4, 12.8, 12.9])
def test_an_older_driver_takes_the_cu129_build_labelled_untried(cuda):
    assert _helpers()["vllm_choice"](cuda) == CU129


def test_the_install_branches_are_the_landing_tools():
    ns = _helpers()
    for cuda in (12.4, 13.0):
        spec, _extra, branch = ns["vllm_choice"](cuda)
        assert land.INSTALL_BRANCHES[branch] == spec


def test_the_cuda13_branch_is_the_one_inference_bench_ran_on_kaggle():
    if not IB_NOTEBOOK.is_file() or not IB_SESSION.is_file():
        pytest.skip("the sibling inference-bench checkout is not in this workspace")
    ib = "".join("".join(c["source"]) for c in json.loads(IB_NOTEBOOK.read_text())["cells"])
    assert 'VLLM_SPEC, EXTRA = "vllm==0.34.0", ""' in ib
    s = json.loads(IB_SESSION.read_text())
    assert (s["vllm_spec"], s["vllm_extra"], s["driver_cuda"], s["vllm"]) == ("vllm==0.34.0", "", 13.0, "0.34.0")
    assert s["torch"].endswith("+cu130") and s["failed_step"] is None
    assert all(g.startswith("Tesla T4, 580.") for g in s["gpus"])


def test_the_lock_pins_every_package_and_fits_vllm_and_the_gpu_extra():
    pins = _pins(LOCK)
    lines = [ln for ln in LOCK.read_text().splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    assert lines and all("==" in ln for ln in lines), "every line of the lock is an exact pin"
    assert pins["vllm"] == "0.34.0" and pins["torch"] == "2.14.0"
    lo, hi = VLLM_TRANSFORMERS
    assert lo <= _ver(pins["transformers"]) < hi, "inside vllm 0.34.0's transformers bound"
    extras = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["optional-dependencies"]["gpu"]
    assert "transformers>=4.51,<6" in extras and (4, 51) <= _ver(pins["transformers"]) < (6,)
    assert "sentence-transformers>=5,<7" in extras and (5,) <= _ver(pins["sentence-transformers"]) < (7,)
    assert (1, 3) <= _ver(pins["huggingface-hub"]) < (3,), "sentence-transformers 6.3's hub bound"
    assert "vrag" not in pins, "the repo itself is installed editable, not from the lock"
    assert "tools/lock_kaggle_venv.sh" in LOCK.read_text(), "the lock says how it was made"
    script = (ROOT / "tools" / "lock_kaggle_venv.sh").read_text()
    assert "vllm==0.34.0" in script and "--python-version 3.11" in script and "manylinux" in script


def test_the_lock_agrees_with_inference_benchs_kaggle_freeze_on_every_shared_package():
    if not IB_FREEZE.is_file():
        pytest.skip("the sibling inference-bench checkout is not in this workspace")
    ours, theirs = _pins(LOCK), _pins(IB_FREEZE)
    shared = ours.keys() & theirs.keys()
    assert len(shared) > 150 and {k: (ours[k], theirs[k]) for k in shared if ours[k] != theirs[k]} == {}


def test_the_notebook_states_the_install_precondition_as_it_is():
    src = _text()
    assert "proven the cu129" not in src and "proved the cu129" not in src
    assert "vllm 0.34.0" in src.lower() and "untried" in src and "inference-bench" in src
    for path in (ROOT / "specs" / "N1.1-text-rag" / "RUN-STATE.md", ROOT / "specs" / "N1.1-text-rag" / "tasks.md"):
        text = path.read_text()
        assert "proven the cu129" not in text and "proved the cu129" not in text, path.name
        assert "0.34.0" in text, path.name


def test_the_switch_is_a_builder_decision():
    text = (ROOT / "docs" / "decisions.md").read_text()
    heads = re.findall(r"^## (D-15: .*)$", text, re.MULTILINE)
    assert heads, "D-15 records the install switch"
    body = text.split("## D-15:")[1].split("\n## ")[0]
    assert "**Decided by:** builder" in body and "0.34.0" in body and "untried" in body
    assert "owner" not in body.split("**Context:**")[0].lower(), "not presented as the owner's decision"


def test_a_good_run_on_kaggles_cuda13_driver_installs_0_34_from_the_lock(tmp_path, monkeypatch, remote):  # noqa: F811
    run = run_notebook(tmp_path, monkeypatch, remote)
    assert run.session["failed_step"] is None and run.session["driver_cuda"] == 13.0
    installs = [" ".join(c["args"]) for c in run.calls("uv") if c["args"][:2] == ["pip", "install"]]
    assert installs and all("vllm==0.34.0" in i and f"-c {LOCK_REL}" in i and "cu129" not in i for i in installs)
    assert run.session["install_branch"] == "cuda13-pypi" and run.session["vllm_spec"] == "vllm==0.34.0"
    assert run.land(remote[0]).status == "complete"


def test_an_older_driver_run_is_labelled_untried_and_still_lands(tmp_path, monkeypatch, remote):  # noqa: F811
    run = run_notebook(tmp_path, monkeypatch, remote, FAKE_CUDA="12.4")
    installs = [" ".join(c["args"]) for c in run.calls("uv") if c["args"][:2] == ["pip", "install"]]
    assert any("vllm==0.32.0" in i and "--torch-backend=cu129" in i for i in installs), installs
    assert run.session["install_branch"] == "cu129-untried"
    assert run.land(remote[0]).status == "complete"


def test_a_missing_lock_fails_the_install(tmp_path, monkeypatch, remote):  # noqa: F811
    run = run_notebook(tmp_path, monkeypatch, remote, FAKE_DROP_LOCK="1")
    assert run.session["failed_step"] == "install"


@pytest.mark.parametrize("edit, needle", [
    ({"install_branch": "cu129-untried"}, "install_branch"),
    ({"install_branch": "latest"}, "install_branch"),
    ({"vllm_spec": "vllm==0.32.0"}, "vllm_spec"),
    ({"driver_cuda": 12.4}, "install_branch"),
])
def test_the_install_branch_must_fit_the_driver_and_the_spec(env, edit, needle):  # noqa: F811
    b = Bundle(env[1])
    b.edit(f"{RUN}-session.json", lambda s: s.update(edit))
    assert has(attempt(env, b), "session.json", needle)


# ---------- MAJOR-2: no cell raises ----------


def test_the_last_cell_prints_a_failed_banner_and_never_raises():
    last = _code()[-1]
    assert not [n for n in ast.walk(ast.parse(last)) if isinstance(n, ast.Raise)] and "!! FAILED" in last


def test_a_failed_run_ends_with_the_banner_and_keeps_failed_step(tmp_path, monkeypatch, remote):  # noqa: F811
    run = run_notebook(tmp_path, monkeypatch, remote, fail="clone")
    assert run.session["failed_step"] == "clone"
    assert "!! FAILED step clone" in run.out and run.out.rstrip().endswith("!" * 78)
    assert zipfile.ZipFile(run.ns["ZIP"]).namelist(), "the zip is still written"


def test_a_good_run_prints_no_banner(tmp_path, monkeypatch, remote):  # noqa: F811
    run = run_notebook(tmp_path, monkeypatch, remote)
    assert "!! FAILED" not in run.out and "all steps passed" in run.out


# ---------- 3: the backend smoke on the GPU, before the engine ----------


def test_the_backend_smoke_is_a_step_after_the_venv_check_and_before_the_engine():
    steps = list(land.STEPS)
    assert steps.index("venv-check") < steps.index("backend-smoke") < steps.index("vllm-start")
    assert steps.index("backend-smoke") == steps.index("venv-check") + 1, "it fails within minutes of the install"
    assert tuple(_helpers()["BUDGET_MIN"]) == land.STEPS
    assert "-m vrag.evaluate backend-smoke" in _text() and "--embed-device cuda:0" in _text()


def _backend_smoke(tmp_path, *extra):
    out = tmp_path / "backend-smoke.json"
    with fake_gpu_stack() as calls:
        code = evaluate.main(["backend-smoke", "--embed-device", "cuda:0", "--rerank-device", "cuda:0", "--dtype",
                              "float16", "--out", str(out), *extra])
    return code, json.loads(out.read_text()), calls


def test_the_backend_smoke_runs_the_real_embed_store_and_rerank_code(tmp_path):
    code, rec, calls = _backend_smoke(tmp_path)
    assert code == 0 and rec["ok"] is True and rec["problems"] == [] and rec["error"] is None
    assert rec["embed_precision"] == "float16" and rec["rerank_precision"] == "float16"
    assert set(rec["embed_precision_check"]) == set(backends.PRECISION_CHECK_KEYS)
    assert rec["embed_revision"] == backends.MODEL_REVISIONS[backends.EMBED_MODEL]
    assert rec["rerank_revision"] == backends.MODEL_REVISIONS[backends.RERANK_MODEL]
    assert rec["n_docs"] == len(backends.PROBE_TEXTS) and rec["dim"] > 0 and rec["search_ids"][0] == "p0"
    assert rec["store"] == "InMemoryStore", "the store class the eval uses (the fake stack swaps in the pure-Python one)"
    kinds = {c["kind"] for c in calls}
    assert {"SentenceTransformer", "AutoTokenizer", "AutoModelForSequenceClassification"} <= kinds
    assert all(c.get("device") in (None, "cuda:0") for c in calls)


def test_a_float16_nan_in_the_smoke_falls_back_and_still_passes(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_FP16", "nan-embed")
    code, rec, _ = _backend_smoke(tmp_path)
    assert code == 0 and rec["embed_precision"] == "float32" and rec["embed_precision_check"]["fallback"] is True


def test_a_cuda_side_clash_fails_the_smoke_with_a_record(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_CUDA_CLASH", "1")
    code, rec, _ = _backend_smoke(tmp_path)
    assert code == 1 and rec["ok"] is False and "no kernel image" in rec["error"]


def test_a_clash_on_the_gpu_fails_its_own_step_before_the_engine_starts(tmp_path, monkeypatch, remote):  # noqa: F811
    run = run_notebook(tmp_path, monkeypatch, remote, FAKE_CUDA_CLASH="1")
    assert run.session["failed_step"] == "backend-smoke" and not run.calls("vllm")
    assert any("no kernel image" in ln for ln in run.session["error_tail"])
    rec = json.loads((run.raw / f"{run.ns['RUN']}-backend-smoke.json").read_text())
    assert rec["ok"] is False
    res = run.land(remote[0])
    assert res.report.problems == [] and res.status == "partial"


def test_a_good_run_carries_its_backend_smoke_record(tmp_path, monkeypatch, remote):  # noqa: F811
    run = run_notebook(tmp_path, monkeypatch, remote)
    assert f"results/raw/{run.ns['RUN']}-backend-smoke.json" in zipfile.ZipFile(run.ns["ZIP"]).namelist()
    assert run.ns["STEPS"]["backend-smoke"] >= 0


def test_the_backend_smoke_record_is_required_once_its_step_has_run(env):  # noqa: F811
    b = Bundle(env[1])
    del b.files[f"{RUN}-backend-smoke.json"]
    assert has(attempt(env, b), f"zip: {RUN}-backend-smoke.json is missing")
    b = Bundle(env[1], failed_step="install", reps=())
    del b.files[f"{RUN}-backend-smoke.json"]
    del b.files[f"{RUN}-llm-smoke.json"]
    assert attempt(env, b, check_only=True).report.problems == []


@pytest.mark.parametrize("edit, needle", [
    ({"ok": False}, "failed_step must be 'backend-smoke'"),
    ({"ok": "yes"}, "ok must be true or false"),
    ({"embed_revision": "main"}, "embed_revision"),
    ({"rerank_revision": "main"}, "rerank_revision"),
    ({"embed_precision": "bfloat16"}, "embed_precision"),
    ({"rerank_precision": None}, "rerank_precision"),
])
def test_the_backend_smoke_record_is_checked(env, edit, needle):  # noqa: F811
    b = Bundle(env[1])
    b.edit(f"{RUN}-backend-smoke.json", lambda s: s.update(edit))
    res = attempt(env, b)
    assert has(res, f"{RUN}-backend-smoke.json", needle) and refused(res, env)


def test_the_backend_smoke_record_must_be_an_object(env):  # noqa: F811
    b = Bundle(env[1])
    b.files[f"{RUN}-backend-smoke.json"] = b"[1]\n"
    assert has(attempt(env, b), f"{RUN}-backend-smoke.json: not an object")


# ---------- 4: the venv is locked and recorded ----------


def test_the_venv_lock_travels_in_the_tag_and_the_freeze_in_the_zip(tmp_path, monkeypatch, remote):  # noqa: F811
    assert (remote[0] / LOCK_REL).is_file(), "the clone holds the lock the install reads"
    run = run_notebook(tmp_path, monkeypatch, remote)
    assert run.session["vllm_extra"] == f"-c {LOCK_REL}"
    assert "vllm==" in (run.raw / f"{run.ns['RUN']}-pip-freeze.txt").read_text()


# ---------- 5: a stale /kaggle/working is refused ----------


def test_a_stale_working_dir_is_refused_and_its_files_never_reach_the_zip(tmp_path, monkeypatch, remote):  # noqa: F811
    stale = tmp_path / "work" / "voice-rag-reference" / "results" / "raw"
    stale.mkdir(parents=True)
    (stale / "n11-20261201T000000Z-session.json").write_text("{}")
    (tmp_path / "work" / "venv-versions.json").write_text(json.dumps({"vllm": "0.1.0"}))
    run = run_notebook(tmp_path, monkeypatch, remote, keep_work=True)
    s = run.session
    assert s["failed_step"] == "gpu-check" and "not empty" in s["error"] and "Save & Run All" in s["error"]
    assert s["vllm"] is None and s["commit"] is None, "nothing from the stale files is recorded"
    names = zipfile.ZipFile(run.ns["ZIP"]).namelist()
    assert names and all(n.startswith(f"results/raw/{run.ns['RUN']}-") for n in names), names
    assert run.land(remote[0]).report.problems == []


def test_kaggles_own_files_in_the_working_dir_are_not_stale(tmp_path, monkeypatch, remote):  # noqa: F811
    work = tmp_path / "work"
    work.mkdir()
    (work / "__notebook__.ipynb").write_text("{}")
    (work / ".virtual_documents").mkdir()
    run = run_notebook(tmp_path, monkeypatch, remote, keep_work=True, fail="clone")
    assert run.session["failed_step"] == "clone"


def test_the_first_cell_says_to_use_save_and_run_all():
    first = "".join(_nb_cells()[0]["source"])
    assert "Save Version" in first and "Save & Run All" in first


def _nb_cells():
    return json.loads((NB_DIR / "n11_text_rag_baseline.ipynb").read_text())["cells"]


# ---------- 6: an optional HF_TOKEN secret ----------


TOKEN = "hf_" + "Q7x" * 12


def test_an_attached_hf_token_is_used_and_never_written(tmp_path, monkeypatch, remote):  # noqa: F811
    run = run_notebook(tmp_path, monkeypatch, remote, hf_secret=TOKEN)
    assert run.session["hf_token_set"] is True and run.session["failed_step"] is None
    loads = run.calls("SentenceTransformer")
    assert loads and all(c["hf_token"] for c in loads), "the model downloads see the token"
    assert TOKEN not in run.out
    with zipfile.ZipFile(run.ns["ZIP"]) as zf:
        assert all(TOKEN.encode() not in zf.read(n) for n in zf.namelist())


def test_without_the_secret_the_run_goes_on_anonymously(tmp_path, monkeypatch, remote):  # noqa: F811
    run = run_notebook(tmp_path, monkeypatch, remote, fail="clone")
    assert run.session["hf_token_set"] is False


def test_the_token_is_read_from_kaggle_secrets_only_by_name():
    src = _code()[0]
    assert 'get_secret("HF_TOKEN")' in src
    assert not re.search(r"print\([^)]*(?:token|HF_TOKEN\])", src.replace('"HF_TOKEN:"', "")), "never printed"


@pytest.mark.parametrize("value", ["yes", None, 1])
def test_hf_token_set_must_be_a_bool(env, value):  # noqa: F811
    b = Bundle(env[1])
    b.edit(f"{RUN}-session.json", lambda s: s.update(hf_token_set=value))
    assert has(attempt(env, b), "hf_token_set")


# ---------- 7: the hosted scan covers requests and model output, not every nvidia.com host ----------


PIP_AND_CUDA_TEXT = [
    "Looking in indexes: https://pypi.org/simple, https://pypi.nvidia.com",
    "ERROR: Could not find a version that satisfies the requirement nvidia-cudnn-cu13 (from https://pypi.nvidia.com/simple/nvidia-cudnn-cu13/)",
    "  Downloading https://pypi.ngc.nvidia.com/nvidia-nccl-cu13/ (12 kB)",
    "see https://forums.developer.nvidia.com/t/cuda-error-no-kernel-image/123456",
    "base image: https://catalog.ngc.nvidia.com/orgs/nvidia/containers/cuda",
    "wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb",
]


@pytest.mark.parametrize("text", PIP_AND_CUDA_TEXT)
def test_a_pip_or_cuda_error_citing_an_nvidia_host_does_not_refuse_a_failed_run(env, text):  # noqa: F811
    b = Bundle(env[1], failed_step="install", reps=())
    del b.files[f"{RUN}-backend-smoke.json"]
    del b.files[f"{RUN}-llm-smoke.json"]
    b.edit(f"{RUN}-session.json", lambda s: s.update(error=f"step install failed (exit 1): {text}",
                                                     error_tail=["Resolved 204 packages", text]))
    res = attempt(env, b, check_only=True)
    assert res.report.problems == [] and res.status == "partial", (text, res.report.problems)


@pytest.mark.parametrize("text", [
    'HTTP Request: POST https://integrate.api.nvidia.com/v1/chat/completions "HTTP/1.1 200 OK"',
    "POST https://ai.api.nvidia.com/v1/retrieval/nvidia/reranking",
    "https://abc123.invocation.api.nvcf.nvidia.com/v2/nvcf/pexec/functions/x",
    "calling https://new-endpoint.nvidia.com/v1/embeddings",
    "see https://build.nvidia.com/nvidia/llama-nemotron-embed-1b-v2",
])
def test_a_request_to_a_hosted_endpoint_in_the_error_still_refuses_the_zip(env, text):  # noqa: F811
    b = Bundle(env[1], failed_step="eval-r0", reps=())
    b.edit(f"{RUN}-session.json", lambda s: s.update(error_tail=[text]))
    res = attempt(env, b)
    assert has(res, "D-2") and refused(res, env), text


def test_model_output_naming_a_hosted_host_still_refuses_the_zip(env):  # noqa: F811
    b = Bundle(env[1])
    b.edit(f"{RUN}-llm-smoke.json", lambda s: s["results"][0].update(answer="see https://pypi.nvidia.com/v1 [P1]"))
    assert has(attempt(env, b), f"{RUN}-llm-smoke.json", "D-2")


@pytest.mark.parametrize("text, hosts", [
    ("Looking in indexes: https://pypi.nvidia.com", []),
    ("https://pypi.nvidia.com/simple/nvidia-cudnn-cu13/", []),
    ("https://forums.developer.nvidia.com/t/x/1", []),
    ("https://catalog.ngc.nvidia.com/orgs/nvidia/containers/cuda", []),
    ("POST https://integrate.api.nvidia.com/v1/chat/completions", ["integrate.api.nvidia.com"]),
    ("integrate.api.nvidia.com", ["integrate.api.nvidia.com"]),  # a known inference host, any path or none
    ("https://x.invocation.api.nvcf.nvidia.com", ["x.invocation.api.nvcf.nvidia.com"]),
    ("https://build.nvidia.com:443/", ["build.nvidia.com"]),
    ("https://new-endpoint.nvidia.com/v1/embeddings", ["new-endpoint.nvidia.com"]),  # any host at a versioned API path
    ("https://new-endpoint.nvidia.com/v12", ["new-endpoint.nvidia.com"]),
    ("https://new-endpoint.nvidia.com/v1x", []),
    ("https://www.nvidia.com/v1/", []),  # a text host stays text
])
def test_hosted_requests_in_free_text(text, hosts):
    assert hosted.hosted_requests(text) == hosts


# ---------- 8: CUDA_DEVICE_ORDER ----------


def test_the_device_order_is_pci_bus_and_recorded(tmp_path, monkeypatch, remote):  # noqa: F811
    assert 'os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"' in _code()[0]
    run = run_notebook(tmp_path, monkeypatch, remote, fail="clone")
    assert run.session["cuda_device_order"] == "PCI_BUS_ID"


@pytest.mark.parametrize("value", ["FASTEST_FIRST", None])
def test_the_landing_tool_wants_pci_bus_order(env, value):  # noqa: F811
    b = Bundle(env[1])
    b.edit(f"{RUN}-session.json", lambda s: s.update(cuda_device_order=value))
    assert has(attempt(env, b), "cuda_device_order")


# ---------- 9: wording (D-3, D-8) ----------


def test_the_n11_row_and_the_readme_name_the_open_weight_llm():
    row = next(ln for ln in (ROOT / "docs" / "graph" / "graph.md").read_text().splitlines() if ln.startswith("| **N1.1**"))
    assert "NIM LLM" not in row and "Qwen3-4B-Instruct-2507" in row and "vLLM" in row
    tagline = (ROOT / "README.md").read_text().split("\n\n")[1]
    assert "NIM)" not in tagline and "NIM LLM" not in tagline
    assert "Qwen3-4B-Instruct-2507" in tagline and "vLLM" in tagline


# ---------- 11: the scripts behind the RUN-STATE counts ----------


def test_the_diff_check_counts_have_their_script(tmp_path):
    state = (ROOT / "specs" / "N1.1-text-rag" / "RUN-STATE.md").read_text()
    assert "tools/degenerate_runs_check.py" in state
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        import degenerate_runs_check as tool
    finally:
        sys.path.remove(str(ROOT / "tools"))
    rec = tool.check(ROOT / "tests" / "fixtures" / "k8s_docs")
    for key in ("docs_files_with_run", "docs_files_with_run_in_sections", "n_gold_pages_with_run", "gold_lines",
                "gold_lines_flagged", "corpus_lines", "corpus_lines_flagged", "corpus_word_run_lines"):
        assert isinstance(rec[key], int), key
    assert rec["flagged"] == []


# ---------- 12: the Kaggle kernel metadata ----------


def test_the_kernel_metadata_runs_the_notebook_privately_on_t4s_with_internet():
    meta = json.loads((NB_DIR / "kernel-metadata.json").read_text())
    assert meta["id"] == "biplob819/voice-rag-reference-n11-text-rag"
    assert meta["is_private"] is True and meta["enable_gpu"] is True and meta["enable_internet"] is True
    assert meta["machine_shape"] == "NvidiaTeslaT4" and meta["enable_tpu"] is False
    assert meta["code_file"] == "n11_text_rag_baseline.ipynb" and (NB_DIR / meta["code_file"]).is_file()
    assert meta["language"] == "python" and meta["kernel_type"] == "notebook"
    slug = re.sub(r"[^a-z0-9]+", "-", meta["title"].lower()).strip("-")
    assert slug == meta["id"].split("/")[1], "Kaggle derives the slug from the title"


# ---------- the tag ----------


def test_the_notebook_clones_n11_measured_v2():
    assert _helpers()["REPO_TAG"] == "n11-measured-v2" == land.notebook_tag(ROOT)

