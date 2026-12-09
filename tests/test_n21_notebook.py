"""N2.1 Kaggle notebook: drafted for the measured voice run on open weights (D-2, D-3), not run.

It follows N1.1's lessons: every step a process group with a budget, a failed step recorded and the session record and
the zip always written, the last cell never raises (D-15), the stale-folder check, the clone under /tmp (L-18), the
locked venv (D-15, L-17), pinned revisions (D-13). The last part runs the notebook itself on CPU with stand-ins
(tests/n21_fakes.py) and checks its zip with vrag.land_voice. Nothing here is a result.
"""
import ast
import json
import os
import re
from pathlib import Path

import pytest
from n21_fakes import (
    READINGS_OK,
    ROOT,
    UNSET,
    code_cells,
    helpers,
    make_recorded_audio,
    make_remote,
    notebook,
    run_notebook,
    text,
)

from vrag import asr, backends, land_voice, tts, voice_eval

TAG = "n21-measured-v1"
LOCK = ROOT / "notebooks" / "kaggle" / "venv-n21-cuda13.txt"
N11_LOCK = ROOT / "notebooks" / "kaggle" / "venv-cuda13.txt"
LOCK_TOOL = ROOT / "tools" / "lock_kaggle_venv_n21.sh"
SAVED_OK = {"n21_results.zip", "vllm.log", "venv-versions.json", "venv_check.py", "readings.json"}


# ---------- the notebook as written ----------


def test_the_notebook_is_drafted_never_run_and_uses_open_weights_only():
    nb = notebook()
    assert nb["metadata"]["kaggle"]["accelerator"] == "nvidiaTeslaT4"
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert code and all(not c.get("outputs") and c.get("execution_count") is None for c in code), "never run"
    src = text()
    for needed in ("--asr parakeet", "--tts kokoro", "-m vrag.voice_eval speech-smoke", "-m vrag.voice_eval readings",
                   "-m vrag.voice_eval verdict", "-m vrag.voice_eval run", "-m vrag.evaluate llm-smoke",
                   "-m vrag.evaluate backend-smoke", "--no-enable-prefix-caching", "--branch {REPO_TAG}",
                   "--generation-config vllm", "--attention-backend TRITON_ATTN", "OWNER TO SET", "L-18",
                   "python -m vrag.land_voice"):
        assert needed in src, needed
    for banned in ("integrate.api.nvidia.com", "NVIDIA_API_KEY", "--backend hosted", "nvcr.io", "git checkout", '"main"',
                   "--tts fake", "--asr fake"):
        assert banned not in src, banned


def test_every_code_cell_is_plain_python():
    for n, src in enumerate(code_cells(), start=1):
        ast.parse(src, f"cell {n}")
        assert not [ln for ln in src.splitlines() if ln.lstrip().startswith(("!", "%"))], f"cell {n} has a shell magic"


def test_the_pins_and_licences_are_the_codes():
    ns = helpers()
    assert ns["REPO_TAG"] == TAG
    assert ns["MODEL_REVISIONS"] == {**backends.MODEL_REVISIONS, asr.ASR_MODEL: asr.ASR_REVISION,
                                     tts.TTS_MODEL: tts.TTS_REVISION}
    assert ns["MODEL_LICENCES"] == land_voice.MODEL_LICENCES
    assert ns["TTS_VOICE"] == tts.TTS_VOICE
    src = text()
    for flag in ("--asr-revision {MODEL_REVISIONS[ASR_MODEL]}", "--tts-revision {MODEL_REVISIONS[TTS_MODEL]}",
                 "--embed-revision {MODEL_REVISIONS[EMBED_MODEL]}", "--rerank-revision {MODEL_REVISIONS[RERANK_MODEL]}",
                 "--llm-revision {LLM_REV}"):
        assert flag in src, flag


def test_the_owner_settings_are_left_unset():
    """The reading is recorded (D-19): the audio comes from the owner's private dataset, which is not uploaded yet;
    nothing is synthesised for the questions."""
    ns = helpers()
    assert ns["QUESTION_AUDIO_DIR"] == "/kaggle/input/vrag-voice-questions" and ns["QUESTION_TTS"] is None
    line = next(ln for ln in code_cells()[0].splitlines() if ln.startswith("QUESTION_AUDIO_DIR = "))
    assert "private" in line and "OWNER TO SET" in line
    assert ns["AUDIO_MANIFEST"] == voice_eval.AUDIO_MANIFEST_REL


def test_the_steps_and_budgets_fit_inside_kaggles_12_hours():
    ns = helpers()
    assert tuple(ns["BUDGET_MIN"]) == land_voice.STEPS
    assert ns["DEADLINE_H"] <= 10 and sum(ns["BUDGET_MIN"].values()) <= ns["DEADLINE_H"] * 60
    assert ns["REPEATS"] == land_voice.REPEATS and ns["WARMUP"] == 2


def test_the_clone_is_made_outside_the_saved_working_dir():
    ns = helpers()
    work, clone = os.path.realpath(ns["WORK_DIR"]), os.path.realpath(ns["CLONE_DIR"])
    assert ns["WORK_DIR"] == "/kaggle/working" and os.path.commonpath([work, clone]) != work
    assert os.path.commonpath([work, os.path.realpath(ns["AUDIO_OUT"])]) != work, "made audio stays out of the output"


def _pins(path: Path) -> dict[str, str]:
    out = {}
    for ln in path.read_text().splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        name, _, ver = ln.partition(" @ ") if " @ " in ln else ln.partition("==")
        out[re.sub(r"[-_.]+", "-", name.lower())] = ver
    return out


def test_the_lock_adds_the_speech_packages_and_keeps_every_n11_pin():
    n21, n11 = _pins(LOCK), _pins(N11_LOCK)
    assert {k: n21.get(k) for k in n11} == n11, "every package of the N1.1 venv keeps its version (D-17)"
    for pkg in ("kokoro", "misaki", "librosa", "soundfile", "spacy", "en-core-web-sm", "espeakng-loader"):
        assert pkg in n21, pkg
    assert n21["kokoro"] == "0.9.4" and n21["misaki"] == "0.9.4" and n21["transformers"] == "5.22.2"
    tool = LOCK_TOOL.read_text()
    for pkg in helpers()["SPEECH_PACKAGES"]:
        assert pkg in tool, f"the lock tool and the notebook install the same speech packages: {pkg}"


def test_only_the_cuda13_driver_has_a_locked_venv():
    ns = helpers()
    assert ns["vllm_choice"](13.0)[2] == "cuda13-pypi"
    with pytest.raises(RuntimeError, match="CUDA 13"):
        ns["vllm_choice"](12.4)


# ---------- the notebook end to end, on CPU, with stand-ins ----------


@pytest.fixture(scope="module")
def audio(tmp_path_factory):
    return make_recorded_audio(tmp_path_factory.mktemp("kaggle-input") / "voice-questions")


@pytest.fixture(scope="module")
def remote(tmp_path_factory, audio):
    """The tag with the owner's readings and the recordings' manifest committed (D-19)."""
    return make_remote(tmp_path_factory.mktemp("remote"), TAG, READINGS_OK, audio / "manifest.json")


def _check(run, remote, readings=READINGS_OK):
    return land_voice.check(run.zip, remote[0], readings=readings, expect_commit=remote[1])


def test_a_good_run_writes_a_zip_that_checks_complete(tmp_path, monkeypatch, remote, audio):
    run = run_notebook(tmp_path, monkeypatch, remote, audio)
    assert "!! FAILED" not in run.out and run.session["failed_step"] is None, run.session["error"]
    assert run.ns["SERVER"].poll() is not None, "the engine was stopped"
    res = _check(run, remote)
    assert res.problems == [] and res.status == "complete", res.problems
    s = run.session
    assert s["commit"] == remote[1] and s["readings"] == READINGS_OK and s["install_branch"] == "cuda13-pypi"
    assert s["model_revisions"] == helpers()["MODEL_REVISIONS"] and s["kokoro"] == "0.9.4+fake"
    run_id = run.ns["RUN"]
    verdict = json.loads((run.raw / f"{run_id}-prereg.json").read_text())
    assert verdict["readings"] == READINGS_OK and verdict["wer"]["pass"] is True
    for kind, model in (("AutoModelForTDT", asr.ASR_MODEL), ("AutoProcessor", asr.ASR_MODEL)):
        calls = run.calls(kind)
        assert calls and all(c["model"] == model and c["revision"] == asr.ASR_REVISION for c in calls), kind
    hub = run.calls("hf_hub_download")
    assert hub and all(c["repo_id"] == tts.TTS_MODEL and c["revision"] == tts.TTS_REVISION for c in hub)
    assert {c["filename"] for c in hub} == {"config.json", "kokoro-v1_0.pth", f"voices/{tts.TTS_VOICE}.pt"}
    chats = run.calls("chat")
    assert chats and all(c["body"]["top_k"] == -1 for c in chats)
    assert sum(1 for c in chats if c["body"].get("stream")) == 3 * (100 + 2), "three repeats, two warm-ups each"
    installs = [" ".join(c["args"]) for c in run.calls("uv") if c["args"][:2] == ["pip", "install"]]
    assert any("-c notebooks/kaggle/venv-n21-cuda13.txt" in i and "kokoro==0.9.4" in i for i in installs), installs


def test_the_run_stops_at_owner_set_while_the_readings_are_unset(tmp_path, monkeypatch, tmp_path_factory, audio):
    remote = make_remote(tmp_path_factory.mktemp("remote-unset"), TAG, UNSET, audio / "manifest.json")
    run = run_notebook(tmp_path, monkeypatch, remote, audio)
    assert run.session["failed_step"] == "owner-set" and "!! FAILED step owner-set" in run.out
    assert run.calls("uv") == [], "nothing is installed before the owner's readings are set"
    res = _check(run, remote, readings=dict(UNSET))
    assert res.problems == [] and res.status == "partial", res.problems


@pytest.mark.parametrize("fail, env, settings, step", [
    ("clone", {}, {}, "clone"),
    ("install", {}, {}, "install"),
    ("", {"FAKE_ASR_FAIL": "load"}, {}, "speech-smoke"),
    ("", {"FAKE_TTS_NAN": "1"}, {}, "speech-smoke"),
    ("", {}, {"QUESTION_AUDIO_DIR": None}, "question-audio"),
    ("snapshot", {}, {}, "snapshot"),
])
def test_a_failed_setup_step_still_writes_the_session_and_a_zip_that_checks_partial(tmp_path, monkeypatch, remote, audio,
                                                                                    fail, env, settings, step):
    run = run_notebook(tmp_path, monkeypatch, remote, audio, fail=fail, settings=settings, **env)
    assert run.session["failed_step"] == step, run.session["error"]
    assert f"!! FAILED step {step}" in run.out and not list(run.raw.glob("*-v0"))
    res = _check(run, remote)
    assert res.problems == [] and res.status == "partial", res.problems


def test_a_missing_recorded_file_fails_the_question_audio_step(tmp_path, monkeypatch, remote, tmp_path_factory, audio):
    broken = tmp_path_factory.mktemp("broken-input") / "voice-questions"
    broken.mkdir()
    for p in audio.iterdir():
        if p.name != "k8s-050.wav":
            (broken / p.name).write_bytes(p.read_bytes())
    run = run_notebook(tmp_path, monkeypatch, remote, broken)
    assert run.session["failed_step"] == "question-audio" and _check(run, remote).status == "partial"


def test_the_private_dataset_is_found_under_the_kaggle_input_root(tmp_path, monkeypatch, remote, audio):
    root = tmp_path / "input"
    found = root / "datasets" / "biplob819" / "vrag-voice-questions"
    found.mkdir(parents=True)
    for p in audio.iterdir():
        (found / p.name).write_bytes(p.read_bytes())
    (tmp_path / "w").mkdir()
    run = run_notebook(tmp_path / "w", monkeypatch, remote, None, fail="install",
                       settings={"INPUT_ROOT": str(root), "QUESTION_AUDIO_DIR": str(root / "vrag-voice-questions")})
    assert run.session["failed_step"] == "install", run.session["error"]
    assert (run.raw / f"{run.ns['RUN']}-audio-manifest.json").read_bytes() == (audio / "manifest.json").read_bytes()


def test_recordings_unlike_the_committed_manifest_fail_before_the_install(tmp_path, monkeypatch, tmp_path_factory, audio):
    remote = make_remote(tmp_path_factory.mktemp("remote-nomanifest"), TAG, READINGS_OK)
    run = run_notebook(tmp_path, monkeypatch, remote, audio)
    assert run.session["failed_step"] == "question-audio" and "no committed audio manifest" in run.out
    assert run.calls("uv") == [], "the recordings are checked before anything is installed"
    assert _check(run, remote).status == "partial"


def test_asr_failing_on_every_turn_stops_the_first_repeat_early(tmp_path, monkeypatch, remote, audio):
    run = run_notebook(tmp_path, monkeypatch, remote, audio, settings={"WARMUP": 0}, FAKE_ASR_FAIL="eval")
    assert run.session["failed_step"] == "eval-v0" and "consecutive" in run.session["error"]
    v0 = run.raw / f"{run.ns['RUN']}-v0"
    assert not (v0 / "summary.json").exists() and len((v0 / "turns.jsonl").read_text().splitlines()) == 3
    res = _check(run, remote)
    assert res.problems == [] and res.status == "partial" and res.incomplete == ["v0"]


def test_an_llm_error_in_a_repeat_is_a_failed_step_not_a_prereg_fail(tmp_path, monkeypatch, remote, audio):
    run = run_notebook(tmp_path, monkeypatch, remote, audio, llm="flaky:20")  # 3 smoke requests, then eval-v0's 17th
    assert run.session["failed_step"] == "eval-v0" and "error" in run.session["error"]
    s = json.loads((run.raw / f"{run.ns['RUN']}-v0" / "summary.json").read_text())
    assert s["n_llm_errors"] == 1 and not (run.raw / f"{run.ns['RUN']}-prereg.json").exists()
    assert _check(run, remote).status == "partial"


@pytest.mark.parametrize("env, why", [({"FAKE_GPU_NAMES": "Tesla P100-PCIE-16GB,Tesla P100-PCIE-16GB"}, "2 x T4"),
                                      ({"FAKE_CUDA": "12.4"}, "CUDA 13")])
def test_the_wrong_session_fails_the_first_step(tmp_path, monkeypatch, remote, audio, env, why):
    run = run_notebook(tmp_path, monkeypatch, remote, audio, **env)
    assert run.session["failed_step"] == "gpu-check" and why in run.session["error"]
    assert _check(run, remote).status == "partial"


def test_a_stale_working_dir_is_refused(tmp_path, monkeypatch, remote, audio):
    (tmp_path / "work").mkdir()
    (tmp_path / "work" / "n21_results.zip").write_text("old")
    run = run_notebook(tmp_path, monkeypatch, remote, audio, keep_work=True)
    assert run.session["failed_step"] == "gpu-check" and "not empty" in run.session["error"]


@pytest.mark.parametrize("fail", ["", "snapshot"])
def test_a_run_leaves_no_clone_and_no_git_in_the_saved_working_dir(tmp_path, monkeypatch, remote, audio, fail):
    run = run_notebook(tmp_path, monkeypatch, remote, audio, fail=fail)
    work = Path(run.ns["WORK_DIR"])
    saved = sorted(p.relative_to(work).as_posix() for p in work.rglob("*"))
    assert set(saved) <= SAVED_OK and "n21_results.zip" in saved, saved
