"""N2.1 Kaggle notebook: drafted for the measured voice run on open weights (D-2, D-3), not run.

It follows N1.1's lessons: every step a process group with a budget, a failed step recorded and the session record and
the zip always written, the last cell never raises (D-15), the stale-folder check, the clone under /tmp (L-18), the
locked venv (D-15, L-17), pinned revisions (D-13). D-22: no private dataset is attached; the WER sets are fetched from
the Hugging Face Hub at pinned commits and the loop's question audio is made by Piper in the session, outside
/kaggle/working. The last part runs the notebook itself on CPU with stand-ins (tests/n21_fakes.py) and checks its zip
with vrag.land_voice. Nothing here is a result.
"""
import ast
import json
import os
import re
import zipfile
from pathlib import Path

import pytest
from n21_fakes import (
    READINGS_OK,
    ROOT,
    SUSPECT_IDS,
    UNSET,
    code_cells,
    helpers,
    make_fake_hub,
    make_remote,
    notebook,
    run_notebook,
    text,
)

from vrag import asr, backends, land_voice, tts, tts_questions, wer_sets

TAG = "n21-measured-v2"  # v1 ran as n21-20261210T160806Z and failed at eval-v0 (L-20)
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
    for needed in ("--asr parakeet", "--tts kokoro", "-m vrag.voice_eval speech-smoke", "--with-backends", "-m vrag.voice_eval readings",
                   "-m vrag.voice_eval verdict", "-m vrag.voice_eval run", "-m vrag.evaluate llm-smoke",
                   "-m vrag.evaluate backend-smoke", "--no-enable-prefix-caching", "--branch {REPO_TAG}",
                   "--generation-config vllm", "--attention-backend TRITON_ATTN", "OWNER TO SET", "L-18",
                   "python -m vrag.land_voice", "-m vrag.voice_eval make-audio --tts piper", "-m vrag.voice_eval wer-set",
                   "D-22", "HeySQuAD", "LibriSpeech", "never redistributed"):
        assert needed in src, needed
    for banned in ("integrate.api.nvidia.com", "NVIDIA_API_KEY", "--backend hosted", "nvcr.io", "git checkout", '"main"',
                   "--tts fake", "--asr fake", "/kaggle/input", "Add Input", "private dataset"):
        assert banned not in src, banned


def test_the_notebook_clones_the_tag_after_the_memory_fix():
    """L-20: v1 (4671c4b) ran out of memory at eval-v0; the re-run clones a new tag, cut by the owner's process on the
    reviewed fix, never the old one."""
    assert helpers()["REPO_TAG"] == TAG == land_voice.notebook_tag(ROOT) == "n21-measured-v2"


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
    assert ns["QUESTION_TTS"] == land_voice.QUESTION_TTS_PINS and ns["WER_SETS"] == land_voice.WER_SET_PINS
    assert ns["QUESTION_TTS"]["revision"] == tts_questions.PIPER_VOICES_REVISION
    assert {k: v["revision"] for k, v in ns["WER_SETS"].items()} == {
        k: ws.revision for k, ws in wer_sets.WER_SETS.items()}
    src = text()
    for flag in ("--asr-revision {MODEL_REVISIONS[ASR_MODEL]}", "--tts-revision {MODEL_REVISIONS[TTS_MODEL]}",
                 "--embed-revision {MODEL_REVISIONS[EMBED_MODEL]}", "--rerank-revision {MODEL_REVISIONS[RERANK_MODEL]}",
                 "--llm-revision {LLM_REV}"):
        assert flag in src, flag


def test_the_question_audio_is_made_by_piper_in_the_session_and_no_dataset_is_attached():
    """D-22: nothing comes from a private Kaggle dataset; Piper makes the loop's audio after the install, and the WER
    sets are fetched from the Hub at pinned commits."""
    ns = helpers()
    for gone in ("QUESTION_AUDIO_DIR", "AUDIO_DATASET", "INPUT_ROOT", "AUDIO_MANIFEST"):
        assert gone not in ns, gone
    assert ns["QUESTION_TTS"]["package"] == "piper-tts==1.9.0" and ns["QUESTION_TTS"]["voice"] == "en_US-ljspeech-high"
    assert "piper-tts==1.9.0" in ns["SPEECH_PACKAGES"]


def test_the_steps_and_budgets_fit_inside_kaggles_12_hours():
    ns = helpers()
    assert tuple(ns["BUDGET_MIN"]) == land_voice.STEPS
    assert ns["DEADLINE_H"] <= 10 and sum(ns["BUDGET_MIN"].values()) <= ns["DEADLINE_H"] * 60
    assert ns["REPEATS"] == land_voice.REPEATS and ns["WARMUP"] == 2
    steps = list(land_voice.STEPS)
    assert steps.index("install") < steps.index("question-audio"), "Piper runs in the locked venv"
    assert steps.index("prereg") < steps.index("question-audio") < steps.index("eval-v0"), "prereg before any measure"
    # Pre-run review 3, major 1: the WER sets run after the voice loop, so a slow or failed set never costs the loop
    # and its latency; the verdict comes last.
    assert steps.index("eval-v2") < steps.index("wer-heysquad") < steps.index("wer-librispeech") < steps.index("verdict")
    assert steps[-1] == "verdict"
    assert ns["WER_STEPS"] == {"wer-heysquad": "heysquad-human-validation", "wer-librispeech": "librispeech-test-clean"}
    assert ns["BUDGET_MIN"]["question-audio"] == 15, "Piper and librosa's first import fit 15 min (spec.md)"
    spec = (ROOT / "specs" / "N2.1-voice-loop" / "spec.md").read_text(encoding="utf-8")
    hours = sum(ns["BUDGET_MIN"].values()) / 60
    assert f"{hours:.1f} session hours" in spec, "spec.md states the worst case from these budgets"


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
    for pkg in ("kokoro", "misaki", "librosa", "soundfile", "spacy", "en-core-web-sm", "espeakng-loader", "piper-tts",
                "onnxruntime", "pyarrow"):
        assert pkg in n21, pkg
    assert n21["kokoro"] == "0.9.4" and n21["misaki"] == "0.9.4" and n21["transformers"] == "5.22.2"
    assert n21["piper-tts"] == "1.9.0" and n21["pyarrow"] == "26.0.1" and n21["onnxruntime"] == "1.32.0"
    # The lock of 2026-12-09 is a constraint too, so adding Piper moved none of its pins (spaCy had newer releases).
    assert (n21["spacy"], n21["thinc"], n21["weasel"]) == ("3.8.18", "8.3.14", "1.0.1")
    assert len(n21) == 258
    tool = LOCK_TOOL.read_text()
    for pkg in helpers()["SPEECH_PACKAGES"]:
        assert pkg in tool, f"the lock tool and the notebook install the same speech packages: {pkg}"
    assert "-c notebooks/kaggle/venv-n21-cuda13.txt" in tool


def test_only_the_cuda13_driver_has_a_locked_venv():
    ns = helpers()
    assert ns["vllm_choice"](13.0)[2] == "cuda13-pypi"
    with pytest.raises(RuntimeError, match="CUDA 13"):
        ns["vllm_choice"](12.4)


# ---------- the notebook end to end, on CPU, with stand-ins ----------


@pytest.fixture(scope="module")
def hub(tmp_path_factory):
    """The fake Hub: the two WER sets' stand-ins and the Piper voice files, with the pins that match them."""
    return make_fake_hub(tmp_path_factory.mktemp("hub"))


@pytest.fixture(scope="module")
def remote(tmp_path_factory, hub):
    """The tag with the owner's readings (D-19, D-20, D-22); the pins point at the stand-ins."""
    return make_remote(tmp_path_factory.mktemp("remote"), TAG, READINGS_OK, hub[1])


def _check(run, remote, readings=READINGS_OK):
    """The landing check with the pins read from the tagged commit itself (pre-run review 3, minor 6)."""
    return land_voice.check(run.zip, remote[0], readings=readings, expect_commit=remote[1])


def test_a_good_run_writes_a_zip_that_checks_complete(tmp_path, monkeypatch, remote, hub):
    run = run_notebook(tmp_path, monkeypatch, remote, hub[0])
    assert "!! FAILED" not in run.out and run.session["failed_step"] is None, run.session["error"]
    assert run.ns["SERVER"].poll() is not None, "the engine was stopped"
    res = _check(run, remote)
    assert res.problems == [] and res.status == "complete", res.problems
    s = run.session
    assert s["commit"] == remote[1] and s["readings"] == READINGS_OK and s["install_branch"] == "cuda13-pypi"
    assert s["model_revisions"] == helpers()["MODEL_REVISIONS"] and s["kokoro"] == "0.9.4+fake"
    assert s["piper_tts"] == "1.9.0+fake" and s["pyarrow"] == "26.0.1+fake" and s["onnxruntime"] == "1.32.0+fake"
    assert s["question_tts"] == land_voice.QUESTION_TTS_PINS and s["wer_sets"] == land_voice.WER_SET_PINS
    run_id = run.ns["RUN"]
    verdict = json.loads((run.raw / f"{run_id}-prereg.json").read_text())
    assert verdict["readings"] == READINGS_OK and verdict["wer"]["pass"] is True
    assert verdict["wer"]["set"] == "heysquad-human-validation" and verdict["wer"]["n_rows"] == 4158
    assert set(verdict["wer_reported"]) == {"librispeech-test-clean", "k8s-loop-piper", "heysquad-suspect-rows"}
    sus = verdict["wer_reported"]["heysquad-suspect-rows"]
    assert sus["computed"] is True and sus["n_rows"] == len(SUSPECT_IDS) and sus["errors"] > 0, "the mismatched row"
    assert verdict["wer_reported"]["librispeech-test-clean"]["complete"] is True
    assert s["wer_failed"] == {} and verdict["prereg_pass"] is True
    smoke = json.loads((run.raw / f"{run_id}-speech-smoke.json").read_text())
    assert smoke["backends"]["embed_model"] and smoke["gpu_memory"]["max_allocated_mib"] > 0, "all four models held"
    for short, n in (("heysquad", 4158), ("librispeech", 2620)):
        rec = json.loads((run.raw / f"{run_id}-wer-{short}.json").read_text())
        assert rec["n_rows"] == n and rec["n_asr_errors"] == 0 and rec["simulated"] is False
    man = json.loads((run.raw / f"{run_id}-audio-manifest.json").read_text())
    assert {r["synthesiser"]["model"] for r in man["rows"]} == {tts_questions.PIPER_NAME}
    for kind, model in (("AutoModelForTDT", asr.ASR_MODEL), ("AutoProcessor", asr.ASR_MODEL)):
        calls = run.calls(kind)
        assert calls and all(c["model"] == model and c["revision"] == asr.ASR_REVISION for c in calls), kind
    hub_calls = run.calls("hf_hub_download")
    kokoro = [c for c in hub_calls if c["repo_id"] == tts.TTS_MODEL]
    assert kokoro and all(c["revision"] == tts.TTS_REVISION for c in kokoro)
    assert {c["filename"] for c in kokoro} == {"config.json", "kokoro-v1_0.pth", f"voices/{tts.TTS_VOICE}.pt"}
    piper = [c for c in hub_calls if c["repo_id"] == tts_questions.PIPER_VOICES_REPO]
    assert {c["filename"] for c in piper} == set(tts_questions.PIPER_VOICE_FILES)
    assert all(c["revision"] == tts_questions.PIPER_VOICES_REVISION for c in piper)
    data = [c for c in hub_calls if c["repo_type"] == "dataset"]
    assert {(c["repo_id"], c["filename"], c["revision"]) for c in data} == {
        (ws.repo_id, f, ws.revision) for ws in wer_sets.WER_SETS.values() for f in ws.files}
    assert {c["repo_id"] for c in hub_calls} == {tts.TTS_MODEL, tts_questions.PIPER_VOICES_REPO,
                                                 wer_sets.HEYSQUAD.repo_id, wer_sets.LIBRISPEECH.repo_id}
    chats = run.calls("chat")
    assert chats and all(c["body"]["top_k"] == -1 for c in chats)
    assert sum(1 for c in chats if c["body"].get("stream")) == 3 * (100 + 2), "three repeats, two warm-ups each"
    installs = [" ".join(c["args"]) for c in run.calls("uv") if c["args"][:2] == ["pip", "install"]]
    assert any("-c notebooks/kaggle/venv-n21-cuda13.txt" in i and "kokoro==0.9.4" in i and "piper-tts==1.9.0" in i
               for i in installs), installs
    with zipfile.ZipFile(run.zip) as zf:
        assert not [n for n in zf.namelist() if n.lower().endswith((".wav", ".flac", ".parquet", ".onnx"))]


def test_the_notebooks_devices_and_memory_plan_fit_a_t4_next_to_vllm(tmp_path, monkeypatch, remote, hub):
    """L-20: every command the notebook runs, with the GPUs it was given, through vrag.gpu_plan: what each loads and
    where, the precision check's fp32 copies, and vLLM's share of its own GPU from the moment it starts. Each GPU's peak
    plus the headroom must fit a 15 GiB T4 (14.56 GiB as torch sees it). With the copies kept, as before L-20, the
    same commands do not fit."""
    from vrag import gpu_plan

    run = run_notebook(tmp_path, monkeypatch, remote, hub[0])
    assert run.session["failed_step"] is None, run.session["error"]
    rows = [json.loads(x) for x in (run.tmp / "calls.jsonl").read_text().splitlines()]
    vllm = [r for r in rows if r.get("kind") == "vllm"]
    assert len(vllm) == 1 and vllm[0]["cuda_visible_devices"] == "1"
    args = vllm[0]["args"]
    utilisation = float(args[args.index("--gpu-memory-utilization") + 1])
    steps, up = [], False
    for r in rows:
        if r.get("kind") == "vllm":
            up = True
        elif r.get("kind") == "python" and r["args"][0] == "-m":
            steps.append(gpu_plan.Step(" ".join(r["args"][1:3]), r["args"], r["cuda_visible_devices"], vllm_up=up))
    gpu_steps = [s for s in steps if gpu_plan.loads_for(s.args)]
    names = [s.name for s in gpu_steps]
    assert names.count("vrag.voice_eval run") == 3 and names.count("vrag.voice_eval wer-set") == 2
    assert "vrag.voice_eval speech-smoke" in names and "vrag.evaluate backend-smoke" in names
    assert all(s.vllm_up for s in gpu_steps if s.name in ("vrag.voice_eval run", "vrag.voice_eval wer-set"))
    assert gpu_plan.notebook_problems(steps, vllm_visible="1", utilisation=utilisation) == []
    assert gpu_plan.notebook_problems(steps, vllm_visible="1", utilisation=utilisation, free_refs=False)
    assert {gpu_plan.physical(x.device, s.visible) for s in gpu_steps for x in gpu_plan.loads_for(s.args)} == {0}


def test_the_run_stops_at_owner_set_while_the_readings_are_unset(tmp_path, monkeypatch, tmp_path_factory, hub):
    remote = make_remote(tmp_path_factory.mktemp("remote-unset"), TAG, UNSET, hub[1])
    run = run_notebook(tmp_path, monkeypatch, remote, hub[0])
    assert run.session["failed_step"] == "owner-set" and "!! FAILED step owner-set" in run.out
    assert run.calls("uv") == [], "nothing is installed before the owner's readings are set"
    res = _check(run, remote, readings=dict(UNSET))
    assert res.problems == [] and res.status == "partial", res.problems


@pytest.mark.parametrize("fail, env, step", [
    ("clone", {}, "clone"),
    ("install", {}, "install"),
    ("", {"FAKE_ASR_FAIL": "load"}, "speech-smoke"),
    ("", {"FAKE_TTS_NAN": "1"}, "speech-smoke"),
    ("", {"FAKE_PIPER_FAIL": "load"}, "question-audio"),
    ("", {"FAKE_PIPER_SILENT": "1"}, "question-audio"),
    ("snapshot", {}, "snapshot"),
])
def test_a_failed_setup_step_still_writes_the_session_and_a_zip_that_checks_partial(tmp_path, monkeypatch, remote, hub,
                                                                                    fail, env, step):
    run = run_notebook(tmp_path, monkeypatch, remote, hub[0], fail=fail, **env)
    assert run.session["failed_step"] == step, run.session["error"]
    assert f"!! FAILED step {step}" in run.out and not list(run.raw.glob("*-v0"))
    if step in ("install", "speech-smoke"):  # a setup step through the prereg skips the WER sets too
        assert not list(run.raw.glob("*-wer-*.json")) and run.session["wer_failed"] == {}
    res = _check(run, remote)
    assert res.problems == [] and res.status == "partial", res.problems


@pytest.mark.parametrize("env, failed", [
    ({"FAKE_HF_FAIL": "yijingwu/HeySQuAD_human"}, {"wer-heysquad"}),
    ({"FAKE_HF_FAIL": "openslr/librispeech_asr"}, {"wer-librispeech"}),
    ({"FAKE_ASR_FAIL": "wer"}, {"wer-heysquad", "wer-librispeech"}),
])
def test_a_failed_wer_set_is_recorded_and_skips_nothing(tmp_path, monkeypatch, remote, hub, env, failed):
    """Pre-run review 3, major 1: a WER step's failure is recorded in the session (`wer_failed`) and never becomes the
    run's failed step: the other set and the verdict still run, and the zip lands as partial."""
    run = run_notebook(tmp_path, monkeypatch, remote, hub[0], **env)
    s = run.session
    assert s["failed_step"] is None and set(s["wer_failed"]) == failed, s["wer_failed"]
    assert all(f"!! {step} FAILED" in run.out for step in failed)
    run_id = run.ns["RUN"]
    assert all((run.raw / f"{run_id}-{rep}" / "summary.json").exists() for rep in ("v0", "v1", "v2"))
    verdict = json.loads((run.raw / f"{run_id}-prereg.json").read_text())
    assert verdict["latency"]["pass"] is True, "the loop and its latency are judged whatever the WER sets did"
    assert verdict["wer"]["judged"] is ("wer-heysquad" not in failed)
    assert verdict["prereg_pass"] is (None if "wer-heysquad" in failed else True)
    assert verdict["wer_reported"]["librispeech-test-clean"]["complete"] is ("wer-librispeech" not in failed)
    res = _check(run, remote)
    assert res.problems == [] and res.status == "partial", res.problems


def test_a_wer_set_killed_at_its_budget_lands_its_checkpointed_rows_as_partial(tmp_path, monkeypatch, remote, hub):
    """Pre-run review 3, major 1: the step budget kills wer-heysquad part way; the rows scored by the last checkpoint
    stay on disk and land, marked incomplete; LibriSpeech, the loop and the verdict are not touched."""
    run = run_notebook(tmp_path, monkeypatch, remote, hub[0], budgets={"wer-heysquad": 0.1}, FAKE_ASR_SLOW="0.005")
    s = run.session
    assert s["failed_step"] is None and "killed at its time budget" in s["wer_failed"]["wer-heysquad"]
    assert "wer-librispeech" not in s["wer_failed"]
    run_id = run.ns["RUN"]
    rec = json.loads((run.raw / f"{run_id}-wer-heysquad.json").read_text())
    assert rec["stopped"].startswith(wer_sets.INCOMPLETE)
    assert 200 <= len(rec["rows"]) < wer_sets.HEYSQUAD.n_rows and len(rec["rows"]) % 200 == 0
    ls = json.loads((run.raw / f"{run_id}-wer-librispeech.json").read_text())
    assert ls["stopped"] is None and len(ls["rows"]) == wer_sets.LIBRISPEECH.n_rows
    verdict = json.loads((run.raw / f"{run_id}-prereg.json").read_text())
    assert verdict["wer"]["judged"] is False and "stopped" in verdict["wer"]["why"] and verdict["prereg_pass"] is None
    assert verdict["latency"]["pass"] is True and verdict["rerun_pass"] is True
    res = _check(run, remote)
    assert res.problems == [] and res.status == "partial", res.problems


def test_a_dataset_file_unlike_its_pin_fails_its_wer_step(tmp_path, monkeypatch, tmp_path_factory, hub):
    """The clone keeps the real dataset pins, which the stand-in files do not match: both sets refuse to read them,
    nothing is written for them, and the loop still runs."""
    remote = make_remote(tmp_path_factory.mktemp("remote-realpins"), TAG, READINGS_OK,
                         {"PIPER_VOICE_FILES": hub[1]["PIPER_VOICE_FILES"], "SUSPECT": hub[1]["SUSPECT"]})
    run = run_notebook(tmp_path, monkeypatch, remote, hub[0])
    assert run.session["failed_step"] is None and set(run.session["wer_failed"]) == {"wer-heysquad", "wer-librispeech"}
    assert "sha256" in run.out and not list(run.raw.glob("*-wer-*.json"))
    res = _check(run, remote)
    assert res.problems == [] and res.status == "partial", res.problems
    assert run.calls("PiperVoice.load"), "the voice pins were the stand-ins', so Piper ran first"


def test_a_voice_file_unlike_its_pin_fails_the_question_audio_step(tmp_path, monkeypatch, tmp_path_factory, hub):
    remote = make_remote(tmp_path_factory.mktemp("remote-voicepins"), TAG, READINGS_OK,
                         {"FILE_SHA256": hub[1]["FILE_SHA256"]})
    run = run_notebook(tmp_path, monkeypatch, remote, hub[0])
    assert run.session["failed_step"] == "question-audio" and "sha256" in run.out
    assert _check(run, remote).status == "partial"


def test_asr_failing_on_every_turn_stops_the_first_repeat_early(tmp_path, monkeypatch, remote, hub):
    run = run_notebook(tmp_path, monkeypatch, remote, hub[0], settings={"WARMUP": 0}, FAKE_ASR_FAIL="eval")
    assert run.session["failed_step"] == "eval-v0" and "consecutive" in run.session["error"]
    v0 = run.raw / f"{run.ns['RUN']}-v0"
    assert not (v0 / "summary.json").exists() and len((v0 / "turns.jsonl").read_text().splitlines()) == 3
    assert run.session["wer_failed"] == {} and all(
        (run.raw / f"{run.ns['RUN']}-wer-{short}.json").exists() for short in ("heysquad", "librispeech")), \
        "a failure in the loop does not skip the WER sets (major 1)"
    res = _check(run, remote)
    assert res.problems == [] and res.status == "partial" and res.incomplete == ["v0"]


def test_an_llm_error_in_a_repeat_is_a_failed_step_not_a_prereg_fail(tmp_path, monkeypatch, remote, hub):
    run = run_notebook(tmp_path, monkeypatch, remote, hub[0], llm="flaky:20")  # 3 smoke requests, then eval-v0's 17th
    assert run.session["failed_step"] == "eval-v0" and "error" in run.session["error"]
    s = json.loads((run.raw / f"{run.ns['RUN']}-v0" / "summary.json").read_text())
    assert s["n_llm_errors"] == 1 and not (run.raw / f"{run.ns['RUN']}-prereg.json").exists()
    assert _check(run, remote).status == "partial"


@pytest.mark.parametrize("env, why", [({"FAKE_GPU_NAMES": "Tesla P100-PCIE-16GB,Tesla P100-PCIE-16GB"}, "2 x T4"),
                                      ({"FAKE_CUDA": "12.4"}, "CUDA 13")])
def test_the_wrong_session_fails_the_first_step(tmp_path, monkeypatch, remote, hub, env, why):
    run = run_notebook(tmp_path, monkeypatch, remote, hub[0], **env)
    assert run.session["failed_step"] == "gpu-check" and why in run.session["error"]
    assert _check(run, remote).status == "partial"


def test_a_stale_working_dir_is_refused(tmp_path, monkeypatch, remote, hub):
    (tmp_path / "work").mkdir()
    (tmp_path / "work" / "n21_results.zip").write_text("old")
    run = run_notebook(tmp_path, monkeypatch, remote, hub[0], keep_work=True)
    assert run.session["failed_step"] == "gpu-check" and "not empty" in run.session["error"]


@pytest.mark.parametrize("fail", ["", "snapshot"])
def test_a_run_leaves_no_clone_and_no_git_in_the_saved_working_dir(tmp_path, monkeypatch, remote, hub, fail):
    run = run_notebook(tmp_path, monkeypatch, remote, hub[0], fail=fail)
    work = Path(run.ns["WORK_DIR"])
    saved = sorted(p.relative_to(work).as_posix() for p in work.rglob("*"))
    assert set(saved) <= SAVED_OK and "n21_results.zip" in saved, saved
