"""N3.2: the Kaggle notebook as written (drafted, not run) and run end to end on CPU with stand-ins (L-14), its zip
checked with vrag.land_opt2. The seed check stops the run before any measured step when the seed does not reproduce
the audio, and every turn records its question-audio checksum. Nothing here is a result."""
import json
import re
import zipfile
from pathlib import Path

import pytest
from n32_fakes import (
    N31_READINGS,
    N32_READINGS,
    N32_UNSET,
    TAG,
    code_cells,
    helpers,
    make_piper_hub,
    make_remote,
    run_notebook,
    text,
)

from vrag import gpu_plan, land_opt2, land_voice, optim, same_audio, tts_questions
from vrag.voice_eval import REPEATS

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "specs" / "N3.2-optimisations-same-audio" / "spec.md"
N_EVALS = len(optim.CONFIGS) * len(REPEATS)


def test_the_notebook_is_drafted_never_run_and_clones_the_n32_tag():
    t = text()
    assert "Drafted, not run" in t and helpers()["REPO_TAG"] == TAG
    assert re.search(r"git clone -q --depth 1 --branch \{REPO_TAG\}", t)
    assert not any(c.get("outputs") for c in json.loads((ROOT / "notebooks/kaggle/n32_optimisations_same_audio.ipynb").read_text())["cells"]
                   if c["cell_type"] == "code")
    assert "integrate.api.nvidia.com" not in t and "--backend hosted" not in t


def test_every_code_cell_is_plain_python():
    for src in code_cells():
        compile(src, "cell", "exec")
        assert not re.search(r"^\s*[!%]", src, re.MULTILINE)


def test_the_clone_and_the_venv_are_outside_the_saved_working_dir():
    ns = helpers()
    assert ns["CLONE_DIR"].startswith("/tmp/") and ns["VENV"].startswith("/tmp/") and ns["WORK_DIR"] == "/kaggle/working"
    assert ns["AUDIO_OUT"].startswith(ns["CLONE_DIR"]) and ns["ZIP"] == "/kaggle/working/n32_results.zip"


def test_the_pins_engine_flags_and_groups_are_the_codes():
    ns = helpers()
    assert ns["AUDIO_SEED"] == tts_questions.AUDIO_SEED
    assert ns["MODEL_REVISIONS"] == land_voice.MODEL_REVISIONS and ns["MODEL_LICENCES"] == land_voice.MODEL_LICENCES
    assert ns["QUESTION_TTS"] == land_voice.QUESTION_TTS_PINS
    assert {g: tuple(v) for g, v in ns["ENGINE_GROUPS"].items()} == optim.ENGINE_GROUPS
    assert ns["LLM_SERVE_ARGS"] == {g: optim.serve_args(optim.CONFIGS[names[0]]) for g, names in optim.ENGINE_GROUPS.items()}
    assert ns["SERVE_ENV"] == {g: optim.serve_env(optim.CONFIGS[names[0]]) for g, names in optim.ENGINE_GROUPS.items()}
    assert ns["LLM_SERVE_ARGS"]["base"] == optim.N21_SERVE_ARGS, "the baseline engine is N2.1's"
    assert ns["VENV_LOCK"] == "notebooks/kaggle/venv-n21-cuda13.txt" and ns["REPEATS"] == REPEATS and ns["WARMUP"] == 2


def test_the_steps_and_budgets_fit_the_deadline_and_the_spec_quotes_them():
    ns = helpers()
    budgets = ns["BUDGET_MIN"]
    assert tuple(budgets) == land_opt2.STEPS
    total = sum(budgets.values())
    assert ns["DEADLINE_H"] == 9.0 and total <= ns["DEADLINE_H"] * 60
    assert total == 511, "N3.1's 505, the 5-minute seed check and the 1-minute seed match"
    setup = list(ns["SETUP_BUDGET"])
    assert setup.index("seed-check") < setup.index("question-audio") == setup.index("seed-match") - 1
    assert setup.index("seed-match") < setup.index("snapshot") and ns["SETUP_BUDGET"]["seed-match"] == 1
    evals = [v for k, v in budgets.items() if k.startswith("eval-")]
    assert len(evals) == N_EVALS and min(evals) >= 1.3 * 12.18, "1.3 x N2.1's slowest repeat"
    spec = SPEC.read_text(encoding="utf-8")
    assert "Worst case: 8.5 session hours** (511 min)" in spec and round(total / 60, 1) == 8.5
    assert "Worst case 511 min (8.5 h)" in text() and "| seed-match | 1 |" in text()


def test_the_committed_notebook_is_the_generators_output():
    """L-17: the notebook is made from N3.1's by a fixed, committed generator; regenerate, never hand-edit."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("make_nb_n32", ROOT / "tools" / "make_nb_n32.py")
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    assert gen.build(ROOT) == (ROOT / "notebooks" / "kaggle" / "n32_optimisations_same_audio.ipynb").read_text()


def test_the_seed_check_n_is_the_codes_and_the_command_uses_it():
    ns = helpers()
    assert ns["SEED_CHECK_N"] == tts_questions.SEED_CHECK_N == 3
    assert re.search(r'seed-check --seed \{AUDIO_SEED\} "\s*f"--n \{SEED_CHECK_N\} ', text())
    assert "--n 3" not in text()


def _seed_rec(rows, n=3, **over):
    shas = [r["sha256"] for r in rows[:n]]
    return {"ok": True, "seed": 0, "n": n, "ids": [r["id"] for r in rows[:n]], "loads": [shas, list(shas)],
            "problems": []} | over


ROWS = [{"id": f"q{i}", "sha256": f"{i:064x}"} for i in range(5)]


@pytest.mark.parametrize("rec, needle", [
    (_seed_rec(ROWS), None),
    (_seed_rec(ROWS, n=0), "n=0"),
    (_seed_rec(ROWS, n=2), "n=2"),
    (_seed_rec(ROWS, ids=["q1", "q0", "q2"]), "question ids"),
    (_seed_rec(ROWS, loads=[["0" * 64] * 3] * 2), "not the manifest's first files"),
    (_seed_rec(ROWS, ok=False), "did not pass"),
    (_seed_rec(ROWS[:2], n=2), "n=2"),
])
def test_the_seed_match_compares_the_seed_checks_first_files_with_the_manifests(rec, needle):
    problems = helpers()["seed_match_problems"](rec, ROWS)
    if needle is None:
        assert problems == []
    else:
        assert any(needle in p for p in problems), problems


@pytest.fixture(scope="module")
def hub(tmp_path_factory):
    return make_piper_hub(tmp_path_factory.mktemp("hub"))


@pytest.fixture(scope="module")
def remote(tmp_path_factory, hub):
    return make_remote(tmp_path_factory.mktemp("remote"), N32_READINGS, hub[1])


@pytest.fixture(scope="module")
def good_run(tmp_path_factory, hub, remote):
    with pytest.MonkeyPatch.context() as mp:
        return run_notebook(tmp_path_factory.mktemp("run"), mp, remote, hub[0])


def _check(run, remote):
    return land_opt2.check(run.zip, remote[0], readings=N32_READINGS, expect_commit=remote[1])


def test_a_good_run_writes_a_zip_that_checks_complete(good_run, remote):
    run = good_run
    assert "!! FAILED" not in run.out and run.session["failed_step"] is None, run.session["error"]
    assert run.session["group_failed"] == {}
    res = _check(run, remote)
    assert res.problems == [] and res.status == "complete", res.problems
    s = run.session
    assert s["commit"] == remote[1] and s["readings"]["n32"] == N32_READINGS and s["readings"]["n31"] == N31_READINGS and s["install_branch"] == "cuda13-pypi"
    assert s["serve_args"] == helpers()["LLM_SERVE_ARGS"] and s["engine_groups"] == helpers()["ENGINE_GROUPS"]
    rid = run.ns["RUN"]
    for name in optim.CONFIGS:
        for rep in REPEATS:
            c = json.loads((run.raw / f"{rid}-{name}-{rep}" / "config.json").read_text())
            assert c["opt_config"] == name and c["repeat"] == rep
    v = json.loads((run.raw / f"{rid}-verdict.json").read_text())
    assert v["n32_readings"] == N32_READINGS and set(v["changes"]) == set(optim.CHANGES)
    assert v["readings"]["guard_reference"] == "in-session-baseline" and v["same_audio"]["problems"] == []
    assert all(v["configs"][n]["judged"] for n in optim.CONFIGS) and v["overall"]["latency_pass"] is not None


def test_the_engine_groups_start_in_turn_with_their_own_flags(good_run):
    starts = good_run.calls("vllm")
    assert len(starts) == 4 and all(c["cuda_visible_devices"] == "1" for c in starts)
    for call, group in zip(starts, optim.ENGINE_GROUPS, strict=True):
        args = " ".join(call["args"])
        assert ("--speculative-config" in args) == (group in ("spec", "both"))
        assert ("--enable-prefix-caching" in args) == (group in ("prefix", "both"))
        assert (call["dev_mode"] == "1") == (group in ("prefix", "both"))
    chats = good_run.calls("chat")
    assert sum(1 for c in chats if c["body"].get("stream")) == N_EVALS * (100 + 2), "21 repeats, two warm-ups each"
    assert len(good_run.calls("reset")) == 2 * len(REPEATS), "after each warm-up of o4-ttft and combined"
    assert {c["body"]["max_tokens"] for c in chats if c["body"].get("stream")} == {512, 128}


def test_the_devices_and_memory_plan_fit_a_t4_next_to_vllm(good_run):
    rows = [json.loads(x) for x in (good_run.tmp / "calls.jsonl").read_text().splitlines()]
    utilisation = float(re.search(r"--gpu-memory-utilization (\S+)", optim.N21_SERVE_ARGS).group(1))
    steps, up = [], False
    for r in rows:
        if r.get("kind") == "vllm":
            up = True
        elif r.get("kind") == "python" and r["args"][0] == "-m":
            steps.append(gpu_plan.Step(" ".join(r["args"][1:3]), r["args"], r["cuda_visible_devices"], vllm_up=up))
    gpu_steps = [s for s in steps if gpu_plan.loads_for(s.args)]
    assert [s.name for s in gpu_steps].count("vrag.voice_eval run") == N_EVALS
    assert gpu_plan.notebook_problems(steps, vllm_visible="1", utilisation=utilisation) == []
    assert {gpu_plan.physical(x.device, s.visible) for s in gpu_steps for x in gpu_plan.loads_for(s.args)} == {0}


def test_the_zip_holds_no_audio_and_the_working_dir_no_clone(good_run):
    with zipfile.ZipFile(good_run.zip) as zf:
        assert not [n for n in zf.namelist() if n.lower().endswith((".wav", ".flac", ".onnx", ".safetensors"))]
    work = Path(good_run.ns["WORK_DIR"])
    left = {p.name for p in work.iterdir()}
    assert ".git" not in left and "results" not in left and "voice-rag-reference" not in left
    assert left <= {"n32_results.zip", "readings.json", "venv-versions.json", "venv_check.py",
                    *(f"vllm-{g}.log" for g in optim.ENGINE_GROUPS)}, left


def test_the_run_stops_at_owner_set_while_the_n32_readings_are_unset(tmp_path, monkeypatch, tmp_path_factory, hub):
    remote = make_remote(tmp_path_factory.mktemp("unset"), N32_UNSET, hub[1])
    run = run_notebook(tmp_path, monkeypatch, remote, hub[0])
    assert run.session["failed_step"] == "owner-set" and not run.calls("uv") and not run.calls("vllm")
    res = land_opt2.check(run.zip, remote[0], readings=N32_UNSET, expect_commit=remote[1])
    assert res.problems == [] and res.status == "partial", res.problems


def test_the_owners_readings_in_the_tree_pass_owner_set(tmp_path, monkeypatch, tmp_path_factory, hub):
    """D-36: with vrag.n32_prereg and the prereg as committed, owner-set passes and the run goes on to the engines."""
    remote = make_remote(tmp_path_factory.mktemp("tree"), None, hub[1])
    run = run_notebook(tmp_path, monkeypatch, remote, hub[0])
    assert "owner-set" not in (run.session["failed_step"] or "") and run.calls("vllm"), run.session["error"]
    assert run.session["readings"]["n32"] == N32_READINGS


def test_the_seed_check_stops_the_run_before_any_measured_step_when_the_seed_does_not_reproduce(
        tmp_path, monkeypatch, remote, hub):
    run = run_notebook(tmp_path, monkeypatch, remote, hub[0], piper_noise="unseedable")
    assert run.session["failed_step"] == "seed-check" and not run.calls("vllm") and "!! FAILED" in run.out
    rec = json.loads((run.raw / f"{run.ns['RUN']}-seed-check.json").read_text())
    assert rec["ok"] is False and rec["seed"] == tts_questions.AUDIO_SEED
    res = _check(run, remote)
    assert res.problems == [] and res.status == "partial", res.problems


def test_a_seed_check_that_is_not_the_question_audio_stops_the_run_before_any_measured_step(
        tmp_path, monkeypatch, remote, hub):
    """Finding 4: the seed reproduces inside each process but the question audio (another process) differs from what
    the seed check heard. The seed match stops the run right after the question audio, before any engine starts,
    instead of the landing check finding it after the whole run."""
    run = run_notebook(tmp_path, monkeypatch, remote, hub[0], piper_noise="per-process")
    assert run.session["failed_step"] == "seed-match" and not run.calls("vllm") and "!! FAILED" in run.out
    assert "not the manifest's first files" in run.session["error"]
    assert run.session["steps_min"].keys() >= {"seed-check", "question-audio", "seed-match"}
    assert "snapshot" not in run.session["steps_min"]
    res = _check(run, remote)
    assert res.problems == [] and res.status == "partial", res.problems


def test_the_verdict_printout_names_n32(good_run):
    assert "N3.2 overall:" in good_run.out and "N3.1 overall" not in text()


def test_every_turn_heard_the_seeded_manifest_and_the_seed_check_heard_it_too(good_run):
    rid = good_run.ns["RUN"]
    man = json.loads((good_run.raw / f"{rid}-audio-manifest.json").read_text())
    assert man["seed"] == tts_questions.AUDIO_SEED
    repeats = {f"{n}-{r}": [json.loads(x) for x in (good_run.raw / f"{rid}-{n}-{r}" / "turns.jsonl").read_text().splitlines()]
               for n in optim.CONFIGS for r in REPEATS}
    assert same_audio.problems(man["rows"], repeats) == [] and len(repeats) == 21
    sc = json.loads((good_run.raw / f"{rid}-seed-check.json").read_text())
    assert sc["ok"] and sc["loads"][0] == [r["sha256"] for r in man["rows"][:sc["n"]]]
    evals = [c for c in good_run.calls("python") if c["args"][1:3] == ["vrag.voice_eval", "run"]]
    assert len(evals) == N_EVALS and all("--record-audio-sha" in c["args"] for c in evals)


def test_a_failed_engine_group_skips_only_its_own_configurations(tmp_path, monkeypatch, remote, hub):
    run = run_notebook(tmp_path, monkeypatch, remote, hub[0], FAKE_VLLM_FAIL_ARG="--speculative-config")
    assert run.session["failed_step"] is None
    assert set(run.session["group_failed"]) == {"vllm-start-spec", "vllm-start-both"}
    res = _check(run, remote)
    assert res.problems == [] and res.status == "partial", res.problems
    v = json.loads((run.raw / f"{run.ns['RUN']}-verdict.json").read_text())
    assert not v["configs"]["o2-specdec"]["judged"] and not v["configs"]["combined"]["judged"]
    assert v["configs"]["o4-ttft"]["judged"] and v["overall"]["pass"] is None
    assert "!! engine group" in run.out


def test_an_llm_error_in_a_repeat_skips_the_rest_of_its_group(tmp_path, monkeypatch, remote, hub):
    """flaky:110 fails each engine's 110th request: 3 smoke requests, then v0's 102 turns, then v1's 5th turn. Every
    engine is a new process, so each group loses its first configuration's v1 and everything after it in the group."""
    run = run_notebook(tmp_path, monkeypatch, remote, hub[0], llm="flaky:110")
    failed = run.session["group_failed"]
    assert set(failed) == {f"eval-{names[0]}-v1" for names in optim.ENGINE_GROUPS.values()}
    assert all("exit 3" in why for why in failed.values()) and run.session["failed_step"] is None
    rid = run.ns["RUN"]
    assert (run.raw / f"{rid}-baseline-v0" / "summary.json").exists()
    assert not (run.raw / f"{rid}-o1-short-v0").exists(), "the rest of the base group was skipped"
    res = _check(run, remote)
    assert res.problems == [] and res.status == "partial", res.problems


@pytest.mark.parametrize("fail, step", [("snapshot", "snapshot"), ("pip", "install")])
def test_a_failed_setup_step_still_writes_a_zip_that_checks_partial(tmp_path, monkeypatch, remote, hub, fail, step):
    run = run_notebook(tmp_path, monkeypatch, remote, hub[0], fail=fail)
    assert run.session["failed_step"] == step and not run.calls("vllm") and "!! FAILED" in run.out
    res = _check(run, remote)
    assert res.problems == [] and res.status == "partial", res.problems


def test_a_stale_working_dir_is_refused(tmp_path, monkeypatch, remote, hub):
    (tmp_path / "work").mkdir()
    (tmp_path / "work" / "n32_results.zip").write_bytes(b"old")
    run = run_notebook(tmp_path, monkeypatch, remote, hub[0], keep_work=True)
    assert run.session["failed_step"] == "gpu-check" and "not empty" in run.session["error"]
