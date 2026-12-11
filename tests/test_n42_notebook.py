"""N4.2: the Kaggle notebook as written (drafted, not run) and run end to end on CPU with stand-ins (L-14), its zip
checked with vrag.land_agent2; the action smoke stops the run before the measured runs when the router never acts
(L-21). Nothing here is a result."""
import json
import re
import zipfile
from pathlib import Path

import pytest
from n42_fakes import READINGS, TAG, UNSET, code_cells, helpers, make_remote, run_notebook, text

from vrag import agent2, agent_eval, gpu_plan, land, land_agent2

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "specs" / "N4.2-agent-step-v2" / "spec.md"
N_TURNS = 100 + sum(1 for x in (ROOT / agent_eval.TRIGGER_REL).read_text().splitlines() if x.strip())


def test_the_notebook_is_drafted_never_run_and_clones_the_n42_tag():
    t = text()
    assert "Drafted, not run" in t and helpers()["REPO_TAG"] == TAG
    assert re.search(r"git clone -q --depth 1 --branch \{REPO_TAG\}", t)
    nb = json.loads((ROOT / "notebooks/kaggle/n42_agent_step_v2.ipynb").read_text())
    assert not any(c.get("outputs") or c.get("execution_count") for c in nb["cells"] if c["cell_type"] == "code")
    assert "integrate.api.nvidia.com" not in t and "--backend hosted" not in t and "nvcr.io" not in t


def test_every_code_cell_is_plain_python():
    for src in code_cells():
        compile(src, "cell", "exec")
        assert not re.search(r"^\s*[!%]", src, re.MULTILINE)


def test_the_clone_and_the_venv_are_outside_the_saved_working_dir():
    ns = helpers()
    assert ns["CLONE_DIR"].startswith("/tmp/") and ns["VENV"].startswith("/tmp/") and ns["WORK_DIR"] == "/kaggle/working"
    assert ns["ZIP"] == "/kaggle/working/n42_results.zip"


def test_the_pins_engine_flags_and_runs_are_the_codes_and_n11s():
    ns = helpers()
    assert ns["MODEL_REVISIONS"] == land_agent2.MODEL_REVISIONS and ns["MODEL_LICENCES"] == land_agent2.MODEL_LICENCES
    assert ns["LLM_SERVE_ARGS"] == land_agent2.SERVE_ARGS
    n11 = json.loads((ROOT / "results/raw/n11-20261209T131404Z-session.json").read_text())
    assert ns["LLM_SERVE_ARGS"] == n11["llm_serve_args"], "the engine is N1.1's, word for word"
    assert ns["VENV_LOCK"] == "notebooks/kaggle/venv-cuda13.txt" and ns["RUNS"] == land_agent2.RUNS
    assert ns["RUNS"] == {"nostep-r0": "off", "step-r0": "on", "step-r1": "on"}


def test_the_steps_and_budgets_fit_the_deadline_and_the_spec_quotes_them():
    ns = helpers()
    budgets = ns["BUDGET_MIN"]
    assert tuple(budgets) == land_agent2.STEPS
    total = sum(budgets.values())
    assert ns["DEADLINE_H"] == 9.0 and total <= ns["DEADLINE_H"] * 60 and total == 184
    n11 = json.loads((ROOT / "results/raw/n11-20261209T131404Z-session.json").read_text())["steps_min"]
    per_q = n11["eval-r0"] / 100
    for run in ns["RUNS"]:
        assert budgets[f"eval-{run}"] >= 2 * per_q * N_TURNS, "twice N1.1's measured time per question"
    spec = SPEC.read_text(encoding="utf-8")
    assert f"Total {total} min" in spec and "Worst case: 3.1 session hours** (184 min)" in spec
    assert round(total / 60, 1) == 3.1


@pytest.fixture(scope="module")
def remote(tmp_path_factory):
    return make_remote(tmp_path_factory.mktemp("remote"), READINGS)


@pytest.fixture(scope="module")
def good_run(tmp_path_factory, remote):
    with pytest.MonkeyPatch.context() as mp:
        return run_notebook(tmp_path_factory.mktemp("run"), mp, remote)


def _check(run, remote, readings=READINGS):
    return land_agent2.check(run.zip, remote[0], readings=readings, expect_commit=remote[1])


def test_a_good_run_writes_a_zip_that_checks_complete(good_run, remote):
    run = good_run
    assert "!! FAILED" not in run.out and run.session["failed_step"] is None, run.session["error"]
    res = _check(run, remote)
    assert res.problems == [] and res.status == "complete", res.problems
    s = run.session
    assert s["commit"] == remote[1] and s["readings"] == READINGS and s["install_branch"] == "cuda13-pypi"
    rid = run.ns["RUN"]
    for name, step in helpers()["RUNS"].items():
        c = json.loads((run.raw / f"{rid}-{name}" / "config.json").read_text())
        assert c["step"] is (step == "on") and c["config_id"] == name
        turns = (run.raw / f"{rid}-{name}" / "turns.jsonl").read_text().splitlines()
        assert len(turns) == N_TURNS
    v = json.loads((run.raw / f"{rid}-verdict.json").read_text())
    assert v["readings"] == READINGS and isinstance(v["pass"], bool)


def test_the_step_runs_route_every_turn_and_stay_within_the_caps(good_run):
    rid = good_run.ns["RUN"]
    turns = [json.loads(x) for x in (good_run.raw / f"{rid}-step-r0" / "turns.jsonl").read_text().splitlines()]
    assert any(t["action"] == "clarify" for t in turns), "the stand-in engine routes a vague trigger question to clarify"
    assert all(t["n_llm_calls"] == agent2.MAX_LLM_CALLS and t["n_actions"] <= 1 and t["router_reply"] for t in turns)
    smoke = json.loads((good_run.raw / f"{rid}-action-smoke.json").read_text())
    calls = sum(t["n_llm_calls"] for name in helpers()["RUNS"]
                for t in map(json.loads, (good_run.raw / f"{rid}-{name}" / "turns.jsonl").read_text().splitlines()))
    assert len(good_run.calls("chat")) == 3 + len(smoke["rows"]) + calls, "the LLM smoke, the action smoke, every call"


def test_the_action_smoke_stops_the_run_before_the_measured_runs_when_the_router_never_acts(tmp_path, monkeypatch,
                                                                                               remote):
    run = run_notebook(tmp_path, monkeypatch, remote, FAKE_ROUTER="never")
    assert run.session["failed_step"] == "action-smoke" and "!! FAILED" in run.out
    rid = run.ns["RUN"]
    assert not any((run.raw / f"{rid}-{n}").exists() for n in helpers()["RUNS"])
    smoke = json.loads((run.raw / f"{rid}-action-smoke.json").read_text())
    assert smoke["ok"] is False and smoke["n_actions"] == 0 and smoke["min_actions"] == 1
    res = _check(run, remote)
    assert res.problems == [] and res.status == "partial", res.problems


def test_the_devices_and_memory_plan_fit_a_t4_next_to_vllm(good_run):
    rows = [json.loads(x) for x in (good_run.tmp / "calls.jsonl").read_text().splitlines()]
    utilisation = float(re.search(r"--gpu-memory-utilization (\S+)", helpers()["LLM_SERVE_ARGS"]).group(1))
    steps, up = [], False
    for r in rows:
        if r.get("kind") == "vllm":
            up = True
        elif r.get("kind") == "python" and r["args"][0] == "-m":
            steps.append(gpu_plan.Step(" ".join(r["args"][1:3]), r["args"], r["cuda_visible_devices"], vllm_up=up))
    gpu_steps = [s for s in steps if gpu_plan.loads_for(s.args)]
    assert [s.name for s in gpu_steps] == ["vrag.agent_eval backend-smoke", "vrag.agent2_eval action-smoke"] + ["vrag.agent2_eval run"] * 3
    assert gpu_plan.notebook_problems(steps, vllm_visible="1", utilisation=utilisation) == []
    assert {gpu_plan.physical(x.device, s.visible) for s in gpu_steps for x in gpu_plan.loads_for(s.args)} == {0}
    assert all(c["cuda_visible_devices"] == "1" for c in good_run.calls("vllm"))


def test_the_zip_holds_no_weights_or_audio_and_the_working_dir_no_clone(good_run):
    with zipfile.ZipFile(good_run.zip) as zf:
        names = zf.namelist()
    assert not [n for n in names if n.lower().endswith((".wav", ".flac", ".onnx", *land.WEIGHT_SUFFIXES))]
    left = {p.name for p in Path(good_run.ns["WORK_DIR"]).iterdir()}
    assert left <= {"n42_results.zip", "readings.json", "venv-versions.json", "venv_check.py", "vllm.log"}, left


def test_the_run_stops_at_owner_set_while_the_readings_are_unset(tmp_path, monkeypatch, tmp_path_factory):
    remote = make_remote(tmp_path_factory.mktemp("unset"), UNSET)
    run = run_notebook(tmp_path, monkeypatch, remote)
    assert run.session["failed_step"] == "owner-set" and not run.calls("uv") and not run.calls("vllm")
    res = _check(run, remote, readings=UNSET)
    assert res.problems == [] and res.status == "partial", res.problems


def test_the_owners_readings_in_the_tree_pass_owner_set(tmp_path, monkeypatch, tmp_path_factory):
    """D-34: with vrag.agent2_prereg as committed (the clone keeps the tree's readings), owner-set passes, the action
    smoke and the runs follow, and the verdict is computed with the owner's readings."""
    remote = make_remote(tmp_path_factory.mktemp("tree"), None)
    run = run_notebook(tmp_path, monkeypatch, remote)
    assert run.session["failed_step"] is None and run.calls("vllm"), run.session["error"]
    assert run.session["readings"] == READINGS
    v = json.loads((run.raw / f"{run.ns['RUN']}-verdict.json").read_text())
    assert v["readings"] == READINGS and isinstance(v["pass"], bool)


def test_an_llm_error_in_a_run_fails_its_step_and_lands_partial(tmp_path, monkeypatch, remote):
    run = run_notebook(tmp_path, monkeypatch, remote, llm="flaky:20")  # after the LLM smoke (3) and the action smoke (8)
    assert run.session["failed_step"] == "eval-nostep-r0" and "exit 3" in run.session["error"]
    assert "!! FAILED" in run.out
    res = _check(run, remote)
    assert res.problems == [] and res.status == "partial", res.problems


@pytest.mark.parametrize("fail, step", [("snapshot", "snapshot"), ("pip", "install"), ("verify-questions", "verify-questions")])
def test_a_failed_setup_step_still_writes_a_zip_that_checks_partial(tmp_path, monkeypatch, remote, fail, step):
    run = run_notebook(tmp_path, monkeypatch, remote, fail=fail)
    assert run.session["failed_step"] == step and not run.calls("vllm") and "!! FAILED" in run.out
    res = _check(run, remote)
    assert res.problems == [] and res.status == "partial", res.problems


def test_a_stale_working_dir_is_refused(tmp_path, monkeypatch, remote):
    (tmp_path / "work").mkdir()
    (tmp_path / "work" / "n42_results.zip").write_bytes(b"old")
    run = run_notebook(tmp_path, monkeypatch, remote, keep_work=True)
    assert run.session["failed_step"] == "gpu-check" and "not empty" in run.session["error"]


def test_the_intro_names_the_readings_and_the_action_smoke():
    intro = "".join(json.loads((ROOT / "notebooks/kaggle/n42_agent_step_v2.ipynb").read_text())["cells"][0]["source"])
    assert "OD-1 to OD-10" in intro and "action smoke" in intro and "L-21" in intro and "D-32" in intro
