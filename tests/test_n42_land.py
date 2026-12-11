"""N4.2 safety: vrag.land_agent2 checks the Kaggle zip as untrusted input before anything lands: layout, sizes, links,
weights, audio, secrets, hosted output (D-2), the session, every config and turn against the run it claims to be (the
caps and the router's record on every turn), the action smoke, every summary and the verdict recomputed. The zips come from the notebook run end to end on CPU with
stand-ins (tests/n42_fakes.py) and are then broken one rule at a time (L-11). Nothing here is a result."""
import json
import stat
import zipfile

import pytest
from n42_fakes import READINGS, make_remote, run_notebook

from vrag import land_agent2

RUNS = ("nostep-r0", "step-r0", "step-r1")


@pytest.fixture(scope="module")
def remote(tmp_path_factory):
    return make_remote(tmp_path_factory.mktemp("remote"), READINGS)


@pytest.fixture(scope="module")
def good(tmp_path_factory, remote):
    with pytest.MonkeyPatch.context() as mp:
        run = run_notebook(tmp_path_factory.mktemp("run"), mp, remote)
    return run.zip, run.ns["RUN"]


def _check(path, remote, readings=READINGS):
    return land_agent2.check(path, remote[0], readings=readings, expect_commit=remote[1])


def _members(path):
    with zipfile.ZipFile(path) as zf:
        return {i.filename: zf.read(i) for i in zf.infolist()}


def _write(path, members, infos=()):
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data)
        for info, data in infos:
            zf.writestr(info, data)
    return path


def _edit(good, tmp, rel, fn):
    """The good zip with one member's text changed by fn (str -> str)."""
    zpath, rid = good
    m = _members(zpath)
    name = f"results/raw/{rid}-{rel}"
    m[name] = fn(m[name].decode()).encode()
    return _write(tmp / "edited.zip", m)


def _jsonl_edit(fn, n=0):
    def edit(text):
        rows = [json.loads(x) for x in text.splitlines()]
        rows[n] = fn(rows[n])
        return "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)
    return edit


def _json_edit(fn):
    return lambda text: json.dumps(fn(json.loads(text)), indent=1, sort_keys=True) + "\n"


def _refused(res, needle):
    assert res.status is None and any(needle in p for p in res.problems), res.problems


def test_the_good_zip_checks_complete_and_lands_once(good, remote, tmp_path):
    res = _check(good[0], remote)
    assert res.problems == [] and res.status == "complete" and res.run == good[1]
    repo = tmp_path / "repo"
    (repo / "results" / "raw").mkdir(parents=True)
    import shutil
    import subprocess
    shutil.copytree(remote[0] / ".git", repo / ".git")
    subprocess.run(["git", "checkout", "-q", "--", "."], cwd=repo, check=True)
    landed = land_agent2.land(good[0], repo, readings=READINGS, expect_commit=remote[1])
    assert landed.problems == [] and (repo / "results" / "raw" / f"{good[1]}-landing.json").exists()
    again = land_agent2.land(good[0], repo, readings=READINGS, expect_commit=remote[1])
    assert any("already landed" in p for p in again.problems)


def test_a_hosted_llm_url_in_a_config_is_refused(good, remote, tmp_path):
    z = _edit(good, tmp_path, "step-r0/config.json",
              _json_edit(lambda c: c | {"llm_base_url": "https://integrate.api.nvidia.com/v1"}))
    _refused(_check(z, remote), "hosted")


def test_a_non_local_llm_url_in_a_config_is_refused_by_the_config_rule(good, remote, tmp_path):
    z = _edit(good, tmp_path, "step-r0/config.json", _json_edit(lambda c: c | {"llm_base_url": "https://example.com/v1"}))
    _refused(_check(z, remote), "is not a local engine")


def test_a_binary_member_is_refused(good, remote, tmp_path):
    m = _members(good[0])
    m[f"results/raw/{good[1]}-vllm.log"] = b"\xff\xfe weights?"
    _refused(_check(_write(tmp_path / "b.zip", m), remote), "not UTF-8 text")


@pytest.mark.parametrize("suffix", [".safetensors", ".bin", ".pt", ".gguf", ".pth", ".ckpt", ".onnx", ".h5", ".npz"])
def test_model_weights_are_refused(good, remote, tmp_path, suffix):
    m = _members(good[0])
    m[f"results/raw/{good[1]}-model{suffix}"] = b"weights"
    _refused(_check(_write(tmp_path / "w.zip", m), remote), "weights")


@pytest.mark.parametrize("suffix", [".wav", ".flac", ".mp3", ".ogg", ".opus", ".m4a", ".webm", ".aac"])
def test_audio_is_refused(good, remote, tmp_path, suffix):
    m = _members(good[0])
    m[f"results/raw/{good[1]}-reply{suffix}"] = b"RIFF"
    _refused(_check(_write(tmp_path / "a.zip", m), remote), "audio")


@pytest.mark.parametrize("name, needle", [
    ("/abs/path.json", "absolute path"),
    ("results/raw/../x.json", "path traversal"),
    ("results/raw/{run}-extra.json", "unexpected layout"),
    ("results/raw/{run}-nostep-r1/config.json", "unexpected layout"),
    ("results/raw/n42-20990101T000000Z-session.json", "more than one run"),
    ("results/cache/hosted/turns.jsonl", "hosted cache"),
])
def test_bad_member_names_are_refused(good, remote, tmp_path, name, needle):
    m = _members(good[0])
    m[name.format(run=good[1])] = b"{}"
    _refused(_check(_write(tmp_path / "n.zip", m), remote), needle)


def test_a_hosted_request_in_any_file_is_refused(good, remote, tmp_path):
    z = _edit(good, tmp_path, "vllm.log", lambda t: t + "POST https://integrate.api.nvidia.com/v1/chat/completions\n")
    _refused(_check(z, remote), "names a hosted endpoint")


def test_the_hosted_label_in_any_file_is_refused(good, remote, tmp_path):
    z = _edit(good, tmp_path, "vllm.log", lambda t: t + "label: hosted, network included\n")
    _refused(_check(z, remote), "carries the hosted label")


def test_a_symlink_is_refused(good, remote, tmp_path):
    info = zipfile.ZipInfo(f"results/raw/{good[1]}-link.json")
    info.external_attr = (stat.S_IFLNK | 0o777) << 16
    _refused(_check(_write(tmp_path / "l.zip", _members(good[0]), [(info, "/etc/passwd")]), remote), "symlink")


def test_an_encrypted_member_is_refused(good, remote, tmp_path):
    z = _write(tmp_path / "e.zip", {f"results/raw/{good[1]}-vllm.log": b"x"})
    data = bytearray(z.read_bytes())  # zipfile clears the bit on write, so set it in both headers by hand
    data[data.index(b"PK\x03\x04") + 6] |= 1
    data[data.index(b"PK\x01\x02") + 8] |= 1
    z.write_bytes(bytes(data))
    assert zipfile.ZipFile(z).infolist()[0].flag_bits & 1
    _refused(_check(z, remote), "encrypted")


def test_a_special_file_is_refused(good, remote, tmp_path):
    info = zipfile.ZipInfo(f"results/raw/{good[1]}-fifo.json")
    info.external_attr = (stat.S_IFIFO | 0o644) << 16
    _refused(_check(_write(tmp_path / "s.zip", _members(good[0]), [(info, "")]), remote), "special file")


def test_a_duplicate_member_is_refused(good, remote, tmp_path):
    info = zipfile.ZipInfo(f"results/raw/{good[1]}-VLLM.log")
    _refused(_check(_write(tmp_path / "d.zip", _members(good[0]), [(info, "log")]), remote), "duplicate member")


def test_too_many_members_are_refused(good, remote, tmp_path, monkeypatch):
    monkeypatch.setattr(land_agent2, "MAX_MEMBERS", 3)
    _refused(_check(good[0], remote), "members, at most 3")


def test_an_oversize_member_is_refused(good, remote, tmp_path, monkeypatch):
    monkeypatch.setattr(land_agent2, "MAX_MEMBER_BYTES", 10)
    _refused(_check(good[0], remote), "bytes, at most 10")


def test_a_secret_is_refused(good, remote, tmp_path):
    z = _edit(good, tmp_path, "session.json", lambda t: t.replace('"provider"', '"hf": "hf_' + "a" * 34 + '", "provider"', 1))
    _refused(_check(z, remote), "looks like it holds")


@pytest.mark.parametrize("key, value, needle", [
    ("commit", "0" * 40, "commit"),
    ("readings", {"max_drop": "5"}, "are not the owner's readings"),
    ("llm_serve_args", "--dtype half", "llm_serve_args"),
    ("model_revisions", {}, "model_revisions"),
    ("model_licences", {}, "model_licences"),
    ("runs", {"step-r0": "on"}, "runs"),
    ("prereg_sha256", "f" * 64, "prereg_sha256"),
    ("provider", "colab", "provider"),
    ("failed_step", "eval-nope", "is not a notebook step"),
    ("install_branch", "cu129-untried", "install_branch"),
    ("cuda_device_order", None, "cuda_device_order"),
    ("llm_model", "Qwen/Qwen3-8B", "llm_model"),
    ("run", "n42-20990101T000000Z", "run or repo_tag"),
    ("error", "something broke", "no error"),
])
def test_each_session_rule_refuses_its_own_case(good, remote, tmp_path, key, value, needle):
    z = _edit(good, tmp_path, "session.json", _json_edit(lambda s: s | {key: value}))
    _refused(_check(z, remote), needle)


CONFIG_KEYS = ["run_id", "config_id", "backend", "label", "simulated", "retrieval", "step", "design", "agent_prompt_id",
               "router_prompt_id", "router_prompt_sha256", "router_schema_sha256", "router_max_tokens", "agent_caps", "no_clarify_reply", "user_simulated", "llm_model", "llm_revision",
               "embed_model", "embed_revision", "rerank_model", "rerank_revision", "max_tokens", "k_search", "k_final",
               "max_chars", "seed", "temperature", "llm_extra_body", "rubric_version", "git_sha", "questions_sha256",
               "trigger_questions_sha256"]


def test_the_config_keys_listed_here_are_the_contracts():
    assert sorted(land_agent2.config_wants("step-r0", "n42-x", "0" * 40, {land_agent2.TEXT_REL: "a",
                                                                         land_agent2.TRIGGER_REL: "b"})) == sorted(CONFIG_KEYS)


@pytest.mark.parametrize("key", CONFIG_KEYS)
def test_each_config_rule_refuses_its_own_case(good, remote, tmp_path, key):
    z = _edit(good, tmp_path, "step-r0/config.json", _json_edit(lambda c: c | {key: "something else"}))
    _refused(_check(z, remote), f"config.json: {key} ")


def _first(action):
    def pick(text):
        rows = [json.loads(x) for x in text.splitlines()]
        return next(n for n, r in enumerate(rows) if r["action"] == action)
    return pick


@pytest.mark.parametrize("edit, needle", [
    (lambda t: t | {"n_llm_calls": 3}, "n_llm_calls 3: a step turn makes 2 calls"),
    (lambda t: t | {"router_reply": "not json"}, "router_reply decides fallback (ROUTER_JSON), the turn says answer"),
    (lambda t: t | {"router_action": "clarify"}, "router_action 'clarify' is not the router_reply's"),
    (lambda t: t | {"n_actions": 2}, "n_actions 2: at most 1"),
    (lambda t: t | {"action": "search"}, "action 'search' is not one of"),
    (lambda t: t | {"expected_action": "clarify"}, "expected_action 'clarify', the question's is"),
    (lambda t: t | {"set": "trigger"}, "set 'trigger', the question's is"),
    (lambda t: t | {"step": False}, "step False in a run whose step is True"),
    (lambda t: t | {"correct": not t["correct"]}, "rescored"),
    (lambda t: t | {"grounded_correct": not t["grounded_correct"]}, "rescored"),
    (lambda t: t | {"turn_ms": -1.0}, "turn_ms -1.0 is not a positive time"),
    (lambda t: t | {"n_actions": 1}, "an answer turn takes no action"),
    (lambda t: t | {"label": "fake (simulated)"}, "label 'fake (simulated)' is not"),
    (lambda t: t | {"question_id": "k8s-999"}, "question ids"),
])
def test_each_turn_rule_refuses_its_own_case(good, remote, tmp_path, edit, needle):
    z = _edit(good, tmp_path, "step-r0/turns.jsonl", _jsonl_edit(edit))
    _refused(_check(z, remote), needle)


@pytest.mark.parametrize("edit, needle", [
    (lambda t: t | {"user_simulated": False}, "user_simulated"),
    (lambda t: t | {"user_reply": "something the script never said"}, "user_reply"),
    (lambda t: t | {"clarify_question": ""}, "clarify_question"),
    (lambda t: t | {"n_llm_calls": 1}, "n_llm_calls 1: a step turn makes 2 calls"),
    (lambda t: t | {"n_actions": 0}, "a clarify turn takes one action"),
    (lambda t: t | {"clarify_question": "Something else?"}, "is not the router's question"),
])
def test_each_clarify_turn_rule_refuses_its_own_case(good, remote, tmp_path, edit, needle):
    zpath, rid = good
    text = _members(zpath)[f"results/raw/{rid}-step-r0/turns.jsonl"].decode()
    z = _edit(good, tmp_path, "step-r0/turns.jsonl", _jsonl_edit(edit, _first("clarify")(text)))
    _refused(_check(z, remote), needle)


def test_a_step_off_turn_that_acted_is_refused(good, remote, tmp_path):
    z = _edit(good, tmp_path, "nostep-r0/turns.jsonl", _jsonl_edit(lambda t: t | {"action": "clarify", "n_llm_calls": 2}))
    _refused(_check(z, remote), "step off")


def test_a_fallback_without_a_known_reason_is_refused(good, remote, tmp_path):
    zpath, rid = good
    text = _members(zpath)[f"results/raw/{rid}-step-r0/turns.jsonl"].decode()
    rows = [json.loads(x) for x in text.splitlines()]
    n = next((i for i, r in enumerate(rows) if r["action"] == "fallback"), None)
    if n is None:
        pytest.skip("the stand-in run has no fallback turn")
    z = _edit(good, tmp_path, "step-r0/turns.jsonl", _jsonl_edit(lambda t: t | {"fallback_reason": "BECAUSE"}, n))
    _refused(_check(z, remote), "fallback_reason 'BECAUSE' is not one of")


@pytest.mark.parametrize("key, value, needle", [
    ("counts", {}, "summary"),
    ("n_llm_calls", 0, "summary"),
    ("n_unneeded_actions", 99, "summary"),
    ("by_set", {}, "summary"),
])
def test_a_summary_that_is_not_its_turns_is_refused(good, remote, tmp_path, key, value, needle):
    z = _edit(good, tmp_path, "step-r1/summary.json", _json_edit(lambda s: s | {key: value}))
    _refused(_check(z, remote), needle)


def test_a_verdict_that_is_not_the_summaries_is_refused(good, remote, tmp_path):
    z = _edit(good, tmp_path, "verdict.json", _json_edit(lambda v: v | {"pass": not v["pass"]}))
    _refused(_check(z, remote), "verdict")


@pytest.mark.parametrize("missing", ["session.json", "verdict.json", "backend-smoke.json", "llm-smoke.json", "action-smoke.json",
                                     "pip-freeze.txt", "vllm.log", "step-r1/summary.json"])
def test_a_complete_run_needs_every_file(good, remote, tmp_path, missing):
    m = _members(good[0])
    del m[f"results/raw/{good[1]}-{missing}"]
    res = _check(_write(tmp_path / "m.zip", m), remote)
    assert res.status is None and any(missing.split("/")[0] in p for p in res.problems), res.problems


def test_a_complete_run_needs_every_runs_summary(good, remote, tmp_path):
    m = _members(good[0])
    del m[f"results/raw/{good[1]}-step-r1/summary.json"]
    del m[f"results/raw/{good[1]}-verdict.json"]
    _refused(_check(_write(tmp_path / "s.zip", m), remote), "step-r1: no summary, and the session names no failed step")


def test_a_backend_smoke_without_headroom_is_refused(good, remote, tmp_path):
    z = _edit(good, tmp_path, "backend-smoke.json", _json_edit(lambda r: r | {"ok": False}))
    _refused(_check(z, remote), "backend-smoke")


# ---------- unit cases of the turn rules ----------

Q = {"set": "trigger", "expected_action": "lookup", "key_facts": ["7 seconds"], "distractors": [], "clarify_reply": None}
LOOKUP_TURN = {"label": "open weights, self-run", "set": "trigger", "expected_action": "lookup", "step": True,
               "action": "lookup", "action_arg": "tasks/x/probes", "lookup_page": "tasks/x/probes",
               "lookup_ids": ["tasks/x/probes.md#timing"], "retrieved_ids": ["a.md#b", "tasks/x/probes.md#timing"],
               "n_llm_calls": 2, "n_actions": 1, "fallback_reason": None, "user_reply": None, "clarify_question": None,
               "turn_ms": 5.0, "answer": "Every 7 seconds [P2].", "correct": True, "abstained": False,
               "grounded_correct": False, "error": None, "router_action": "lookup",
               "router_reply": '{"action": "lookup", "question": "", "page": "tasks/x/probes"}'}


def test_a_lookup_turn_that_holds_passes_the_turn_rules():
    assert land_agent2.turn_problems(LOOKUP_TURN, Q, True) == []


def test_lookup_ids_must_be_among_the_passages_the_answer_was_given():
    t = LOOKUP_TURN | {"retrieved_ids": ["a.md#b"]}
    assert land_agent2.turn_problems(t, Q, True) == ["lookup_ids are not among the passages the answer was given"]


def test_an_unknown_page_is_a_fallback_not_a_lookup():
    t = LOOKUP_TURN | {"action": "fallback", "fallback_reason": "UNKNOWN_PAGE", "n_actions": 0, "lookup_ids": [],
                       "lookup_page": None}
    assert land_agent2.turn_problems(t, Q, True) == []
    assert land_agent2.turn_problems(t | {"fallback_reason": "ROUTER_JSON"}, Q, True) == \
        ["router_reply decides lookup, the turn says fallback (ROUTER_JSON)"]


def test_an_error_on_the_router_call_is_one_call():
    t = LOOKUP_TURN | {"action": "answer", "n_actions": 0, "lookup_ids": [], "lookup_page": None, "n_llm_calls": 1,
                       "error": "engine down", "router_reply": None, "router_action": None, "answer": "",
                       "correct": False}
    assert land_agent2.turn_problems(t, Q, True) == []
    assert land_agent2.turn_problems(t | {"error": None}, Q, True)[0].startswith("n_llm_calls 1: a step turn makes 2 calls")


@pytest.mark.parametrize("key, value, needle", [
    ("ok", False, "action-smoke"),
    ("min_actions", 4, "min_actions"),
    ("n_actions", 7, "n_actions"),
])
def test_a_smoke_record_that_does_not_hold_is_refused(good, remote, tmp_path, key, value, needle):
    z = _edit(good, tmp_path, "action-smoke.json", _json_edit(lambda r: r | {key: value}))
    _refused(_check(z, remote), needle)


def test_a_prereg_unreadable_at_the_commit_is_refused(good, remote, monkeypatch):
    real = land_agent2._git_show
    monkeypatch.setattr(land_agent2, "_git_show",
                        lambda repo, commit, rel: None if rel == land_agent2.PREREG_REL else real(repo, commit, rel))
    res = _check(good[0], remote)
    want = f"expected: {land_agent2.PREREG_REL} is not readable at {remote[1][:12]}; the run's prereg_sha256 cannot be checked"
    assert res.status is None and res.problems == [want]


def test_a_step_off_turn_with_a_router_reply_is_refused():
    t = LOOKUP_TURN | {"step": False, "action": "answer", "n_llm_calls": 1, "n_actions": 0, "lookup_ids": [],
                       "lookup_page": None}
    assert land_agent2.turn_problems(t, Q, False) == ["a step off turn acted (action 'answer', 1 calls, 0 actions)"]
    assert land_agent2.turn_problems(t | {"router_reply": None, "router_action": None}, Q, False) == []


def test_a_step_turn_without_its_router_reply_is_refused():
    t = LOOKUP_TURN | {"router_reply": None, "router_action": None}
    assert land_agent2.turn_problems(t, Q, True) == ["router_reply None is missing on a turn whose router call answered"]


def test_an_executable_smoke_row_must_have_an_acting_router_reply():
    rec = {"ok": True, "min_actions": 1, "n_actions": 1, "rows": [
        {"question_id": "k8s-a01", "router_reply": '{"action": "answer", "question": "", "page": ""}',
         "executable": True, "error": None}]}
    problems = land_agent2.smoke_problems(rec, "x-action-smoke.json", {"smoke_min_actions": "1"}, None)
    assert problems == ["x-action-smoke.json: k8s-a01: executable, but its router_reply decides no action"]


def test_a_session_whose_action_smoke_failed_names_a_notebook_step(good, remote, tmp_path):
    z = _edit(good, tmp_path, "session.json",
              _json_edit(lambda s: s | {"failed_step": "action-smoke", "error": "too few actions"}))
    res = _check(z, remote)
    assert not any("is not a notebook step" in p for p in res.problems), res.problems


@pytest.mark.parametrize("action, acts, extra", [
    ("clarify", 1, {"clarify_question": "Which one?", "user_reply": "Please answer the question as I asked it.",
                    "user_simulated": True}),
    ("lookup", 1, {"lookup_page": "tasks/x/probes", "lookup_ids": ["tasks/x/probes.md#timing"]}),
    ("fallback", 0, {"fallback_reason": "ROUTER_JSON"}),
    ("answer", 1, {}),
])
def test_a_turn_whose_router_call_errored_takes_no_action(action, acts, extra):
    base = LOOKUP_TURN | {"action": "answer", "n_actions": 0, "lookup_ids": [], "lookup_page": None, "n_llm_calls": 1,
                          "error": "engine down", "router_reply": None, "router_action": None, "answer": "",
                          "correct": False}
    q = Q | {"expected_action": "clarify", "clarify_reply": None}
    t = base | {"action": action, "n_actions": acts, **extra}
    problems = land_agent2.turn_problems(t, q, True)
    assert f"a turn whose router call errored takes no action (action {action!r}, {acts} actions)" in problems, problems
