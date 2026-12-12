"""N3.1 safety: vrag.land_opt checks the Kaggle zip as untrusted input against the contract, refuses hosted output
(D-2), weights and audio, and lands it into results/raw/ without overwriting. The zip comes from the notebook itself,
run on CPU with stand-ins (L-14). One case per key of every refusal set (L-11). Nothing here is a result."""
import json
import stat
import zipfile

import pytest
from n31_fakes import N31_READINGS, make_piper_hub, make_remote, run_notebook

from vrag import land, land_opt, optim
from vrag.voice import FALLBACK_TEXT


@pytest.fixture(scope="module")
def good(tmp_path_factory):
    """(zip, remote repo, commit, run id) of one clean run."""
    hub, pins = make_piper_hub(tmp_path_factory.mktemp("hub"))
    remote = make_remote(tmp_path_factory.mktemp("remote"), N31_READINGS, pins)
    with pytest.MonkeyPatch.context() as mp:
        run = run_notebook(tmp_path_factory.mktemp("run"), mp, remote, hub)
    assert run.session["failed_step"] is None and run.session["group_failed"] == {}, run.session
    return run.zip, remote[0], remote[1], run.ns["RUN"]


def _check(path, good, readings=N31_READINGS):
    return land_opt.check(path, good[1], readings=readings, expect_commit=good[2])


def _raw(good, rel):
    return f"results/raw/{good[3]}-{rel}"


def _rewrite(good, tmp_path, edit=None, add=(), drop=()):
    out = tmp_path / "edited.zip"
    with zipfile.ZipFile(good[0]) as src, zipfile.ZipFile(out, "w") as dst:
        for info in src.infolist():
            if info.filename in drop:
                continue
            data = src.read(info)
            if edit and info.filename in edit:
                data = edit[info.filename](data)
            dst.writestr(info, data)
        for name, data in add:
            dst.writestr(name, data)
    return out


def _json_edit(fn):
    def edit(data):
        obj = json.loads(data)
        fn(obj)
        return json.dumps(obj).encode()
    return edit


def _lines_edit(fn):
    def edit(data):
        rows = [json.loads(x) for x in data.decode().splitlines()]
        fn(rows)
        return "".join(json.dumps(r) + "\n" for r in rows).encode()
    return edit


def _refused(path, good, needle):
    res = _check(path, good)
    assert res.status is None and res.problems, "refused"
    assert any(needle in p for p in res.problems), res.problems
    return res


def test_the_good_zip_checks_complete(good):
    res = _check(good[0], good)
    assert res.problems == [] and res.status == "complete" and res.run == good[3] and res.incomplete == []


# ---------- members ----------


@pytest.mark.parametrize("suffix", land.WEIGHT_SUFFIXES + land.OTHER_WEIGHT_SUFFIXES)
def test_model_weights_are_refused(good, tmp_path, suffix):
    _refused(_rewrite(good, tmp_path, add=[(_raw(good, f"x{suffix}"), b"w")]), good, "weights")


AUDIO = (".wav", ".flac", ".mp3", ".ogg", ".opus", ".m4a", ".webm", ".aac")
NEEDS = ("session.json", "backend-smoke.json", "speech-smoke.json", "audio-manifest.json", "verdict.json",
         *(f"llm-smoke-{g}.json" for g in ("base", "spec", "prefix", "both")))


def test_the_refusal_lists_are_the_ones_tested():
    assert land_opt.AUDIO_SUFFIXES == AUDIO and land_opt.COMPLETE_NEEDS == NEEDS


@pytest.mark.parametrize("suffix", AUDIO)
def test_audio_is_refused(good, tmp_path, suffix):
    _refused(_rewrite(good, tmp_path, add=[(_raw(good, f"x{suffix}"), b"a")]), good, "audio")


def _symlink(name):
    info = zipfile.ZipInfo(name)
    info.external_attr = (stat.S_IFLNK | 0o777) << 16
    return info


@pytest.mark.parametrize("name, needle", [
    ("/etc/passwd", "absolute"), ("results/raw/../../x.json", ".."), ("results\\raw\\x.json", "backslash"),
    ("results/raw/n31-20991231T000000Z-session.json", "more than one run"),
    ("results/raw/{run}-extra.json", "unexpected layout"), ("results/raw/{run}-o9-bogus-v0/config.json", "unexpected"),
    ("cache/hosted/x.json", "hosted cache content"),
])
def test_bad_member_names_are_refused(good, tmp_path, name, needle):
    _refused(_rewrite(good, tmp_path, add=[(name.format(run=good[3]), b"{}")]), good, needle)


def test_a_symlink_member_is_refused(good, tmp_path):
    _refused(_rewrite(good, tmp_path, add=[(_symlink(_raw(good, "link.json")), b"/etc/passwd")]), good, "symlink")


def test_an_oversized_member_is_refused(good, tmp_path):
    big = b"0" * (land_opt.MAX_MEMBER_BYTES + 1)
    _refused(_rewrite(good, tmp_path, edit={_raw(good, "pip-freeze.txt"): lambda d: big}), good, "per file")


def test_too_many_members_are_refused(good, tmp_path):
    with zipfile.ZipFile(good[0]) as zf:
        n = len(zf.infolist())
    extra = [(f"results/raw/{good[3]}-baseline-v0/x{i}.json", b"{}") for i in range(land_opt.MAX_MEMBERS - n + 1)]
    _refused(_rewrite(good, tmp_path, add=extra), good, "members")


# ---------- hosted output and secrets (D-2) ----------


def test_a_hosted_llm_url_in_a_config_is_refused(good, tmp_path):
    rel = _raw(good, "o1-short-v0/config.json")
    path = _rewrite(good, tmp_path, edit={rel: _json_edit(lambda c: c.update(llm_base_url="https://integrate.api.nvidia.com/v1"))})
    _refused(path, good, "the voice loop is self-run")


def test_a_public_llm_url_the_whole_zip_scan_does_not_know_is_refused_by_the_config_check(good, tmp_path):
    """The per-config check alone (land_opt's is_hosted_url on llm_base_url): a public host that is not NVIDIA's passes
    the whole-zip scan and is not a CONFIG_KEYS key, so only the config check refuses it (N3.2 verifier, 2026-12-12)."""
    rel = _raw(good, "o1-short-v0/config.json")
    path = _rewrite(good, tmp_path, edit={rel: _json_edit(lambda c: c.update(llm_base_url="https://llm.example.org/v1"))})
    _refused(path, good, "the voice loop is self-run")


def test_a_hosted_request_in_the_session_record_is_refused(good, tmp_path):
    path = _rewrite(good, tmp_path, edit={_raw(good, "session.json"): _json_edit(
        lambda s: s.update(error_tail=["POST https://integrate.api.nvidia.com/v1/chat/completions"]))})
    _refused(path, good, "hosted")


def test_a_secret_is_refused(good, tmp_path):
    key = "nvapi-" + "A" * 60
    path = _rewrite(good, tmp_path, edit={_raw(good, "vllm-base.log"): lambda d: d + f"\nkey {key}\n".encode()})
    res = _check(path, good)
    assert res.status is None and res.problems


# ---------- the session ----------


@pytest.mark.parametrize("key, value, needle", [
    ("commit", "0" * 40, "commit"), ("readings", {"n31": {}, "voice": {}}, "readings"),
    ("model_revisions", {}, "model_revisions"), ("model_licences", {}, "model_licences"),
    ("question_tts", {}, "question_tts"), ("serve_env", {}, "serve_env"), ("engine_groups", {}, "engine_groups"),
    ("prereg_sha256", "0" * 64, "prereg_sha256"), ("failed_step", "eval-nope", "is not a setup step"),
    ("group_failed", {"verdict": "x"}, "group_failed"), ("repeats", ["v0"], "repeats"), ("warmup", 0, "warmup"),
    ("provider", "colab", "provider"),
])
def test_each_session_field_is_checked(good, tmp_path, key, value, needle):
    path = _rewrite(good, tmp_path, edit={_raw(good, "session.json"): _json_edit(lambda s: s.update({key: value}))})
    _refused(path, good, needle)


@pytest.mark.parametrize("group", list(optim.ENGINE_GROUPS))
def test_each_groups_engine_flags_are_checked(good, tmp_path, group):
    def edit(s):
        s["serve_args"][group] = s["serve_args"][group].replace("--seed 0", "--seed 1")
    _refused(_rewrite(good, tmp_path, edit={_raw(good, "session.json"): _json_edit(edit)}), good, "serve_args")


# ---------- each repeat's config ----------

WRONG = {"opt_config": "o2-specdec", "opt_flags": ["ttft"], "speak_mode": "per-sentence-pass", "max_tokens": 64,
         "k_final": 4, "k_search": 30, "rerank_candidates": 5, "rerank_batch": 4, "system_prompt_sha256": "0" * 64,
         "serve_args": "--seed 1", "prefix_caching": True, "spec_decode": {"method": "ngram"}, "repeat": "v2",
         "simulated": True, "backend": "fake", "asr_revision": "0" * 40, "tts_revision": "0" * 40,
         "llm_revision": "0" * 40, "embed_revision": "0" * 40, "rerank_revision": "0" * 40,
         "audio_synthesiser": "kokoro", "label": "x", "asr_model": "x", "tts_model": "x", "readings": {},
         "n31_readings": {}}


def test_every_checked_config_key_has_a_case():
    assert set(land_opt.CONFIG_KEYS) == set(WRONG)


@pytest.mark.parametrize("key", sorted(WRONG))
def test_each_config_key_is_checked(good, tmp_path, key):
    rel = _raw(good, "o1-short-v0/config.json")
    _refused(_rewrite(good, tmp_path, edit={rel: _json_edit(lambda c: c.update({key: WRONG[key]}))}), good,
             f"config.json: {key} is")


# ---------- turns, summaries, engine counters, the verdict ----------


def test_an_edited_wer_is_refused(good, tmp_path):
    rel = _raw(good, "baseline-v0/turns.jsonl")
    _refused(_rewrite(good, tmp_path, edit={rel: _lines_edit(lambda r: r[0].update(wer=0.5))}), good,
             "is not the WER of its transcript")


FAILED = {"citation_check_ok": False, "fallback": True, "correct": False, "grounded_correct": False,
          "evidence_match": False, "citation_ok": False}


@pytest.mark.parametrize("config, change, needle", [
    ("baseline", {"citation_check_ok": False, "fallback": False}, "failed the citation check but was spoken"),
    ("o5-sentence", {"citation_check_ok": False, "fallback": False}, "failed the citation check but was spoken"),
    ("o5-sentence", dict(FAILED, citation_check_ok=True, spoken_text=FALLBACK_TEXT), "a fallback on an answer that passed"),
    ("baseline", dict(FAILED, spoken_text="Something else."), "not the fixed fallback line"),
    ("o5-sentence", dict(FAILED, spoken_text="Something else."), "does not end with the fixed fallback line"),
    ("baseline", dict(FAILED, spoken_text=FALLBACK_TEXT, correct=True), "scored as correct"),
    ("o5-sentence", dict(FAILED, spoken_text=FALLBACK_TEXT, correct=True), "scored as correct"),
    ("baseline", {"partial_spoken": True}, "speaks only after the check"),
    ("o5-sentence", dict(FAILED, spoken_text=FALLBACK_TEXT, partial_spoken=True), "does not match what was said"),
    ("o5-sentence", dict(FAILED, spoken_text=f"A claim. {FALLBACK_TEXT}", partial_spoken=False),
     "does not match what was said"),
])
def test_fallback_turns_follow_d20_and_d27(good, tmp_path, config, change, needle):
    rel = _raw(good, f"{config}-v0/turns.jsonl")
    _refused(_rewrite(good, tmp_path, edit={rel: _lines_edit(lambda rows: rows[0].update(change))}), good, needle)


@pytest.mark.parametrize("config, change, needle", [
    ("baseline", lambda r: r.update(search_ids=r["search_ids"][:-1]), "search_ids"),
    ("baseline", lambda r: r.update(search_ids=r["search_ids"] + r["search_ids"][:1],
                                    rerank_scores=r["rerank_scores"] + [0.0]), "distinct ids"),
    ("baseline", lambda r: r.update(rerank_scores=r["rerank_scores"][:-1]), "rerank_scores"),
    ("o3-rerank", lambda r: r.update(rerank_scores=[0.5] * len(r["search_ids"])), "rerank_scores"),
    ("o3-rerank", lambda r: r.update(retrieved_ids=[r["search_ids"][-1], *r["retrieved_ids"][1:]]), "retrieved"),
    ("o4-ttft", lambda r: r.update(retrieved_ids=r["retrieved_ids"] + ["x"]), "retrieved"),
    ("o4-ttft", lambda r: r.update(retrieved_ids=r["retrieved_ids"] + [next(x for x in r["search_ids"]
                                                                            if x not in r["retrieved_ids"])]),
     "at most 3 of the first"),
])
def test_the_search_and_rerank_records_fit_the_config(good, tmp_path, config, change, needle):
    rel = _raw(good, f"{config}-v0/turns.jsonl")
    _refused(_rewrite(good, tmp_path, edit={rel: _lines_edit(lambda rows: change(rows[0]))}), good, needle)


def test_an_edited_summary_is_refused(good, tmp_path):
    rel = _raw(good, "o2-specdec-v1/summary.json")
    _refused(_rewrite(good, tmp_path, edit={rel: _json_edit(lambda s: s.update(n_partial_spoken=7))}), good,
             "summary field 'n_partial_spoken' differs")


@pytest.mark.parametrize("bad", [{"counters": "x", "why": None}, {"counters": None, "why": None},
                                 {"counters": {"vllm:prefix_cache_hits": -1.0}, "why": None}, [],
                                 {"counters": None, "why": "x", "extra": 1},
                                 {"counters": dict.fromkeys(optim.ENGINE_COUNTERS, 0.0) | {"vllm:prefix_cache_hits": -1.0},
                                  "why": None},
                                 {"counters": dict.fromkeys(optim.ENGINE_COUNTERS, 0.0) | {"vllm:prefix_cache_hits": True},
                                  "why": None}])
def test_a_malformed_engine_record_is_refused(good, tmp_path, bad):
    rel = _raw(good, "o4-ttft-v0/engine.json")
    _refused(_rewrite(good, tmp_path, edit={rel: lambda d: json.dumps(bad).encode()}), good, "engine.json")


def test_an_edited_verdict_is_refused(good, tmp_path):
    rel = _raw(good, "verdict.json")
    path = _rewrite(good, tmp_path, edit={rel: _json_edit(lambda v: v["overall"].update(pass_=True, p50_ms=1.0))})
    _refused(path, good, "verdict")


def test_a_missing_summary_without_a_failed_step_is_refused(good, tmp_path):
    _refused(_rewrite(good, tmp_path, drop=[_raw(good, "combined-v2/summary.json")]), good, "no summary")


def test_a_missing_summary_named_in_group_failed_lands_partial(good, tmp_path):
    def edit(s):
        s["group_failed"] = {"eval-combined-v2": "step eval-combined-v2 was killed at its time budget"}
    path = _rewrite(good, tmp_path, drop=[_raw(good, "combined-v2/summary.json"), _raw(good, "verdict.json")],
                    edit={_raw(good, "session.json"): _json_edit(edit)})
    res = _check(path, good)
    assert res.problems == [] and res.status == "partial" and res.incomplete == ["combined-v2"], res.problems


def test_readings_other_than_the_owners_are_refused(good, tmp_path):
    res = _check(good[0], good, readings=dict(N31_READINGS, rerun_scope="report"))
    assert res.status is None and any("readings" in p for p in res.problems)


# ---------- landing ----------


def test_landing_copies_the_run_and_never_overwrites(good, tmp_path):
    import shutil
    import subprocess

    repo = tmp_path / "repo"
    shutil.copytree(good[1], repo, symlinks=True)
    res = land_opt.land(good[0], repo, readings=N31_READINGS, expect_commit=good[2])
    assert res.problems == [] and res.status == "complete"
    raw = repo / "results" / "raw"
    assert (raw / f"{good[3]}-landing.json").is_file() and (raw / f"{good[3]}-combined-v2" / "summary.json").is_file()
    again = land_opt.land(good[0], repo, readings=N31_READINGS, expect_commit=good[2])
    assert again.problems and "already landed" in again.problems[0]
    assert subprocess.run(["git", "status", "--porcelain"], cwd=repo, capture_output=True, text=True, check=True).stdout


def test_the_cli_checks_and_refuses(good, tmp_path, capsys, monkeypatch):
    from vrag import optim_prereg

    monkeypatch.setattr(optim_prereg, "READINGS", dict(N31_READINGS))
    assert land_opt.main([str(good[0]), "--check", "--repo", str(good[1]), "--expect-commit", good[2]]) == 0
    assert "complete" in capsys.readouterr().out
    bad = _rewrite(good, tmp_path, add=[(_raw(good, "x.wav"), b"a")])
    assert land_opt.main([str(bad), "--check", "--repo", str(good[1]), "--expect-commit", good[2]]) == 1
    assert FALLBACK_TEXT  # the fixed line the turn checks compare with (D-20)


# ---------- one case per key of the remaining refusal sets (L-11) ----------


@pytest.mark.parametrize("fname", NEEDS)
def test_each_file_a_complete_run_needs_is_required(good, tmp_path, fname):
    _refused(_rewrite(good, tmp_path, drop=[_raw(good, fname)]), good, fname)


def test_a_duplicate_member_is_refused(good, tmp_path):
    _refused(_rewrite(good, tmp_path, add=[(_raw(good, "pip-freeze.txt"), b"again")]), good, "duplicate")


def test_an_encrypted_member_is_refused(good, tmp_path):
    """zipfile clears the encryption bit on write, so it is set by hand in the last member's two headers (as N1.1)."""
    path = _rewrite(good, tmp_path, add=[(_raw(good, "pip-freeze2.txt"), b"x")])
    data = bytearray(path.read_bytes())
    data[data.rindex(b"PK\x03\x04") + 6] |= 1
    data[data.rindex(b"PK\x01\x02") + 8] |= 1
    path.write_bytes(bytes(data))
    assert zipfile.ZipFile(path).infolist()[-1].flag_bits & 1
    _refused(path, good, "encrypted")


def test_a_special_file_member_is_refused(good, tmp_path):
    info = zipfile.ZipInfo(_raw(good, "fifo.json"))
    info.external_attr = (stat.S_IFIFO | 0o644) << 16
    _refused(_rewrite(good, tmp_path, add=[(info, b"")]), good, "special file")


@pytest.mark.parametrize("group", list(optim.ENGINE_GROUPS))
def test_a_failed_llm_smoke_needs_its_step_named(good, tmp_path, group):
    rel = _raw(good, f"llm-smoke-{group}.json")
    _refused(_rewrite(good, tmp_path, edit={rel: _json_edit(lambda r: r.update(ok=False))}), good, f"llm-smoke-{group}")


def test_a_failed_repeat_needs_its_step_named(good, tmp_path):
    def edit(rows):
        rows[0]["error"] = "HTTP 500"
    rel = _raw(good, "o3-rerank-v1/turns.jsonl")
    summary = _raw(good, "o3-rerank-v1/summary.json")
    path = _rewrite(good, tmp_path, edit={rel: _lines_edit(edit), summary: _json_edit(lambda s: s.update(n_llm_errors=1))})
    _refused(path, good, "names no failed eval-o3-rerank-v1")
