"""N2.1: vrag.land_voice checks the Kaggle zip as untrusted input against the contract, refuses hosted output (D-2),
and lands it into results/raw/ without overwriting. The zips come from the notebook itself, run on CPU with stand-ins
(L-14: fixtures from the real writer). Nothing here is a result."""
import dataclasses
import json
import stat
import subprocess
import zipfile
from pathlib import Path

import pytest
from n21_fakes import READINGS_OK, make_fake_hub, make_remote, run_notebook

from vrag import land_voice

TAG = "n21-measured-v2"  # the notebook's REPO_TAG; v1 ran as n21-20261210T160806Z (L-20)


@pytest.fixture(scope="module")
def good(tmp_path_factory):
    """(zip, remote repo, commit, run id, the stand-in dataset file pins) of one clean run."""
    hub, pins = make_fake_hub(tmp_path_factory.mktemp("hub"))
    remote = make_remote(tmp_path_factory.mktemp("remote"), TAG, READINGS_OK, pins)
    with pytest.MonkeyPatch.context() as mp:
        run = run_notebook(tmp_path_factory.mktemp("run"), mp, remote, hub)
    assert run.session["failed_step"] is None, run.session["error"]
    return run.zip, remote[0], remote[1], run.ns["RUN"], pins["FILE_SHA256"]


def _check(path, good, readings=READINGS_OK, **kw):
    """The landing check as it runs on the laptop: the dataset pins are read from the tagged commit (minor 6)."""
    return land_voice.check(path, good[1], readings=readings, expect_commit=good[2], **kw)


def _rewrite(good, tmp_path, edit=None, add=(), drop=()) -> Path:
    """A copy of the good zip with members edited (name -> bytes -> bytes), added (ZipInfo or name, bytes) or dropped."""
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
        rows = [json.loads(ln) for ln in data.decode().splitlines()]
        rows = fn(rows)
        return "".join(json.dumps(r) + "\n" for r in rows).encode()
    return edit


def test_the_good_zip_checks_complete(good):
    res = _check(good[0], good)
    assert res.problems == [] and res.status == "complete" and res.run == good[3] and res.incomplete == []


def _raw(good, rel):
    return f"results/raw/{good[3]}-{rel}"


def _symlink(name):
    info = zipfile.ZipInfo(name)
    info.external_attr = (stat.S_IFLNK | 0o777) << 16
    return info


@pytest.mark.parametrize("member, why", [
    ("../evil.json", "traversal"),
    ("/etc/evil.json", "absolute"),
    ("results/raw/n21-20261209T000000Z-v0/model.safetensors", "weights"),
    ("results/raw/n21-20261209T000000Z-v0/answer.wav", "audio"),
    ("results/raw/n21-20261209T000000Z-v0/notes.txt", "unexpected layout"),
    ("results/raw/n11-20261209T000000Z-session.json", "unexpected layout"),
    ("cache/hosted/x/turns.jsonl", "hosted"),
])
def test_bad_member_names_are_refused(good, tmp_path, member, why):
    res = _check(_rewrite(good, tmp_path, add=[(member, b"{}")]), good)
    assert res.status is None and any(why in p for p in res.problems), res.problems


def test_a_symlink_and_a_duplicate_are_refused(good, tmp_path):
    res = _check(_rewrite(good, tmp_path, add=[(_symlink(_raw(good, "vllm.log")), b"/etc/passwd")]), good)
    assert res.status is None and any("symlink" in p or "duplicate" in p for p in res.problems)


def test_an_oversize_member_is_refused(good, tmp_path, monkeypatch):
    monkeypatch.setattr(land_voice, "MAX_MEMBER_BYTES", 1000)
    res = _check(good[0], good)
    assert res.status is None and any("at most 1000" in p for p in res.problems)


@pytest.mark.parametrize("rel, edit, why", [
    ("v0/config.json", _json_edit(lambda c: c.update(llm_base_url="https://integrate.api.nvidia.com/v1")), "hosted"),
    ("v1/config.json", _json_edit(lambda c: c.update(label="hosted, network included")), "hosted"),
    ("v2/turns.jsonl", _lines_edit(lambda rs: [dict(rs[0], label="hosted, network included"), *rs[1:]]), "hosted"),
    ("session.json", _json_edit(lambda s: s.update(error="POST https://integrate.api.nvidia.com/v1/chat/completions")),
     "hosted"),
    ("vllm.log", lambda d: d + b"\nkey nvapi-abcdefghijklmnopqrstuvwxyz0123\n", "NVIDIA API key"),
])
def test_hosted_output_and_secrets_are_refused(good, tmp_path, rel, edit, why):
    res = _check(_rewrite(good, tmp_path, edit={_raw(good, rel): edit}), good)
    assert res.problems and any(why in p for p in res.problems), res.problems


@pytest.mark.parametrize("rel, edit, why", [
    ("v0/turns.jsonl", _lines_edit(lambda rs: rs[1:]), "question ids"),
    ("v0/turns.jsonl", _lines_edit(lambda rs: [dict(rs[0], wer=0.5), *rs[1:]]), "not the WER of its transcript"),
    ("v0/turns.jsonl", _lines_edit(lambda rs: [dict(rs[0], citation_check_ok=False), *rs[1:]]),
     "failed the citation check but was spoken"),
    ("v1/turns.jsonl", _lines_edit(lambda rs: [dict(rs[0], fallback=True), *rs[1:]]), "is not the fixed fallback line"),
    ("v1/summary.json", _json_edit(lambda s: s.update(wer=0.0123)), "summary"),
    ("v2/spans.jsonl", _lines_edit(lambda rs: [dict(rs[0], stage="mystery"), *rs[1:]]), "stage"),
    ("v0/config.json", _json_edit(lambda c: c.update(asr_revision="main")), "asr_revision"),
    ("v0/config.json", _json_edit(lambda c: c.update(repeat="v1")), "repeat"),
    ("v0/config.json", _json_edit(lambda c: c.update(simulated=True)), "simulated"),
    ("prereg.json", _json_edit(lambda v: v.update(prereg_pass=False)), "prereg.json"),
    ("session.json", _json_edit(lambda s: s["model_revisions"].update({"hexgrad/Kokoro-82M": "0" * 40})),
     "model_revisions"),
    ("session.json", _json_edit(lambda s: s.update(readings=dict(s["readings"], wer_aggregate="mean"))), "readings"),
    ("session.json", _json_edit(lambda s: s.update(commit="0" * 40)), "commit"),
    ("session.json", _json_edit(lambda s: s.update(failed_step="eval-v9")), "failed_step"),
    ("audio-manifest.json", _json_edit(lambda m: m["rows"][0].update(source="spoken")), "manifest"),
    ("audio-manifest.json", _json_edit(lambda m: m["rows"][3]["synthesiser"].update(model="fake-tts")), "synthesiser"),
    ("audio-manifest.json", _json_edit(lambda m: m["rows"][3]["synthesiser"].update(revision="0" * 40)), "synthesiser"),
    ("audio-manifest.json", _json_edit(lambda m: m.update(simulated=True)), "simulated"),
    ("v0/config.json", _json_edit(lambda c: c.update(audio_synthesiser="fake-tts")), "audio_synthesiser"),
    ("speech-smoke.json", _json_edit(lambda m: m.update(ok=False)), "speech-smoke"),
    ("wer-heysquad.json", _json_edit(lambda r: r["rows"].pop()), "rows"),
    ("wer-heysquad.json", _json_edit(lambda r: r.update(wer=0.5)), "recomputed"),
    ("wer-heysquad.json", _json_edit(lambda r: r.update(revision="0" * 40)), "revision"),
    ("wer-heysquad.json", _json_edit(lambda r: r.update(transcripts=["what did"])), "unexpected"),
    ("wer-librispeech.json", _json_edit(lambda r: r.update(n_asr_errors=1)), "no failed wer-librispeech"),
    ("wer-heysquad.json", _json_edit(lambda r: r.update(stopped="incomplete: 200 of 4158 rows")),
     "no failed wer-heysquad"),
    ("session.json", _json_edit(lambda s: s.update(wer_failed={"wer-nope": "x"})), "wer_failed"),
    ("session.json", _json_edit(lambda s: s.update(wer_failed={"wer-heysquad": ""})), "wer_failed"),
    ("session.json", _json_edit(lambda s: s.update(wer_failed=["wer-heysquad"])), "wer_failed"),
    ("wer-librispeech.json", _json_edit(lambda r: r.update(set="heysquad-human-validation")), "set"),
    ("session.json", _json_edit(lambda s: s["question_tts"].update(voice="en_US-lessac-high")), "question_tts"),
    ("session.json", _json_edit(lambda s: s["wer_sets"]["librispeech-test-clean"].update(revision="0" * 40)),
     "wer_sets"),
])
def test_the_contract(good, tmp_path, rel, edit, why):
    res = _check(_rewrite(good, tmp_path, edit={_raw(good, rel): edit}), good)
    assert res.problems and any(why in p for p in res.problems), res.problems


def test_a_complete_run_needs_every_file(good, tmp_path):
    for rel in ("v2/summary.json", "prereg.json", "speech-smoke.json", "audio-manifest.json", "session.json",
                "wer-heysquad.json", "wer-librispeech.json"):
        res = _check(_rewrite(good, tmp_path, drop={_raw(good, rel)}), good)
        assert res.problems, rel


def _clone(good, dest):
    """The laptop's checkout the run lands into: a clone that has the tagged commit."""
    subprocess.run(["git", "clone", "-q", str(good[1]), str(dest)], check=True, capture_output=True)
    return dest


def test_landing_copies_the_files_writes_a_record_and_never_overwrites(good, tmp_path):
    repo = _clone(good, tmp_path / "repo")
    res = land_voice.land(good[0], repo, readings=READINGS_OK, expect_commit=good[2])
    assert res.problems == [] and res.status == "complete"
    raw = repo / "results" / "raw"
    assert (raw / f"{good[3]}-v0" / "turns.jsonl").is_file() and (raw / f"{good[3]}-session.json").is_file()
    record = json.loads((raw / f"{good[3]}-landing.json").read_text())
    assert record["status"] == "complete" and len(record["zip_sha256"]) == 64
    again = land_voice.land(good[0], repo, readings=READINGS_OK, expect_commit=good[2])
    assert again.problems and any("already" in p for p in again.problems)


def test_the_dataset_pins_are_read_at_the_expected_commit_not_the_working_tree(good):
    """Pre-run review 3, minor 6: the landing check reads vrag/wer_sets.py and the suspect list at the commit the run
    cloned (git show), so an edited working tree cannot change what a record is checked against."""
    got = land_voice.wer_pins_at(good[1], good[2])
    assert got["FILE_SHA256"] == good[4] and got["SUSPECT_SHA256"] == land_voice.hashlib.sha256(
        got["suspect_bytes"]).hexdigest()
    path = good[1] / "src" / "vrag" / "wer_sets.py"
    before = path.read_text()
    try:
        path.write_text(before.replace(next(iter(good[4].values())), "f" * 64))  # uncommitted edit
        assert land_voice.wer_pins_at(good[1], good[2])["FILE_SHA256"] == good[4]
        res = _check(good[0], good)
        assert res.problems == [] and res.status == "complete", res.problems
    finally:
        path.write_text(before)


def test_pins_that_are_not_the_commits_are_refused(good, monkeypatch):
    real = land_voice.check(good[0], good[1], readings=READINGS_OK, expect_commit=good[2],
                            file_pins=land_voice.wer_sets.FILE_SHA256)
    assert any("file_pins" in p and "commit" in p for p in real.problems), real.problems
    hs = land_voice.wer_sets.HEYSQUAD
    monkeypatch.setitem(land_voice.wer_sets.WER_SETS, hs.name,
                        dataclasses.replace(hs, revision="1" * 40))
    res = _check(good[0], good)
    assert any("differ" in p and "commit" in p for p in res.problems), res.problems


def test_a_commit_whose_pins_cannot_be_read_is_refused(good):
    res = land_voice.check(good[0], good[1], readings=READINGS_OK, expect_commit="1" * 40)
    assert res.problems and any("wer_sets.py" in p for p in res.problems), res.problems


def test_a_failed_wer_set_named_in_the_session_lands_partial(good, tmp_path):
    """A record stopped part way (a checkpoint, then a kill) lands when the session names its step in `wer_failed`;
    a missing record does too. Either way the zip is partial, never complete."""
    def session(s):
        s["wer_failed"] = {"wer-heysquad": "step wer-heysquad was killed at its time budget after 60.0 min"}

    def stopped(r):
        r["rows"] = r["rows"][:400]
        r["n_rows"] = 400
        r["stopped"] = "incomplete: 400 of 4158 rows scored when this checkpoint was written"
        r.update(land_voice.wer_sets.summarize_rows(r["rows"]))

    edited = _rewrite(good, tmp_path, edit={_raw(good, "session.json"): _json_edit(session),
                                            _raw(good, "wer-heysquad.json"): _json_edit(stopped)},
                      drop={_raw(good, "prereg.json")})
    res = _check(edited, good)
    assert res.problems == [] and res.status == "partial", res.problems
    (tmp_path / "x").mkdir()
    missing = _rewrite(good, tmp_path / "x", edit={_raw(good, "session.json"): _json_edit(session)},
                       drop={_raw(good, "wer-heysquad.json"), _raw(good, "prereg.json")})
    res = _check(missing, good)
    assert res.problems == [] and res.status == "partial", res.problems


def test_the_landed_files_hold_no_audio_and_no_dataset_text(good, tmp_path):
    res = _check(good[0], good)
    assert res.problems == []
    names = sorted(res.files)
    assert not [n for n in names if n.lower().endswith((".wav", ".flac", ".parquet", ".onnx"))]
    blob = b"".join(res.files[n] for n in names if "wer-" in n)
    assert b"What did fact number" not in blob and b"CONCORD RETURNED" not in blob and b"NOT THE REFERENCE" not in blob


def test_check_only_writes_nothing(good, tmp_path):
    repo = _clone(good, tmp_path / "repo")
    res = land_voice.land(good[0], repo, readings=READINGS_OK, expect_commit=good[2], check_only=True)
    assert res.status == "complete" and not (repo / "results").exists()
