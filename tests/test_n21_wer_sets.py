"""N2.1 WER sets (D-22): word error rate judged on HeySQuAD_human validation and reported on LibriSpeech test-clean,
apart from the voice loop's own audio. Every set is fetched at a pinned commit with every file checked against its
pinned sha256; the reference is the `question` (or `text`) field, never the dataset's own ASR `transcription`; the
record holds ids, counts and aggregates only. The datasets here are stand-ins served by a fake Hub (tests/n21_fakes.py);
nothing here is a result.
"""
import dataclasses
import json
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest
from n11_fakes import fake_gpu_stack
from n21_fakes import MISMATCH_ID, MISMATCH_SAID, ROOT, make_fake_hub

from vrag import asr, voice_eval, wer_sets
from vrag.asr import ASRError, FakeASR, word_errors
from vrag.audio import encode_text_audio, write_wav

HS, LS = wer_sets.HEYSQUAD, wer_sets.LIBRISPEECH


@pytest.fixture(scope="module")
def hub(tmp_path_factory):
    return make_fake_hub(tmp_path_factory.mktemp("hub"))


@pytest.fixture
def served(hub, monkeypatch):
    """The fake Hub in this process: its files served, the pins swapped for the stand-ins' (the real ones stay
    asserted in test_the_pins_are_the_ones_read_from_the_hub)."""
    monkeypatch.setenv("FAKE_HF_FILES", str(hub[0]))
    monkeypatch.setattr(wer_sets, "FILE_SHA256", hub[1]["FILE_SHA256"])
    with fake_gpu_stack() as calls:
        yield calls


# ---------- the pins (read from the Hugging Face API on 2026-12-10; tools/check_n21_pins.py reads them again) ----------


def test_the_pins_are_the_ones_read_from_the_hub():
    assert (HS.repo_id, HS.revision, HS.split) == ("yijingwu/HeySQuAD_human", "2a9aff6032a76185b98eff703144a2a896313e49",
                                                   "validation")
    assert HS.files == ("data/validation-00000-of-00002.parquet", "data/validation-00001-of-00002.parquet")
    assert (HS.n_rows, HS.id_field, HS.reference_field, HS.judged) == (4158, "id", "question", True)
    assert (LS.repo_id, LS.revision, LS.split) == ("openslr/librispeech_asr", "71cacbfb7e2354c4226d01e70d77d5fca3d04ba1",
                                                   "test")
    assert LS.files == ("clean/test/0000.parquet",)
    assert (LS.n_rows, LS.id_field, LS.reference_field, LS.judged) == (2620, "id", "text", False)
    assert LS.published_wer_pct == 1.93 and HS.published_wer_pct is None
    assert wer_sets.FILE_SHA256 == {
        "yijingwu/HeySQuAD_human/data/validation-00000-of-00002.parquet":
            "c49d31ab316824d8bdb4ed377fbefc40fa8aa5038f60e57ad0ff0f0787f7466f",
        "yijingwu/HeySQuAD_human/data/validation-00001-of-00002.parquet":
            "23305f46f551cf0e27c5a90888d029634f0a48f8cf7158e2ca6f8d0dcc66c3ce",
        "openslr/librispeech_asr/clean/test/0000.parquet":
            "7113aa4c3cf963fb54697145719a7725f984c8836d1c494a554cbb9f1a017df0",
    }
    assert "CC-BY-4.0" in HS.licence and "SQuAD" in HS.licence and "CC-BY-SA-4.0" in HS.licence
    assert LS.licence == "CC-BY-4.0"
    assert "2304.13689" in HS.attribution and "LibriSpeech" in LS.attribution
    assert wer_sets.WER_SETS == {HS.name: HS, LS.name: LS}
    data_card = (ROOT / "DATA_CARD.md").read_text(encoding="utf-8")
    for needle in (HS.repo_id, HS.revision, LS.repo_id, LS.revision, "CC-BY-SA-4.0"):
        assert needle in data_card, needle


# ---------- fetch ----------


def test_every_file_is_fetched_at_the_pinned_commit_and_checked(served):
    paths = wer_sets.fetch(HS)
    assert [Path(p).name for p in paths] == [Path(f).name for f in HS.files]
    hub_calls = [c for c in served if c["kind"] == "hf_hub_download"]
    assert [(c["repo_id"], c["filename"], c["revision"], c["repo_type"]) for c in hub_calls] == [
        (HS.repo_id, f, HS.revision, "dataset") for f in HS.files]


def test_a_file_unlike_its_pin_is_refused(served, monkeypatch):
    pins = dict(wer_sets.FILE_SHA256)
    pins[f"{LS.repo_id}/{LS.files[0]}"] = "0" * 64
    monkeypatch.setattr(wer_sets, "FILE_SHA256", pins)
    with pytest.raises(wer_sets.WerSetError, match="clean/test/0000.parquet.*sha256"):
        wer_sets.fetch(LS)


def test_an_unpinned_revision_is_refused(served):
    with pytest.raises(ValueError, match="40-hex"):
        wer_sets.fetch(dataclasses.replace(HS, revision="main"))


# ---------- rows and audio ----------


def test_rows_carry_the_reference_field_never_the_transcription(served):
    rows = list(wer_sets.iter_rows(HS, wer_sets.fetch(HS)))
    assert len(rows) == HS.n_rows and rows[1][:2] == ("hsq00001", "What did fact number 1 of the set announce?")
    assert all("NOT THE REFERENCE" not in ref for _, ref, _ in rows)
    reads = [c for c in served if c["kind"] == "ParquetFile"]
    assert len(reads) == 2 and sum(c["rows"] for c in reads) == HS.n_rows


def test_wav_is_read_by_the_standard_library_and_flac_by_soundfile(served):
    wav = write_wav(encode_text_audio("hello there", 16000))
    assert wer_sets.decode_audio(wav).pcm == encode_text_audio("hello there", 16000).pcm
    assert not [c for c in served if c["kind"] == "soundfile.read"]
    flac = wer_sets.decode_audio(b"fLaC" + wav)
    assert flac.sample_rate == 16000 and flac.pcm == encode_text_audio("hello there", 16000).pcm
    assert [c["dtype"] for c in served if c["kind"] == "soundfile.read"] == ["int16"]


# ---------- the record ----------


def _rows(n=5, said=None):
    out = []
    for i in range(n):
        ref = f"Which port does service {i} use?"
        out.append((f"q{i}", ref, write_wav(encode_text_audio((said or {}).get(i, ref), 16000))))
    return out


def test_the_counts_are_exact_and_the_record_holds_no_text(served):
    ws = dataclasses.replace(HS, n_rows=5)
    rows = _rows(said={2: "Which pod does service two use"})
    rec = wer_sets.evaluate_set(ws, rows, FakeASR())
    want = word_errors(rows[2][1], "Which pod does service two use")
    assert rec["rows"][2] == ["q2", want["sub"], want["dele"], want["ins"], want["ref_words"]]
    assert rec["wer_counts"]["errors"] == want["errors"] and rec["wer_counts"]["ref_words"] == 5 * want["ref_words"]
    assert rec["wer"] == want["errors"] / (5 * want["ref_words"])
    assert rec["n_rows"] == 5 and rec["n_asr_errors"] == 0 and rec["stopped"] is None and rec["simulated"] is True
    text = json.dumps(rec)
    assert "Which port" not in text and "service" not in text, "no reference text and no transcript (D-22)"
    assert rec["attribution"] == HS.attribution and rec["licence"] == HS.licence
    assert rec["revision"] == HS.revision and rec["files"] == {f: wer_sets.FILE_SHA256[f"{HS.repo_id}/{f}"]
                                                              for f in HS.files}
    assert wer_sets.record_problems(rec, ws, complete=False) == []


class _FlakyASR(FakeASR):
    def __init__(self, fail_ids):
        super().__init__()
        self.fail, self.n = set(fail_ids), -1

    def transcribe(self, audio):
        self.n += 1
        if self.n in self.fail:
            raise ASRError("CUDA error: an illegal memory access was encountered")
        return super().transcribe(audio)


def test_an_asr_error_is_counted_scored_as_deletions_and_three_in_a_row_stop():
    ws = dataclasses.replace(HS, n_rows=8)
    rec = wer_sets.evaluate_set(ws, _rows(8), _FlakyASR({1}))
    assert rec["n_asr_errors"] == 1 and rec["rows"][1][2] == rec["rows"][1][4], "every reference word deleted"
    assert rec["stopped"] is None and len(rec["rows"]) == 8
    stopped = wer_sets.evaluate_set(ws, _rows(8), _FlakyASR({2, 3, 4}))
    assert stopped["stopped"] and "3 consecutive" in stopped["stopped"] and len(stopped["rows"]) == 5


def test_a_row_without_reference_words_is_refused():
    ws = dataclasses.replace(HS, n_rows=1)
    with pytest.raises(wer_sets.WerSetError, match="no reference words"):
        wer_sets.evaluate_set(ws, [("q0", " ?! ", write_wav(encode_text_audio("x", 16000)))], FakeASR())


def test_the_rows_are_checkpointed_every_200_so_a_killed_set_leaves_a_partial_record():
    """Pre-run review 3, major 1: a set killed at its budget or by the session must leave its rows so far on disk."""
    assert wer_sets.CHECKPOINT_EVERY == 200
    ws = dataclasses.replace(HS, n_rows=450)
    saved = []
    rec = wer_sets.evaluate_set(ws, _rows(450), FakeASR(), checkpoint=lambda r: saved.append(json.loads(json.dumps(r))))
    assert [len(r["rows"]) for r in saved] == [200, 400]
    for r in saved:
        assert r["stopped"].startswith(wer_sets.INCOMPLETE) and f"{len(r['rows'])} of 450" in r["stopped"]
        assert wer_sets.record_problems(r, ws, complete=False) == [], "a checkpoint lands as a well-formed record"
        assert any("stopped" in p for p in wer_sets.record_problems(r, ws)), "and is never judged"
    assert rec["stopped"] is None and len(rec["rows"]) == 450


def test_a_row_that_fails_the_set_checkpoints_what_was_scored_before_it_raises():
    ws = dataclasses.replace(HS, n_rows=5)
    rows = _rows(5)
    rows[3] = ("q3", " ?! ", rows[3][2])
    saved = []
    with pytest.raises(wer_sets.WerSetError, match="no reference words"):
        wer_sets.evaluate_set(ws, rows, FakeASR(), checkpoint=saved.append)
    assert len(saved) == 1 and len(saved[0]["rows"]) == 3 and "failed after 3 rows" in saved[0]["stopped"]


def _good():
    rows = [[f"r{i}", i % 2, 0, 0, 10] for i in range(HS.n_rows)]
    return wer_sets.make_record(HS, rows, asr_model=asr.ASR_MODEL, asr_revision=asr.ASR_REVISION,
                                asr_precision="float32", simulated=False)


@pytest.mark.parametrize("edit, why", [
    (lambda r: r.update(set="librispeech-test-clean"), "set"),
    (lambda r: r.update(revision="0" * 40), "revision"),
    (lambda r: r.update(files={}), "files"),
    (lambda r: r["rows"].pop(), "rows"),
    (lambda r: r["rows"].append(list(r["rows"][0])), "twice"),
    (lambda r: r["rows"][0].__setitem__(4, 0), "reference words"),
    (lambda r: r["rows"][0].__setitem__(1, -1), "counts"),
    (lambda r: r.update(wer_counts=dict(r["wer_counts"], errors=0)), "recomputed"),
    (lambda r: r.update(wer_mean=0.25), "recomputed"),
    (lambda r: r.update(n_asr_errors=2), "n_asr_errors"),
    (lambda r: r.update(stopped="stopped"), "stopped"),
    (lambda r: r.update(simulated=True), "simulated"),
    (lambda r: r.update(asr_model="openai/whisper-large-v3"), "asr_model"),
    (lambda r: r.update(judged=False), "judged"),
    (lambda r: r.update(reference_field="transcription"), "reference_field"),
    (lambda r: r.update(transcripts=["x"]), "unexpected"),
])
def test_a_record_that_cannot_be_judged_says_why(edit, why):
    rec = _good()
    assert wer_sets.record_problems(rec, HS) == []
    edit(rec)
    problems = wer_sets.record_problems(rec, HS)
    assert any(why in p for p in problems), problems


def test_the_aggregates_are_exact_fractions():
    rec = _good()
    assert wer_sets.aggregate(rec, "corpus") == Fraction(HS.n_rows // 2, HS.n_rows * 10)
    assert wer_sets.aggregate(rec, "mean") == Fraction(1, 20)


# ---------- the CLI ----------


def _cli(tmp_path, name=HS.name, asr_kind="fake"):
    out = tmp_path / "out" / "wer.json"
    code = voice_eval.main(["wer-set", "--set", name, "--asr", asr_kind, "--asr-device", "cpu", "--out", str(out)])
    return code, out


def test_the_cli_writes_the_record_of_every_row(served, tmp_path, capsys):
    code, out = _cli(tmp_path)
    assert code == 0, capsys.readouterr().out
    rec = json.loads(out.read_text())
    assert rec["n_rows"] == HS.n_rows == len(rec["rows"]) and rec["simulated"] is True
    mismatch = next(r for r in rec["rows"] if r[0] == MISMATCH_ID)
    want = word_errors("What did fact number 0 of the set announce?", MISMATCH_SAID)
    assert mismatch[1:] == [want["sub"], want["dele"], want["ins"], want["ref_words"]]
    assert rec["wer_counts"]["errors"] == want["errors"], "every other row is heard exactly"
    assert sorted(p.name for p in out.parent.iterdir()) == ["wer.json"], "no audio and nothing else written"
    assert out.stat().st_size < 400_000
    code, out = _cli(tmp_path / "ls", LS.name, "parakeet")
    rec = json.loads(out.read_text())
    assert code == 0 and rec["n_rows"] == LS.n_rows and rec["wer"] == 0.0 and rec["simulated"] is False
    assert rec["asr_model"] == asr.ASR_MODEL and rec["asr_revision"] == asr.ASR_REVISION


def test_the_cli_writes_each_checkpoint_whole(served, tmp_path, monkeypatch):
    """Every checkpoint replaces the file in one rename, so a kill mid-write never leaves half a record."""
    writes = []
    real = voice_eval._write_json

    def spy(path, obj):
        real(path, obj)
        writes.append(json.loads(Path(path).read_text()))

    monkeypatch.setattr(voice_eval, "_write_json", spy)
    code, out = _cli(tmp_path)
    assert code == 0 and [len(w["rows"]) for w in writes] == [*range(200, HS.n_rows, 200), HS.n_rows]
    assert writes[-1]["stopped"] is None and all(w["stopped"].startswith(wer_sets.INCOMPLETE) for w in writes[:-1])
    assert sorted(p.name for p in out.parent.iterdir()) == ["wer.json"], "no temporary file left behind"


def test_a_write_that_dies_before_its_rename_leaves_the_last_checkpoint_whole(tmp_path, monkeypatch):
    """A kill between the write and the rename leaves the previous record as it was, never a half-written one."""
    out = tmp_path / "wer.json"
    voice_eval._write_json(out, {"rows": [1, 2]})
    before = out.read_bytes()

    def killed(src, dst):
        raise OSError("killed mid-checkpoint")

    monkeypatch.setattr(voice_eval.os, "replace", killed)
    with pytest.raises(OSError, match="killed"):
        voice_eval._write_json(out, {"rows": [1, 2, 3]})
    assert out.read_bytes() == before


def test_a_download_failure_writes_nothing_and_exits_1(served, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FAKE_HF_FAIL", HS.repo_id)
    code, out = _cli(tmp_path)
    assert code == 1 and not out.exists() and "Repository Not Found" in capsys.readouterr().out


def test_a_set_whose_asr_fails_on_every_row_stops_after_3_and_exits_4_with_its_record(served, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_ASR_FAIL", "wer")
    monkeypatch.setattr(sys, "argv", ["vrag.voice_eval", "wer-set"])  # the fake model fails only under `wer-set`
    code, out = _cli(tmp_path, LS.name, "parakeet")
    rec = json.loads(out.read_text())
    assert code == voice_eval.EXIT_DOWN and rec["stopped"] and len(rec["rows"]) == 3


def test_one_asr_error_writes_the_record_and_exits_3_so_the_set_is_never_judged(served, tmp_path, monkeypatch):
    monkeypatch.setattr(voice_eval, "_asr", lambda *a, **k: _FlakyASR({5}))
    code, out = _cli(tmp_path)
    rec = json.loads(out.read_text())
    assert code == voice_eval.EXIT_ERRORS and rec["n_asr_errors"] == 1 and len(rec["rows"]) == HS.n_rows
    assert any("n_asr_errors" in p for p in wer_sets.record_problems(rec, HS))


# ---------- no audio in the repo; the recording kit is retired (D-21, D-22) ----------


def _git(*args):
    env = dict(os.environ)
    if Path("/Library/Developer/CommandLineTools").is_dir():
        env.setdefault("DEVELOPER_DIR", "/Library/Developer/CommandLineTools")
    return subprocess.run(["git", *args], cwd=ROOT, env=env, capture_output=True, text=True, check=False)


@pytest.mark.parametrize("path", ["k8s-001.wav", "recordings/k8s-001.wav", "data/questions/k8s-001.wav",
                                  "data/questions/audio/k8s-042.flac", "k8s-001.m4a", "notes/k8s-100.mp3",
                                  "x/k8s-007.aiff", "y/k8s-008.ogg"])
def test_question_audio_is_ignored_by_git(path):
    res = _git("check-ignore", "-q", "--no-index", path)
    assert res.returncode == 0, f"{path} is not ignored: {res.stderr}"


def test_no_audio_or_dataset_file_is_tracked():
    res = _git("ls-files")
    assert res.returncode == 0, res.stderr
    bad = (*voice_eval.AUDIO_SUFFIXES, ".parquet", ".onnx", ".arrow")
    assert [p for p in res.stdout.splitlines() if Path(p).suffix.lower() in bad] == []


def test_the_recording_kit_is_retired_and_nothing_needs_owner_recordings():
    assert not (ROOT / "docs" / "recording").exists()
    assert not (ROOT / "data" / "questions" / "k8s_voice_v1_audio_manifest.json").exists()
    for gone in ("AUDIO_MANIFEST_REL", "READING_LIST_REL", "record_manifest", "write_recorded_manifest",
                 "manifest_matches", "recording_problems"):
        assert not hasattr(voice_eval, gone), gone
    for cmd in ("record-manifest", "reading-list"):
        with pytest.raises(SystemExit):
            voice_eval.main([cmd])
    nb = (ROOT / "notebooks" / "kaggle" / "n21_voice_loop.ipynb").read_text(encoding="utf-8")
    for gone in ("/kaggle/input", "vrag-voice-questions", "record-manifest", "Add Input", "--expect-manifest"):
        assert gone not in nb, gone
    for rel in ("specs/N2.1-voice-loop/tasks.md", "specs/N2.1-voice-loop/RUN-STATE.md", "specs/N2.1-voice-loop/spec.md"):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert "The owner records" not in text and "Record the 100 questions" not in text, rel
