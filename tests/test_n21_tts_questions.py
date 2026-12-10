"""N2.1 loop audio (D-22): the 100 Kubernetes questions' spoken forms, synthesised by Piper (piper-tts 1.9.0, voice
en_US-ljspeech-high from rhasspy/piper-voices at a pinned commit, every voice file checked against its sha256),
resampled to 16 kHz, written outside the repo, with a manifest of ids, hashes and the synthesiser only. Piper here is
the stand-in in tests/fakes/mods/piper_tts; nothing here is a result.
"""
import json
from pathlib import Path

import pytest
from n11_fakes import fake_gpu_stack
from n21_fakes import ROOT, make_fake_hub
from vrag.tts_questions import PIPER_NAME, PiperQuestionTTS

from vrag import evaluate, tts, tts_questions, voice_eval
from vrag.asr import FakeASR
from vrag.audio import concat, decode_text_audio
from vrag.tts import TTSError

QUESTIONS = ROOT / voice_eval.TEXT_REL
SPOKEN = ROOT / voice_eval.SPOKEN_REL


@pytest.fixture(scope="module")
def hub(tmp_path_factory):
    return make_fake_hub(tmp_path_factory.mktemp("hub"))


@pytest.fixture
def served(hub, monkeypatch):
    monkeypatch.setenv("FAKE_HF_FILES", str(hub[0]))
    monkeypatch.setattr(tts_questions, "PIPER_VOICE_FILES", hub[1]["PIPER_VOICE_FILES"])
    with fake_gpu_stack() as calls:
        yield calls


def test_the_pins_are_the_ones_read_from_pypi_and_the_hub():
    assert tts_questions.PIPER_PACKAGE == "piper-tts==1.9.0" and tts_questions.PIPER_LICENCE == "GPL-3.0-or-later"
    assert tts_questions.PIPER_VOICES_REPO == "rhasspy/piper-voices"
    assert tts_questions.PIPER_VOICES_REVISION == "3aa81dc90fa03bbac332095ba85e1f705d495d13"
    assert tts_questions.PIPER_VOICES_LICENCE == "MIT" and "public domain" in tts_questions.PIPER_VOICE_DATA_LICENCE
    assert tts_questions.PIPER_VOICE == "en_US-ljspeech-high" and PIPER_NAME == "piper-tts/en_US-ljspeech-high"
    assert tts_questions.PIPER_VOICE_FILES == {
        "en/en_US/ljspeech/high/en_US-ljspeech-high.onnx":
            "5d4f08ba6a2a48c44592eed3ce56bf85e9de3dd4e20df90541ae68a8310c029a",
        "en/en_US/ljspeech/high/en_US-ljspeech-high.onnx.json":
            "7e1f4634af596d83cca997fb7a931ba80b70f8a316a2655ee69c55365e0ace14",
        "en/en_US/ljspeech/high/MODEL_CARD": "289f7421072d689a3d91f6c632f486af46f9b8b04417536104a4ea667b8a394b",
    }
    data_card = (ROOT / "DATA_CARD.md").read_text(encoding="utf-8")
    for needle in (tts_questions.PIPER_VOICES_REVISION, "en_US-ljspeech-high", "piper-tts 1.9.0", "GPL-3.0"):
        assert needle in data_card, needle


def test_only_the_ljspeech_voice_is_named_in_the_code():
    """D-22: the voice is en_US-ljspeech-high; the lessac, ryan, hfc_* and libritts voices are not used."""
    src = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "src" / "vrag").glob("*.py"))
    for other in ("lessac", "ryan", "hfc_", "libritts"):
        assert other not in src, other


def test_the_voice_loads_at_the_pinned_commit_with_every_file_checked(served):
    voice = PiperQuestionTTS()
    assert voice.revision == tts_questions.PIPER_VOICES_REVISION and voice.sample_rate == 16000
    hub_calls = [c for c in served if c["kind"] == "hf_hub_download"]
    assert {c["filename"] for c in hub_calls} == set(tts_questions.PIPER_VOICE_FILES)
    assert all(c["repo_id"] == "rhasspy/piper-voices" and c["revision"] == voice.revision for c in hub_calls)
    loads = [c for c in served if c["kind"] == "PiperVoice.load"]
    assert loads == [{"kind": "PiperVoice.load", "model": "en_US-ljspeech-high.onnx",
                      "config": "en_US-ljspeech-high.onnx.json", "use_cuda": False}]


def test_a_voice_file_unlike_its_pin_is_refused_before_it_loads(served, monkeypatch):
    pins = dict(tts_questions.PIPER_VOICE_FILES)
    pins["en/en_US/ljspeech/high/en_US-ljspeech-high.onnx"] = "0" * 64
    monkeypatch.setattr(tts_questions, "PIPER_VOICE_FILES", pins)
    with pytest.raises(TTSError, match="en_US-ljspeech-high.onnx.*sha256"):
        PiperQuestionTTS()
    assert not [c for c in served if c["kind"] == "PiperVoice.load"]


def test_an_unpinned_revision_is_refused(served):
    with pytest.raises(ValueError, match="40-hex"):
        PiperQuestionTTS(revision="main")


def test_the_voice_speaks_each_sentence_resampled_to_16_khz(served):
    chunks = list(PiperQuestionTTS().stream("Which port is it? It is 6443."))
    assert len(chunks) == 2 and all(c.sample_rate == 16000 for c in chunks)
    assert decode_text_audio(concat(chunks)) == "Which port is it? It is 6443."
    assert [(c["orig_sr"], c["target_sr"]) for c in served if c["kind"] == "resample"] == [(22050, 16000)] * 2


def _make(tmp_path, *extra):
    out = tmp_path / "question-audio"
    copy = tmp_path / "raw" / "n21-x-audio-manifest.json"
    code = voice_eval.main(["make-audio", "--tts", "piper", "--out", str(out), "--copy-manifest", str(copy), *extra])
    return code, out, copy


def test_make_audio_writes_the_100_questions_and_a_manifest_of_hashes_only(served, tmp_path, capsys):
    code, out, copy = _make(tmp_path)
    assert code == 0, capsys.readouterr().out
    man = json.loads((out / voice_eval.MANIFEST).read_text())
    assert copy.read_bytes() == (out / voice_eval.MANIFEST).read_bytes()
    assert len(man["rows"]) == 100 and man["simulated"] is False and man["repeat_identical"] is True
    synth = {"model": PIPER_NAME, "revision": tts_questions.PIPER_VOICES_REVISION, "voice": "en_US-ljspeech-high",
             "package": "piper-tts==1.9.0"}
    assert all(r["source"] == "synthesised" and r["synthesiser"] == synth for r in man["rows"])
    assert man["attribution"] == tts_questions.PIPER_ATTRIBUTION
    assert sorted(p.suffix for p in copy.parent.iterdir()) == [".json"], "no audio next to the run's records"
    rows = voice_eval.load_spoken(SPOKEN, evaluate.load_questions(QUESTIONS))
    assert voice_eval.check_audio(out, rows) == []
    heard = {r["id"]: FakeASR().transcribe(a["audio"]) for r, a in
             zip(rows, voice_eval.load_audio_set(out, rows).values(), strict=True)}
    assert heard == {r["id"]: r["spoken"] for r in rows}, "Piper says the spoken form (D-18)"


def test_a_piper_load_failure_or_silent_audio_fails_make_audio(served, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FAKE_PIPER_FAIL", "load")
    with pytest.raises(RuntimeError, match="INVALID_PROTOBUF"):
        _make(tmp_path / "a")
    monkeypatch.delenv("FAKE_PIPER_FAIL")
    monkeypatch.setenv("FAKE_PIPER_SILENT", "1")
    code, _out, copy = _make(tmp_path / "b")
    assert code == 1 and "silent" in capsys.readouterr().out and not copy.exists()


def test_piper_is_not_the_answer_tts():
    assert PIPER_NAME != tts.TTS_MODEL and "kokoro" not in PIPER_NAME.lower()


def test_a_voice_run_on_piper_audio_records_its_synthesiser(served, tmp_path):
    code, out, _ = _make(tmp_path)
    assert code == 0
    run = tmp_path / "run"
    assert voice_eval.main(["run", "--backend", "fake", "--asr", "fake", "--tts", "fake", "--questions", str(QUESTIONS),
                            "--docs", str(ROOT / "tests" / "fixtures" / "k8s_docs"), "--spoken", str(SPOKEN),
                            "--audio-dir", str(out), "--out", str(run), "--root", str(tmp_path),
                            "--run-id", "n21-x-v0", "--config-id", "voice"]) == 0
    config = json.loads((run / "config.json").read_text())
    summary = json.loads((run / "summary.json").read_text())
    assert config["audio_synthesiser"] == summary["audio_synthesiser"] == PIPER_NAME
    assert summary["audio_sources"] == {"synthesised": 100}
    assert not [p for p in Path(run).rglob("*") if p.suffix == ".wav"]
