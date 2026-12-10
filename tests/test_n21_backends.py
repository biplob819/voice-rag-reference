"""N2.1: the open-weight speech backends (D-17), run through the fake heavy modules: pinned revisions on every load,
errors turned into ASRError / TTSError, resampling to 16 kHz, numerics refused. Nothing here is a result."""
import os

import pytest
from n11_fakes import fake_gpu_stack

from vrag import asr, tts
from vrag.audio import AudioError, concat, decode_text_audio, encode_text_audio


def test_the_pins_are_full_commits_and_the_licences_are_the_data_cards():
    assert asr.ASR_MODEL == "nvidia/parakeet-tdt-0.6b-v3" and asr.ASR_REVISION == "541d1f99c6b0c3cd0b11a95167540bb8edefd82b"
    assert tts.TTS_MODEL == "hexgrad/Kokoro-82M" and tts.TTS_REVISION == "f3ff3571791e39611d31c381e3a41a3af07b4987"
    assert asr.ASR_LICENCE == "CC-BY-4.0" and tts.TTS_LICENCE == "Apache-2.0"


def test_parakeet_loads_at_the_pinned_commit_and_transcribes():
    with fake_gpu_stack() as calls:
        model = asr.ParakeetASR(device="cpu")
        assert model.precision == "float32" and model.revision == asr.ASR_REVISION
        assert model.transcribe(encode_text_audio("Which port does the API server bind to?", 16000)) == \
            "Which port does the API server bind to?"
        loads = [c for c in calls if c["kind"] in ("AutoModelForTDT", "AutoProcessor")]
        assert {c["kind"] for c in loads} == {"AutoModelForTDT", "AutoProcessor"}
        assert all(c["model"] == asr.ASR_MODEL and c["revision"] == asr.ASR_REVISION for c in loads)


def test_parakeet_resamples_other_rates_to_16_khz():
    with fake_gpu_stack() as calls:
        model = asr.ParakeetASR(device="cpu")
        assert model.transcribe(encode_text_audio("hello there", 24000)) == "hello there"
        assert [(c["orig_sr"], c["target_sr"]) for c in calls if c["kind"] == "resample"] == [(24000, 16000)]


def test_parakeet_refuses_an_unpinned_revision():
    with fake_gpu_stack(), pytest.raises(ValueError, match="40-hex"):
        asr.ParakeetASR(device="cpu", revision="main")


def test_a_failing_transcription_is_an_asr_error(monkeypatch):
    monkeypatch.setenv("FAKE_ASR_FAIL", "run")
    with fake_gpu_stack():
        model = asr.ParakeetASR(device="cpu")
        with pytest.raises(asr.ASRError, match="illegal memory access"):
            model.transcribe(encode_text_audio("hello", 16000))


def test_kokoro_loads_every_file_at_the_pinned_commit_and_streams_by_sentence():
    with fake_gpu_stack() as calls:
        model = tts.KokoroTTS(device="cpu")
        chunks = list(model.stream("It defaults to Always. Pods restart on failure."))
        assert len(chunks) == 2 and all(c.sample_rate == 24000 for c in chunks)
        assert decode_text_audio(concat(chunks)) == "It defaults to Always. Pods restart on failure."
        hub = [c for c in calls if c["kind"] == "hf_hub_download"]
        assert {c["filename"] for c in hub} == {"config.json", "kokoro-v1_0.pth", f"voices/{tts.TTS_VOICE}.pt"}
        assert all(c["repo_id"] == tts.TTS_MODEL and c["revision"] == tts.TTS_REVISION for c in hub)
        assert [c["kind"] for c in calls if c["kind"].startswith("K")] == ["KModel", "KPipeline"]


def test_kokoro_nan_audio_is_refused(monkeypatch):
    monkeypatch.setenv("FAKE_TTS_NAN", "1")
    with fake_gpu_stack():
        model = tts.KokoroTTS(device="cpu")
        with pytest.raises(AudioError, match="not finite"):
            list(model.stream("Hello."))


def test_a_kokoro_load_failure_is_raised_at_load(monkeypatch):
    monkeypatch.setenv("FAKE_TTS_FAIL", "load")
    with fake_gpu_stack(), pytest.raises(RuntimeError, match="state_dict"):
        tts.KokoroTTS(device="cpu")
    assert "FAKE_TTS_FAIL" in os.environ


def test_the_speech_smoke_runs_tts_into_asr(tmp_path):
    from vrag.voice_eval import speech_smoke

    with fake_gpu_stack():
        rec = speech_smoke(asr.ParakeetASR(device="cpu"), tts.KokoroTTS(device="cpu"))
    assert rec["ok"] is True and rec["problems"] == [] and rec["wer"] == 0.0
    assert rec["asr_revision"] == asr.ASR_REVISION and rec["tts_revision"] == tts.TTS_REVISION
    assert rec["audio_s"] > 0 and rec["ttfa_ms"] >= 0 and rec["asr_ms"] >= 0


def test_the_speech_smoke_can_load_embed_and_rerank_too_and_records_gpu_0s_peak(tmp_path, monkeypatch):
    """Pre-run review 3, minor 5: with --with-backends the smoke holds all four GPU 0 models at once (ASR, TTS, then
    embed and rerank, in the voice run's order, L-20), so an out-of-memory shows in the first hour, and it records the
    peak and the headroom it needs."""
    import json

    from vrag import backends, voice_eval

    monkeypatch.setenv("FAKE_GPU_PEAK_MIB", "11264")
    out = tmp_path / "smoke.json"
    with fake_gpu_stack() as calls:
        code = voice_eval.main(["speech-smoke", "--asr", "parakeet", "--tts", "kokoro", "--asr-device", "cpu",
                                "--tts-device", "cpu", "--with-backends", "--embed-device", "cpu", "--rerank-device",
                                "cpu", "--dtype", "float16", "--out", str(out)])
        loads = [c for c in calls if c["kind"] in ("SentenceTransformer", "AutoModelForSequenceClassification",
                                                   "AutoModelForTDT")]
    rec = json.loads(out.read_text())
    assert code == 0 and rec["ok"] is True, rec["problems"]
    b = rec["backends"]
    assert b["embed_model"] == backends.EMBED_MODEL and b["embed_revision"] == backends.MODEL_REVISIONS[backends.EMBED_MODEL]
    assert b["rerank_model"] == backends.RERANK_MODEL
    assert b["rerank_revision"] == backends.MODEL_REVISIONS[backends.RERANK_MODEL]
    assert b["embed_precision"] and b["rerank_precision"] and b["embed_dim"] > 0 and len(b["rerank_scores"]) == 4
    assert rec["gpu_memory"] == {"device": 0, "name": "Tesla T4", "max_allocated_mib": 11264.0, "total_mib": 15360.0,
                                 "headroom_mib": 1024.0}
    kinds = [c["kind"] for c in loads]
    # L-20: the speech models first, then embed and rerank, as the voice run loads them (the smoke of run
    # n21-20261210T160806Z loaded the backends first, so its peak was not the run's).
    assert kinds.index("AutoModelForTDT") < kinds.index("SentenceTransformer"), "the voice run's load order"
    assert {c["revision"] for c in loads if c["kind"] != "AutoModelForTDT"} == {
        backends.MODEL_REVISIONS[backends.EMBED_MODEL], backends.MODEL_REVISIONS[backends.RERANK_MODEL]}


def test_the_speech_smoke_fails_when_a_backend_does_not_load(tmp_path, monkeypatch):
    import json

    from vrag import voice_eval

    out = tmp_path / "smoke.json"
    with fake_gpu_stack():
        monkeypatch.setattr("vrag.backends.NemotronReranker.__init__",
                            lambda self, *a, **k: (_ for _ in ()).throw(RuntimeError("CUDA out of memory")))
        code = voice_eval.main(["speech-smoke", "--asr", "parakeet", "--tts", "kokoro", "--asr-device", "cpu",
                                "--tts-device", "cpu", "--with-backends", "--embed-device", "cpu", "--rerank-device",
                                "cpu", "--out", str(out)])
    rec = json.loads(out.read_text())
    assert code == 1 and rec["ok"] is False and any("out of memory" in p for p in rec["problems"])
