"""N2.1 contract: the voice loop. Audio in, N1.1's pipeline, speech out, one span per stage; every error path.

Offline, with fakes (the simulated text audio of vrag.audio, the extractive fake LLM, the fake TTS). Nothing is a result.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest
from n11_fakes import LLMServer

from vrag import voice_eval
from vrag.asr import ASRError, FakeASR
from vrag.audio import Audio, decode_text_audio, encode_text_audio
from vrag.evaluate import load_questions
from vrag.ingest import chunk_corpus
from vrag.llm import ExtractiveFakeLLM, LLMError, OpenAICompatClient, ScriptedFakeLLM
from vrag.rag import TextRAG
from vrag.retrieve import HashingEmbedder, InMemoryStore, OverlapReranker, Retriever
from vrag.tts import FakeTTS, TTSError, speakable
from vrag.voice import STAGES, VoiceRAG

FIXTURE = Path(__file__).parent / "fixtures"
CONFIG = {"config_id": "voice-fake", "label": "fake (simulated)", "simulated": True, "speak_mode": "after-check-pass"}


def _rag(llm):
    retriever = Retriever(chunk_corpus(FIXTURE / "k8s_docs"), HashingEmbedder(), InMemoryStore(), OverlapReranker(),
                          k_search=8, k_final=4)
    retriever.index()
    return TextRAG(retriever, llm)


def _questions():
    return load_questions(FIXTURE / "questions.jsonl")


def _items():
    qs = _questions()
    spoken = voice_eval.spoken_rows(qs)
    return [voice_eval.VoiceItem(q, s, encode_text_audio(s["spoken"], 16000), "synthesised") for q, s in zip(qs, spoken, strict=True)]


# ---------- the streaming LLM call and the time to first token ----------


def test_the_streaming_call_returns_the_same_answer_and_records_the_time_to_first_token():
    with LLMServer(mode="slow-first:0.3") as srv:
        client = OpenAICompatClient(srv.url, "m", logprobs=True)
        q = _questions()[0]
        msgs = [{"role": "user", "content": f"[P1] (source: a.md#x)\nThe default is Always.\n\nQuestion: {q['question']}\nAnswer:"}]
        whole = client.complete(msgs)
        start = time.perf_counter()
        streamed = client.complete_stream(msgs)
        total = (time.perf_counter() - start) * 1000
        assert streamed == whole and client.last_finish_reason == "stop"
        assert 300 <= client.last_ttft_ms <= total, (client.last_ttft_ms, total)
        assert client.last_logprobs and all(lp == -0.05 for lp in client.last_logprobs)
        body = srv.bodies[-1]
        assert body["stream"] is True and body["logprobs"] is True and body["top_k"] == -1


@pytest.mark.parametrize("mode, why", [("flaky:1", "HTTP 500"), ("stream-cut", "stream ended")])
def test_a_broken_stream_is_an_llm_error(mode, why):
    with LLMServer(mode=mode) as srv:
        client = OpenAICompatClient(srv.url, "m")
        with pytest.raises(LLMError, match=why):
            client.complete_stream([{"role": "user", "content": "[P1] (source: a)\nx\n\nQuestion: q\nAnswer:"}])


def test_the_text_pipeline_puts_the_time_to_first_token_on_the_llm_span():
    res = _rag(ExtractiveFakeLLM()).answer(_questions()[0]["question"], stream=True)
    [llm] = [s for s in res.spans if s["stage"] == "llm"]
    assert llm["ttft_ms"] is not None and 0 <= llm["ttft_ms"] <= llm["dur_ms"] and res.ttft_ms == llm["ttft_ms"]
    plain = _rag(ExtractiveFakeLLM()).answer(_questions()[0]["question"])
    assert "ttft_ms" not in next(s for s in plain.spans if s["stage"] == "llm"), "the N1.1 path is unchanged"
    assert plain.answer == res.answer


# ---------- the loop ----------


def test_audio_in_gives_a_checked_cited_answer_spoken_without_labels_and_one_span_per_stage():
    vr = VoiceRAG(FakeASR(), _rag(ExtractiveFakeLLM()), FakeTTS())
    for item in _items():
        va = vr.turn(item.audio, trace_id=f"t-{item.q['id']}")
        assert va.transcript == item.spoken["spoken"]
        assert va.rag.report.ok and va.rag.report.cited_ids
        assert "[P" in va.rag.answer and "[P" not in va.spoken_text and va.spoken_text == speakable(va.rag.answer)
        assert decode_text_audio(va.answer_audio) == va.spoken_text, "the answer audio says the checked answer"
        assert [s["stage"] for s in va.spans] == list(STAGES)
        assert all(s["trace_id"] == f"t-{item.q['id']}" and s["ok"] for s in va.spans)
        llm = next(s for s in va.spans if s["stage"] == "llm")
        tts = next(s for s in va.spans if s["stage"] == "tts")
        assert llm["ttft_ms"] == va.ttft_ms and tts["ttfa_ms"] == va.ttfa_ms and 0 <= va.ttfa_ms <= tts["dur_ms"]
        before_tts = sum(s["dur_ms"] for s in va.spans if s["stage"] != "tts")
        assert va.voice_to_voice_ms >= before_tts + va.ttfa_ms - 1.0, "voice-to-voice covers every stage before audio"
        assert va.question_audio_s == item.audio.duration_s and va.answer_audio_s == va.answer_audio.duration_s


def test_speakable_drops_citation_labels_and_keeps_the_abstention():
    assert speakable("It defaults to Always [P1][P3]. Pods restart [P2] .") == "It defaults to Always. Pods restart."
    assert speakable("The provided documents do not answer this question.") == \
        "The provided documents do not answer this question."


def test_the_speak_mode_is_after_check_pass_only():
    with pytest.raises(ValueError, match="not built"):
        VoiceRAG(FakeASR(), _rag(ExtractiveFakeLLM()), FakeTTS(), speak_mode="sentence-stream")


class BrokenASR(FakeASR):
    def transcribe(self, audio):
        raise ASRError("CUDA out of memory in the encoder")


class BrokenTTS(FakeTTS):
    def stream(self, text):
        yield from ()
        raise TTSError("vocoder failed")


class SilentTTS(FakeTTS):
    def stream(self, text):
        yield Audio(b"\x00\x00" * 160, 16000)


class FailingLLM(ScriptedFakeLLM):
    def complete_stream(self, messages):
        raise LLMError("request to http://127.0.0.1:8000/v1/chat/completions failed: refused")


def test_an_asr_error_skips_the_rest_of_the_turn():
    va = VoiceRAG(BrokenASR(), _rag(ExtractiveFakeLLM()), FakeTTS()).turn(_items()[0].audio, "t")
    assert va.asr_error and va.transcript == "" and va.rag is None and va.answer_audio is None
    assert [(s["stage"], s["ok"]) for s in va.spans] == [("asr", False)]
    assert va.voice_to_voice_ms is None


def test_an_llm_error_speaks_nothing():
    va = VoiceRAG(FakeASR(), _rag(FailingLLM("x")), FakeTTS()).turn(_items()[0].audio, "t")
    assert va.rag.error and va.answer_audio is None and va.voice_to_voice_ms is None
    assert "tts" not in [s["stage"] for s in va.spans]
    assert next(s for s in va.spans if s["stage"] == "llm")["ok"] is False


def test_a_tts_error_and_silent_audio_are_recorded():
    va = VoiceRAG(FakeASR(), _rag(ExtractiveFakeLLM()), BrokenTTS()).turn(_items()[0].audio, "t")
    assert va.tts_error == "vocoder failed" and va.voice_to_voice_ms is None
    assert next(s for s in va.spans if s["stage"] == "tts")["ok"] is False
    va = VoiceRAG(FakeASR(), _rag(ExtractiveFakeLLM()), SilentTTS()).turn(_items()[0].audio, "t")
    assert va.bad_audio == "silent" and va.voice_to_voice_ms is None


# ---------- scoring, the run and the summary ----------


def _run(asr=None, llm=None, tts=None, items=None, **kw):
    vr = VoiceRAG(asr or FakeASR(), _rag(llm or ExtractiveFakeLLM()), tts or FakeTTS())
    return voice_eval.run_voice(items or _items(), vr, CONFIG, **kw)


def test_voice_turns_carry_the_transcript_the_wer_and_the_timings():
    turns, spans = _run(asr=FakeASR(substitutions={"fixture": "fixed"}))
    for t in turns:
        for f in voice_eval.VOICE_TURN_FIELDS:
            assert f in t, f
        assert t["transcript"] != t["spoken"] and t["wer"] > 0, "the substitution is a word error"
        assert t["wer_counts"]["sub"] == 1 and t["audio_source"] == "synthesised"
        assert t["voice_to_voice_ms"] > 0 and t["answer_audio_sha256"]
    s = voice_eval.summarize_voice(turns, spans, CONFIG)
    assert s["n_questions"] == 4 and s["wer_counts"]["sub"] == 4
    assert s["wer"] == s["wer_counts"]["errors"] / s["wer_counts"]["ref_words"]
    assert set(s["latency_ms"]) == {*STAGES, "ttft", "ttfa", "voice_to_voice", "voice_to_voice_answered"}
    assert all(v["n"] == 4 and v["p50"] <= v["p95"] for v in s["latency_ms"].values())
    assert "prereg" not in s, "a voice summary carries no verdict; the verdict file does"
    assert s["simulated"] is True and s["audio_sources"] == {"synthesised": 4}


def test_percentiles_are_nearest_rank():
    assert voice_eval.percentile([5, 1, 4, 2, 3], 50) == 3
    assert voice_eval.percentile(list(range(1, 101)), 95) == 95
    assert voice_eval.percentile(list(range(1, 301)), 50) == 150
    assert voice_eval.percentile([7], 95) == 7
    assert voice_eval.percentile([], 50) is None


@pytest.mark.parametrize("kind", ["asr", "llm", "tts", "silent"])
def test_every_kind_of_error_is_counted_kept_in_the_denominators_and_fails_the_step(kind):
    asr = BrokenASR() if kind == "asr" else None
    llm = FailingLLM("x") if kind == "llm" else None
    tts = {"tts": BrokenTTS(), "silent": SilentTTS()}.get(kind)
    turns, spans = _run(asr=asr, llm=llm, tts=tts, items=_items()[:2], max_consecutive_errors=0)
    s = voice_eval.summarize_voice(turns, spans, CONFIG)
    counts = {"asr": "n_asr_errors", "llm": "n_llm_errors", "tts": "n_tts_errors", "silent": "n_bad_audio"}
    assert s[counts[kind]] == 2 and s["n_questions"] == 2
    assert voice_eval.failures(s) == {counts[kind]: 2}
    assert s["counts"]["correct"] == (2 if kind in ("tts", "silent") else 0)
    assert s["latency_ms"]["voice_to_voice"]["n"] == 0
    if kind == "asr":
        assert all(t["wer"] == 1.0 and t["transcript"] == "" for t in turns), "an ASR error deletes every word"
        assert s["counts"]["evidence_retrieved"] == 0
    else:
        assert all(t["wer"] == 0.0 for t in turns), "ASR ran, so its WER stands"


def test_three_errors_in_a_row_stop_the_run():
    with pytest.raises(voice_eval.VoiceUnavailable, match="3 consecutive"):
        _run(asr=BrokenASR(), items=_items() * 2)


def test_warm_up_turns_are_not_recorded():
    calls = []

    class CountingASR(FakeASR):
        def transcribe(self, audio):
            calls.append(1)
            return super().transcribe(audio)

    turns, _ = _run(asr=CountingASR(), warmup=2)
    assert len(turns) == 4 and len(calls) == 6


def test_an_empty_transcript_is_a_result_not_an_error():
    class DeafASR(FakeASR):
        def transcribe(self, audio):
            return ""

    turns, spans = _run(asr=DeafASR())
    s = voice_eval.summarize_voice(turns, spans, CONFIG)
    assert s["n_asr_errors"] == 0 and s["n_empty_transcripts"] == 4 and s["wer"] == 1.0


# ---------- the CLI ----------


def _fixture_audio(tmp_path):
    spoken = tmp_path / "spoken.jsonl"
    audio = tmp_path / "audio"
    for cmd in (["spoken", "--questions", str(FIXTURE / "questions.jsonl"), "--out", str(spoken), "--write"],
                ["make-audio", "--spoken", str(spoken), "--questions", str(FIXTURE / "questions.jsonl"), "--tts", "fake",
                 "--out", str(audio)]):
        assert voice_eval.main(cmd) == 0
    return spoken, audio


def test_the_fake_voice_run_cli_writes_a_simulated_run(tmp_path):
    spoken, audio = _fixture_audio(tmp_path)
    out = tmp_path / "results" / "raw" / "fake-v0"
    proc = subprocess.run([sys.executable, "-m", "vrag.voice_eval", "run", "--backend", "fake", "--asr", "fake", "--tts",
                           "fake", "--docs", str(FIXTURE / "k8s_docs"), "--questions", str(FIXTURE / "questions.jsonl"),
                           "--spoken", str(spoken), "--audio-dir", str(audio), "--out", str(out), "--root", str(tmp_path),
                           "--repeat", "v0"], capture_output=True, text=True, timeout=120, check=False)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    s = json.loads((out / "summary.json").read_text())
    c = json.loads((out / "config.json").read_text())
    assert s["simulated"] is True and s["n_questions"] == 4 and s["wer"] == 0.0
    assert c["asr_model"] == "fake-asr" and c["tts_model"] == "fake-tts" and c["speak_mode"] == "after-check-pass"
    assert c["repeat"] == "v0" and c["audio_manifest_sha256"] and c["readings"] == dict(voice_eval.READINGS)
    stages = [json.loads(ln)["stage"] for ln in (out / "spans.jsonl").read_text().splitlines()]
    assert stages == list(STAGES) * 4


def test_a_voice_run_refuses_a_hosted_llm(tmp_path, monkeypatch):
    # With the readings set, so the hosted check alone must refuse (the unset readings would refuse too).
    monkeypatch.setattr(voice_eval, "READINGS", dict.fromkeys(voice_eval.READINGS, "set-for-test"))
    monkeypatch.setattr(voice_eval, "readings_problems", lambda readings=None: [])
    spoken, audio = _fixture_audio(tmp_path)
    code = voice_eval.main(["run", "--backend", "local", "--retrieval", "fake", "--asr", "fake", "--tts", "fake",
                            "--llm-model", "m", "--llm-base-url", "https://integrate.api.nvidia.com/v1",
                            "--docs", str(FIXTURE / "k8s_docs"), "--questions", str(FIXTURE / "questions.jsonl"),
                            "--spoken", str(spoken), "--audio-dir", str(audio), "--out", str(tmp_path / "o"),
                            "--root", str(tmp_path)])
    assert code == 2 and not (tmp_path / "o").exists(), "the voice loop is self-run on open weights only (D-2, D-3)"


def test_a_measured_voice_run_refuses_while_the_owner_readings_are_unset(tmp_path, monkeypatch):
    monkeypatch.setattr(voice_eval, "READINGS", dict.fromkeys(voice_eval.READINGS, "OWNER TO SET"))
    spoken, audio = _fixture_audio(tmp_path)
    with LLMServer() as srv:
        code = voice_eval.main(["run", "--backend", "local", "--retrieval", "fake", "--asr", "fake", "--tts", "fake",
                                "--llm-model", "m", "--llm-base-url", srv.url, "--docs", str(FIXTURE / "k8s_docs"),
                                "--questions", str(FIXTURE / "questions.jsonl"), "--spoken", str(spoken),
                                "--audio-dir", str(audio), "--out", str(tmp_path / "o"), "--root", str(tmp_path)])
    assert code == 2 and not (tmp_path / "o").exists()


@pytest.mark.parametrize("mode, code, n_turns", [("flaky:4", 3, 4), ("die:2", 4, 4)])
def test_llm_failures_in_a_voice_run_exit_3_or_4(tmp_path, monkeypatch, mode, code, n_turns):
    monkeypatch.setattr(voice_eval, "READINGS", dict.fromkeys(voice_eval.READINGS, "set-for-test"))
    monkeypatch.setattr(voice_eval, "readings_problems", lambda readings=None: [])
    spoken, audio = _fixture_audio(tmp_path)
    out = tmp_path / "o"
    with LLMServer(mode=mode) as srv:
        got = voice_eval.main(["run", "--backend", "local", "--retrieval", "fake", "--asr", "fake", "--tts", "fake",
                               "--llm-model", "m", "--llm-base-url", srv.url, "--docs", str(FIXTURE / "k8s_docs"),
                               "--questions", str(FIXTURE / "questions.jsonl"), "--spoken", str(spoken),
                               "--audio-dir", str(audio), "--out", str(out), "--root", str(tmp_path), "--warmup", "0"])
    assert got == code
    assert len((out / "turns.jsonl").read_text().splitlines()) == n_turns
    assert (out / "summary.json").exists() == (code == 3)
