"""N3.1: the per-sentence voice loop (D-27), the prefix-cache reset and the engine counters, and the run hooks.

Offline, with fakes (vrag's simulated text audio, scripted LLMs, the fake TTS, the fake engine). Nothing is a result."""
import re
import time
from pathlib import Path

import pytest
from n11_fakes import LLMServer

from vrag import optim, voice_eval
from vrag.asr import FakeASR
from vrag.audio import encode_text_audio
from vrag.cite import split_sentences
from vrag.evaluate import load_questions
from vrag.ingest import chunk_corpus
from vrag.llm import _PASSAGE, FAKE_LABEL
from vrag.rag import TextRAG
from vrag.retrieve import HashingEmbedder, InMemoryStore, OverlapReranker, Retriever
from vrag.tts import FakeTTS, TTSError
from vrag.voice import FALLBACK_TEXT, SPEAK_MODES, STAGES, VoiceRAG

FIXTURE = Path(__file__).parent / "fixtures"
CONFIG = {"config_id": "o5", "label": FAKE_LABEL, "simulated": True, "speak_mode": "per-sentence-pass"}


class TwoSentenceLLM:
    """Answers with the first sentence of P1 cited [P1] and of P2 cited [P2] (or `second` in its place), streamed word
    by word with `delay` seconds before each word. `stream_text` makes the stream differ from the returned answer."""

    label = FAKE_LABEL
    last_finish_reason = "stop"

    def __init__(self, second=None, first=None, delay=0.0, stream_text=None):
        self.second, self.first, self.delay, self.stream_text = second, first, delay, stream_text

    def _text(self, messages):
        out = []
        for label, block in _PASSAGE.findall(messages[-1]["content"])[:2]:
            body = block.split("\n", 1)[1] if "\n" in block else block
            sent = split_sentences(" ".join(body.split()))[0].rstrip(".!?")
            out.append(f"{sent} [{label}].")
        if self.first is not None:
            out[0] = self.first
        if self.second is not None:
            out[1] = self.second
        return " ".join(out)

    def complete(self, messages):
        return self._text(messages)

    def complete_stream(self, messages, on_piece=None):
        text = self._text(messages)
        start, self.last_ttft_ms = time.perf_counter(), None
        for w in re.findall(r"\S+\s*", self.stream_text or text):
            time.sleep(self.delay)
            if self.last_ttft_ms is None:
                self.last_ttft_ms = round((time.perf_counter() - start) * 1000, 3)
            if on_piece is not None:
                on_piece(w)
        return text


class BrokenTTS(FakeTTS):
    def __init__(self, fail_on: int):
        super().__init__()
        self.calls, self.fail_on = 0, fail_on

    def stream(self, text):
        self.calls += 1
        if self.calls == self.fail_on:
            raise TTSError("the TTS backend fell over")
        yield from super().stream(text)


def _rag(llm):
    retriever = Retriever(chunk_corpus(FIXTURE / "k8s_docs"), HashingEmbedder(), InMemoryStore(), OverlapReranker(),
                          k_search=8, k_final=4)
    retriever.index()
    return TextRAG(retriever, llm)


def _question_passing_both_modes():
    """A fixture question whose two-sentence answer passes the citation check (so the loop speaks it)."""
    for q in load_questions(FIXTURE / "questions.jsonl"):
        res = _rag(TwoSentenceLLM()).answer(q["question"], stream=True)
        if res.report.ok and len(res.report.claims) == 2:
            return q
    raise AssertionError("no fixture question gives a passing two-sentence answer")


def _turn(llm, tts=None, mode="per-sentence-pass"):
    q = _question_passing_both_modes()
    vr = VoiceRAG(FakeASR(), _rag(llm), tts or FakeTTS(), speak_mode=mode)
    return vr.turn(encode_text_audio(q["question"], 16000), trace_id="t1"), q


def _span(va, stage):
    return next(s for s in va.spans if s["stage"] == stage)


def test_per_sentence_is_a_built_speak_mode_next_to_the_n21_one():
    assert SPEAK_MODES == ("after-check-pass", "per-sentence-pass")


def test_a_passing_answer_is_spoken_sentence_by_sentence_while_generation_continues():
    va, _ = _turn(TwoSentenceLLM(delay=0.03))
    claims = [c.text for c in va.rag.report.claims]
    assert va.rag.report.ok and not va.fallback and not va.partial_spoken and va.n_spoken == 2
    assert va.spoken_text == " ".join(claims)
    assert [s["stage"] for s in va.spans] == list(STAGES)
    asr, llm, tts = _span(va, "asr"), _span(va, "llm"), _span(va, "tts")
    llm_end = llm["start_ms"] + llm["dur_ms"] - asr["start_ms"]
    assert tts["speak_at_ms"] < llm_end - 100, "the first sentence was spoken before the LLM finished"
    assert abs(va.voice_to_voice_ms - (tts["speak_at_ms"] + tts["ttfa_ms"])) < 0.01
    assert tts["n_spoken"] == 2 and tts["partial"] is False and tts["fallback"] is False
    assert llm["inline_tts_ms"] >= 0 and llm["ttft_ms"] is not None


def test_the_after_check_mode_waits_for_the_whole_answer():
    va, _ = _turn(TwoSentenceLLM(delay=0.03), mode="after-check-pass")
    asr, llm, tts = _span(va, "asr"), _span(va, "llm"), _span(va, "tts")
    assert va.voice_to_voice_ms > llm["start_ms"] + llm["dur_ms"] - asr["start_ms"]
    assert "speak_at_ms" not in tts and "inline_tts_ms" not in llm, "the N2.1 spans are unchanged"


def test_a_failing_second_sentence_stops_the_speech_and_says_the_fallback():
    va, _ = _turn(TwoSentenceLLM(second="Zebra quantum flux harmonics [P2].", delay=0.01))
    first = va.rag.report.claims[0].text
    assert not va.rag.report.ok and va.fallback and va.partial_spoken and va.n_spoken == 1
    assert va.spoken_text == f"{first} {FALLBACK_TEXT}"
    assert va.voice_to_voice_ms is not None and _span(va, "tts")["partial"] is True


def test_a_partly_spoken_turn_is_scored_as_failed():
    va, q = _turn(TwoSentenceLLM(second="Zebra quantum flux harmonics [P2]."))
    item = voice_eval.VoiceItem(q, voice_eval.spoken_rows([q])[0], encode_text_audio(q["question"], 16000), "synthesised")
    turn = voice_eval.score_voice_turn(item, va, CONFIG)
    assert turn["fallback"] is True and not any(turn[k] for k in ("correct", "grounded_correct", "citation_ok"))
    assert set(optim.opt_turn_fields(va)) == {"search_ids", "rerank_scores", "n_spoken", "partial_spoken", "speak_error"}


def test_a_failing_first_sentence_says_only_the_fallback():
    va, _ = _turn(TwoSentenceLLM(first="Zebra quantum flux harmonics [P1]."))
    assert va.fallback and not va.partial_spoken and va.n_spoken == 0 and va.spoken_text == FALLBACK_TEXT


def test_a_tts_error_while_speaking_is_a_tts_error_with_no_voice_to_voice():
    va, _ = _turn(TwoSentenceLLM(), tts=BrokenTTS(fail_on=2))
    assert va.tts_error and va.voice_to_voice_ms is None and voice_eval.turn_error(va).startswith("TTS")


def test_a_stream_unlike_the_answer_is_a_speak_error_never_a_result():
    va, _ = _turn(TwoSentenceLLM(stream_text="Something else entirely [P1]. And more [P2]."))
    assert va.speak_error and va.voice_to_voice_ms is None and voice_eval.turn_error(va).startswith("speak")


# ---------- run hooks ----------


def _items():
    qs = load_questions(FIXTURE / "questions.jsonl")
    spoken = voice_eval.spoken_rows(qs)
    return [voice_eval.VoiceItem(q, s, encode_text_audio(s["spoken"], 16000), "synthesised") for q, s in zip(qs, spoken, strict=True)]


def test_the_after_warmup_hook_runs_once_between_the_warmups_and_the_first_recorded_turn():
    events = []

    class Recording(VoiceRAG):
        def turn(self, audio, trace_id="t0"):
            events.append(trace_id)
            return super().turn(audio, trace_id)

    vr = Recording(FakeASR(), _rag(TwoSentenceLLM()), FakeTTS(), speak_mode="per-sentence-pass")
    turns, _ = voice_eval.run_voice(_items(), vr, dict(CONFIG), warmup=2, after_warmup=lambda: events.append("RESET"),
                                    extra=optim.opt_turn_fields)
    assert events[:3] == ["o5-warmup-0", "o5-warmup-1", "RESET"] and events.count("RESET") == 1
    assert all(len(t["search_ids"]) == 8 and len(t["rerank_scores"]) == 8 for t in turns)
    assert all(set(t["retrieved_ids"]) <= set(t["search_ids"]) for t in turns)


def test_without_hooks_run_voice_writes_the_n21_turn_fields():
    vr = VoiceRAG(FakeASR(), _rag(TwoSentenceLLM()), FakeTTS())
    turns, _ = voice_eval.run_voice(_items(), vr, dict(CONFIG, speak_mode="after-check-pass"))
    assert {"search_ids", "rerank_scores", "n_spoken", "partial_spoken", "speak_error"}.isdisjoint(turns[0])


# ---------- the prefix-cache reset and the engine counters ----------


def test_the_prefix_cache_reset_posts_to_the_local_engine():
    with LLMServer() as srv:
        optim.reset_prefix_cache(srv.url)
        assert srv.httpd.resets == 1


def test_a_reset_that_never_succeeds_is_an_engine_error():
    with LLMServer(mode="reset-fail") as srv:
        with pytest.raises(optim.EngineError, match="reset"):
            optim.reset_prefix_cache(srv.url, tries=3, wait=0)
        assert srv.httpd.resets == 3


@pytest.mark.parametrize("url", ["https://integrate.api.nvidia.com/v1", "http://example.org:8000/v1"])
def test_the_reset_is_never_sent_to_a_hosted_url(url):
    with pytest.raises(optim.EngineError, match="local"):
        optim.reset_prefix_cache(url)


def test_the_engine_counters_are_read_from_metrics_and_differenced():
    with LLMServer() as srv:
        before = optim.engine_counters(srv.url)
        OpenAI = __import__("vrag.llm", fromlist=["OpenAICompatClient"]).OpenAICompatClient
        OpenAI(srv.url, "m").complete([{"role": "user", "content": "[P1] (source: a)\nx y z\n\nQuestion: q\nAnswer:"}])
        after = optim.engine_counters(srv.url)
    assert set(before) == set(optim.ENGINE_COUNTERS)
    delta = optim.engine_delta(before, after)
    assert delta["counters"]["vllm:prefix_cache_queries"] > 0 and delta["why"] is None


def test_unreadable_counters_are_null_with_why():
    assert optim.engine_counters("http://127.0.0.1:9/v1") is None
    d = optim.engine_delta(None, {"vllm:prefix_cache_hits": 1.0})
    assert d["counters"] is None and d["why"]
