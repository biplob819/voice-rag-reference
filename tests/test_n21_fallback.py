"""N2.1 fallback (D-20): an answer that fails the citation check is never spoken. The voice says one fixed line
(vrag.voice.FALLBACK_TEXT), the turn is scored as failed, the spans record that the fallback was spoken, and
voice-to-voice runs to the first fallback audio (spec, "Fallback turns"). Offline, with fakes. Nothing is a result."""
import json
from pathlib import Path

import pytest

from vrag import demo, voice, voice_eval, voice_prereg
from vrag.asr import FakeASR
from vrag.audio import decode_text_audio, encode_text_audio
from vrag.evaluate import load_questions
from vrag.ingest import chunk_corpus
from vrag.llm import ExtractiveFakeLLM, ScriptedFakeLLM
from vrag.rag import TextRAG
from vrag.retrieve import HashingEmbedder, InMemoryStore, OverlapReranker, Retriever
from vrag.tts import FakeTTS, speakable
from vrag.voice import FALLBACK_TEXT, STAGES, VoiceRAG

FIXTURE = Path(__file__).parent / "fixtures"
CONFIG = {"config_id": "voice-fake", "label": "fake (simulated)", "simulated": True, "speak_mode": "after-check-pass"}
FAILING_ANSWER = "Pods are restarted by the kubelet on failure [P9]."  # cites a passage that was not given


def _rag(llm):
    retriever = Retriever(chunk_corpus(FIXTURE / "k8s_docs"), HashingEmbedder(), InMemoryStore(), OverlapReranker(),
                          k_search=8, k_final=4)
    retriever.index()
    return TextRAG(retriever, llm)


def _items():
    qs = load_questions(FIXTURE / "questions.jsonl")
    spoken = voice_eval.spoken_rows(qs)
    return [voice_eval.VoiceItem(q, s, encode_text_audio(s["spoken"], 16000), "synthesised")
            for q, s in zip(qs, spoken, strict=True)]


class RecordingTTS(FakeTTS):
    """The fake TTS, keeping every text it was asked to say."""

    def __init__(self):
        super().__init__()
        self.said = []

    def stream(self, text):
        self.said.append(text)
        yield from super().stream(text)


def test_the_fallback_is_one_fixed_line():
    assert isinstance(FALLBACK_TEXT, str) and FALLBACK_TEXT.strip() == FALLBACK_TEXT
    assert "[P" not in FALLBACK_TEXT and speakable(FALLBACK_TEXT) == FALLBACK_TEXT
    # N3.1 added per-sentence speaking (the owner's D-27); N2.1's verdict still accepts only after-check-pass.
    from vrag import voice_prereg

    assert voice.SPEAK_MODES == ("after-check-pass", "per-sentence-pass")
    assert voice_prereg.BUILT_SPEAK_MODES == ("after-check-pass",)


def test_an_answer_that_fails_the_check_is_never_sent_to_tts():
    tts = RecordingTTS()
    vr = VoiceRAG(FakeASR(), _rag(ScriptedFakeLLM(FAILING_ANSWER)), tts)
    item = _items()[0]
    va = vr.turn(item.audio, trace_id="t-fail")
    assert va.rag.report.ok is False and va.rag.answer == FAILING_ANSWER
    assert tts.said == [FALLBACK_TEXT], "only the fixed line reaches TTS"
    assert va.fallback is True and va.spoken_text == FALLBACK_TEXT
    assert decode_text_audio(va.answer_audio) == FALLBACK_TEXT
    assert [s["stage"] for s in va.spans] == list(STAGES)
    [tts_span] = [s for s in va.spans if s["stage"] == "tts"]
    assert tts_span["fallback"] is True and tts_span["ok"] is True
    [cite] = [s for s in va.spans if s["stage"] == "cite"]
    assert cite["ok"] is True, "the check ran; its failing verdict is a result, not a span error"


def test_an_answer_that_passes_the_check_is_spoken_and_the_span_says_no_fallback():
    tts = RecordingTTS()
    vr = VoiceRAG(FakeASR(), _rag(ExtractiveFakeLLM()), tts)
    va = vr.turn(_items()[0].audio, trace_id="t-ok")
    assert va.rag.report.ok and va.fallback is False
    assert tts.said == [speakable(va.rag.answer)] and FALLBACK_TEXT not in tts.said
    assert next(s for s in va.spans if s["stage"] == "tts")["fallback"] is False


def test_voice_to_voice_on_a_fallback_turn_runs_to_the_first_fallback_audio():
    vr = VoiceRAG(FakeASR(), _rag(ScriptedFakeLLM(FAILING_ANSWER)), FakeTTS())
    va = vr.turn(_items()[0].audio, trace_id="t-fail")
    tts = next(s for s in va.spans if s["stage"] == "tts")
    before_tts = sum(s["dur_ms"] for s in va.spans if s["stage"] != "tts")
    assert va.ttfa_ms is not None and tts["ttfa_ms"] == va.ttfa_ms
    assert va.voice_to_voice_ms is not None and va.voice_to_voice_ms >= before_tts + va.ttfa_ms - 1.0


def test_a_fallback_turn_is_scored_as_failed_and_keeps_the_text_scores_apart():
    items = _items()
    vr = VoiceRAG(FakeASR(), _rag(ScriptedFakeLLM(FAILING_ANSWER)), FakeTTS())
    turns, _ = voice_eval.run_voice(items, vr, CONFIG)
    for t in turns:
        assert t["fallback"] is True and t["spoken_text"] == FALLBACK_TEXT and t["citation_check_ok"] is False
        assert t["correct"] is False and t["grounded_correct"] is False and t["evidence_match"] is False
        assert t["citation_ok"] is False
        assert set(t["text_scores"]) == {"correct", "evidence_match"} and t["answer"] == FAILING_ANSWER
    ok = voice_eval.run_voice(items, VoiceRAG(FakeASR(), _rag(ExtractiveFakeLLM()), FakeTTS()), CONFIG)[0]
    assert all(t["fallback"] is False and t["text_scores"] is None for t in ok)


def test_a_text_answer_that_would_score_correct_is_still_a_failed_turn_when_it_fails_the_check():
    """The fallback overrides the text scores: what the caller hears is the fixed line, not the answer."""
    item = _items()[0]
    answer = item.q["gold_answer"].rstrip(".") + " [P9]."  # the right answer, citing a passage that was not given
    vr = VoiceRAG(FakeASR(), _rag(ScriptedFakeLLM(answer)), FakeTTS())
    [t], _ = voice_eval.run_voice([item], vr, CONFIG)
    assert t["fallback"] is True and t["citation_check_ok"] is False
    assert t["text_scores"]["correct"] is True, "the text answer alone would have scored correct"
    assert t["correct"] is False and t["grounded_correct"] is False


def test_the_summary_counts_fallbacks_and_keeps_them_in_voice_to_voice():
    items = _items()
    fail = voice_eval.run_voice(items, VoiceRAG(FakeASR(), _rag(ScriptedFakeLLM(FAILING_ANSWER)), FakeTTS()), CONFIG)
    s = voice_eval.summarize_voice(*fail, CONFIG)
    assert s["n_fallback"] == len(items) and voice_eval.failures(s) == {}, "a fallback is a result, not an error"
    assert s["latency_ms"]["voice_to_voice"]["n"] == len(items)
    assert s["latency_ms"]["voice_to_voice_answered"]["n"] == 0
    assert s["answer_correctness"] == 0 and s["grounded_correct"] == 0
    ok = voice_eval.run_voice(items, VoiceRAG(FakeASR(), _rag(ExtractiveFakeLLM()), FakeTTS()), CONFIG)
    s2 = voice_eval.summarize_voice(*ok, CONFIG)
    assert s2["n_fallback"] == 0 and s2["latency_ms"]["voice_to_voice_answered"]["n"] == len(items)


def test_the_speak_mode_reading_is_after_check_pass():
    assert voice_prereg.CHOICES["speak_mode"][0] == "after-check-pass"
    assert voice_prereg.READINGS["speak_mode"] == "after-check-pass"
    assert voice_prereg.BUILT_SPEAK_MODES == voice.SPEAK_MODES[:1] == ("after-check-pass",)  # N3.1 adds the 2nd (D-27)
    prereg = (Path(__file__).resolve().parents[1] / "docs" / "prereg.md").read_text()
    assert "spoken only after it passes the citation check" in prereg


def test_the_demo_reports_the_fallback():
    vr = VoiceRAG(FakeASR(), _rag(ScriptedFakeLLM(FAILING_ANSWER)), FakeTTS())
    va = vr.turn(_items()[0].audio)
    body = demo.turn_response(va, "fake (simulated)", True)
    assert body["fallback"] is True and body["spoken_text"] == FALLBACK_TEXT and body["citation_check_ok"] is False
    json.dumps(body)


@pytest.mark.parametrize("edit, needle", [
    (lambda t: dict(t, fallback=False, spoken_text=t["answer"]), "failed the citation check but was spoken"),
    (lambda t: dict(t, spoken_text="Something else."), "is not the fixed fallback line"),
])
def test_the_landing_turn_check_refuses_a_spoken_failed_answer(edit, needle):
    from vrag import land_voice

    items = _items()
    turns, _ = voice_eval.run_voice(items, VoiceRAG(FakeASR(), _rag(ScriptedFakeLLM(FAILING_ANSWER)), FakeTTS()),
                                    CONFIG)
    assert land_voice.fallback_problems(turns[0]) == []
    problems = land_voice.fallback_problems(edit(turns[0]))
    assert any(needle in p for p in problems), problems
