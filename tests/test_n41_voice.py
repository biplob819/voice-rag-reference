"""N4.1: the step inside the voice loop (D-30): ASR, the step, TTS of the clarifying question, ASR of the reply, the
answer spoken only after it passes the check (D-20). Offline, with the simulated text audio of vrag.audio, the fake ASR
and TTS. Built and tested here, not measured (OD-8). Nothing here is a result."""
from pathlib import Path

from vrag.agent import AgentVoice, ScriptedUser, SequenceFakeLLM
from vrag.asr import FakeASR
from vrag.audio import decode_text_audio, encode_text_audio
from vrag.ingest import chunk_corpus
from vrag.rag import TextRAG
from vrag.retrieve import HashingEmbedder, InMemoryStore, OverlapReranker, Retriever
from vrag.tts import FakeTTS
from vrag.voice import FALLBACK_TEXT, VoiceRAG

FIXTURE = Path(__file__).parent / "fixtures" / "k8s_docs"
GOOD = "ClusterIP is the default Service type in the fixture cluster [P1]."
VAGUE = "Which type is the default?"
REPLY = "I mean the type of a Service."


def _rag(llm):
    r = Retriever(chunk_corpus(FIXTURE), HashingEmbedder(), InMemoryStore(), OverlapReranker(), k_search=8, k_final=4)
    r.index()
    return TextRAG(r, llm)


def _say(text):
    return encode_text_audio(text, 16000)


def _voice(replies, user=None):
    return AgentVoice(FakeASR(), _rag(SequenceFakeLLM(replies)), FakeTTS(), user or ScriptedUser({VAGUE: REPLY}), _say)


def test_a_clarify_turn_says_the_question_hears_the_reply_and_speaks_the_checked_answer():
    t = _voice(["CLARIFY: Do you mean a Service type or a probe type?", GOOD]).turn(_say(VAGUE), "c1")
    va, res = t.voice, t.voice.rag
    assert va.transcript == VAGUE and res.action == "clarify" and res.user_reply == REPLY
    assert t.clarify_spoken == "Do you mean a Service type or a probe type?"
    assert decode_text_audio(t.clarify_audio) == t.clarify_spoken
    assert va.spoken_text == "ClusterIP is the default Service type in the fixture cluster." and not va.fallback
    stages = [s["stage"] for s in va.spans]
    for stage in ("asr", "llm", "tts-clarify", "asr-reply", "clarify", "embed-2", "llm-2", "cite", "tts"):
        assert stage in stages, stage
    assert stages.index("tts-clarify") < stages.index("asr-reply") < stages.index("llm-2") < stages.index("tts")
    assert all(s["trace_id"] == "c1" for s in va.spans)
    assert 0 < t.voice_to_first_audio_ms <= t.voice_to_answer_ms == va.voice_to_voice_ms


def test_the_reply_is_what_asr_heard_not_the_script():
    t = AgentVoice(FakeASR({"mean": "meant"}), _rag(SequenceFakeLLM(["CLARIFY: Which one?", GOOD])), FakeTTS(),
                   ScriptedUser({VAGUE: REPLY}), _say).turn(_say(VAGUE))
    assert t.voice.rag.user_reply == "I meant the type of a Service."


def test_an_answer_turn_is_the_n21_loop():
    q = "Which Service type does the fixture cluster use by default?"
    agent_turn = _voice([GOOD]).turn(_say(q))
    plain = VoiceRAG(FakeASR(), _rag(SequenceFakeLLM([GOOD])), FakeTTS()).turn(_say(q))
    assert agent_turn.voice.spoken_text == plain.spoken_text and agent_turn.clarify_spoken is None
    assert [s["stage"] for s in agent_turn.voice.spans] == [s["stage"] for s in plain.spans]
    assert agent_turn.voice_to_first_audio_ms == agent_turn.voice_to_answer_ms


def test_an_answer_that_fails_the_check_after_a_clarification_is_never_spoken():
    t = _voice(["CLARIFY: Which one?", "ClusterIP is the default Service type."]).turn(_say(VAGUE))
    assert t.voice.fallback and t.voice.spoken_text == FALLBACK_TEXT and not t.voice.rag.report.ok
