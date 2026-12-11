"""N4.2 logical: the router step (D-33). A separate call held to a JSON schema decides answer, clarify or lookup; the
answer call is N1.1's, byte for byte, on every turn without an action; the caps drive the logic; a reply that is not the
schema falls back to N1.1's call. Offline, with fakes and the fixture docs. Nothing here is a result."""
import json
from pathlib import Path

import pytest

from vrag import agent, agent2
from vrag.agent import ScriptedUser, SequenceFakeLLM, VoiceUser
from vrag.agent2 import (
    ROUTER_PROMPT,
    ROUTER_SCHEMA,
    RouterAgentRAG,
    RouterFakeLLM,
    build_router_messages,
    parse_router,
)
from vrag.asr import FakeASR
from vrag.audio import encode_text_audio
from vrag.ingest import chunk_corpus
from vrag.llm import SYSTEM_PROMPT, ExtractiveFakeLLM, LLMError, build_messages
from vrag.rag import TextRAG
from vrag.retrieve import HashingEmbedder, InMemoryStore, OverlapReranker, Retriever
from vrag.tts import FakeTTS
from vrag.voice import VoiceRAG

FIXTURE = Path(__file__).parent / "fixtures" / "k8s_docs"
PROBES = "tasks/configure-pod-container/configure-probes"
GOOD = "ClusterIP is the default Service type in the fixture cluster [P1]."
Q = "Which Service type does the fixture cluster use by default?"
VAGUE = "Which type is the default?"


def _r(action="answer", question="", page=""):
    return json.dumps({"action": action, "question": question, "page": page})


def _retriever(k_final=4):
    r = Retriever(chunk_corpus(FIXTURE), HashingEmbedder(), InMemoryStore(), OverlapReranker(), k_search=8,
                  k_final=k_final)
    r.index()
    return r


def _step(router_replies, answers, user=None, k_final=4):
    router, llm = SequenceFakeLLM(router_replies), SequenceFakeLLM(answers)
    return RouterAgentRAG(TextRAG(_retriever(k_final), llm), router, user or ScriptedUser()), router, llm


# ---------- the schema and the parse ----------


def test_the_schema_is_three_keys_with_the_action_an_enum():
    assert ROUTER_SCHEMA["required"] == ["action", "question", "page"] and ROUTER_SCHEMA["additionalProperties"] is False
    assert ROUTER_SCHEMA["properties"]["action"]["enum"] == ["answer", "clarify", "lookup"]
    assert agent2.ROUTER_REQUEST == {"structured_outputs": {"json": ROUTER_SCHEMA}}
    assert agent2.ROUTER_MAX_TOKENS == 96 and agent2.ROUTER_PROMPT_ID == "router-v1"
    assert agent2.CAPS == {"max_actions": 1, "max_llm_calls": 2, "max_clarify_words": 30, "max_lookup_passages": 3}


@pytest.mark.parametrize("text, kind, arg", [
    (_r(), "answer", ""),
    (_r("clarify", "Do you mean a Service type or a probe type?"), "clarify", "Do you mean a Service type or a probe type?"),
    (_r("lookup", page=PROBES), "lookup", PROBES),
    ("  " + _r() + "\n", "answer", ""),
])
def test_a_reply_in_the_schema_is_its_decision(text, kind, arg):
    a = parse_router(text)
    assert (a.kind, a.arg, a.reason) == (kind, arg, None)


@pytest.mark.parametrize("text, reason", [
    ("CLARIFY: Which one?", "ROUTER_JSON"),
    ("", "ROUTER_JSON"),
    ("[1, 2]", "ROUTER_JSON"),
    (json.dumps({"action": "answer", "question": ""}), "ROUTER_JSON"),
    (json.dumps({"action": "answer", "question": "", "page": "", "extra": 1}), "ROUTER_JSON"),
    (json.dumps({"action": "search", "question": "", "page": ""}), "ROUTER_JSON"),
    (json.dumps({"action": "clarify", "question": 3, "page": ""}), "ROUTER_JSON"),
    (_r("clarify", ""), "EMPTY_CLARIFY"),
    (_r("clarify", " ".join(["word"] * 31) + "?"), "LONG_CLARIFY"),
    (_r("clarify", "Tell me which one."), "NOT_A_QUESTION"),
    (_r("clarify", "Do you mean ClusterIP [P1]?"), "CITES_IN_ACTION"),
    (_r("clarify", "Which one?\nThe answer is 7 [P1]."), "MULTI_LINE"),
    (_r("lookup", page=""), "EMPTY_PAGE"),
    (_r("lookup", page="tasks/a\ntasks/b"), "MULTI_LINE"),
])
def test_a_reply_outside_the_rules_is_never_executed(text, reason):
    a = parse_router(text)
    assert a.kind == "malformed" and a.reason == reason


def test_the_router_messages_are_the_passages_and_the_question():
    passages = _retriever().retrieve(Q)
    msgs = build_router_messages(Q, passages)
    assert msgs[0] == {"role": "system", "content": ROUTER_PROMPT}
    assert msgs[1]["content"] == build_messages(Q, passages)[1]["content"].removesuffix("Answer:") + "Decision:"


# ---------- no prompt drift ----------


def test_a_turn_without_an_action_sends_n11s_answer_request_byte_for_byte():
    rag, router, llm = _step([_r()], [GOOD])
    res = rag.answer(Q)
    plain = TextRAG(_retriever(), SequenceFakeLLM([GOOD]))
    want = plain.answer(Q)
    assert llm.messages == [build_messages(Q, want.passages, SYSTEM_PROMPT)] == plain.llm.messages
    assert router.messages == [build_router_messages(Q, want.passages)]
    assert res.action == "answer" and res.n_llm_calls == 2 and res.n_actions == 0 and res.answer == want.answer
    assert [s["stage"] for s in res.spans] == ["embed", "search", "rerank", "route", "llm", "cite"]


@pytest.mark.parametrize("router", ["not json", _r("clarify", "Tell me."), _r("lookup", page="tasks/no-such-page")])
def test_a_fallback_sends_the_same_n11_request(router):
    rag, _, llm = _step([router], [ExtractiveFakeLLM().complete])
    res = rag.answer(Q)
    plain = TextRAG(_retriever(), ExtractiveFakeLLM()).answer(Q)
    assert res.action == "fallback" and res.fallback_reason in agent2.FALLBACK_REASONS and res.n_actions == 0
    assert llm.messages == [build_messages(Q, plain.passages, SYSTEM_PROMPT)] and res.answer == plain.answer


def test_a_clarification_asks_the_routers_question_and_answers_with_n11s_prompt():
    user = ScriptedUser({VAGUE: "I mean the type of a Service."})
    rag, _, llm = _step([_r("clarify", "Do you mean a Service type or a probe type?")], [GOOD], user)
    res = rag.answer(VAGUE)
    assert res.action == "clarify" and res.n_actions == 1 and res.n_llm_calls == 2
    assert user.asked == [(VAGUE, "Do you mean a Service type or a probe type?")]
    assert llm.messages == [agent.build_clarified_messages(VAGUE, "Do you mean a Service type or a probe type?",
                                                           "I mean the type of a Service.", res.passages)]
    assert llm.messages[0][0]["content"] == SYSTEM_PROMPT
    stages = [s["stage"] for s in res.spans]
    assert stages == ["embed", "search", "rerank", "route", "clarify", "embed-2", "search-2", "rerank-2", "llm", "cite"]


def test_a_lookup_adds_the_pages_passages_and_answers_with_n11s_prompt():
    rag, _, llm = _step([_r("lookup", page=PROBES)], [GOOD], k_final=2)
    res = rag.answer(Q)
    added = [p for p in res.passages if p.chunk.id in res.lookup_ids]
    assert res.action == "lookup" and 1 <= len(added) <= 3 and all(p.chunk.source_path == PROBES + ".md" for p in added)
    assert llm.messages == [build_messages(Q, res.passages, SYSTEM_PROMPT)]
    assert [s["stage"] for s in res.spans] == ["embed", "search", "rerank", "route", "tool", "llm", "cite"]


# ---------- the caps, errors, records ----------


def test_the_caps_drive_the_step(monkeypatch):
    monkeypatch.setattr(agent2, "MAX_ACTIONS", 0)
    rag, _, _ = _step([_r("clarify", "Which one?")], [GOOD])
    res = rag.answer(VAGUE)
    assert res.action == "fallback" and res.fallback_reason == "CAP" and res.n_llm_calls == 2
    monkeypatch.setattr(agent2, "MAX_ACTIONS", 1)
    monkeypatch.setattr(agent2, "MAX_LLM_CALLS", 1)
    rag, _, llm = _step([_r()], [GOOD])
    res = rag.answer(Q)
    assert res.n_llm_calls == 1 and llm.messages == [] and res.answer == "" and not res.report.ok


def test_a_second_action_line_in_the_answer_is_scored_as_written():
    rag, _, _ = _step([_r()], ["CLARIFY: Which one?"])
    res = rag.answer(Q)
    assert res.second_action is True and not res.report.ok and res.n_llm_calls == 2


def test_an_error_on_the_router_call_is_the_turns_error_and_no_answer_call_follows():
    rag, _, llm = _step([LLMError("engine down")], [GOOD])
    res = rag.answer(Q)
    assert res.error == "engine down" and res.answer == "" and res.n_llm_calls == 1 and llm.messages == []


def test_the_turn_records_the_router_reply_and_every_calls_logprobs():
    router = SequenceFakeLLM([_r()], logprobs=[[-0.1]])
    llm = SequenceFakeLLM([GOOD], logprobs=[[-0.2, -0.3]])
    res = RouterAgentRAG(TextRAG(_retriever(), llm), router, ScriptedUser()).answer(Q)
    assert res.router_reply == _r() and res.router_action == "answer"
    assert res.logprobs == [-0.1, -0.2, -0.3] and res.logprobs_asked and res.turn_ms > 0


# ---------- the rule-based fake router (the notebook's stand-in engine) ----------


def test_the_fake_router_clarifies_a_vague_question_looks_up_a_named_page_and_otherwise_answers():
    r = _retriever()
    assert json.loads(RouterFakeLLM().complete(build_router_messages(VAGUE, r.retrieve(VAGUE))))["action"] == "clarify"
    named = f"On the page {PROBES}, how long is the timeout?"
    passages = [p for p in r.retrieve(named) if not p.chunk.id.startswith(PROBES)]
    assert json.loads(RouterFakeLLM().complete(build_router_messages(named, passages))) == \
        {"action": "lookup", "question": "", "page": PROBES}
    assert parse_router(RouterFakeLLM().complete(build_router_messages(Q, r.retrieve(Q)))).kind == "answer"


# ---------- voice (built, tested with fakes, not measured: OD-9) ----------


def test_the_router_step_sits_in_the_voice_loop():
    say = lambda t: encode_text_audio(t, 16000)
    rag = RouterAgentRAG(TextRAG(_retriever(), SequenceFakeLLM([GOOD])), SequenceFakeLLM([_r("clarify", "Which one?")]))
    rag.user = VoiceUser(ScriptedUser({VAGUE: "I mean the type of a Service."}), FakeTTS(), FakeASR(), say)
    va = VoiceRAG(FakeASR(), rag, FakeTTS()).turn(say(VAGUE))
    stages = [s["stage"] for s in va.spans]
    assert va.rag.action == "clarify" and va.rag.user_reply == "I mean the type of a Service."
    assert {"asr", "route", "tts-clarify", "asr-reply", "llm", "tts"} <= set(stages) and not va.fallback


# ---------- mutation pass 1 findings ----------


def test_a_clarification_retrieves_again_on_the_question_and_the_reply():
    user = ScriptedUser({VAGUE: "I mean the type of a Service."})
    rag, _, _ = _step([_r("clarify", "Which one?")], [GOOD], user)
    queries = []
    search = rag.rag.retriever.search
    rag.rag.retriever.search = lambda q, spans=None: (queries.append(q), search(q, spans))[1]
    rag.answer(VAGUE)
    assert queries == [VAGUE, f"{VAGUE} I mean the type of a Service."]


def test_the_echo_rule_reads_the_question_and_the_reply():
    user = ScriptedUser({VAGUE: "I mean the fixture Service type ClusterIP."})
    rag, _, _ = _step([_r("clarify", "Which type do you mean?")], ["The fixture Service type is ClusterIP [P1]."], user)
    res = rag.answer(VAGUE)
    assert not res.report.ok and any(p.code == "ECHO" for p in res.report.problems)


def test_the_lookup_never_adds_a_passage_already_given():
    rag, _, _ = _step([_r("lookup", page=PROBES)], [GOOD], k_final=4)
    res = rag.answer("How often does the kubelet run the fixture liveness probe?")
    first = [p.chunk.id for p in res.passages if p.chunk.id not in res.lookup_ids]
    assert any(i.startswith(PROBES) for i in first), "the first pass already holds a chunk of the page"
    assert not set(first) & set(res.lookup_ids)
