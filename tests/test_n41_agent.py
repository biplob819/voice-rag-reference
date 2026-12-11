"""N4.1 logical: the bounded agent step (D-30). One call with the actions in the prompt; at most one action and two LLM
calls per turn; a malformed action or an unknown page falls back to N1.1's call; clarify and lookup; the baseline is
N1.1. Offline, with fakes and the fixture docs. Nothing here is a result."""
from pathlib import Path

import pytest

from vrag import agent
from vrag.agent import (
    AGENT_PROMPT,
    MAX_CLARIFY_WORDS,
    MAX_LLM_CALLS,
    MAX_LOOKUP_PASSAGES,
    NO_CLARIFY_REPLY,
    AgentFakeLLM,
    AgentRAG,
    PageIndex,
    ScriptedUser,
    SequenceFakeLLM,
    page_key,
    parse_action,
)
from vrag.ingest import chunk_corpus
from vrag.llm import SYSTEM_PROMPT, ExtractiveFakeLLM, LLMError, build_messages
from vrag.rag import TextRAG
from vrag.retrieve import HashingEmbedder, InMemoryStore, OverlapReranker, Retriever

FIXTURE = Path(__file__).parent / "fixtures" / "k8s_docs"
PROBES = "tasks/configure-pod-container/configure-probes"
GOOD = "ClusterIP is the default Service type in the fixture cluster [P1]."


def _retriever(k_final=4):
    r = Retriever(chunk_corpus(FIXTURE), HashingEmbedder(), InMemoryStore(), OverlapReranker(), k_search=8,
                  k_final=k_final)
    r.index()
    return r


def _agent(replies, user=None, k_final=4):
    llm = SequenceFakeLLM(replies)
    return AgentRAG(TextRAG(_retriever(k_final), llm), user or ScriptedUser()), llm


def _cite(needle, claim):
    """A reply that cites the passage holding `needle`, whatever label it was given."""
    def reply(messages):
        user = messages[-1]["content"]
        block = next(b for b in user.split("\n\n[") if needle in b)
        return f"{claim} [{block.split(']', 1)[0].lstrip('[')}]."
    return reply


# ---------- the action grammar ----------


@pytest.mark.parametrize("text, kind, arg", [
    ("CLARIFY: Do you mean the liveness probe or the readiness probe?", "clarify",
     "Do you mean the liveness probe or the readiness probe?"),
    ("  CLARIFY:   Which Service type do you mean?  ", "clarify", "Which Service type do you mean?"),
    ("LOOKUP: tasks/configure-pod-container/configure-probes", "lookup", "tasks/configure-pod-container/configure-probes"),
    (GOOD, "answer", GOOD),
    ("The answer mentions CLARIFY: but is a sentence [P1].", "answer", "The answer mentions CLARIFY: but is a sentence [P1]."),
    ("", "answer", ""),
])
def test_a_reply_is_an_action_only_when_it_is_one_action_line(text, kind, arg):
    a = parse_action(text)
    assert (a.kind, a.arg, a.reason) == (kind, arg, None)


@pytest.mark.parametrize("text, reason", [
    ("CLARIFY:", "EMPTY_CLARIFY"),
    ("CLARIFY: " + " ".join(["word"] * (MAX_CLARIFY_WORDS + 1)) + "?", "LONG_CLARIFY"),
    ("CLARIFY: Tell me which probe you mean.", "NOT_A_QUESTION"),
    ("CLARIFY: Do you mean ClusterIP [P1]?", "CITES_IN_ACTION"),
    ("CLARIFY: Which probe do you mean?\nThe default is 1 second [P1].", "MULTI_LINE"),
    ("LOOKUP:", "EMPTY_PAGE"),
    ("LOOKUP: tasks/a\nLOOKUP: tasks/b", "MULTI_LINE"),
])
def test_a_malformed_action_is_never_executed(text, reason):
    a = parse_action(text)
    assert a.kind == "malformed" and a.reason == reason


def test_the_clarify_word_cap_is_inclusive_at_its_bound():
    words = " ".join(["word"] * (MAX_CLARIFY_WORDS - 1))
    assert parse_action(f"CLARIFY: {words} now?").kind == "clarify"
    assert parse_action(f"CLARIFY: {words} now more?").reason == "LONG_CLARIFY"


@pytest.mark.parametrize("given", [
    PROBES, PROBES + ".md", "/docs/" + PROBES + "/", "https://kubernetes.io/docs/" + PROBES + "/",
    PROBES + ".md#liveness-probe-timing", "  " + PROBES + "  ",
])
def test_a_page_id_resolves_in_every_written_form(given):
    assert page_key(given) == PROBES
    idx = PageIndex(chunk_corpus(FIXTURE))
    assert idx.resolve(given) and all(c.source_path == PROBES + ".md" for c in idx.resolve(given))


@pytest.mark.parametrize("given", ["reference/glossary/pod", "tasks/nope", "", "../concepts/x", "concepts"])
def test_an_unknown_or_unsafe_page_does_not_resolve(given):
    assert PageIndex(chunk_corpus(FIXTURE)).resolve(given) is None


# ---------- the prompt ----------


def test_the_agent_prompt_is_n11s_with_the_action_rules_added():
    assert AGENT_PROMPT.startswith(SYSTEM_PROMPT + "\n")
    rules = AGENT_PROMPT.removeprefix(SYSTEM_PROMPT + "\n")
    assert "CLARIFY:" in rules and "LOOKUP:" in rules and rules == agent.AGENT_RULES
    assert agent.AGENT_PROMPT_ID == "agent-v1"


def test_the_first_call_sends_the_agent_prompt_and_the_second_n11s():
    rag, llm = _agent(["CLARIFY: Which Service do you mean?", GOOD])
    rag.answer("Which type is the default?")
    assert [m[0]["content"] for m in llm.messages] == [AGENT_PROMPT, SYSTEM_PROMPT]


# ---------- answer, clarify, lookup ----------


def test_an_answer_costs_one_call_and_is_n11s_check():
    rag, llm = _agent([GOOD])
    res = rag.answer("Which Service type does the fixture cluster use by default?")
    assert res.action == "answer" and res.n_llm_calls == 1 and len(llm.messages) == 1
    assert res.answer == GOOD and res.report.ok and res.fallback_reason is None and res.user_reply is None
    assert [s["stage"] for s in res.spans] == ["embed", "search", "rerank", "llm", "cite"]


def test_a_clarification_asks_once_retrieves_again_on_the_reply_and_answers():
    user = ScriptedUser({"Which type is the default?": "I mean the type of a Service."})
    rag, llm = _agent(["CLARIFY: Do you mean a Service type or a probe type?", GOOD], user)
    res = rag.answer("Which type is the default?")
    assert res.action == "clarify" and res.n_llm_calls == 2 and res.n_actions == 1
    assert res.clarify_question == "Do you mean a Service type or a probe type?"
    assert res.user_reply == "I mean the type of a Service." and res.user_simulated is True
    assert user.asked == [("Which type is the default?", "Do you mean a Service type or a probe type?")]
    second = llm.messages[1][1]["content"]
    assert "Question: Which type is the default?" in second
    assert "You asked: Do you mean a Service type or a probe type?" in second
    assert "The user replied: I mean the type of a Service." in second and second.endswith("Answer:")
    stages = [s["stage"] for s in res.spans]
    assert stages == ["embed", "search", "rerank", "llm", "clarify", "embed-2", "search-2", "rerank-2", "llm-2", "cite"]
    assert res.answer == GOOD and res.report.ok


def test_a_question_without_a_scripted_reply_gets_the_fixed_one():
    rag, _ = _agent(["CLARIFY: Which one?", GOOD])
    assert rag.answer("Which Service type does the fixture cluster use by default?").user_reply == NO_CLARIFY_REPLY


def test_the_echo_rule_reads_the_question_and_the_reply():
    user = ScriptedUser({"Which type is the default?": "I mean the fixture Service type ClusterIP."})
    echo = "The fixture Service type is ClusterIP [P1]."
    rag, _ = _agent(["CLARIFY: Which type do you mean?", echo], user)
    res = rag.answer("Which type is the default?")
    assert not res.report.ok and any(p.code == "ECHO" for p in res.report.problems)


def test_a_lookup_appends_the_pages_best_passages_as_the_next_labels():
    rag, llm = _agent([f"LOOKUP: {PROBES}", GOOD], k_final=2)
    res = rag.answer("Which Service type does the fixture cluster use by default?")
    assert res.action == "lookup" and res.lookup_page == PROBES and res.n_llm_calls == 2
    first = [p for p in res.passages if p.chunk.id not in res.lookup_ids]
    added = [p for p in res.passages if p.chunk.id in res.lookup_ids]
    assert [p.label for p in first] == ["P1", "P2"] and not any(p.chunk.source_path == PROBES + ".md" for p in first)
    assert 1 <= len(added) <= MAX_LOOKUP_PASSAGES and all(p.chunk.source_path == PROBES + ".md" for p in added)
    assert [p.label for p in added] == [f"P{n}" for n in range(3, 3 + len(added))]
    assert len({p.chunk.id for p in res.passages}) == len(res.passages), "nothing already given is added again"
    assert [s["stage"] for s in res.spans] == ["embed", "search", "rerank", "llm", "tool", "llm-2", "cite"]
    assert llm.messages[1] == build_messages(res.question, res.passages, SYSTEM_PROMPT)


def test_the_lookup_never_adds_a_passage_already_given():
    rag, _ = _agent([f"LOOKUP: {PROBES}", GOOD], k_final=4)
    res = rag.answer("How often does the kubelet run the fixture liveness probe?")
    given = [p.chunk.id for p in res.passages if p.chunk.id not in res.lookup_ids]
    assert not set(given) & set(res.lookup_ids) and len(res.lookup_ids) <= MAX_LOOKUP_PASSAGES


def test_a_citation_to_a_looked_up_passage_passes_the_check():
    claim = "The kubelet runs the fixture liveness probe every 7 seconds"
    rag, _ = _agent([f"LOOKUP: {PROBES}", _cite("every 7 seconds", claim)], k_final=2)
    res = rag.answer("Which Service type does the fixture cluster use by default?")
    cited = {cid for c in res.report.claims for cid, _ in c.cited}
    assert cited and cited <= set(res.lookup_ids) and res.report.ok, res.report.problems


# ---------- the cap and the fallback ----------


@pytest.mark.parametrize("first, reason", [
    ("CLARIFY: Tell me more.", "NOT_A_QUESTION"),
    ("LOOKUP: tasks/no-such-page", "UNKNOWN_PAGE"),
    ("CLARIFY:", "EMPTY_CLARIFY"),
])
def test_a_malformed_action_falls_back_to_n11s_call_on_the_same_passages(first, reason):
    rag, llm = _agent([first, GOOD])
    res = rag.answer("Which Service type does the fixture cluster use by default?")
    assert res.action == "fallback" and res.fallback_reason == reason and res.n_llm_calls == 2
    assert llm.messages[1] == build_messages(res.question, res.passages, SYSTEM_PROMPT)
    assert res.user_reply is None and res.lookup_ids == []


def test_the_fallback_is_n11s_answer():
    q = "Which Service type does the fixture cluster use by default?"
    plain = TextRAG(_retriever(), ExtractiveFakeLLM()).answer(q)
    rag, _ = _agent(["CLARIFY: no question mark", ExtractiveFakeLLM().complete])
    res = rag.answer(q)
    assert res.answer == plain.answer and [p.chunk.id for p in res.passages] == [p.chunk.id for p in plain.passages]


def test_a_second_action_is_never_taken_and_is_scored_as_written():
    rag, llm = _agent(["CLARIFY: Which one?", "CLARIFY: And which version?"])
    res = rag.answer("Which type is the default?")
    assert res.n_llm_calls == 2 == MAX_LLM_CALLS and res.n_actions == 1 and res.second_action is True
    assert len(llm.messages) == 2 and not res.report.ok


def test_no_turn_makes_more_than_two_calls_or_one_action():
    """Every reply sequence the fake can give: the caps hold whatever the model writes."""
    firsts = [GOOD, "CLARIFY: Which?", "CLARIFY: bad", f"LOOKUP: {PROBES}", "LOOKUP: tasks/none", "CLARIFY:"]
    seconds = [GOOD, "CLARIFY: Again?", f"LOOKUP: {PROBES}", ""]
    for a in firsts:
        for b in seconds:
            rag, llm = _agent([a, b, "THIRD CALL"])
            res = rag.answer("Which type is the default?")
            assert res.n_llm_calls == len(llm.messages) <= MAX_LLM_CALLS and res.n_actions <= agent.MAX_ACTIONS
            assert "THIRD CALL" not in res.answer


def test_an_llm_error_on_the_first_call_stops_the_turn():
    rag, llm = _agent([LLMError("engine down")])
    res = rag.answer("Which type is the default?")
    assert res.error == "engine down" and res.answer == "" and res.n_llm_calls == 1 and len(llm.messages) == 1
    assert any(p.code == "LLM_ERROR" for p in res.report.problems)


def test_an_llm_error_on_the_second_call_is_the_turns_error():
    rag, _ = _agent(["CLARIFY: Which one?", LLMError("timed out")])
    res = rag.answer("Which type is the default?")
    assert res.error == "timed out" and res.answer == "" and res.action == "clarify" and res.n_llm_calls == 2


def test_the_turn_records_its_time_and_every_calls_logprobs():
    llm = SequenceFakeLLM(["CLARIFY: Which one?", GOOD], logprobs=[[-0.1, -0.2], [-0.3]])
    res = AgentRAG(TextRAG(_retriever(), llm), ScriptedUser()).answer("Which type is the default?")
    assert res.turn_ms > 0 and res.logprobs == [-0.1, -0.2, -0.3] and res.logprobs_asked


# ---------- the rule-based fake (the notebook's stand-in engine) ----------


def test_the_agent_fake_is_n11s_extractive_fake_on_n11s_prompt():
    r = _retriever()
    for q in ("Which Service type does the fixture cluster use by default?", "How often does the kubelet probe?"):
        passages = r.retrieve(q)
        msgs = build_messages(q, passages)
        assert AgentFakeLLM().complete(msgs) == ExtractiveFakeLLM().complete(msgs)


def test_the_agent_fake_clarifies_a_vague_question_and_looks_up_a_named_page():
    r = _retriever()
    vague = "Which one is default?"
    assert AgentFakeLLM().complete(build_messages(vague, r.retrieve(vague), AGENT_PROMPT)).startswith("CLARIFY: ")
    named = f"On the page {PROBES}, how long is the timeout?"
    passages = [p for p in r.retrieve(named) if not p.chunk.id.startswith(PROBES)]
    assert AgentFakeLLM().complete(build_messages(named, passages, AGENT_PROMPT)) == f"LOOKUP: {PROBES}"


# ---------- mutation pass 1 findings: the caps' values, the page rule, the exclusion, the retrieval on the reply ----------


def test_the_caps_are_the_specs_numbers():
    assert agent.CAPS == {"max_actions": 1, "max_llm_calls": 2, "max_clarify_words": 30, "max_lookup_passages": 3}
    assert (agent.MAX_ACTIONS, MAX_LLM_CALLS, MAX_CLARIFY_WORDS, MAX_LOOKUP_PASSAGES) == (1, 2, 30, 3)


@pytest.mark.parametrize("given", ["reference/glossary/pod", "concepts/../tasks/x", "../concepts/x", "concepts/./x",
                                   "api/concepts/x", "concepts//x"])
def test_page_key_refuses_a_path_outside_the_sections_or_with_dots(given):
    assert page_key(given) is None


def test_the_lookup_tool_skips_what_was_already_given_and_returns_at_most_three():
    idx, pods = PageIndex(chunk_corpus(FIXTURE)), "concepts/workloads/pods/pod-basics"
    assert len(idx.resolve(pods)) > MAX_LOOKUP_PASSAGES, "the fixture page has more chunks than the cap"
    every = agent.lookup(idx, pods, "fixture Pod restart and termination", OverlapReranker(), set())
    assert len(every) == MAX_LOOKUP_PASSAGES
    skip = agent.lookup(idx, pods, "fixture Pod restart and termination", OverlapReranker(), {every[0].id})
    assert every[0].id not in {c.id for c in skip} and len(skip) == MAX_LOOKUP_PASSAGES


def test_a_clarification_retrieves_again_on_the_question_and_the_reply():
    user = ScriptedUser({"Which type is the default?": "I mean the type of a Service."})
    rag, _ = _agent(["CLARIFY: Which one?", GOOD], user)
    queries = []
    search = rag.rag.retriever.search
    rag.rag.retriever.search = lambda q, spans=None: (queries.append(q), search(q, spans))[1]
    rag.answer("Which type is the default?")
    assert queries == ["Which type is the default?", "Which type is the default? I mean the type of a Service."]


@pytest.mark.parametrize("first", ["CLARIFY: Tell me more.", "LOOKUP: tasks/no-such-page"])
def test_a_fallback_takes_no_action(first):
    rag, _ = _agent([first, GOOD])
    res = rag.answer("Which Service type does the fixture cluster use by default?")
    assert res.action == "fallback" and res.n_actions == 0


# ---------- the pre-run review of d7b68d4 ----------


@pytest.mark.parametrize("text, kind", [("clarify: Which one do you mean?", "clarify"), ("Lookup: tasks/a/b", "lookup")])
def test_the_action_words_are_read_in_any_case(text, kind):
    assert parse_action(text).kind == kind


def test_the_caps_drive_the_step(monkeypatch):
    """With no action allowed, an action line goes to N1.1's call (reason CAP); with one call allowed, nothing follows
    the first and the action line is scored as written."""
    monkeypatch.setattr(agent, "MAX_ACTIONS", 0)
    rag, llm = _agent(["CLARIFY: Which one?", GOOD])
    res = rag.answer("Which type is the default?")
    assert res.action == "fallback" and res.fallback_reason == "CAP" and res.n_actions == 0 and res.n_llm_calls == 2
    monkeypatch.setattr(agent, "MAX_ACTIONS", 1)
    monkeypatch.setattr(agent, "MAX_LLM_CALLS", 1)
    rag, llm = _agent(["CLARIFY: Which one?", GOOD])
    res = rag.answer("Which type is the default?")
    assert res.n_llm_calls == 1 == len(llm.messages) and res.answer == "CLARIFY: Which one?" and not res.report.ok
