"""The agent step v2 (N4.2, D-33): a router call decides; N1.1's answer call answers.

A separate, short LLM call (`ROUTER_PROMPT`, `router-v1`) sees N1.1's passages and the question and returns JSON held to
`ROUTER_SCHEMA` by vLLM's structured outputs (`ROUTER_REQUEST`): `action` in answer, clarify or lookup, with the
clarifying `question` or the `page`. Then the answer call runs with N1.1's system prompt:
- on `answer`, and on any fallback, it is N1.1's request on the same passages, byte for byte, so a turn without an action
  cannot drift from the no-step answer (N4.1's failure);
- after a clarification, retrieval runs again on the question and the reply and the call is
  `vrag.agent.build_clarified_messages` (N1.1's system prompt);
- after a lookup, the page's best chunks not already given are appended as the next labels (`vrag.agent.lookup`).

A reply that is not JSON or not the schema is `ROUTER_JSON`; a clarifying question or page that breaks N4.1's rules gets
N4.1's reason; an unknown page is `UNKNOWN_PAGE`; an action beyond the caps is `CAP`. Each falls back to N1.1's call.
The caps drive the logic: at most `MAX_ACTIONS` (1) action and `MAX_LLM_CALLS` (2) calls (the router and the answer).
Spans: embed, search, rerank, route, then clarify (with the -2 retrieval spans) or tool, then llm and cite.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass

from vrag import agent
from vrag.agent import (
    Action,
    AgentAnswer,
    PageIndex,
    ScriptedUser,
    build_clarified_messages,
    lookup,
    page_key,
)
from vrag.cite import Problem, check_citations
from vrag.llm import FAKE_LABEL, SYSTEM_PROMPT, LLMError, build_messages
from vrag.retrieve import Passage
from vrag.text import content_tokens
from vrag.trace import span

ROUTER_PROMPT_ID = "router-v1"
ROUTER_PROMPT = (
    "You decide the next step of an assistant that answers questions about the Kubernetes documentation from the "
    "passages provided. Do not answer the question.\n"
    "Reply with JSON only, with the keys action, question and page:\n"
    '- action "clarify": the question can mean two or more different things in these passages, with different '
    'answers. Put one short question that asks which one the user means in "question".\n'
    '- action "lookup": the user names a documentation page by its path (for example '
    "concepts/workloads/pods/pod-lifecycle) and no passage comes from that page. Put that page path in \"page\".\n"
    '- action "answer": otherwise.\n'
    "Leave the keys you do not use as empty strings."
)
ROUTER_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["answer", "clarify", "lookup"]},
        "question": {"type": "string", "maxLength": 300},
        "page": {"type": "string", "maxLength": 200},
    },
    "required": ["action", "question", "page"],
    "additionalProperties": False,
}
ROUTER_REQUEST = {"structured_outputs": {"json": ROUTER_SCHEMA}}  # vLLM v0.34.0 chat completions (D-33)
ROUTER_MAX_TOKENS = 96

MAX_ACTIONS = 1    # one clarifying question or one lookup per turn
MAX_LLM_CALLS = 2  # the router call and the answer call
CAPS = {"max_actions": MAX_ACTIONS, "max_llm_calls": MAX_LLM_CALLS, "max_clarify_words": agent.MAX_CLARIFY_WORDS,
        "max_lookup_passages": agent.MAX_LOOKUP_PASSAGES}
FALLBACK_REASONS = (*agent.FALLBACK_REASONS, "ROUTER_JSON")
ACTIONS = agent.ACTIONS


def schema_sha256() -> str:
    return hashlib.sha256(json.dumps(ROUTER_SCHEMA, sort_keys=True).encode()).hexdigest()


def router_prompt_sha256() -> str:
    return hashlib.sha256(ROUTER_PROMPT.encode()).hexdigest()


def build_router_messages(question: str, passages) -> list[dict]:
    """N1.1's passage block and the question, ending "Decision:", under the router's system prompt."""
    user = build_messages(question, passages)[1]["content"].removesuffix("Answer:") + "Decision:"
    return [{"role": "system", "content": ROUTER_PROMPT}, {"role": "user", "content": user}]


def parse_router(text: str) -> Action:
    """The router's decision. Not JSON, or not exactly the schema: `ROUTER_JSON`. A clarifying question or page is held
    to N4.1's rules (`vrag.agent.parse_action`)."""
    try:
        d = json.loads((text or "").strip())
    except ValueError:
        return Action("malformed", "", "ROUTER_JSON")
    props = ROUTER_SCHEMA["properties"]
    if not isinstance(d, dict) or set(d) != set(props) or not all(isinstance(d[k], str) for k in props) \
            or d["action"] not in props["action"]["enum"]:
        return Action("malformed", "", "ROUTER_JSON")
    if d["action"] == "answer":
        return Action("answer", "")
    if d["action"] == "clarify":
        a = agent.parse_action(f"CLARIFY: {d['question']}")  # N4.1's rules: empty, long, not a question, labels, lines
        return a if a.kind == "malformed" else Action("clarify", a.arg)
    page = d["page"].strip()
    if not page:
        return Action("malformed", page, "EMPTY_PAGE")
    if "\n" in page:
        return Action("malformed", page, "MULTI_LINE")
    return Action("lookup", page)


def router_action(text: str) -> str | None:
    """The action the router's reply names when it is the schema, whatever its other fields; None otherwise."""
    a = parse_router(text)
    if a.reason == "ROUTER_JSON":
        return None
    return json.loads(text)["action"]


def _usage(u) -> dict | None:
    """The engine's usage block, as {prompt_tokens, completion_tokens} integers; None when it gave none."""
    if not isinstance(u, dict):
        return None
    keys = ("prompt_tokens", "completion_tokens")
    if not all(isinstance(u.get(k), int) and not isinstance(u.get(k), bool) for k in keys):
        return None
    return {k: u[k] for k in keys}


@dataclass
class RouterAnswer(AgentAnswer):
    router_reply: str | None = None   # the router's reply as written
    router_action: str | None = None  # its parsed action (answer, clarify, lookup) or None when it did not parse
    router_usage: dict | None = None  # the router call's prompt and completion tokens, when the engine reports them
    router_finish_reason: str | None = None
    router_ms: float | None = None    # the route span's time


class RouterAgentRAG:
    """The router step around N1.1's pipeline (`rag`: a TextRAG). `router`: the client for the router call (its own
    max_tokens and structured outputs); `user` answers clarifying questions."""

    def __init__(self, rag, router, user=None):
        self.rag, self.router = rag, router
        self.user = user if user is not None else ScriptedUser()
        self.pages = PageIndex(rag.retriever.chunks)

    @staticmethod
    def _logs(llm, logs: list) -> None:
        if getattr(llm, "logprobs", False):
            logs.extend(getattr(llm, "last_logprobs", None) or [])

    def answer(self, question: str, trace_id: str = "t0", stream: bool = False, listener=None) -> RouterAnswer:
        if listener is not None:
            raise ValueError("per-sentence speaking is not built for the agent step (after-check-pass only, D-20)")
        t0 = time.perf_counter()
        retriever, llm = self.rag.retriever, self.rag.llm
        spans: list[dict] = []
        passages, search_ids = retriever.search(question, spans=spans)
        out = RouterAnswer(question, "", passages, search_ids, None, first_search_ids=list(search_ids))
        logs: list[float] = []
        asked = bool(getattr(llm, "logprobs", False) or getattr(self.router, "logprobs", False))
        check_q, text, error, ttft = question, "", None, None
        try:
            with span(spans, "route") as route:
                out.n_llm_calls = 1
                reply = self.router.complete(build_router_messages(question, passages))
            out.router_ms = route["dur_ms"]
            out.router_usage = _usage(getattr(self.router, "last_usage", None))
            out.router_finish_reason = getattr(self.router, "last_finish_reason", None)
            self._logs(self.router, logs)
            out.router_reply = reply
            action = parse_router(reply)
            out.router_action = router_action(reply)
            if action.kind in ("clarify", "lookup") and (out.n_actions >= MAX_ACTIONS or out.n_llm_calls >= MAX_LLM_CALLS):
                action = Action("malformed", action.arg, "CAP")
            msgs = build_messages(question, passages, SYSTEM_PROMPT)  # N1.1's request: answer and every fallback
            if action.kind == "clarify":
                out.action, out.action_arg, out.clarify_question, out.n_actions = "clarify", action.arg, action.arg, 1
                with span(spans, "clarify"):
                    r = (self.user.reply(question, action.arg, spans) or "").strip()
                out.user_reply, out.user_simulated = r, bool(getattr(self.user, "simulated", False))
                check_q = f"{question} {r}"
                more: list[dict] = []
                passages, search_ids = retriever.search(check_q, spans=more)
                for s in more:
                    s["stage"] += "-2"
                spans.extend(more)
                msgs = build_clarified_messages(question, action.arg, r, passages)
            elif action.kind == "lookup":
                with span(spans, "tool") as rec:
                    found = lookup(self.pages, action.arg, question, retriever.reranker, {p.chunk.id for p in passages})
                    rec["page"] = page_key(action.arg)
                if found is None:
                    spans.pop()  # an unknown page is a fallback, not a tool call
                    action = Action("malformed", action.arg, "UNKNOWN_PAGE")
                else:
                    out.action, out.action_arg, out.lookup_page, out.n_actions = "lookup", action.arg, page_key(action.arg), 1
                    out.lookup_ids = [c.id for c in found]
                    base = len(passages)
                    passages = [*passages, *(Passage(f"P{base + n}", c, 0.0) for n, c in enumerate(found, 1))]
                    msgs = build_messages(question, passages, SYSTEM_PROMPT)
            if action.kind == "malformed":
                out.action, out.action_arg, out.fallback_reason = "fallback", action.arg, action.reason
            if out.n_llm_calls < MAX_LLM_CALLS:
                with span(spans, "llm") as rec:
                    out.n_llm_calls += 1
                    if stream:
                        text = llm.complete_stream(msgs)
                        rec["ttft_ms"] = ttft = getattr(llm, "last_ttft_ms", None)
                    else:
                        text = llm.complete(msgs)
                self._logs(llm, logs)
                out.second_action = agent.parse_action(text).kind != "answer"
                out.finish_reason = getattr(llm, "last_finish_reason", None)
        except LLMError as exc:  # recorded as a failed turn, never dropped (the run then fails its step; D-13)
            text, error = "", str(exc)
        with span(spans, "cite"):
            report = check_citations(text, {p.label: (p.chunk.id, p.chunk.display_text) for p in passages},
                                     self.rag.known_ids, question=check_q)
        if error:
            report.problems.append(Problem("LLM_ERROR", error))
            out.finish_reason = None
        for s in spans:
            s["trace_id"] = trace_id
        out.answer, out.passages, out.search_ids, out.report, out.spans, out.error = \
            text, passages, search_ids, report, spans, error
        out.search_chunks = [retriever.by_id[i] for i in search_ids]
        out.logprobs, out.logprobs_asked = (logs if asked and not error else None), asked
        out.ttft_ms = ttft
        out.rerank_scores = getattr(retriever, "last_rerank_scores", None)
        out.turn_ms = round((time.perf_counter() - t0) * 1000, 3)
        return out


_PAGE_IN_TEXT = re.compile(r"\b(?:concepts|tasks|tutorials)/[A-Za-z0-9_./-]*[A-Za-z0-9_-]")


class RouterFakeLLM:
    """Deterministic stand-in router (tests and the notebook's fake vLLM): a question naming a page none of the passages
    comes from gets `lookup`; a question with at most four content words gets `clarify`; otherwise `answer`."""

    label = FAKE_LABEL
    last_finish_reason = "stop"

    def complete(self, messages: list[dict]) -> str:
        user = messages[-1]["content"]
        question = user.rsplit("Question:", 1)[1].split("\n", 1)[0].strip()
        decision = {"action": "answer", "question": "", "page": ""}
        m = _PAGE_IN_TEXT.search(question)
        if m:
            page = page_key(m.group(0))
            sources = re.findall(r"^\[P\d+\] \(source: ([^)#\n]*)", user, re.MULTILINE)
            if page and not any(page_key(s) == page for s in sources):
                decision = {"action": "lookup", "question": "", "page": page}
        elif len(content_tokens(question)) <= 4:
            decision = {"action": "clarify", "question": "Which one do you mean?", "page": ""}
        return json.dumps(decision)
