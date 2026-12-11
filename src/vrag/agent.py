"""The agent step (N4.1, D-30): one clarifying question or one document lookup per turn, bounded, with N1.1's call as
the fallback.

One LLM call with the actions in the prompt (`AGENT_PROMPT`, N1.1's prompt plus `AGENT_RULES`). A reply that is exactly
one `CLARIFY: <question>` or `LOOKUP: <page path>` line is an action; anything else is an answer and is checked as one.
The caps: at most `MAX_ACTIONS` (1) action and `MAX_LLM_CALLS` (2) LLM calls per turn. The second call always uses
N1.1's plain prompt, which offers no action, so a second action cannot be taken; a second reply that is itself an
action line is scored as written (it fails the citation check) and marked `second_action`. An action that does not
parse, or a lookup of a page the corpus does not have, is never executed: the turn answers with N1.1's call on the same
passages (`action: fallback`, with `fallback_reason`).

Clarify: the user's reply comes from `user.reply(question, clarifying, spans)`; retrieval runs again on the question
and the reply together, and the second call sees the new passages, the question, the clarifying question and the reply.
Lookup: the page's chunks, ranked by the run's reranker for the question, the best `MAX_LOOKUP_PASSAGES` (3) not
already given, appended as the next labels.

Spans: N1.1's for the first pass (embed, search, rerank, llm), then `tool` or `clarify`, then the second pass with the
suffix `-2`, then `cite`. `turn_ms` is the whole step on one perf_counter clock.
"""
from __future__ import annotations

import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from vrag.cite import Problem, check_citations
from vrag.corpus import SECTIONS
from vrag.ingest import DOCS_URL, Chunk
from vrag.llm import FAKE_LABEL, SYSTEM_PROMPT, ExtractiveFakeLLM, LLMError, build_messages
from vrag.rag import RagAnswer, TextRAG
from vrag.retrieve import OverlapReranker, Passage
from vrag.text import content_tokens
from vrag.trace import span

AGENT_PROMPT_ID = "agent-v1"
AGENT_RULES = (
    "Before answering, you may take one action instead:\n"
    "- If the question can mean two or more different things in these passages, with different answers, do not "
    "answer. Reply with exactly one line: CLARIFY: followed by one short question that asks which one the user means.\n"
    "- If the user names a documentation page by its path (for example concepts/workloads/pods/pod-lifecycle) and no "
    "passage comes from that page, reply with exactly one line: LOOKUP: followed by that page path.\n"
    "- Otherwise answer as the rules above say."
)
AGENT_PROMPT = SYSTEM_PROMPT + "\n" + AGENT_RULES

MAX_ACTIONS = 1           # one clarifying question or one lookup per turn
MAX_LLM_CALLS = 2         # the action call and the answer call; the second never offers an action
MAX_CLARIFY_WORDS = 30    # a clarifying question longer than this is not executed
MAX_LOOKUP_PASSAGES = 3   # passages a lookup may add
CAPS = {"max_actions": MAX_ACTIONS, "max_llm_calls": MAX_LLM_CALLS, "max_clarify_words": MAX_CLARIFY_WORDS,
        "max_lookup_passages": MAX_LOOKUP_PASSAGES}
NO_CLARIFY_REPLY = "Please answer the question as I asked it."  # the scripted user's reply to an unexpected question
ACTIONS = ("answer", "clarify", "lookup", "fallback")
FALLBACK_REASONS = ("EMPTY_CLARIFY", "LONG_CLARIFY", "NOT_A_QUESTION", "CITES_IN_ACTION", "MULTI_LINE", "EMPTY_PAGE",
                    "UNKNOWN_PAGE", "CAP")
_ACTION = re.compile(r"^(CLARIFY|LOOKUP):", re.IGNORECASE)
_LABEL = re.compile(r"\[P\d+\]")


@dataclass(frozen=True)
class Action:
    kind: str          # "answer", "clarify", "lookup" or "malformed"
    arg: str           # the answer text, the clarifying question or the page id
    reason: str | None = None  # why a malformed action is not executed (FALLBACK_REASONS)


def parse_action(text: str) -> Action:
    """The reply's action. Only a reply whose first line starts `CLARIFY:` or `LOOKUP:` is an action."""
    stripped = (text or "").strip()
    first = stripped.split("\n", 1)[0].strip()
    m = _ACTION.match(first)
    if not m:
        return Action("answer", stripped)
    kind = m.group(1).lower()
    arg = first[m.end():].strip()
    if "\n" in stripped:
        return Action("malformed", arg, "MULTI_LINE")
    if kind == "clarify":
        if not arg:
            return Action("malformed", arg, "EMPTY_CLARIFY")
        if len(arg.split()) > MAX_CLARIFY_WORDS:
            return Action("malformed", arg, "LONG_CLARIFY")
        if _LABEL.search(arg):
            return Action("malformed", arg, "CITES_IN_ACTION")
        if not arg.endswith("?"):
            return Action("malformed", arg, "NOT_A_QUESTION")
        return Action("clarify", arg)
    if not arg:
        return Action("malformed", arg, "EMPTY_PAGE")
    return Action("lookup", arg)


def page_key(text: str) -> str | None:
    """A page id as the corpus keys it (`tasks/x/y`), from a path, a `.md` file, `/docs/...` or a kubernetes.io URL;
    None when it is not a safe page path under the corpus's sections."""
    s = (text or "").strip().strip("`'\"<>").split("#", 1)[0].split("?", 1)[0]
    for prefix in (DOCS_URL, DOCS_URL.replace("https://", "http://"), "kubernetes.io/docs/", "/docs/", "docs/"):
        s = s.removeprefix(prefix)
    s = s.strip("/").removesuffix(".md").removesuffix("/_index").strip("/")
    parts = s.split("/")
    if len(parts) < 2 or parts[0] not in SECTIONS or any(p in ("", ".", "..") for p in parts):
        return None
    if not re.fullmatch(r"[A-Za-z0-9_./-]+", s):
        return None
    return s


class PageIndex:
    """The corpus's chunks by page."""

    def __init__(self, chunks: Sequence[Chunk]):
        self.pages: dict[str, list[Chunk]] = {}
        for c in chunks:
            key = page_key(c.source_path)
            if key:
                self.pages.setdefault(key, []).append(c)

    def resolve(self, page: str) -> list[Chunk] | None:
        key = page_key(page)
        return list(self.pages[key]) if key in self.pages else None


def lookup(index: PageIndex, page: str, question: str, reranker, exclude: set[str],
           k: int = MAX_LOOKUP_PASSAGES) -> list[Chunk] | None:
    """The tool: the page's chunks ranked by the reranker for the question (ties in page order), the best k not
    already given; None for an unknown page."""
    chunks = index.resolve(page)
    if chunks is None:
        return None
    pool = [c for c in chunks if c.id not in exclude]
    if not pool:
        return []
    scores = (reranker or OverlapReranker()).rerank(question, [c.display_text for c in pool])
    order = sorted(range(len(pool)), key=lambda n: (-float(scores[n]), n))
    return [pool[n] for n in order[:k]]


class ScriptedUser:
    """The measured run's user (simulated): a trigger-set question has its own reply; any other gets NO_CLARIFY_REPLY.
    `replies` maps a question's text to its reply. `asked` records every (question, clarifying question)."""

    simulated = True

    def __init__(self, replies: Mapping[str, str] | None = None):
        self.replies = dict(replies or {})
        self.asked: list[tuple[str, str]] = []

    def reply(self, question: str, clarifying: str, spans: list[dict] | None = None) -> str:
        self.asked.append((question, clarifying))
        return self.replies.get(question, NO_CLARIFY_REPLY)


def build_clarified_messages(question: str, clarifying: str, reply: str, passages: Sequence[Passage]) -> list[dict]:
    """The second call after a clarification: N1.1's plain prompt (no action offered), the new passages, the question,
    the clarifying question and the user's reply."""
    blocks = [f"[{p.label}] (source: {p.chunk.id})\n{p.chunk.display_text}" for p in passages]
    user = ("Passages:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}\nYou asked: {clarifying}\n"
            f"The user replied: {reply}\nAnswer:")
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


@dataclass
class AgentAnswer(RagAnswer):
    action: str = "answer"
    action_arg: str | None = None
    fallback_reason: str | None = None
    first_reply: str | None = None       # the action line as the model wrote it (None when it answered at once)
    clarify_question: str | None = None
    user_reply: str | None = None
    user_simulated: bool | None = None
    lookup_page: str | None = None
    lookup_ids: list[str] = field(default_factory=list)
    first_search_ids: list[str] = field(default_factory=list)
    n_llm_calls: int = 0
    n_actions: int = 0
    second_action: bool = False
    turn_ms: float = 0.0


class AgentRAG:
    """The step around N1.1's pipeline (`rag`: a TextRAG). `user` answers clarifying questions."""

    def __init__(self, rag: TextRAG, user=None):
        self.rag, self.user = rag, user if user is not None else ScriptedUser()
        self.pages = PageIndex(rag.retriever.chunks)

    def _call(self, messages: list[dict], stream: bool, logs: list, rec: dict) -> str:
        llm = self.rag.llm
        if stream:
            text = llm.complete_stream(messages)
            rec["ttft_ms"] = getattr(llm, "last_ttft_ms", None)
        else:
            text = llm.complete(messages)
        if getattr(llm, "logprobs", False):
            logs.extend(getattr(llm, "last_logprobs", None) or [])
        return text

    def answer(self, question: str, trace_id: str = "t0", stream: bool = False, listener=None) -> AgentAnswer:
        if listener is not None:
            raise ValueError("per-sentence speaking is not built for the agent step (after-check-pass only, D-20)")
        t0 = time.perf_counter()
        retriever, llm = self.rag.retriever, self.rag.llm
        spans: list[dict] = []
        passages, search_ids = retriever.search(question, spans=spans)
        first_search_ids = list(search_ids)
        out = AgentAnswer(question, "", passages, search_ids, None, first_search_ids=first_search_ids)
        logs: list[float] = []
        asked = bool(getattr(llm, "logprobs", False))
        check_q = question
        text, error, ttft = "", None, None
        try:
            with span(spans, "llm") as rec:
                out.n_llm_calls = 1
                first = self._call(build_messages(question, passages, AGENT_PROMPT), stream, logs, rec)
                ttft = rec.get("ttft_ms") if stream else None
            action = parse_action(first)
            if action.kind in ("clarify", "lookup") and (out.n_actions >= MAX_ACTIONS or out.n_llm_calls >= MAX_LLM_CALLS):
                action = Action("malformed", action.arg, "CAP")  # the caps decide: no action beyond them
            if action.kind == "answer" or out.n_llm_calls >= MAX_LLM_CALLS:
                text = first  # nothing may follow the last allowed call: the reply is scored as written
            else:
                out.first_reply = first.strip()
                out.n_actions = 1 if action.kind in ("clarify", "lookup") else 0
                second_msgs = None
                if action.kind == "clarify":
                    out.action, out.action_arg, out.clarify_question = "clarify", action.arg, action.arg
                    with span(spans, "clarify"):
                        reply = (self.user.reply(question, action.arg, spans) or "").strip()
                    out.user_reply, out.user_simulated = reply, bool(getattr(self.user, "simulated", False))
                    check_q = f"{question} {reply}"
                    more: list[dict] = []
                    passages, search_ids = retriever.search(check_q, spans=more)
                    for s in more:
                        s["stage"] += "-2"
                    spans.extend(more)
                    second_msgs = build_clarified_messages(question, action.arg, reply, passages)
                elif action.kind == "lookup":
                    with span(spans, "tool") as rec:
                        found = lookup(self.pages, action.arg, question, retriever.reranker,
                                       {p.chunk.id for p in passages})
                        rec["page"] = page_key(action.arg)
                    if found is None:
                        spans.pop()  # an unknown page is a fallback, not a tool call
                        action = Action("malformed", action.arg, "UNKNOWN_PAGE")
                        out.n_actions = 0
                    else:
                        out.action, out.action_arg, out.lookup_page = "lookup", action.arg, page_key(action.arg)
                        out.lookup_ids = [c.id for c in found]
                        base = len(passages)
                        passages = [*passages, *(Passage(f"P{base + n}", c, 0.0) for n, c in enumerate(found, 1))]
                        second_msgs = build_messages(question, passages, SYSTEM_PROMPT)
                if action.kind == "malformed":
                    out.action, out.action_arg, out.fallback_reason = "fallback", action.arg, action.reason
                    second_msgs = build_messages(question, passages, SYSTEM_PROMPT)
                with span(spans, "llm-2") as rec:
                    out.n_llm_calls = 2
                    text = self._call(second_msgs, stream, logs, rec)
                out.second_action = parse_action(text).kind != "answer"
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


# ---------- the voice loop (built and tested with fakes, not measured: OD-8) ----------


class VoiceUser:
    """The user on a voice turn: TTS says the clarifying question at once (span `tts-clarify`, it cites nothing, so the
    after-check rule does not apply to it), the reply is said (`say`: text to audio; Piper in a measured run, the
    simulated text audio in tests) and transcribed by ASR (span `asr-reply`). The reply is what ASR heard."""

    def __init__(self, script, tts, asr, say: Callable[[str], object]):
        self.script, self.tts, self.asr, self.say = script, tts, asr, say
        self.simulated = bool(getattr(script, "simulated", False))
        self.first_audio_at: float | None = None
        self.spoken: str | None = None
        self.audio = None

    def reply(self, question: str, clarifying: str, spans: list[dict] | None = None) -> str:
        from vrag.audio import concat

        chunks = []
        with span(spans, "tts-clarify") as rec:
            t = time.perf_counter()
            rec["ttfa_ms"] = None
            for chunk in self.tts.stream(clarifying):
                if self.first_audio_at is None:
                    self.first_audio_at = time.perf_counter()
                    rec["ttfa_ms"] = round((self.first_audio_at - t) * 1000, 3)
                chunks.append(chunk)
        self.spoken, self.audio = clarifying, concat(chunks) if chunks else None
        text = self.script.reply(question, clarifying)
        with span(spans, "asr-reply"):
            heard = (self.asr.transcribe(self.say(text)) or "").strip()
        return heard


@dataclass
class AgentVoiceTurn:
    voice: object                        # the VoiceAnswer (its `rag` is the AgentAnswer)
    clarify_spoken: str | None = None
    clarify_audio: object | None = None
    voice_to_first_audio_ms: float | None = None  # to the first sound of the turn: the clarifying question, if asked
    voice_to_answer_ms: float | None = None       # to the first sound of the answer (N2.1's voice-to-voice)


class AgentVoice:
    """ASR, the step, TTS: N2.1's loop (vrag.voice.VoiceRAG, after-check-pass, D-20) with the step as its pipeline."""

    def __init__(self, asr, rag: TextRAG, tts, script, say: Callable[[str], object]):
        from vrag.voice import VoiceRAG

        self.asr, self.tts, self.script, self.say = asr, tts, script, say
        self.agent = AgentRAG(rag)
        self.voice = VoiceRAG(asr, self.agent, tts)

    def turn(self, audio, trace_id: str = "t0") -> AgentVoiceTurn:
        user = VoiceUser(self.script, self.tts, self.asr, self.say)
        self.agent.user = user
        t0 = time.perf_counter()
        va = self.voice.turn(audio, trace_id)
        out = AgentVoiceTurn(va, user.spoken, user.audio, voice_to_answer_ms=va.voice_to_voice_ms)
        if user.first_audio_at is not None:
            out.voice_to_first_audio_ms = round((user.first_audio_at - t0) * 1000, 3)
        else:
            out.voice_to_first_audio_ms = va.voice_to_voice_ms
        return out


# ---------- test doubles ----------


class SequenceFakeLLM:
    """Returns `replies` in order, one per call: a string, a callable on the messages, or an exception to raise.
    `messages` records every call's messages; `logprobs` (per call) are reported as the engine's."""

    label = FAKE_LABEL
    last_finish_reason = "stop"

    def __init__(self, replies: Sequence, logprobs: Sequence[Sequence[float]] | None = None):
        self.replies = list(replies)
        self.messages: list[list[dict]] = []
        self.per_call_logprobs = list(logprobs) if logprobs is not None else None
        self.logprobs = logprobs is not None
        self.last_logprobs: list[float] | None = None

    def complete(self, messages: list[dict]) -> str:
        n = len(self.messages)
        self.messages.append(messages)
        reply = self.replies[n] if n < len(self.replies) else ""
        if isinstance(reply, BaseException):
            raise reply
        if self.per_call_logprobs is not None:
            self.last_logprobs = list(self.per_call_logprobs[n]) if n < len(self.per_call_logprobs) else []
        return reply(messages) if callable(reply) else reply

    def complete_stream(self, messages: list[dict], on_piece=None) -> str:
        self.last_ttft_ms = 0.0
        return self.complete(messages)


_PAGE_IN_TEXT = re.compile(r"\b(?:" + "|".join(SECTIONS) + r")/[A-Za-z0-9_./-]*[A-Za-z0-9_-]")


class AgentFakeLLM:
    """Deterministic stand-in engine for the step (tests and the notebook's fake vLLM). On N1.1's prompt it is
    ExtractiveFakeLLM exactly. On the agent prompt: a question naming a page none of the passages comes from gets
    `LOOKUP: <page>`; a question with at most four content words gets a clarifying question; otherwise the extractive
    answer. On the clarified prompt it answers the question and the reply together."""

    label = FAKE_LABEL
    last_finish_reason = "stop"

    def complete(self, messages: list[dict]) -> str:
        system, user = messages[0]["content"], messages[-1]["content"]
        if "\nThe user replied: " in user and "\nYou asked: " in user:
            head, tail = user.rsplit("\nQuestion: ", 1)
            question = tail.split("\nYou asked: ", 1)[0]
            reply = tail.split("\nThe user replied: ", 1)[1].split("\nAnswer:", 1)[0]
            user = f"{head}\nQuestion: {question} {reply}\nAnswer:"
            return ExtractiveFakeLLM().complete([messages[0], {"role": "user", "content": user}])
        if system == AGENT_PROMPT:
            question = user.rsplit("Question:", 1)[1].split("\n", 1)[0].strip()
            m = _PAGE_IN_TEXT.search(question)
            if m:
                page = page_key(m.group(0))
                sources = re.findall(r"^\[P\d+\] \(source: ([^)#\n]*)", user, re.MULTILINE)
                if page and not any(page_key(s) == page for s in sources):
                    return f"LOOKUP: {page}"
            elif len(content_tokens(question)) <= 4:
                return "CLARIFY: Which one do you mean?"
        return ExtractiveFakeLLM().complete(messages)

    def complete_stream(self, messages: list[dict], on_piece=None) -> str:
        self.last_ttft_ms = 0.0
        return self.complete(messages)
