"""Text pipeline: retrieve, rerank, generate with citations, check the citations; one span per stage."""
from __future__ import annotations

from dataclasses import dataclass, field

from vrag.cite import CitationReport, Problem, check_citations
from vrag.llm import LLMError, build_messages
from vrag.retrieve import Passage, Retriever
from vrag.trace import span


@dataclass
class RagAnswer:
    question: str
    answer: str
    passages: list[Passage]
    search_ids: list[str]
    report: CitationReport
    search_chunks: list = field(default_factory=list)
    spans: list[dict] = field(default_factory=list)
    error: str | None = None
    finish_reason: str | None = None  # the engine's ("stop", "length" at the token cap); None on an LLM error
    logprobs: list[float] | None = None  # the chosen tokens' log-probabilities, when the LLM was asked for them
    logprobs_asked: bool = False
    ttft_ms: float | None = None  # time to first token, when the answer was streamed (N2.1)


class TextRAG:
    def __init__(self, retriever: Retriever, llm, known_ids: set[str] | None = None):
        self.retriever, self.llm = retriever, llm
        self.known_ids = known_ids if known_ids is not None else set(retriever.by_id)

    def answer(self, question: str, trace_id: str = "t0", stream: bool = False) -> RagAnswer:
        """`stream=True` (the voice loop, N2.1) streams the LLM's answer and puts its time to first token on the `llm`
        span as `ttft_ms`; the text, the check and the scoring are the same as the N1.1 path."""
        spans: list[dict] = []
        passages, search_ids = self.retriever.search(question, spans=spans)
        error = finish = logprobs = ttft = None
        asked = bool(getattr(self.llm, "logprobs", False))
        try:
            with span(spans, "llm") as rec:
                if stream:
                    rec["ttft_ms"] = None
                    text = self.llm.complete_stream(build_messages(question, passages))
                    rec["ttft_ms"] = ttft = getattr(self.llm, "last_ttft_ms", None)
                else:
                    text = self.llm.complete(build_messages(question, passages))
            finish = getattr(self.llm, "last_finish_reason", None)
            logprobs = getattr(self.llm, "last_logprobs", None) if asked else None
        except LLMError as exc:  # recorded as a failed turn, never dropped (the run then fails its step; D-13)
            text, error = "", str(exc)
        with span(spans, "cite"):
            report = check_citations(text, {p.label: (p.chunk.id, p.chunk.display_text) for p in passages},
                                     self.known_ids, question=question)
        if error:
            report.problems.append(Problem("LLM_ERROR", error))
        for s in spans:
            s["trace_id"] = trace_id
        search_chunks = [self.retriever.by_id[i] for i in search_ids]
        return RagAnswer(question, text, passages, search_ids, report, search_chunks, spans, error, finish, logprobs,
                         asked, ttft)
