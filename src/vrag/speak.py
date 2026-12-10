"""Per-sentence speaking (N3.1, the owner's choice D-27): a claim of a streaming answer is spoken only once its own
citation check passes; the first claim that fails stops the speech.

The gate is fed the answer's text as it streams. A claim (vrag.cite's unit: a sentence or list item, with the citations
written after its full stop) is final only when the next claim has started, so its citations are complete; a trailing
"[" that has not closed yet is ignored until it does, and nothing inside an unclosed <think> block is ever final. Each
final claim is checked with vrag.cite.check_claim, the same function check_citations applies to every claim. At the end
of the stream the rest are checked, and an empty answer, the exact abstention and an answer that cites nothing are
decided on the whole text, as check_citations decides them. So the gate passes exactly when the whole-answer check
passes, and what it approved is always a prefix of the whole answer's claims. If the final answer is not what was
streamed (its claims do not start with the approved ones), `mismatch` says so, and the voice loop records a step
failure, never a result.
"""
from __future__ import annotations

import re
from collections.abc import Mapping

from vrag.cite import ABSTAIN, Claim, Problem, check_claim, split_claims
from vrag.text import content_tokens

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_OPEN_BRACKET = re.compile(r"\[[^\]]*$")


class SentenceGate:
    def __init__(self, retrieved: Mapping[str, tuple[str, str]], known_ids: set[str], question: str = ""):
        self.retrieved, self.known_ids = retrieved, known_ids
        self.question_words = content_tokens(question)
        self.text = ""
        self.approved: list[Claim] = []
        self.problems: list[Problem] = []
        self.abstained = False
        self.mismatch: str | None = None
        self.finished = False

    @property
    def ok(self) -> bool:
        """Every claim checked so far passed (after finish: the whole answer passed)."""
        return not self.problems and self.mismatch is None

    def _view(self) -> str | None:
        text = _THINK.sub("", self.text)
        if "<think>" in text:
            return None
        return _OPEN_BRACKET.sub("", text).strip()

    def _approve(self, claims: list[Claim]) -> list[str]:
        out = []
        for c in claims:
            _, problems = check_claim(c, self.retrieved, self.known_ids, self.question_words)
            if problems:
                self.problems = problems
                break
            self.approved.append(c)
            out.append(c.text)
        return out

    def feed(self, piece: str) -> list[str]:
        """Add streamed text; return the texts of the claims that became final and passed, in order."""
        self.text += piece
        if self.problems or self.finished:
            return []
        view = self._view()
        if not view:
            return []
        final = split_claims(view)[:-1]
        return self._approve(final[len(self.approved):])

    def finish(self, answer: str) -> list[str]:
        """The stream is over; `answer` is the final answer as the pipeline returns it (think blocks removed, stripped).
        Return the texts still to speak: the remaining claims that passed, or the abstention."""
        self.finished = True
        if self.problems:
            return []
        text = answer.strip()
        if not text:
            self.problems = [Problem("EMPTY", "empty answer")]
            return []
        if text == ABSTAIN:
            if self.approved:
                self.mismatch = "the answer is the abstention, but claims were already approved"
                return []
            self.abstained = True
            return [ABSTAIN]
        claims = split_claims(text)
        head = [(c.text, c.labels) for c in claims[:len(self.approved)]]
        if head != [(c.text, c.labels) for c in self.approved]:
            self.mismatch = "the final answer's claims do not start with the claims already spoken"
            return []
        if not any(c.labels for c in claims):
            self.problems = [Problem("NO_CITATIONS", "the answer cites no passage")]
            return []
        return self._approve(claims[len(self.approved):])
