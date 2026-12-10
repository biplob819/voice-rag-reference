"""Citation check (D-4, amended by D-9). Question-aware, gold-free: it runs on every live answer.

The LLM sees passages labelled [P1]..[Pk] and must cite them in square brackets. An answer passes when it is
exactly ABSTAIN, or when:
  1. at least one claim is cited (else NO_CITATIONS) and every claim is cited (UNCITED_CLAIM);
  2. every cited label resolves to a retrieved passage whose chunk id exists in the index (UNKNOWN_ID);
  3. no claim cites more than MAX_CITATIONS passages (TOO_MANY_CITATIONS);
  4. each claim says something beyond the question's own words (ECHO);
and, judging each cited passage on its own (never the union of passages):
  5. every number-bearing word of the claim appears in the passage (NUMBER_MISSING);
  6. the passage contains at least one of the claim's words that are not in the question (IRRELEVANT_CITATION).
Whether a cited passage really supports the claim is judged by the scorer against the question's structured
gold (evidence spans, key facts, distractors; D-9), not by word overlap.
A claim is a sentence (or list item); citations written after its full stop belong to it.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field

from vrag.text import MARKER, content_tokens, number_tokens

ABSTAIN = "The provided documents do not answer this question."
MAX_CITATIONS = 3

SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
LEADING_MARKERS = re.compile(r"^(?:\s*\[\s*P\d+(?:\s*,\s*P\d+)*\s*\])+")
LIST_ITEM = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")


@dataclass
class Claim:
    text: str
    labels: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Problem:
    code: str
    detail: str


@dataclass
class CheckedClaim:
    text: str
    cited: list[tuple[str, str]] = field(default_factory=list)  # (chunk id, passage text) that resolved


@dataclass
class CitationReport:
    ok: bool
    abstained: bool = False
    cited_ids: list[str] = field(default_factory=list)
    problems: list[Problem] = field(default_factory=list)
    claims: list[CheckedClaim] = field(default_factory=list)


def _labels(text: str) -> list[str]:
    return [lab.strip() for m in MARKER.finditer(text) for lab in m.group(1).split(",")]


def split_sentences(text: str) -> list[str]:
    out = []
    for line in text.splitlines():
        line = LIST_ITEM.sub("", line).strip()
        out.extend(p.strip() for p in SENTENCE_END.split(line) if p.strip())
    return out


BARE_ANSWER = re.compile(r"(?i)(yes|no)[.!,]?")


def split_claims(answer: str) -> list[Claim]:
    claims: list[Claim] = []
    for piece in split_sentences(answer):
        lead = LEADING_MARKERS.match(piece)
        if lead and claims:
            claims[-1].labels.extend(_labels(lead.group(0)))
            piece = piece[lead.end():]
        text = re.sub(r"\s+([.!?,;:])", r"\1", MARKER.sub(" ", piece))
        text = " ".join(text.split())
        if not re.search(r"\w", text):
            continue
        claims.append(Claim(text, _labels(piece)))
    # A bare "Yes." or "No." states nothing on its own: it joins the claim after it (and its citations).
    merged: list[Claim] = []
    for c in reversed(claims):
        if merged and BARE_ANSWER.fullmatch(c.text):
            merged[-1] = Claim(f"{c.text} {merged[-1].text}", c.labels + merged[-1].labels)
        else:
            merged.append(c)
    return merged[::-1]


def _found(word: str, passage_words: set[str]) -> bool:
    """A claim word is in a passage if it is a passage word, or (5+ letters) part of one: 'encrypted' in
    'unencrypted', so a negated paraphrase still finds its passage."""
    return word in passage_words or (len(word) >= 5 and any(word in w for w in passage_words))


def check_claim(c: Claim, retrieved: Mapping[str, tuple[str, str]], known_ids: set[str],
                question_words: set[str]) -> tuple[CheckedClaim, list[Problem]]:
    """Rules 1 to 6 for one claim, each cited passage judged on its own. check_citations applies this to every claim,
    and vrag.speak applies it to each claim as it completes (N3.1), so the two can never disagree on a claim."""
    cc = CheckedClaim(c.text)
    if not c.labels:
        return cc, [Problem("UNCITED_CLAIM", c.text)]
    problems: list[Problem] = []
    labels = list(dict.fromkeys(c.labels))
    for lab in labels:
        if lab not in retrieved:
            problems.append(Problem("UNKNOWN_ID", f"{lab} was not among the retrieved passages"))
            continue
        cid, passage = retrieved[lab]
        if cid not in known_ids:
            problems.append(Problem("UNKNOWN_ID", f"{lab} -> {cid} is not in the index"))
            continue
        cc.cited.append((cid, passage))
    if len(labels) > MAX_CITATIONS:
        problems.append(Problem("TOO_MANY_CITATIONS", f"{len(labels)} > {MAX_CITATIONS}: {c.text}"))
        return cc, problems
    new_words = content_tokens(c.text) - question_words
    if not new_words:
        problems.append(Problem("ECHO", f"says nothing beyond the question: {c.text}"))
        return cc, problems
    numbers = number_tokens(c.text)
    for cid, passage in cc.cited:
        missing = sorted(numbers - number_tokens(passage))
        if missing:
            problems.append(Problem("NUMBER_MISSING", f"{', '.join(missing)} not in {cid}: {c.text}"))
        passage_words = content_tokens(passage)
        if not any(_found(w, passage_words) for w in new_words):
            problems.append(Problem("IRRELEVANT_CITATION", f"{cid} shares nothing with: {c.text}"))
    return cc, problems


def check_citations(answer: str, retrieved: Mapping[str, tuple[str, str]], known_ids: set[str],
                    question: str = "") -> CitationReport:
    """`retrieved` maps each label shown to the LLM to (chunk id, the passage text it saw)."""
    text = answer.strip()
    if not text:
        return CitationReport(ok=False, problems=[Problem("EMPTY", "empty answer")])
    if text == ABSTAIN:
        return CitationReport(ok=True, abstained=True)
    claims = split_claims(text)
    if not any(c.labels for c in claims):
        return CitationReport(ok=False, problems=[Problem("NO_CITATIONS", "the answer cites no passage")])
    question_words = content_tokens(question)
    problems: list[Problem] = []
    cited_ids: list[str] = []
    checked: list[CheckedClaim] = []
    for c in claims:
        cc, found = check_claim(c, retrieved, known_ids, question_words)
        checked.append(cc)
        problems += found
        for cid, _ in cc.cited:
            if cid not in cited_ids:
                cited_ids.append(cid)
    return CitationReport(ok=not problems, cited_ids=cited_ids, problems=problems, claims=checked)
