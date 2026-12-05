"""Citation check (D-4).

The LLM sees passages labelled [P1]..[Pk] and must cite them in square brackets. An answer passes when:
  1. it is exactly ABSTAIN (no claims to check), or
  2. every cited label resolves to a retrieved passage whose chunk id exists in the index (else UNKNOWN_ID);
  3. at least one claim is cited (else NO_CITATIONS) and every claim sentence carries a citation (UNCITED_CLAIM);
  4. every number-bearing word in a claim appears in the text it cites (NUMBER_MISSING);
  5. at least SUPPORT_MIN of the claim's content words (stemmed, stopwords removed) appear in the text it
     cites (UNSUPPORTED).
A claim is a sentence (or list item); citations written after its full stop belong to it.
Lexical support is a proxy: a paraphrase can fail it and a negation can pass it. See D-4.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field

from vrag.text import MARKER, content_tokens, number_tokens

ABSTAIN = "The provided documents do not answer this question."
SUPPORT_MIN = 0.6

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
class CitationReport:
    ok: bool
    abstained: bool = False
    cited_ids: list[str] = field(default_factory=list)
    problems: list[Problem] = field(default_factory=list)


def _labels(text: str) -> list[str]:
    return [lab.strip() for m in MARKER.finditer(text) for lab in m.group(1).split(",")]


def split_sentences(text: str) -> list[str]:
    out = []
    for line in text.splitlines():
        line = LIST_ITEM.sub("", line).strip()
        out.extend(p.strip() for p in SENTENCE_END.split(line) if p.strip())
    return out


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
    return claims


def support(claim: str, cited_text: str) -> float:
    """Share of the claim's content words present in the cited text (1.0 for a claim with none)."""
    words = content_tokens(claim)
    return len(words & content_tokens(cited_text)) / len(words) if words else 1.0


def check_citations(answer: str, retrieved: Mapping[str, tuple[str, str]], known_ids: set[str]) -> CitationReport:
    """`retrieved` maps each label shown to the LLM to (chunk id, the passage text it saw)."""
    text = answer.strip()
    if not text:
        return CitationReport(ok=False, problems=[Problem("EMPTY", "empty answer")])
    if text == ABSTAIN:
        return CitationReport(ok=True, abstained=True)
    claims = split_claims(text)
    if not any(c.labels for c in claims):
        return CitationReport(ok=False, problems=[Problem("NO_CITATIONS", "the answer cites no passage")])
    problems: list[Problem] = []
    cited_ids: list[str] = []
    for c in claims:
        if not c.labels:
            problems.append(Problem("UNCITED_CLAIM", c.text))
            continue
        texts = []
        for lab in c.labels:
            if lab not in retrieved:
                problems.append(Problem("UNKNOWN_ID", f"{lab} was not among the retrieved passages"))
                continue
            cid, passage = retrieved[lab]
            if cid not in known_ids:
                problems.append(Problem("UNKNOWN_ID", f"{lab} -> {cid} is not in the index"))
                continue
            texts.append(passage)
            if cid not in cited_ids:
                cited_ids.append(cid)
        if not texts:
            continue
        cited = "\n".join(texts)
        missing = sorted(number_tokens(c.text) - number_tokens(cited))
        if missing:
            problems.append(Problem("NUMBER_MISSING", f"{', '.join(missing)} not in the cited text: {c.text}"))
        score = support(c.text, cited)
        if score < SUPPORT_MIN:
            problems.append(Problem("UNSUPPORTED", f"support {score:.2f} < {SUPPORT_MIN}: {c.text}"))
    return CitationReport(ok=not problems, cited_ids=cited_ids, problems=problems)
