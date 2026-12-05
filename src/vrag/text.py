"""Shared text helpers: tokens for the fake retriever, the citation check and the scorer."""
from __future__ import annotations

import re

WORD = re.compile(r"[a-z0-9]+")
# Citation markers as the LLM writes them: [P1], [P1][P2], [P1, P2].
MARKER = re.compile(r"\[\s*(P\d+(?:\s*,\s*P\d+)*)\s*\]")
# "no" and "not" are content words, never stopwords: they flip a claim (D-9).
STOPWORDS = frozenset([
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by", "can", "could", "did", "do",
    "does", "for", "from", "had", "has", "have", "how", "i", "if", "in", "into", "is", "it", "its", "it's",
    "may", "might", "more", "most", "must", "of", "on", "or", "our", "over", "shall", "should", "so",
    "such", "than", "that", "the", "their", "them", "then", "there", "these", "they", "this", "those",
    "to", "under", "up", "us", "was", "we", "were", "what", "when", "where", "which", "while", "who",
    "whom", "why", "will", "with", "would", "you", "your",
])


def stem(word: str) -> str:
    """Fold simple plurals and third-person -s so 'pods'/'pod' and 'defaults'/'default' match."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def words(text: str) -> list[str]:
    """Lowercased alphanumeric words with citation markers removed (unstemmed, with repeats)."""
    return WORD.findall(MARKER.sub(" ", text).lower())


def tokens(text: str) -> list[str]:
    """Stemmed content words, stopwords removed, with repeats."""
    return [stem(w) for w in words(text) if w not in STOPWORDS]


def content_tokens(text: str) -> set[str]:
    return set(tokens(text))


def number_tokens(text: str) -> set[str]:
    """Words that contain a digit: ports, versions, sizes ('30000', '1', '31', '10mi')."""
    return {w for w in words(text) if any(ch.isdigit() for ch in w)}


def normalize(text: str) -> str:
    """Lowercase, markers and backticks removed, whitespace collapsed (for key-fact and quote matching)."""
    return " ".join(MARKER.sub(" ", text).replace("`", "").lower().split())
