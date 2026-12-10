"""Retrieval behind small interfaces: embed, vector store, rerank. Deterministic fakes live here;
the open-weight backends are in vrag.backends and load lazily."""
from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from vrag.ingest import Chunk
from vrag.text import content_tokens, tokens
from vrag.trace import span


class Embedder(Protocol):
    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class VectorStore(Protocol):
    def add(self, ids: Sequence[str], vectors: Sequence[Sequence[float]]) -> None: ...
    def search(self, vector: Sequence[float], k: int) -> list[tuple[str, float]]: ...


class Reranker(Protocol):
    def rerank(self, query: str, texts: Sequence[str]) -> list[float]: ...


@dataclass(frozen=True)
class Passage:
    label: str  # what the LLM cites: P1..Pk
    chunk: Chunk
    score: float


class HashingEmbedder:
    """Fake embedder: feature-hashed bag of stemmed content words, L2-normalised. Deterministic everywhere."""

    name = "fake-hashing"

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for tok in tokens(text):
            h = int.from_bytes(hashlib.md5(tok.encode()).digest()[:8], "big")
            v[h % self.dim] += 1.0 if (h >> 32) & 1 else -1.0
        norm = math.sqrt(sum(x * x for x in v))
        return [x / norm for x in v] if norm else v

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


class InMemoryStore:
    """Exact cosine search in pure Python (fine for fixtures; NumpyStore in vrag.backends for real runs)."""

    def __init__(self):
        self._ids: list[str] = []
        self._vecs: list[list[float]] = []

    def __len__(self) -> int:
        return len(self._ids)

    def add(self, ids: Sequence[str], vectors: Sequence[Sequence[float]]) -> None:
        for i, v in zip(ids, vectors, strict=True):
            norm = math.sqrt(sum(x * x for x in v)) or 1.0
            self._ids.append(i)
            self._vecs.append([x / norm for x in v])

    def search(self, vector: Sequence[float], k: int) -> list[tuple[str, float]]:
        norm = math.sqrt(sum(x * x for x in vector)) or 1.0
        q = [x / norm for x in vector]
        scored = [(sum(a * b for a, b in zip(q, v, strict=True)), n) for n, v in enumerate(self._vecs)]
        scored.sort(key=lambda s: (-s[0], s[1]))
        return [(self._ids[n], score) for score, n in scored[:k]]


class OverlapReranker:
    """Fake reranker: share of the query's content words found in the passage."""

    name = "fake-overlap"

    def rerank(self, query: str, texts: Sequence[str]) -> list[float]:
        q = content_tokens(query)
        return [len(q & content_tokens(t)) / len(q) if q else 0.0 for t in texts]


class Retriever:
    def __init__(self, chunks: Sequence[Chunk], embedder: Embedder, store: VectorStore,
                 reranker: Reranker | None = None, k_search: int = 20, k_final: int = 5,
                 rerank_candidates: int | None = None):
        self.chunks = list(chunks)
        self.by_id = {c.id: c for c in self.chunks}
        self.embedder, self.store, self.reranker = embedder, store, reranker
        self.k_search, self.k_final = k_search, k_final
        # N3.1 (D-28): rerank only the first `rerank_candidates` search hits (None: all of them, as N1.1 and N2.1); the
        # rest are dropped. `last_rerank_scores` is aligned to the last search's candidates, None where not scored.
        self.rerank_candidates = rerank_candidates
        self.last_rerank_scores: list[float | None] | None = None

    def index(self, batch_size: int = 64) -> None:
        for i in range(0, len(self.chunks), batch_size):
            batch = self.chunks[i:i + batch_size]
            self.store.add([c.id for c in batch], self.embedder.embed_documents([c.display_text for c in batch]))

    def search(self, query: str, spans: list[dict] | None = None) -> tuple[list[Passage], list[str]]:
        """(final labelled passages, ids of the first-stage search candidates)."""
        with span(spans, "embed"):
            qv = self.embedder.embed_query(query)
        with span(spans, "search"):
            hits = self.store.search(qv, self.k_search)
        candidates = [(self.by_id[i], s) for i, s in hits]
        self.last_rerank_scores = None
        if self.reranker is not None:
            pool = candidates if self.rerank_candidates is None else candidates[:self.rerank_candidates]
            with span(spans, "rerank"):
                scores = self.reranker.rerank(query, [c.display_text for c, _ in pool])
            order = sorted(range(len(pool)), key=lambda n: (-scores[n], n))
            ranked = [(pool[n][0], float(scores[n])) for n in order]
            self.last_rerank_scores = [float(x) for x in scores] + [None] * (len(candidates) - len(pool))
        else:
            ranked = candidates
        passages = [Passage(f"P{n}", c, s) for n, (c, s) in enumerate(ranked[:self.k_final], start=1)]
        return passages, [c.id for c, _ in candidates]

    def retrieve(self, query: str, spans: list[dict] | None = None) -> list[Passage]:
        return self.search(query, spans)[0]
