"""N1.1 retrieval interfaces with deterministic fakes; real backends import lazily."""
import math
import subprocess
import sys
from pathlib import Path

from vrag.ingest import chunk_corpus
from vrag.retrieve import HashingEmbedder, InMemoryStore, OverlapReranker, Retriever

FIXTURE = Path(__file__).parent / "fixtures" / "k8s_docs"


def test_fake_embedder_is_deterministic_and_normalised():
    e = HashingEmbedder(dim=64)
    a = e.embed_query("default restart policy")
    assert a == HashingEmbedder(dim=64).embed_query("default restart policy")
    assert len(a) == 64 and math.isclose(sum(x * x for x in a), 1.0, rel_tol=1e-9)
    assert e.embed_documents(["x y", "default restart policy"])[1] == a


def test_in_memory_store_returns_top_k_by_cosine():
    s = InMemoryStore()
    s.add(["a", "b", "c"], [[1.0, 0.0], [0.6, 0.8], [0.0, 1.0]])
    assert [i for i, _ in s.search([1.0, 0.0], k=2)] == ["a", "b"]
    assert [i for i, _ in s.search([0.0, 1.0], k=1)] == ["c"]
    assert len(s) == 3


def test_retriever_labels_reranked_passages_and_finds_the_relevant_chunk():
    chunks = chunk_corpus(FIXTURE)
    r = Retriever(chunks, HashingEmbedder(), InMemoryStore(), OverlapReranker(), k_search=6, k_final=3)
    r.index()
    spans = []
    passages = r.retrieve("What port range does a NodePort Service use?", spans=spans)
    assert [p.label for p in passages] == ["P1", "P2", "P3"]
    assert passages[0].chunk.anchor == "type-nodeport"
    assert [s["stage"] for s in spans] == ["embed", "search", "rerank"]
    assert passages == r.retrieve("What port range does a NodePort Service use?"), "deterministic"
    no_rerank = Retriever(chunks, HashingEmbedder(), InMemoryStore(), None, k_search=6, k_final=2)
    no_rerank.index()
    assert len(no_rerank.retrieve("NodePort range")) == 2


def test_real_backends_import_lazily():
    code = ("import sys, vrag.backends, vrag.evaluate; "
            "heavy = {'torch', 'transformers', 'sentence_transformers', 'numpy'} & set(sys.modules); "
            "print(sorted(heavy)); sys.exit(1 if heavy else 0)")
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60, check=False)
    assert proc.returncode == 0, proc.stdout + proc.stderr
