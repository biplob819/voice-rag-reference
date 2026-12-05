# N1.1: Text RAG with citation check

## Problem
The voice loop (N2.1) is only worth timing if the text answer underneath it is grounded. A fluent answer that cites a passage it was never given, or cites a passage that does not say what the answer claims, is worse than no answer for a support team. Before any GPU time is spent, the pipeline, the citation check and the scorer have to be right on CPU, with fakes, so the measured run tests the models and not the plumbing.

## Scope
This node has a CPU part (this build) and a measured part (later, in the GPU queue order).

CPU part delivers:
- `vrag.corpus`: snapshot script for kubernetes/website `content/en/docs` (concepts, tasks, tutorials; English) at a pinned commit, with a manifest recording the commit and the licence (CC-BY-4.0). The snapshot lives in gitignored `data/corpus/`; tests use a hand-written fixture and never touch the network.
- `vrag.ingest`: markdown chunker. Each chunk keeps its source path, heading path and Hugo heading anchor, so a citation resolves to a URL on kubernetes.io.
- `vrag.retrieve`: small `Embedder`, `VectorStore` and `Reranker` interfaces with deterministic fakes; `vrag.backends`: the open-weight backends from DATA_CARD (nvidia/llama-nemotron-embed-1b-v2, nvidia/llama-nemotron-rerank-1b-v2), imported lazily so CI never installs torch.
- `vrag.llm`: prompt with labelled passages, an OpenAI-compatible chat client (key from the environment, never logged), a hosted preset labelled "hosted, network included", and a deterministic fake LLM for tests.
- `vrag.cite`: the citation check (D-4).
- `vrag.evaluate`: EvalKit-style scorer for answer correctness and citation accuracy against a question set with gold pages (D-5), plus the run writer that keeps hosted answer text in gitignored `cache/hosted/` (D-2).
- `vrag.rag`: the text pipeline (retrieve, rerank, generate, check) with per-stage timing spans.
- `data/questions/k8s_text_v1.jsonl`: 45 questions authored for this repo, each grounded in one doc page with a gold answer, key facts and a verbatim supporting quote.
- `notebooks/kaggle/n11_text_rag_baseline.ipynb`: drafted for the measured run; not run.

Measured part (not in this build): the baseline run on a Kaggle T4 with open weights, its prereg check, and the published results. VR-01 stays `building` until then.

Does not deliver: ASR, TTS, the FastAPI orchestrator, the agent step, any NIM container (D-3), or any committed hosted output (D-2).

## Design
- Passages are shown to the LLM with short labels `[P1]..[Pk]`; the pipeline maps labels back to chunk ids. A label that maps to nothing is an unknown id. Short labels are easier for a small model to copy than path-style ids, and make "cited ids are a subset of retrieved ids" true by construction once the labels resolve.
- The citation check is lexical and deterministic (D-4): every cited label must resolve to a retrieved chunk that exists in the index, every claim sentence must carry a citation, every number in a claim must appear in its cited text, and at least 60% of a claim's content words must appear in its cited text. Rejected alternative: an LLM judge for support. It costs a model call per claim, is not reproducible within the prereg's 2-point rerun bound without care, and would need a second model the owner has not chosen.
- Correctness uses per-question key facts (D-5): an answer is correct when every key-fact group has at least one alternative in it. Rejected alternative: exact match on the gold answer, which fails every paraphrase.
- Exact vector search over the chunk matrix (pure Python for fakes, numpy for the real run). At a few thousand chunks this is fast enough; FAISS can come in N3.1 if retrieval time matters.
- Heavy ML dependencies sit in the optional `gpu` extra and are imported inside the backend constructors, so `uv sync` in CI installs none of them.
