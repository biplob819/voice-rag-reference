# Voice RAG Reference

A voice-to-voice RAG assistant on NVIDIA's open models (Parakeet ASR, NeMo Retriever embed and rerank) and an open-weight LLM (Qwen/Qwen3-4B-Instruct-2507, served by vLLM), with a latency budget per stage, cited answers checked against retrieved passages, and a reference architecture and workshop kit. Every measured number comes from open weights run directly; NIM appears only as the production packaging the architecture maps onto (D-3).

**Status:** in build. Built node by node with [Build Harness](https://github.com/biplob819/build-harness); progress is in [docs/graph/graph.md](docs/graph/graph.md). Results, the dashboard and the walkthrough appear here as each node ships. No numbers are published until they come from committed results.

- [PRD](Voice%20RAG%20Reference%20PRD.md)
- [Tech Spec](Voice%20RAG%20Reference%20Tech%20Spec.md)
- [Pre-registered thresholds](docs/prereg.md)
- Dashboard (once live): https://biplob819.github.io/voice-rag-reference/

Small-scale and hands-on by design: single node, one or two small GPUs, synthetic load. Anything simulated is labelled simulated.

Licence: Apache-2.0.

## Third-party content

The retrieval corpus and the `evidence` excerpts in `data/questions/` come from the Kubernetes documentation (https://kubernetes.io/docs/, source: https://github.com/kubernetes/website), by The Kubernetes Authors, licensed under CC-BY-4.0 (https://creativecommons.org/licenses/by/4.0/). The excerpts are short and verbatim; each question names its source page. The corpus itself is fetched at a pinned commit and not committed. Details are in [DATA_CARD.md](DATA_CARD.md).
