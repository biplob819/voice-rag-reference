# Voice RAG Reference

A voice-to-voice RAG assistant on NVIDIA's stack (Parakeet ASR, NeMo Retriever, NIM), with a latency budget per stage, cited answers checked against retrieved passages, and a reference architecture and workshop kit.

**Status:** in build. Built node by node with [Build Harness](https://github.com/biplob819/build-harness); progress is in [docs/graph/graph.md](docs/graph/graph.md). Results, the dashboard and the walkthrough appear here as each node ships. No numbers are published until they come from committed results.

- [PRD](Voice%20RAG%20Reference%20PRD.md)
- [Tech Spec](Voice%20RAG%20Reference%20Tech%20Spec.md)
- [Pre-registered thresholds](docs/prereg.md)
- Dashboard (once live): https://biplob819.github.io/voice-rag-reference/

Small-scale and hands-on by design: single node, one or two small GPUs, synthetic load. Anything simulated is labelled simulated.

Licence: Apache-2.0.
