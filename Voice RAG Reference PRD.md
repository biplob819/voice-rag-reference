# Voice RAG Reference PRD

Status: in build. Each capability is built node by node with Build Harness (see docs/graph/graph.md).

## Problem
A support or field team wants to ask a voice assistant questions about its own documents and hear a grounded, cited answer fast enough to feel like a conversation. Every stage adds latency and its own errors: speech recognition, retrieval, reranking, generation, speech synthesis. Teams rarely see the latency budget and the error rate per stage, so they cannot tell which stage to fix first.

## Users
- **Customer's technical team (the SA's audience):** wants a reference architecture it can deploy and tune.
- **Solutions architect:** wants a demo, a workshop kit and numbers to defend design choices.

## Goals
1. **Build the pipeline.**
   - Speech in: Parakeet (NeMo ASR), self-hosted on a free GPU.
   - Retrieval: NeMo Retriever embedding and reranking models (via NIM endpoints on build.nvidia.com free credits, or open checkpoints).
   - Generation: an LLM through a NIM endpoint, with citations.
   - Speech out: Riva TTS if the free tier allows, otherwise an open TTS model; say which on the page.
   - A simple agent step: the assistant can ask a clarifying question or call one tool (for example a document lookup by ID).
2. **Pick an open document set** (licence checked on day 1), for example public technical docs, with a voice question set recorded or synthesised and labelled as such.
3. **Measure each stage.** Latency per stage (p50, p95) and end to end; word error rate for ASR; retrieval hit rate and reranker gain; answer correctness and citation accuracy (EvalKit).
4. **Optimise and show before → after.** At least 3 changes, each measured: for example streaming ASR, a smaller reranker, caching repeated retrievals, a quantised LLM endpoint.
5. **Package it for a customer.** A one-page reference architecture, a deployment guide (docker compose), and a 60-minute workshop deck with exercises.

## Success thresholds (written in docs/prereg.md before the first run)
- End-to-end voice-to-voice latency p50 under 2.5 seconds (prereg).
- Answer correctness at least 80% and grounded-correct (correct and citing a passage that contains the gold evidence) at least 90% (prereg) on the question set. Citation accuracy and the exact-evidence-match rate are reported next to it.
- ASR word error rate under 8% (prereg) on the recorded questions.
- If a threshold fails, the page says so.

## Scope
**Build**
- The pipeline as services (ASR, retrieval, LLM, TTS) behind one orchestrator, OpenAI-compatible where possible.
- Per-stage tracing (OpenTelemetry spans or a simple timing log).
- The eval set and EvalKit scoring.
- A browser demo page (push-to-talk) for local runs, plus a recorded GIF.
- The dashboard, reference architecture, deployment guide and workshop deck.

**Cut (say so on the page)**
- Production telephony.
- Multi-language support beyond English (listed as later).
- Self-hosting NIM containers: the licence forbids publishing their benchmark results (NSLA §8.9; D-3). Open-weight models run directly instead; hosted endpoints are timed only as a labelled comparison.
- Real customer data: open documents only.

**Later**
- Self-host the LLM with project 1's best serving recipe and compare it with the hosted NIM endpoint on cost and latency.
- Hindi and one more Indian language for ASR and TTS.

## How it works
1. The browser records speech and streams it to the ASR service.
2. The transcript goes to the orchestrator, which retrieves and reranks passages.
3. The LLM answers with citations; the orchestrator checks that each citation points at a retrieved passage.
4. TTS speaks the answer; the transcript and citations show on screen.
5. Every stage writes a timing span; the dashboard builder aggregates them.

Stack: Python, NeMo (Parakeet), NIM endpoints (LLM, embedding, reranking), a vector store (FAISS or pgvector), FastAPI, docker compose, EvalKit, Plotly.

## Dashboard
A static site on GitHub Pages:
- **Latency budget:** a stacked bar per stage (ASR, retrieval, rerank, LLM, TTS), p50 and p95, before and after each optimisation.
- **Quality:** WER, retrieval hit rate, answer correctness and citation accuracy.
- **Optimisation log:** each change with its measured latency and quality effect.
- **Error browser:** failed questions with the stage that failed (misheard, wrong passage, wrong answer, bad citation).

## Evals
- EvalKit scores answers and citations with a fixed rubric.
- WER computed against the reference transcripts.
- A seeded rerun reproduces the quality metrics within 2 percentage points (prereg).

## Metrics on the page
End-to-end latency (p50, p95), latency per stage, WER, retrieval hit rate at k, reranker gain, answer correctness, citation accuracy, cost per 1,000 questions at the hosted prices used (dated).

## Open source
Repo: biplob819/voice-rag-reference (Apache-2.0). `docker compose up` runs it with an NVIDIA API key supplied by the user (never committed). The workshop deck and reference architecture live in docs/.

## Compute
Kaggle or Colab free GPU for Parakeet; build.nvidia.com free credits for NIM endpoints. $0 planned.
