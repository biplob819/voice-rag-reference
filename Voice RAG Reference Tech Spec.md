# Voice RAG Reference Tech Spec

Companion to the Voice RAG on the NVIDIA stack PRD. Repo: biplob819/voice-rag-reference. Package: `vrag`. Depends on `ibench` (pinned) for schemas and site components.

> **Licensing constraint (D-2, D-3, 2026-12-05):** the measured pipeline runs open-weight models directly, not NIM or Riva containers, because NSLA §8.9 forbids publishing their performance results. Hosted endpoints are timed only as a labelled comparison, and their outputs are never published. NIM below means "the model behind a NIM-compatible OpenAI-style interface".

## 1. Architecture

```
browser (push-to-talk) ──audio──► ASR service (Parakeet / NeMo) ──text──► orchestrator (FastAPI)
                                                                            │
                                    ┌───────────────────────────────────────┼──────────────────────┐
                                    ▼                                       ▼                      ▼
                         embed (NeMo Retriever NIM) ──► vector store ──► rerank (NIM)        tool: doc lookup
                                                                            │
                                                                            ▼
                                                            LLM (NIM endpoint) with citations
                                                                            │
                                                            citation check (cited ids ⊆ retrieved ids)
                                                                            ▼
                                                    TTS (Riva if free tier allows, else open model) ──audio──► browser
every hop ──► timing span (OpenTelemetry-style JSONL) ──► results builder ──► site/
```

## 2. Repo layout
```
src/vrag/
  asr.py          # Parakeet inference (NeMo), streaming + batch modes; WER helper
  ingest.py       # chunk documents, embed, build the index (FAISS)
  retrieve.py     # embed query, search, rerank; caches
  llm.py          # NIM chat client (OpenAI-compatible), citation-format prompt
  cite.py         # verify citations against retrieved passage IDs
  tts.py          # TTS adapter (Riva or open model), same interface
  agent.py        # one clarifying question or one tool call, bounded
  orchestrator.py # FastAPI app wiring the stages; per-stage spans
  trace.py        # span writer; results builder
  evaluate.py     # EvalKit tasks: answer correctness, citation accuracy
  site.py
web/              # static push-to-talk demo page
configs/{models,pipeline,optimisations}.yaml
data/questions/   # question set with reference answers + audio (recorded or synthesised, labelled)
docker-compose.yml, .env.example   # NVIDIA_API_KEY read from env; never committed
docs/reference-architecture.md, docs/workshop/ (deck + exercises)
results/, site/, tests/
```

## 3. Data and schemas
- Documents: one open, permissively licensed technical doc set; licence and snapshot date in DATA_CARD.md.
- Questions: 100–200 with reference answers and gold passage IDs; audio recorded by Biplob or synthesised (labelled per item).
- **spans**: trace_id, stage (asr|embed|search|rerank|llm|cite|tts), start_ms, dur_ms, ok, config_id.
- **turns**: trace_id, question_id, transcript, wer, retrieved_ids, cited_ids, answer, correct, citation_ok, config_id.
- **configs**: config_id, description, the optimisation flags.

## 4. CLI and Make targets
- `make ingest`, `make up` (docker compose), `make eval CONFIG=baseline|opt1|...`, `make site`, `make all-local`.

## 5. Method
- Baseline config, then at least 3 optimisations each measured alone on the same question set: streaming ASR; smaller or no reranker; retrieval cache; a smaller or quantised LLM endpoint.
- Latency: p50/p95 per stage and voice-to-voice end to end, from spans, 3 repeats.
- Quality: WER vs reference transcripts; retrieval hit@k vs gold IDs; answer correctness and citation accuracy via EvalKit.
- Cost: hosted endpoint prices (dated) × measured tokens per question → cost per 1,000 questions.

## 6. Dashboard
Pages: Overview, Latency budget (stacked by stage, before/after), Quality, Optimisation log, Error browser (failed questions labelled by failing stage), Cost.

## 7. Tests and CI
- Unit: citation checker truth table; chunker determinism; WER against known pairs; span writer.
- Integration (CPU): orchestrator with stub ASR/LLM/TTS returns a cited answer and full spans.
- Secrets: CI fails if any file matches an API-key pattern; `.env` gitignored.
- Site builds from fixtures; portfolio.yml shape test.

## 8. Milestones
- **M0 Scaffold + prereg + data choice** (licences checked, including NIM / Riva developer terms). *Accept:* prereg and DATA_CARD committed.
- **M1 Text-only RAG** with NIM LLM + NeMo Retriever, citation check, EvalKit. *Accept:* baseline quality published.
- **M2 ASR + TTS** added; voice-to-voice demo locally. *Accept:* WER measured; end-to-end spans complete.
- **M3 Optimisations** (≥3), each measured. *Accept:* before → after table.
- **M4 Agent step** (clarify or tool call), bounded. *Accept:* eval shows no quality regression.
- **M5 Reference architecture, deployment guide, workshop deck.** *Accept:* a clean machine runs `docker compose up` from the guide.
- **M6 Dashboard + README + GIF + diagrams.**

## 9. Risks
- Free NIM credits run out → cache LLM responses for evals; cap requests per run.
- Riva not available on the free tier → open TTS model, stated on the page.
- Parakeet on T4 too slow for streaming → batch mode, stated.
