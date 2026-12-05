# Decisions

<!-- One entry per decision, newest last. Read the last entry for the next number; never reuse one. -->

## D-1: Use Build Harness for this repository

**Date:** 2026-12-05 · **Decided by:** owner

**Context:** Agents repeat mistakes and drift without gates and memory.
**Decision:** Build node by node behind `node_start.py` and `node_converge.py`; record decisions here and lessons in `docs/lessons.md`.
**Strongest argument against:** The ceremony slows the first week.
**Why it loses:** Each gate is written once and then runs for free on every node.
**Reopen if:** The gates cost more time than the defects they catch.

## D-2: Public examples come from open-weight models, never from hosted NVIDIA endpoints

**Date:** 2026-12-05 · **Decided by:** the owner (chosen 2026-12-05 between this, aggregates only, and publishing hosted answers)

**Context:** NVIDIA API Trial Terms §4.2 forbid distributing or making available any Generated Content from the hosted endpoints. The PRD's error browser, the walkthrough GIF and the stored `turns.answer` text would all publish such content.
**Decision:**
- Hosted endpoints are used only for latency and aggregate scores (WER, correctness and citation rates).
- Hosted responses are cached in a gitignored folder (`cache/hosted/`) and never committed.
- Any answer text, transcript or audio shown publicly (error browser, GIF, demo) comes from open-weight models run on a free GPU: Parakeet, an open LLM, and Kokoro or Magpie TTS.
**Strongest argument against:** The public examples will not be from the exact hosted stack the latency numbers describe.
**Why it loses:** It is the only option that keeps a vivid demo and stays inside the terms. The page states which stack produced which artefact.
**Reopen if:** NVIDIA grants written permission, or the terms change (§15.7).

## D-3: No NIM-container benchmarks; latency is measured with open weights, plus hosted endpoints labelled as such

**Date:** 2026-12-05 · **Decided by:** the owner (chosen 2026-12-05 between this, asking NVIDIA first, and open weights only). This amends Tech Spec §1 and §3.

**Context:** The NVIDIA Software License Agreement §8.9 forbids disclosing benchmark or performance results of self-hosted NIM or Riva containers without NVIDIA's written permission. The latency budget is the core deliverable.
**Decision:**
- The measured latency budget runs the open-weight models directly (NeMo or Hugging Face on Kaggle), with no NIM or Riva containers:
  - Parakeet ASR
  - NeMo Retriever embed and rerank weights
  - an open LLM
  - TTS
- Hosted build.nvidia.com endpoints may also be timed, since the trial terms have no benchmark clause. Their numbers are labelled "hosted, network included" and kept apart from the self-run budget.
- NIM containers stay out of the measured path. The reference architecture may name NIM as the production packaging, but quotes no NIM numbers.
**Strongest argument against:** The project's angle was a NIM reference architecture, and this weakens it.
**Why it loses:** Publishing NIM numbers without permission breaks the licence in a public repo. The architecture still maps 1:1 onto NIM, because the same models sit behind the same OpenAI-compatible interfaces.
**Reopen if:** NVIDIA gives written permission to publish NIM benchmark results.

## Owner-written decisions

The owner writes these entries himself, in his own words, once the evidence exists. Build sessions leave them alone and never draft them.

- [ ] why each model and stage, and what the latency budget says to fix first
- [ ] how retrieval and reranking trade recall against latency
- [ ] why citations are checked against retrieved passages
- [ ] hosted NIM vs self-hosting: when each makes sense
- [ ] how this would scale to 1,000 concurrent callers.
