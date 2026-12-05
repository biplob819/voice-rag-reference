# Decisions

<!-- One entry per decision, newest last. Read the last entry for the next number; never reuse one. -->

## D-1: Use Build Harness for this repository

**Date:** 2026-12-05 · **Decided by:** owner

**Context:** Agents repeat mistakes and drift without gates and memory.
**Decision:** Build node by node behind `node_start.py` and `node_converge.py`; record decisions here and lessons in `docs/lessons.md`.
**Strongest argument against:** The ceremony slows the first week.
**Why it loses:** Each gate is written once and then runs for free on every node.
**Reopen if:** The gates cost more time than the defects they catch.

## Owner-written decisions

The owner writes these entries himself, in his own words, once the evidence exists. Build sessions leave them alone and never draft them.

- [ ] why each model and stage, and what the latency budget says to fix first
- [ ] how retrieval and reranking trade recall against latency
- [ ] why citations are checked against retrieved passages
- [ ] hosted NIM vs self-hosting: when each makes sense
- [ ] how this would scale to 1,000 concurrent callers.
