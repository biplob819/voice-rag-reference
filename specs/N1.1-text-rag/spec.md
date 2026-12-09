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
- `vrag.cite`: the citation check (D-4, amended by D-9).
- `vrag.evaluate`: EvalKit-style scorer for answer correctness and citation accuracy against a question set with structured gold (D-5, amended by D-9), plus the run writer that keeps hosted answer text in gitignored `cache/hosted/` (D-2).
- `vrag.rag`: the text pipeline (retrieve, rerank, generate, check) with per-stage timing spans.
- `data/questions/k8s_text_v1.jsonl`: 100 questions authored for this repo (owner's size, D-8), each grounded in one doc page with a gold answer, key facts, distractors and verbatim evidence spans (D-9).
- `notebooks/kaggle/n11_text_rag_baseline.ipynb`: the measured run's notebook. Run on Kaggle on 2026-12-09 (run `n11-20261209T131404Z`, tag `n11-measured-v2`); changed since for L-18 (the clone moved out of `/kaggle/working`), so it is ahead of that tag.
- `vrag.land` (`make land ZIP=...`, D-11): the check and the landing of the zip that notebook produces, built while the notebook was under pre-run review so that nothing it runs changed.

Measured part: the baseline run on Kaggle T4s with open weights, its prereg check, and the published results. Done 2026-12-09: run `n11-20261209T131404Z`, landed in `results/raw/`, prereg FAIL (grounded-correct 68 of 100 against 90; answer correctness and the rerun pass). Results are in RUN-STATE. VR-01 is green after the verifier PASS (2026-12-09).

Does not deliver: ASR, TTS, the FastAPI orchestrator, the agent step, any NIM container (D-3), or any committed hosted output (D-2).

## Design
- Passages are shown to the LLM with short labels `[P1]..[Pk]`; the pipeline maps labels back to chunk ids. A label that maps to nothing is an unknown id. Short labels are easier for a small model to copy than path-style ids, and make "cited ids are a subset of retrieved ids" true by construction once the labels resolve.
- The citation check is lexical and deterministic (D-4 as amended by D-9): every cited label must resolve to a retrieved chunk that exists in the index, every claim sentence must carry 1 to 3 citations, a claim must say more than the question, and each cited passage on its own must hold the claim's numbers and at least one of its own content words. Rejected alternative: an LLM judge for support. It costs a model call per claim, is not reproducible within the prereg's 2-point rerun bound without care, and would need a second model the owner has not chosen.
- Correctness uses per-question key facts and distractors (D-9): an answer is correct when it states every key fact and no distractor. Citation accuracy needs every cited passage to hold an evidence span or the key facts. Rejected alternative: exact match on the gold answer, which fails every paraphrase.
- Exact vector search over the chunk matrix (pure Python for fakes, numpy for the real run). At a few thousand chunks this is fast enough; FAISS can come in N3.1 if retrieval time matters.
- Heavy ML dependencies sit in the optional `gpu` extra and are imported inside the backend constructors, so `uv sync` in CI installs none of them.

## Metrics on errors, timeouts and retries
Added 2026-12-07 (lesson L-16, carried over from gpu-cluster-scheduler); changed the same day at pre-run review 1 (D-13). The LLM call is made once per question: no retry, a 120-second timeout (`OpenAICompatClient.timeout`), and the same seed. Any `LLMError` (timeout, connection failure, HTTP error, malformed response) is caught in `TextRAG.answer` and recorded; any other exception stops the run, so a bug never becomes a quiet failed turn.

An LLM error is an infrastructure failure, not a result, so any LLM error fails the step (D-13):
- `evaluate run` writes the run, with `n_llm_errors` in the summary and no prereg block, and exits 3. The notebook records the step (`eval-r0`, `eval-r1` or `eval-norerank`) as `failed_step`, skips the later steps, and the run lands as partial.
- After 3 consecutive LLM errors (`MAX_CONSECUTIVE_LLM_ERRORS`: a hung or dead engine) the run stops at once and exits 4 with no summary, so a dead engine costs minutes, not 100 timeouts.
- Turns and their spans stream to disk as each question completes (config.json first, summary.json last), so a run that is stopped, by its budget or by consecutive errors, keeps the answers already given. Such a folder has no summary, is never judged, and lands as an incomplete part of a partial run (re-review item 11).
- The same holds for numerics failures, the fp16 guard on every turn (re-review item 1). Every request asks for the chosen token's log-probability, which leaves greedy output unchanged. A degenerate answer (`vrag.smoke.degenerate`, given the turn's passages: a run the passages hold verbatim, such as a copied table separator or a long literal, is not decay) or a token log-probability that is not finite or is below -20 fails the step like an LLM error: exit 3, no prereg block.
- The prereg verdict (`<RUN>-prereg.json`, written by `evaluate verdict` from r0 and r1, D-14) refuses any run with an LLM error or a numerics failure, so it is never computed over runs that had errors. Errors are not paired between the baseline and the rerun; that no longer matters, because a run with an error is never compared. A failed no-rerank run only makes the reranker gain unavailable.

Inside a written run, an errored turn keeps its place in every denominator. It is never dropped and never retried, and the summary always has `n_questions` equal to the size of the question set. It has an empty answer, `error` set to the message, `finish_reason` null, and an `LLM_ERROR` problem next to `EMPTY`. Per metric:
- `answer_correctness`: not correct (an empty answer states no key fact).
- `citation_accuracy`: not accurate.
- `exact_evidence_match`: no match (nothing is cited).
- `grounded_correct`: not grounded-correct.
- `citation_check_pass_rate`: the check fails.
- `retrieval_hit_at_k` and `retrieval_hit_at_search_k`: still measured, because retrieval runs before the LLM call. They can be true on an errored turn.
- `abstained`: not counted; an error is not an abstention.
- `counts`: the integer count behind each rate above, with the same rule per turn; the prereg thresholds and the seeded rerun are judged on these counts out of all the questions (D-12).
- `n_llm_errors`: the number of errored turns; any value above 0 means no prereg block and a failed step.
- `n_degenerate` and `n_bad_logprob`: answered turns whose `degenerate` reason is set, or whose `logprob_ok` is false. An errored turn has neither (both null), so it is counted only in `n_llm_errors`; any value above 0 means no prereg block and a failed step.
- `n_truncated`: answers whose `finish_reason` is `length` (they hit the 512-token cap). A truncated answer is not an error: it is scored as written, and the landing tool prints how many there were. An errored turn has no finish reason, so it is never counted here.
- Spans: the `llm` span has `ok: false`; `embed`, `search`, `rerank` and `cite` are still recorded.
