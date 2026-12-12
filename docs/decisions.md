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

## D-4: The citation check is a fixed lexical rule over labelled passages

**Date:** 2026-12-05 · **Decided by:** builder (engineering call at N1.1), for the engineering-manager or owner to confirm or overrule

**Context:** VR-01 needs a citation check: every cited chunk must exist, and the answer's claims must be supported by the text they cite. The check must be deterministic, so the prereg's seeded rerun (within 2 percentage points) tests the pipeline and not the checker.
**Decision:** Implemented in `src/vrag/cite.py`; the truth table is `tests/test_n11_cite.py`.
- The LLM sees passages labelled `[P1]..[Pk]` and cites them in square brackets. The pipeline maps labels back to chunk ids.
- A claim is a sentence or list item. Citations written after its full stop belong to it.
- The exact sentence "The provided documents do not answer this question." is an abstention. It passes the check, but it scores as neither correct nor citation-accurate (D-5).
- Otherwise an answer passes only if all of these hold:
  1. Every cited label resolves to a retrieved passage whose chunk id exists in the index (else `UNKNOWN_ID`).
  2. At least one claim is cited (else `NO_CITATIONS`), and every claim is cited (else `UNCITED_CLAIM`).
  3. Every number-bearing word in a claim appears in the text it cites (else `NUMBER_MISSING`).
  4. At least 60% of the claim's content words appear in the text it cites, after lowercasing, removing stopwords and folding plurals (else `UNSUPPORTED`).
**Strongest argument against:** Word overlap is a proxy for support. A faithful paraphrase can fail it, and a claim that negates its source ("is not encrypted" against "is encrypted") can pass it.
**Why it loses:** An LLM or NLI judge would need a second model the owner has not chosen. It would add a model call per claim and its own run-to-run noise. The lexical rule is free, reproducible and auditable per claim, and the number rule catches the commonest grounding error in these docs (ports, sizes, defaults). Answer correctness is scored separately (D-5), so a negation that slips past the check still fails correctness.
**Reopen if:** A manual review of the measured baseline finds that more than 10% of correct, faithful answers fail as `UNSUPPORTED`, or the owner wants a model-based support judge.

## D-5: EvalKit-style scorer: key facts for correctness, gold page for citation accuracy

**Date:** 2026-12-05 · **Decided by:** builder (engineering call at N1.1), for the engineering-manager or owner to confirm or overrule

**Context:** The PRD and Tech Spec name EvalKit for answer correctness and citation accuracy, but no EvalKit package exists in this workspace or on its dependency list. The prereg thresholds (correctness at least 80%, citation accuracy at least 90%) need a fixed, versioned rubric before the measured run.
**Decision:** `src/vrag/evaluate.py` implements the rubric as `vrag-evalkit-1`. Every summary records the rubric version.
- **Answer correctness:** each question carries key-fact groups. An answer is correct when every group has at least one alternative in it (case-insensitive, on word boundaries, so "6" does not match "16"). An abstention is not correct.
- **Citation accuracy:** the citation check passes (D-4), the answer did not abstain, and at least one cited chunk comes from the question's gold page.
- **Retrieval hit at k:** a chunk of the gold page is among the passages given to the LLM. The summary also reports hit at the first-stage search depth.
- **Question set:** each question records the question, the gold page path, a gold answer, the key facts and a verbatim `gold_quote` from the page. The loader requires every key fact to appear in its quote and in its gold answer. `verify-questions` checks every quote against the pinned snapshot.
**Strongest argument against:** Key facts can pass an answer that states the fact alongside a wrong claim, and can fail a correct paraphrase that the alternatives do not list.
**Why it loses:** The rubric is deterministic and auditable per question. Wrong extra claims are what the citation check is for. Alternatives can be added to the question set without changing the code.
**Reopen if:** The owner points to an EvalKit release to use instead (swap it in behind `score_turn`, keeping the rubric version in the results), or a manual review of the baseline disagrees with the key-fact verdict on more than 5% of questions.

## D-6: Corpus pinned to kubernetes/website 31bcbb6; snapshot not committed; chunks by heading with Hugo anchors

**Date:** 2026-12-05 · **Decided by:** builder (engineering call at N1.1, inside the owner's data choice in DATA_CARD.md)

**Context:** DATA_CARD left the snapshot commit to N1.1. Citations must resolve to a page and a section.
**Decision:**
- **Pin and scope:** `src/vrag/corpus.py` pins commit `31bcbb60202f8148265e25efcbba08bf9c0596b5` (main on 2026-12-05). It fetches only `content/en/docs/{concepts,tasks,tutorials}` (sparse, blobless, depth 1). That was 457 pages on 2026-12-05.
- **Manifest:** each snapshot writes a manifest with the commit, the licence (CC-BY-4.0) and a sha256 per file. It refuses any other checked-out commit.
- **Not committed:** the snapshot lives in gitignored `data/corpus/`.
- **Chunks:** the chunker splits pages at headings and keeps the source path, heading path and Hugo anchor (custom `{#id}` first, then the goldmark slug, with `-1`, `-2` for repeats). `{{% heading "whatsnext" %}}` and similar become their English text from the site's i18n file. Sections are cut into parts of at most 1,500 characters at paragraph breaks. On the pinned snapshot this gives 5,323 chunks with unique ids.
**Strongest argument against:** Committing the snapshot would make runs independent of GitHub.
**Why it loses:** The pin plus the per-file hashes give the same reproducibility, without 6 MB of third-party text in the repo. The question set commits only short quotes, with attribution (DATA_CARD).
**Reopen if:** The pinned commit stops being fetchable, or a question needs `reference/`.

## D-7: Open weights by default; hosted LLM only behind an explicit flag; the LLM choice stays with the owner

**Date:** 2026-12-05 · **Decided by:** builder (implements D-2 and D-3). The LLM itself is left open for the owner.

**Context:** D-2 and D-3 bind the backends. DATA_CARD lists nvidia/Nemotron-3.5-Bolt-E4B as the candidate LLM, with its card body to be read at N1.1.
**Decision:**
- **Backends:** `--backend local` runs the DATA_CARD embed and rerank weights directly (sentence-transformers and transformers, fp16 on T4) and an OpenAI-compatible LLM server on open weights (vLLM in the Kaggle notebook). `--backend hosted` swaps only the LLM for build.nvidia.com. Its results are labelled "hosted, network included", its key comes from `NVIDIA_API_KEY`, and its answers and response cache go only under gitignored `cache/hosted/`. A guard refuses any other path, and `tests/test_n11_hosted.py` breaks each piece to prove it.
- **Key hygiene:** keys are read at call time and never stored, logged or included in an error.
- **The LLM is the owner's choice:** the Kaggle notebook refuses to run while `LLM_MODEL` is empty.
- **Draft candidates, with licences checked on 2026-12-05 and recorded in DATA_CARD:**
  - nvidia/Nemotron-3.5-Bolt-E4B: OpenMDW-1.1. It has 8B total parameters, about 16 GB in BF16, so it does not fit one T4 in fp16, and thinking is on by default.
  - Qwen/Qwen3-4B-Instruct-2507: Apache-2.0, about 8 GB in fp16, no thinking mode. Proposed as the draft alternative.
**Strongest argument against:** Leaving the LLM open blocks the measured run until the owner decides.
**Why it loses:** The choice is the owner's under the project rules, and the CPU part does not need it.
**Reopen if:** The owner names the LLM. Record it here, set it in the notebook, and run the pre-run review (L-9).
**Status:** the owner named the LLM on 2026-12-05 (D-8); hosted labelling was tightened by D-9.

## D-8: LLM is Qwen/Qwen3-4B-Instruct-2507; the question set grows to 100 before any measured run (owner, 2026-12-05)

**Date:** 2026-12-05 · **Decided by:** owner (answers given in session on 2026-12-05; recorded by the builder)

**Context:** D-7 left the LLM to the owner, and the N1.1 question set had 45 questions.
**Decision:**
- **LLM:** Qwen/Qwen3-4B-Instruct-2507 on open weights (served by vLLM in the Kaggle notebook). The builder checked its licence on 2026-12-05: Apache-2.0, from the model's LICENSE file (https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/blob/main/LICENSE) and its Hugging Face metadata. It is about 8 GB in fp16 and has no thinking mode.
- **Excluded:** nvidia/Nemotron-3.5-Bolt-E4B is about 16 GB in BF16, so it does not fit one T4 in fp16 (DATA_CARD, Excluded).
- **Question set:** 100 questions before any measured run (55 more than at N1.1), authored for this repo. Every gold quote matches the pinned snapshot, the questions spread across pages and topics, and no question duplicates or leaks another. The format is D-9's.
- **D-4 and D-5 stay builder decisions.** A verifier reviewed them; D-9 records the amendments that followed.
**Strongest argument against:** A 4B model may fall short of the prereg's 80% correctness, where a larger model would not.
**Why it loses:** It fits one free T4 next to the embed and rerank models, the licence allows publishing its outputs, and the prereg publishes the result pass or fail.
**Reopen if:** The owner changes the LLM or the set size. The notebook's `LLM_MODEL` and this entry change together, and the pre-run review (L-9) is redone.

## D-9: Structured gold per question, per-passage citation judging, host-based hosted labelling, T4 precision guard (amends D-4 and D-5)

**Date:** 2026-12-05 · **Decided by:** engineering manager (direction after the N1.1 verifier FAIL), implemented by the builder before any measured run. The D-4 and D-5 entries above are kept as written; where they disagree with this entry, this entry wins.

**Context:** The verifier found that, under D-4/D-5:
- wrong claims passed the lexical check ("restartPolicy is Never", "Secrets stored encrypted");
- correct paraphrases failed it;
- correctness could be gamed by listing every option, or by a stray word;
- echoing the question while citing every passage scored well;
- the hosted label depended on the preset, not on where the request went.
**Decision:**
- **Question format (rubric `vrag-evalkit-2`):**
  - `key_facts`: 1 to 3 per question, all required. Each is a multi-word phrase, or a `re:` regex over the normalised answer, and negations are part of the fact (for example "not encrypted").
  - `distractors`: phrases or regexes whose presence makes an answer wrong (the other enum values, swapped numbers and names).
  - `evidence`: one or more exact spans of the gold page, each at least 4 words. `verify-questions` checks each span against the pinned snapshot, and checks that it sits inside one chunk.
  - Every question carries `evidence_source` (its kubernetes.io URL) and `evidence_licence` (CC-BY-4.0).
- **Checks on every question:**
  - each key fact appears in the evidence;
  - the gold answer states every key fact and no distractor;
  - no key fact appears in the question itself, so an echo cannot pass;
  - the question does not copy its evidence: no shared run of 3 content words, and at most 60% of its content words in the evidence.
- **Checks across the set:** no duplicate or near-duplicate questions (content-word Jaccard of 0.7 or more), and no question whose own text satisfies another question's key facts.
- **Answer correctness:** every key fact and no distractor appears in the answer. An abstention is not correct.
- **Citation accuracy:**
  - The citation check passes and the answer did not abstain.
  - Every cited passage, judged on its own (not the union of passages), contains an evidence span or all the key facts. Any page that holds the evidence counts, not only the gold page.
  - No cited claim states a distractor.
- **Retrieval hit at k:** a passage given to the LLM contains an evidence span (or all the key facts).
- **Citation check (replaces D-4 rule 4):**
  - At most 3 citations per claim (`TOO_MANY_CITATIONS`).
  - A claim with no content words beyond the question's own is `ECHO`.
  - Each cited passage must contain the claim's numbers (`NUMBER_MISSING`) and at least one of the claim's own content words (`IRRELEVANT_CITATION`). Words of 5 or more letters also match inside a passage word, so "encrypted" finds "unencrypted".
  - The 60% overlap bar is gone. "no" and "not" are not stopwords.
  - A bare "Yes." or "No." joins the claim after it.
  - The check stays gold-free. Wrong-but-relevant claims are caught by the distractors and the evidence rule in the scorer.
- **Hosted labelling (tightens D-7):**
  - The client labels itself from the URL's host. Any host that is not localhost or a loopback or private address, and any `*.nvidia.com` host, is "hosted, network included".
  - A hosted client always caches under `<root>/cache/hosted/`.
  - A root inside the repo other than the repo root is refused.
  - The gitignore pattern is `**/cache/hosted/`.
  - The CLI's hosted branch goes through `hosted_client`. A CLI-level test runs it against a fake hosted server and fails if any answer text lands outside `cache/hosted/`.
- **T4 precision guard:**
  - At load, each embed and rerank model runs probe inputs in fp16 and in fp32.
  - It falls back to fp32 on NaN or Inf, or when the two disagree (embeddings: minimum cosine below 0.99; rerank: Pearson below 0.98, or a different top passage).
  - The precision used goes into config.json.
- **Notebook:** clones a tag, never a branch, and adds a `--no-rerank` run so the reranker's gain is reported.
**Strongest argument against:** Hand-written facts and distractors are only as good as their author. A correct answer phrased outside the alternatives still fails, and a wrong claim the distractors do not anticipate still passes.
**Why it loses:**
- Each verdict is deterministic and auditable against the question row.
- The adversarial tests (`tests/test_n11_adversarial.py`) pin the known failure cases on the real question set.
- A model-based judge would need a second model the owner has not chosen.
**Reopen if:** A manual review of the measured baseline disagrees with the verdict on more than 5% of questions, or the owner chooses a model-based judge.

## D-10: The prereg's 90% bar applies to grounded-correct (owner, 2026-12-05)

**Date:** 2026-12-05 · **Decided by:** owner (recorded by the builder on 2026-12-06, before any measured run)

**Context:** The N1.1 re-check showed that citation accuracy alone can be gamed: an answer that echoes the question, adds one word from the top passage and cites that passage looks citation-accurate without answering. It also showed that negated answers ("does not allow overlap", "JSON rather than text") were scored as correct.
**Decision:**
- **Prereg (docs/prereg.md):** "Answer correctness at least 80% and grounded-correct (correct and citing a passage that contains the gold evidence) at least 90% on the question set." The seeded-rerun item names answer correctness and grounded-correct.
- **Metrics:** the scorer (rubric `vrag-evalkit-3`) reports three:
  - citation accuracy (D-9);
  - exact evidence match: a cited passage holds a gold evidence span verbatim;
  - grounded-correct: the answer is correct, has an exact evidence match, passes the citation check, and no cited claim states a distractor or negates a key fact (tightened 2026-12-06 after the final re-check).
  Only grounded-correct is judged against the 90% bar. The PRD and `PREREG_VALUES` in `tests/test_w01_scaffold.py` were changed on purpose to match.
- **Negation (builder, under this direction):**
  - A key fact or distractor counts as stated only outside a negation. A match right after "not", "never", "no longer", "nor", "rather than" or "instead of" (with at most one word between) does not count. The negation also covers a bare coordinated pair ("does not wait or skip"), but never runs past a comma or a new clause ("does not wait, or it skips" still states "skips"; verifier finding, 2026-12-06). Limit: a negation further back, or over a longer list, is not seen; a contradictory claim no distractor anticipates still passes (D-9).
  - A cited claim that negates a key fact counts as a distractor claim.
  - The loader test negates every key fact of every question four ways and requires each variant to be rejected.
  - Entries with regex syntax must carry the `re:` prefix; the loader rejects them otherwise.
**Strongest argument against:** Grounded-correct requires the exact span, so a correct answer that cites a different passage that also states the fact fails it. That is stricter than citation accuracy.
**Why it loses:** The bar is meant to show the answer came from the gold evidence, and citation accuracy, which accepts any passage stating the key facts, is still reported next to it.
**Reopen if:** The owner changes the bar, or a manual review of the baseline finds that more than 5% of correct answers cite a non-gold passage that fully supports them.

## D-11: The results zip is untrusted; `vrag.land` checks it against the contract, refuses hosted output, and lands failed runs as partial

**Date:** 2026-12-07 · **Decided by:** builder (engineering call at N1.1, for the engineering-manager or owner to confirm or overrule)

**Context:** The measured baseline comes back from Kaggle as one zip that goes into `results/raw/` and is then committed in a public repo. D-2 forbids publishing any hosted output. The notebook and the code it runs were under pre-run review, so the landing check could not be built into them.
**Decision:** `python -m vrag.land <zip>` (`make land ZIP=...`) in `src/vrag/land.py`; its tests are `tests/test_n11_land.py`.
- **Untrusted input:** members are checked before anything is written (absolute paths, `.` and `..`, backslashes, symlinks and other special files, encrypted members, weights `.safetensors .bin .pt .gguf` and similar, duplicate names, more than 64 members, 32 MiB per file, 64 MiB in total, any layout other than `results/raw/<run>-{r0,r1,norerank}/{config,summary}.json, {turns,spans}.jsonl`, `<run>-session.json`, `<run>-vllm.log`). Files go into a fresh temporary folder that is deleted afterwards, and nothing from the zip is run. Files that look like they hold a key or token are refused.
- **Contract:** 100 turns per run with exactly the ids of `data/questions/k8s_text_v1.jsonl`, every field typed, scores consistent with each other, summaries recomputed from the turns, rubric `vrag-evalkit-3`, provenance (git sha equal to the tag's commit, questions and prereg hashes, model revisions, GPU, driver, `failed_step`), and a seeded rerun that matches the baseline's configuration.
- **Hosted output (D-2):** refused, not quarantined. Any hosted label, hosted backend or non-local endpoint makes the whole zip fail and nothing lands; the temporary copy is deleted. Quarantine would keep NVIDIA-generated text on disk inside the working tree for a later accident to commit.
- **Failed runs:** a zip whose session file has `failed_step` lands labelled `partial` (in `<run>-landing.json` and in the printed compute-log row and commit message). Run folders that exist are still checked in full.
- **No overwrite, no side effects:** an existing file or folder of the same run stops the landing; nothing is edited in `docs/` or the catalog, and nothing is committed or pushed.
**Strongest argument against:** Refusing the whole zip for one hosted turn blocks landing the rest of an otherwise good run.
**Why it loses:** A mixed run cannot be published as one run, and the owner can re-run the affected step on open weights. Landing part of it would need a rule for which parts are safe, which is the kind of rule that fails quietly.
**Reopen if:** The notebook starts writing a separate hosted-comparison folder (the layout allow-list then needs that folder), or NVIDIA allows publishing hosted output.

## D-12: Grounded-correct counts out of all 100 questions (owner, 2026-12-07; amends D-10)

**Date:** 2026-12-07 · **Decided by:** owner (the option "90% of all 100 questions (Recommended)", chosen 2026-12-07 at pre-run review 1; recorded by the builder; reworded twice on 2026-12-07, at the re-review and at the diff check, so that it holds only what the owner chose; the builder's readings are notes in D-13). This amends D-10. docs/prereg.md is not edited: this entry records how its words are read.

**Context:** The first pre-run review (L-9) asked how the prereg's bars are read: out of which questions grounded-correct is counted, and how the 80% correctness bar relates to the 90% grounded-correct bar.
**Decision:**
- The owner chose "90% of all 100 questions". Grounded-correct counts out of all 100 questions, as written: at least 90 of the 100 must be grounded-correct.
- The 80% correctness bar stays and is reported, but it is implied by the 90% bar, and this decision says so.
**Reopen if:** The owner changes the prereg (a new dated line in docs/prereg.md, before any measured run).

## D-13: Pre-run review 1 fixes: failed steps, LLM errors, smoke, pinned revisions, engine settings (engineering manager, 2026-12-07)

**Date:** 2026-12-07 · **Decided by:** engineering manager (direction after the first pre-run review of the N1.1 notebook returned NOT READY), implemented by the builder before any measured run. Amends D-9 (precision record) and D-11 (the landing contract).

**Context:** The review found:
- a failed notebook cell lost everything (no session record, no zip);
- an LLM error was scored as a wrong answer, so an engine failure would have been published as a prereg FAIL;
- the zip as drafted would have been refused by `vrag.land`;
- the repeatability check compared floats;
- model revisions, step time limits and several engine settings were left to defaults.
**Decision:**
- **Steps.** The notebook runs every step through `run()`/`measured()`, ported from train-to-serve N2.1. Each step is its own process group with a time budget and a kill, and the session has a 9-hour deadline (Kaggle allows 12). A failure records `failed_step`, `error` and `error_tail` and skips the later steps. The session and zip cells always run, and the engine is always stopped first. The steps, in order, are `vrag.land.STEPS`.
- **LLM errors (findings 3, 9).** `evaluate run` exits 3 on any LLM error, with `n_llm_errors` in the summary and no prereg block. It exits 4, writing nothing, after 3 consecutive errors (a hung engine). The 120 s client timeout stays. `evaluate verdict` refuses runs with errors.
- **Verdict (finding 5, applying D-12 and D-14).** `evaluate verdict` writes `<RUN>-prereg.json` on integer counts out of all the questions, never floats. Which run is judged is the owner's choice, D-14:
  - the bars are judged on r0 only (`baseline`, `baseline_pass`); r1 is not judged against them;
  - the repeatability check (`rerun`, `rerun_pass`) passes when r1's counts are within 2 of r0's on each metric. The code applies "each metric" to the two the prereg names, answer correctness and grounded-correct;
  - it holds both runs' counts and the differences;
  - since the re-review it is computed from r0 and r1 only. The reranker gain (r0 against the no-rerank run) is recorded as unavailable, with the reason, when that run failed, and the verdict step still runs after a failed `eval-norerank`.

  `vrag.land` recomputes it and refuses a file that differs.
- **LLM smoke and fp16 guard.** `evaluate llm-smoke` runs 3 questions before r0. Every answer must:
  - come back without an LLM error;
  - be non-empty and cite a passage (`[P`);
  - not be degenerate;
  - have a finite log-probability of at least -20 for every generated token.

  The last check is the LLM's float16 sanity guard. A parity check against float32, like the embed and rerank ones, is not possible: Qwen3-4B in float32 (about 16 GB) does not fit a 15 GB T4, and the T4 has no bfloat16.
- **Precision record (amends D-9).** `embed_precision` and `rerank_precision` hold `"float16"` or `"float32"`. The check behind each (requested, used, finite, agreement, minimum, fallback) is in `embed_precision_check` and `rerank_precision_check`.
- **Revisions (finding 8).** Every load passes `revision=` at the commit in `vrag.backends.MODEL_REVISIONS`, and vLLM gets `--revision` and `--tokenizer-revision`. The builder read the commits from the Hugging Face API on 2026-12-07 without downloading weights; they equal the reviewer's. They are recorded in DATA_CARD and in every run (`model_revisions`, and each config's `*_revision`).
- **Engine (finding 10).** vLLM 0.32.0 is pinned: the cu129 build from the vLLM wheel index (inference-bench's reviewed path). Review 1 used PyPI's build on CUDA 13 or later; since the re-review the cu129 build is used on every driver (below). The serve flags are `--generation-config vllm` and `--attention-backend TRITON_ATTN`; both were checked in the v0.32.0 source (`vllm/engine/arg_utils.py`, `vllm/v1/attention/backends/registry.py`; TRITON_ATTN supports every compute capability and float16). Each request sends temperature 0, top_p 1, top_k -1, repetition_penalty 1 and seed 0. Every turn records `finish_reason`, and the summary counts truncations at 512 tokens (`n_truncated`).
- **Landing contract (amends D-11).** The session file must carry:
  - `commit`, `failed_step`, `error`, `error_tail` and `steps_min`;
  - `prereg_sha256`;
  - `model_revisions`, equal to the pinned commits;
  - `model_licences`, equal to DATA_CARD's.

  The zip must carry `<RUN>-pip-freeze.txt`, `<RUN>-llm-smoke.json` (passing, unless the run failed at or before the smoke) and `<RUN>-prereg.json` (required when nothing failed, and equal to what the summaries give). In a failed run the environment fields a failed setup cannot know may be null (`PARTIAL_MAY_BE_NULL`). The landing fixtures come from the real `evaluate run`, `llm-smoke` and `verdict` commands, and a test runs the notebook itself on CPU with stand-ins and lands its zip.
- **Re-review of 9d829d6 (READY, with these changes before the tag; 2026-12-07):**
  - **fp16 guard on every turn.** Every eval request asks for the chosen token's log-probability (greedy output is unchanged). Each turn records `degenerate` (smoke's rule), `min_logprob` and `logprob_ok` (finite and at least -20). The summary counts `n_degenerate` and `n_bad_logprob`. Either above 0 exits 3, like an LLM error, with no prereg block: a numerics failure is never published as a prereg FAIL.
  - **Hosted check by host.** `vrag.land` refuses only URLs on NVIDIA's hosted-endpoint hosts (`vrag.hosted.HOSTED_ENDPOINT_HOSTS`), so an error message naming www.nvidia.com or docs.nvidia.com no longer refuses a failed run's zip.
  - **Streaming.** Turns and spans stream to disk as they complete, after config.json; summary.json is written last. A run stopped by its budget, or after 3 consecutive errors, keeps its answers and lands partial (`incomplete_runs` in the landing record).
  - **One install path.** The cu129 build of vllm 0.32.0 is used on every driver; this replaces the PyPI branch for CUDA 13 above.
  - **Other changes:**
    - uv is pinned (`uv==0.11.21`);
    - the gpu extras have upper bounds (sentence-transformers <7, transformers <6);
    - gpu-check requires 2 Tesla T4s;
    - venv-check records the package versions once;
    - the verdict printout cannot stop Run All;
    - a truncated smoke answer fails the smoke.
- **Diff check of 0380905 (NOT READY on one item; 2026-12-07):**
  - **Degenerate rule and copied text.** On every eval turn the degenerate rule must not flag text the answer copied: at the pin, 48 files of content/en/docs hold a run of 20 or more of one visible character, 28 of them in the three sections the corpus uses, and 13 of the 100 gold pages. Two changes:
    - a character run or a repeated-word run that the turn's own passages hold verbatim (the same character or word, repeated the same number of times) is not counted;
    - table and rule characters (`-=_─│|*#~.:`) and spaces never form a decaying run.

    Real garbage (20 of one letter or symbol, or 6 repeats of one word, that the passages do not hold) still fails. `vrag.land` recomputes the rule from the answer alone. That can only flag more, so a set `degenerate` must hold without the passages; the passages are not in the zip, so a cleared one cannot be re-checked.
  - **Atomic summary.** summary.json is written through a hidden temporary file next to the run folder and renamed into place; the notebook's zip leaves hidden files out.
  - **Hosted check inverted.** Any nvidia.com host is hosted unless it is a text host (`nvidia.com`, `www`, `docs`, `developer`, `download`), with or without a scheme, with ports, subdomains, a trailing dot and userinfo (`vrag.hosted.nvidia_hosted_hosts`). Bare `nvidia.com` is on the text list too, so that a plain mention in an error message does not refuse a failed run.
  - **The no-rerank run and the verdict.** When `eval-norerank` failed, `<RUN>-prereg.json` is still required, since r0 and r1 decide the verdict.
  - **Log-probability rule.** `logprob_ok` false needs `min_logprob` below -20 or null.
  - **GPU names.** gpu-check, and land for a complete run, accept 2 GPUs named `(Tesla |NVIDIA )?T4`.
- **Builder notes (the readings behind D-12 and D-14, which hold only the owner's choices):**
  - D-12: the 80% bar is implied by the 90% bar because a grounded-correct answer is a correct one, so 90 grounded-correct answers are at least 90 correct ones. Both bars count out of all n_questions questions.
  - D-14: "each metric" is applied to the two metrics the prereg names for the rerun, answer correctness and grounded-correct. The counts are compared as integers. r1 is not judged against the bars.
  - The -20 log-probability bound adds nothing beyond "finite, not clamped". Under greedy decoding the chosen token is the most likely one, so its log-probability is at least -ln(151,936) = -11.93 for Qwen3's vocabulary. A value below -20 can only be the -9999 that vLLM writes for -inf; NaN is caught as not finite.
**Strongest argument against:** The notebook and the contract grow, and a stricter contract refuses more zips.
**Why it loses:** Every new rule is one the notebook's own output is tested against, and a refused zip costs a rerun. The alternatives are a lost session, or an engine failure published as a prereg FAIL.
**Reopen if:** A real Kaggle run shows a budget is too tight (raise it, with the run's `steps_min` as evidence), or the T4 install path changes (follow inference-bench's next review).

## D-14: r0 is judged; r1 must agree with it within 2 (owner, 2026-12-07)

**Date:** 2026-12-07 · **Decided by:** owner (the option "Judge r0; r1 within 2 (Recommended)", chosen 2026-12-07 at the re-review of 9d829d6; recorded by the builder).

**Context:** The question put to the owner: which of the two runs, the baseline (r0) or the seeded rerun (r1), carries the bars. The builder's readings of this choice are notes in D-13.
**Decision:**
- r0 is the measured result, and it must clear the bars.
- r1 exists to show the run is reproducible. It must agree with r0 to within 2 questions on each metric. If it does not, the repeatability check fails and the page says so.
**Reopen if:** The owner changes the prereg (a new dated line in docs/prereg.md, before any measured run).

## D-15: Pre-run review 2 fixes: vllm 0.34.0 on CUDA 13 drivers, a locked venv, a backend smoke, no raising cell (builder, 2026-12-09)

**Date:** 2026-12-09 · **Decided by:** builder (the fixes a second pre-run review of the notebook asked for when it returned NOT READY on `n11-measured-v1`). Amends D-13's install path and landing contract.

**Context:** The review found that the notebook installed the cu129 build of vllm 0.32.0 on every driver, on the stated ground that inference-bench had proven that path on a T4. It had not: inference-bench's Kaggle sessions ran on driver 580.178.04, which reports CUDA 13.0, so its notebook took its CUDA 13 branch, `vllm==0.34.0` from PyPI with torch 2.14.0+cu130 (`results/n21-run2/session.json` and `pip-freeze.txt` in inference-bench). Its cu129 branch has never run. The review also found that the last cell raised (Kaggle may not keep a failed version's output), and asked for the minors below.
**Decision:**
- **Install (MAJOR-1).** `vllm_choice` follows inference-bench's notebook:
  - on CUDA 13 or later, `vllm==0.34.0` from PyPI, with every package pinned by `notebooks/kaggle/venv-cuda13.txt` (`uv pip install -c`), branch `cuda13-pypi`;
  - on an older driver, the cu129 build of vllm 0.32.0 from the vLLM wheel index, kept only as a fallback and labelled `cu129-untried`, since no session has run it.

  The session records `install_branch`, and `vrag.land` checks that it fits `driver_cuda` and `vllm_spec`.
- **Compatibility, checked without weights.**
  - vllm 0.34.0 requires `transformers>=5.16.1,<5.23.0` (its wheel metadata).
  - `uv pip compile` for Python 3.11 on x86_64 Linux resolves vllm 0.34.0 with the gpu extra to transformers 5.22.2, sentence-transformers 6.3.0, huggingface-hub 2.6.0, tokenizers 0.23.3, torch 2.14.0 and numpy 2.3.5. It resolves the same offline from uv's cache. These sit inside the gpu extra's bounds (`transformers>=4.51,<6`, `sentence-transformers>=5,<7`), so pyproject.toml is unchanged.
  - The lock agrees with inference-bench's Kaggle pip freeze on all 198 packages the two share. The extra ones are sentence-transformers and its dependencies.
  - The serve flags were checked in the vLLM v0.34.0 source (`vllm/engine/arg_utils.py`, `vllm/v1/attention/backends/registry.py` and `triton_attn.py`): `--attention-backend TRITON_ATTN` (every compute capability, float16), `--tokenizer-revision`, `--seed`, `--generation-config vllm`, `--no-enable-prefix-caching` and `--dtype half` all exist.
  - The pinned Nemotron embed and rerank remote code (`llama_bidirectional_model.py` at the pinned commits) loads and runs under transformers 5.22.2, sentence-transformers 6.3.0 and torch 2.14.0 on CPU. The real `NemotronEmbedder` and `NemotronReranker` ran in float16 on a two-layer random-weight copy of each model's config, so no weights were downloaded. `tools/remote_code_check.py` repeats this check.
- **Backend smoke (3).** A new step, `backend-smoke`, runs right after `venv-check` (budget 20 minutes). `python -m vrag.evaluate backend-smoke` runs the real embed and rerank code on GPU 0 on the four probe passages:
  - `NemotronEmbedder` and `NemotronReranker`, each with its fp16 precision check;
  - `NumpyStore` search;
  - a rerank.

  A load or CUDA error becomes the failed step within minutes, before the engine starts. `<RUN>-backend-smoke.json` is in the zip; `vrag.land` requires it once the step has run, and checks its pins and precisions.
- **No cell raises (MAJOR-2).** The last cell prints a `!! FAILED` banner, as in inference-bench and train-to-serve. `failed_step` stays in the session record, and the zip is written either way.
- **Fresh working folder (5).** The first step refuses a non-empty `/kaggle/working`, apart from Kaggle's and Jupyter's own files. The session records a commit and venv versions only from this session's own clone and venv check. The zip holds only this run's `<RUN>-*` files. The first cell says to use Save Version, then Save & Run All.
- **HF_TOKEN (6).** An optional Kaggle secret, used only if attached. It is never printed; the session records only `hf_token_set`.
- **Hosted scan (7).** In the session record, which holds error text and output tails, `vrag.land` refuses only a request to a hosted inference endpoint (`vrag.hosted.hosted_requests`): a host under `api.nvidia.com`, `nvcf.nvidia.com` or `build.nvidia.com`, or any other non-text nvidia.com host addressed at a versioned API path (`/v1/...`). The package indexes, forums, catalogue and download pages that pip and CUDA errors cite no longer refuse a failed run. Records of model output (the LLM smoke record) keep the full rule: any non-text nvidia.com host. Configs and turns keep their label and URL checks. D-2 is unchanged.
- **Device order (8).** `CUDA_DEVICE_ORDER=PCI_BUS_ID` is set and recorded (`cuda_device_order`), and `vrag.land` requires it.
- **Tag.** The notebook clones `n11-measured-v2`. `n11-measured-v1` stays where it is.
**Strongest argument against:** vllm 0.34.0 is a different engine version from the one D-13's engine flags were read against (0.32.0).
**Why it loses:**
- It is the version that has actually run on a Kaggle T4 at this driver, and a CUDA 12.9 build on a CUDA 13 driver has never run there.
- The serve flags the run depends on are checked against the session's `llm_serve_args`.
- The LLM smoke, the per-turn numerics checks and the new backend smoke fail the run, rather than score it, if the engine or the models misbehave.
**Reopen if:** Kaggle's driver drops below CUDA 13 (the untried branch would then run first, and needs its own review), or the backend smoke or the LLM smoke fails on 0.34.0.

## D-16: Standing go to push main and tags after a READY review or a verifier pass (owner, 2026-12-09)

**Date:** 2026-12-09 · **Decided by:** owner (the option "Yes, standing go (Recommended)", chosen 2026-12-09 in the question widget; recorded by the builder).

**Context:** Claude pushed main (d525f74..0831fe0, at 13:08:29Z) and the tag `n11-measured-v2` before the N1.1 Kaggle run started at 13:14:04Z, after pre-run review 3 returned READY. No explicit go from the owner for that push existed then. The owner's push approvals so far were all on 2026-12-05. The owner's 2026-12-09 04:55Z answer "Run each when ready" covered the free Kaggle runs and said nothing about pushes. The owner was told on 2026-12-09 at about 15:35Z, in the question widget.
**Decision:**
- The question: "From now on, may I push main and tags to the biplob819 repos whenever a fresh review says READY or a verifier passes?"
- The owner's answer: "Yes, standing go (Recommended)".
- This covers pushes from then on. It does not approve the 13:08Z push after the fact; that push is recorded as made without an explicit go.
**Reopen if:** The owner withdraws or narrows the go.

## D-17: N2.1 speech models and venv: Parakeet TDT 0.6B v3 through transformers, Kokoro-82M, one locked venv (builder, 2026-12-09)

**Date:** 2026-12-09 · **Decided by:** builder (engineering). The owner confirms or replaces the models through the reading `speech_models` (OWNER TO SET in `vrag.voice_prereg`); no measured run starts before that.

**Context:** VR-02 needs an open-weight ASR and TTS that run on a Kaggle T4 next to embed and rerank (D-2, D-3: no NIM or Riva container, no hosted output). The DATA_CARD listed nvidia/parakeet-tdt-0.6b-v2 and Kokoro-82M. Read from the Hugging Face API on 2026-12-09 (no weights downloaded):
- parakeet-tdt-0.6b-v2 (CC-BY-4.0, commit `c00e38779b028d48624b08ab3d9909952db43901`) holds only a `.nemo` checkpoint, so it needs NeMo;
- parakeet-tdt-0.6b-v3 (CC-BY-4.0, commit `541d1f99c6b0c3cd0b11a95167540bb8edefd82b`) also holds `model.safetensors` and a transformers config, and transformers 5.22.2 (already in the N1.1 lock, D-15) ships `ParakeetForTDT` / `AutoModelForTDT` and `ParakeetFeatureExtractor`;
- hexgrad/Kokoro-82M (Apache-2.0, commit `f3ff3571791e39611d31c381e3a41a3af07b4987`) runs with the `kokoro` 0.9.4 package (Apache-2.0), which uses misaki 0.9.4 (Apache-2.0) for phonemes.
**Decision:**
- ASR is nvidia/parakeet-tdt-0.6b-v3 in fp32 through transformers (`vrag.asr.ParakeetASR`), at the pinned commit, with librosa resampling anything that is not 16 kHz. TTS is Kokoro-82M with voice `af_heart` (`vrag.tts.KokoroTTS`); its config, weights and voice files are fetched at the pinned commit with `hf_hub_download(revision=...)`. Both reject a revision that is not 40 hex (as D-13).
- One venv. `uv pip compile` of the N1.1 inputs plus `librosa>=0.10`, `soundfile>=0.12`, `kokoro==0.9.4`, `misaki[en]==0.9.4` and the spaCy `en_core_web_sm` 3.8.0 wheel, with the N1.1 lock as constraints, for Python 3.11 on x86_64 Linux, resolves with all 204 N1.1 pins unchanged and 49 added (`notebooks/kaggle/venv-n21-cuda13.txt`, made by `tools/lock_kaggle_venv_n21.sh`; it resolves the same offline from uv's cache). The speech packages are not added to pyproject.toml: the notebook installs them explicitly with `-c` the lock.
- Only the CUDA 13 branch is locked for N2.1. On an older driver the notebook fails its first step rather than install an unpinned venv.
- ASR and TTS run in the eval process on GPU 0 with embed and rerank; vLLM keeps GPU 1.
**Strongest argument against:** v2 is the checkpoint the PRD names and the better-known English model; v3 is multilingual, and its English WER may differ.
**Why it loses:** v2 needs NeMo, which brings its own torch, lightning and hydra pins next to vLLM's (the kind of clash L-17 records) and a second process. v3 has the same licence and size, runs in the venv that already passed N1.1's review, and the measured WER is reported whatever it is.
**Reopen if:** the owner's `speech_models` reading names other models; the pre-run review finds that Parakeet through transformers 5.22.2 or Kokoro on the Kaggle image fails; or GPU 0 runs out of memory with embed, rerank, ASR and TTS together.

## D-18: N2.1 measurement method: spoken form, WER, voice-to-voice, repeats (builder, 2026-12-09)

**Date:** 2026-12-09 · **Decided by:** builder (engineering). It sets how the numbers are computed. How the prereg's lines are read (which audio, which WER aggregate, how latency is pooled, the speak mode, whether quality is judged again) is the owner's, and stays OWNER TO SET in `vrag.voice_prereg.READINGS`.

**Context:** The prereg says "End-to-end voice-to-voice latency p50 under 2.5 seconds" and "ASR word error rate under 8% on the recorded questions". Neither says how a question is spoken, how WER is normalised, or where voice-to-voice starts and ends.
**Decision:**
- **Spoken form.** Each of the 100 questions has a spoken form, the text a reader or a synthesiser says and the WER reference, made by a fixed rule (`vrag.voice_eval.spoken_form`, rule `vrag-spoken-1`): `kubectl` is "kube control" and `KUBECONFIG` "kube config"; a file name `x.yml` is "x dot yml"; camelCase is split ("NodePort" is "Node Port"; QoS, IPv4 and IPv6 are kept); hyphens become spaces; backticks are dropped; digits stay as written. `data/questions/k8s_voice_v1.jsonl` is that rule's output, each row tied to its question by sha256; a changed question is refused until the file is remade.
- **WER.** One normaliser on both sides (`vrag.asr.normalise`): case and punctuation folded, hyphens split, camelCase split, letters and digits split, digits and thousands written as words. Word alignment is the minimum edit distance, ties broken toward a substitution and then a deletion, so the counts are deterministic. Corpus WER (total errors over total reference words) and the mean of per-question WERs are both written. An ASR error gives an empty transcript, so WER 1.0. An empty transcript without an error is a result, not an error.
- **Voice-to-voice** is measured on one `perf_counter` clock from the start of the `asr` span (the end of the question; batch ASR) to the first audio chunk out of TTS. It covers every stage and the gaps between them. It is null on a turn with any error.
- **Spans.** N1.1's format with the stages `asr`, `embed`, `search`, `rerank`, `llm` (with `ttft_ms`, from the streamed answer), `cite` and `tts` (with `ttfa_ms`). Percentiles are nearest-rank, so every p50 and p95 is a measured value.
- **Speak mode.** Only `after-check` is built: the answer streams in, the citation check runs, then TTS says the checked answer without its [P1] labels.
- **Fallback turns** (added 2026-12-10, builder, after the owner's D-20; the mode is now `after-check-pass`). A turn whose answer fails the citation check says `vrag.voice.FALLBACK_TEXT` instead. Its voice-to-voice runs from the start of ASR to the first fallback audio, which is what the caller waits for before hearing anything. Fallback turns stay in the pooled p50 that the 2.5 s bar is read on. The summary also reports `voice_to_voice_answered`, the same distribution without fallback turns, and `n_fallback`, the fail count. A fallback is a result, not an error: it does not fail the step. The thresholds are unchanged.
- **Repeats.** Three repeats (`v0`, `v1`, `v2`) of the 100 questions with the same seed, each after 2 warm-up turns that are not recorded. A failed warm-up stops the repeat. `v1` against `v0` is the seeded rerun (as D-14, within 2 questions on answer correctness and grounded-correct).
- **Failures.** Any ASR, LLM or TTS error, bad answer audio or numerics failure in a repeat fails its step (exit 3) and is never judged; 3 errored turns in a row stop it (exit 4). As D-13.
- **Verdict.** The bars are strict ("under"): 8.00% WER and 2500 ms fail. WER is compared on integer counts, or on exact fractions for the mean.
**Strongest argument against:** A fixed rule can produce a spoken form a person would not say ("Mongo DB's"), and a recorded reader may say it differently, which counts as ASR error.
**Why it loses:** The rule is deterministic and its output is committed, so a reader reads the committed text and every row can be checked. If the owner's recordings depart from it, the rule is changed and the file remade before the run, in the open.
**Reopen if:** the owner's readings or recordings need a different spoken form, or the pre-run review finds the normaliser folding something it should not.

## D-19: N2.1 readings: the owner records the questions privately; Parakeet v3 and Kokoro; corpus WER, pooled p50, after-check, quality reported (owner, 2026-12-09)

**Date:** 2026-12-09 · **Decided by:** owner (answers in the question widget, 2026-12-09 at about 17:20Z; recorded by the builder). This sets the readings D-18 left OWNER TO SET. The thresholds in docs/prereg.md are unchanged.

**Context:** N2.1 was built on CPU with every reading of the voice prereg OWNER TO SET (D-17, D-18). Three questions were put to the owner.
**Decision:**
- Question 1: "voice-rag-reference N2.1 (voice loop): how should the spoken test questions be made? Word error rate (your target: under 8%) is judged on this audio, and the prereg says "on the recorded questions". Recording means reading the 102 short questions aloud once, about 15–20 minutes."
  - The owner's answer: "I record, private (Recommended)". The option read: "You record them. The audio sits in a private Kaggle dataset, and the public repo holds only a list of file checksums, so your voice isn't published."
- Question 2: "voice-rag-reference N2.1: which speech models? Recommended: NVIDIA Parakeet TDT 0.6B v3 for speech recognition (CC-BY-4.0, runs through transformers, no NeMo needed) and Kokoro-82M for speech output (Apache-2.0). Both are pinned to exact versions and run on your own Kaggle GPU, not hosted."
  - The owner's answer: "Parakeet v3 + Kokoro (Recommended)".
- Question 3: "voice-rag-reference N2.1, the scoring choices, as recommended: word error rate = total errors / total words across all questions; the 2.5 s latency target uses one median over all three repeats pooled; the answer is spoken only after the citation check passes (the PRD's order, built); voice answer quality is reported next to N1.1's text results, not judged again against the 80%/90% bars. Accept these?"
  - The owner's answer: "Accept all (Recommended)".
**Recorded as** (builder, the mapping only): `vrag.voice_prereg.READINGS` = `question_audio: recorded`, `speech_models: confirmed` (D-17's pins), `wer_aggregate: corpus`, `latency_pooling: pooled`, `speak_mode: after-check`, `voice_quality: report`. The recordings live only in the owner's private Kaggle dataset `biplob819/vrag-voice-questions`. The repo commits only their checksum manifest, `data/questions/k8s_voice_v1_audio_manifest.json`, and refuses audio files (`.gitignore`, tests/test_n21_recording.py). The kit is in `docs/recording/`.
**Noted for the pre-run review** (builder; facts, nothing decided):
- The question set has 100 questions, not 102. The warm-up turns reuse recorded questions.
- The built `after-check` mode speaks the answer after the citation check has run, whether the check passed or not. Question 3 says "only after the citation check passes". What is spoken when the check fails is not changed without the owner.
**Reopen if:** The owner changes an answer, or the prereg (a new dated line in docs/prereg.md, before any measured voice run).

## D-20: N2.1: a failed answer is never spoken, one fixed fallback line is; the recordings' dataset grants no reuse (owner, 2026-12-10)

**Date:** 2026-12-10 · **Decided by:** owner (answers in the question widget, 2026-12-10 at about 03:20Z; recorded by the builder). This settles the gap noted under D-19, and changes the reading `speak_mode`. The thresholds in docs/prereg.md are unchanged.

**Context:** D-19 noted that the built mode spoke the answer after the citation check whether it passed or not, while the owner had accepted "the answer is spoken only after the citation check passes". It also left the dataset licence to the owner. Two questions were put to the owner.
**Decision:**
- Question 1: "voice-rag-reference N2.1: you accepted "the answer is spoken only after the citation check passes". But the code as built speaks the answer after the check runs, whether it passed or not. What should the voice say when an answer fails the citation check? (Correction: the question set has 100 questions, not 102, so there are 100 files to record.)"
  - The owner's answer: "Speak a fixed fallback (Recommended)". The option read: "Matches what you accepted. A failed answer is never spoken; the voice says one fixed line, such as "I couldn't find a supported answer in the docs", and the turn is scored as failed. Small code change, tests first."
- Question 2: "voice-rag-reference N2.1: your recordings will go into a private Kaggle dataset (biplob819/vrag-voice-questions). Which licence should its metadata carry? It stays private either way, so this only matters if you ever share it."
  - The owner's answer: "No reuse granted (Recommended)". The option read: "copyright-authors: all rights reserved. Your voice can't be reused even if the dataset is ever shared."
**Recorded as** (builder, the mapping only):
- `vrag.voice_prereg.READINGS["speak_mode"]` = `after-check-pass` (was `after-check`; the only mode built).
- The fixed line is `vrag.voice.FALLBACK_TEXT` = "I couldn't find a supported answer in the docs."
- A fallback turn is scored as failed, and its `tts` span carries `fallback: true`. How latency counts it is a builder call, in D-18.
- `docs/recording/dataset-metadata.json` carries the licence `copyright-authors`, which the template already held.
**Reopen if:** The owner changes an answer, or the prereg (a new dated line in docs/prereg.md, before any measured voice run).

## Owner-written decisions

The owner writes these entries in the owner's own words, once the evidence exists. Build sessions leave them alone and never draft them.

- [ ] why each model and stage, and what the latency budget says to fix first
- [ ] how retrieval and reranking trade recall against latency
- [ ] why citations are checked against retrieved passages
- [ ] hosted NIM vs self-hosting: when each makes sense
- [ ] how this would scale to 1,000 concurrent callers.

## D-21: N2.1: the owner will not record the questions; a public dataset replaces the recordings (owner, 2026-12-10; design open)

**Date:** 2026-12-10 · **Decided by:** owner (answer in the question widget, 2026-12-10 at about 08:10Z; recorded by the orchestrating session).
**Context:** D-19 question 1 set `question_audio: recorded`: the owner was to read the 100 questions in docs/recording/ into a private Kaggle dataset. N2.1 was blocked on those recordings.
**Decision:**
- Asked "voice-rag N2.1 is blocked until you record the 100 questions in docs/recording/questions-to-read.txt. You chose earlier to record them yourself and keep them private. How do you want to go ahead?", the owner chose "Switch to a public dataset". The option read: "Use a public licensed speech set instead. This reopens D-17 and D-19, needs a prereg change and a new review, and drops your own voice."
- This replaces D-19's answer to question 1. D-19's other answers (Parakeet v3 and Kokoro, corpus WER, pooled p50, after-check, quality reported) and D-20 stand until the owner says otherwise.
- Open, for the owner: which public dataset, and how the voice loop gets audio of the 100 Kubernetes questions (no public dataset is expected to hold them). Options are researched from primary sources and put to the owner; nothing is chosen for the owner. The prereg's "on the recorded questions" wording needs an amendment before any measured N2.1 run, and a fresh pre-run review.

## D-22: N2.1 design A: judged WER on HeySQuAD_human, LibriSpeech reported, the k8s loop on Piper audio (owner, 2026-12-10)

**Date:** 2026-12-10 · **Decided by:** owner (a message to the orchestrating session at about 08:40Z, quoted as given: "A, go with the recommended design"). The options were put in plain text, from a read-only research pass of primary sources on 2026-12-10.
**The option the owner chose, as it was put:** "A (recommended): WER judged on HeySQuAD (CC BY 4.0), 4,158 general-knowledge questions spoken by 12 native English speakers. Our 100 k8s questions read by Piper, the error rate on that audio reported, not judged. LibriSpeech test-clean also run as a reported check that the setup reproduces Parakeet's published 1.93%."
**Decision:**
- The owner's 8% WER threshold in docs/prereg.md is unchanged; it is judged on the HeySQuAD_human validation split (all rows, pinned to a commit), with the original `question` text as the reference and corpus WER (D-19).
- LibriSpeech test-clean (CC BY 4.0) is reported, not judged.
- The voice loop's latency (2.5 s p50, pooled) and answer quality use the 100 k8s questions synthesised by Piper (voice `en_US-ljspeech-high`, LJ Speech public domain; voices repo MIT; the `piper-tts` engine GPL-3.0, installed, never vendored). Their WER is reported, not judged.
- No audio is published or redistributed: the repo holds ids, aggregate counts and attribution only. D-2 and D-3 stand.
- D-19's other readings, D-17's models and D-20 stand. The recording kit (docs/recording/) is retired.
- Before any measured run: a dated prereg amendment, the readings and code changed tests first, the venv lock updated, and a fresh pre-run review (L-9).


## D-23: N2.1 build of D-22: Piper settings, records without text, step order, the lock (builder, 2026-12-10)

**Date:** 2026-12-10 · **Decided by:** builder (engineering), inside D-22. Nothing here changes an owner reading or a prereg threshold.
**Context:** D-22 fixed the design: the 8% judged on HeySQuAD_human validation, all rows, reference `question`, corpus WER; LibriSpeech test-clean reported; the loop on Piper `en_US-ljspeech-high`, its WER reported; no audio published. The engineering under it was open.
**Decision:**
- **Piper.** piper-tts 1.9.0 from PyPI (installed, never vendored), voice `en_US-ljspeech-high` at rhasspy/piper-voices `3aa81dc90fa03bbac332095ba85e1f705d495d13`. Its `.onnx`, `.onnx.json` and `MODEL_CARD` are fetched at that commit and each checked against its sha256 before `PiperVoice.load(..., use_cuda=False)`: the CPU onnxruntime, so Piper never competes with GPU 0. The voice config's own synthesis settings are used (noise 0.667 and so on, nothing tuned). The 22,050 Hz output is resampled to 16 kHz with librosa. Piper's noise can make two takes differ, so the manifest records `repeat_identical` (the first question said twice) and its hashes are that run's.
- **Records hold no text.** A WER-set record holds the set's pins, the ASR's model and commit, and per row `[id, substitutions, deletions, insertions, reference words]`; no audio, no reference text, no transcript. The landing check refuses any other field. This keeps the SQuAD questions (CC-BY-SA-4.0) and the speakers' audio out of the repo, and is enough to recompute every aggregate.
- **Reading the sets.** `hf_hub_download(repo_type="dataset", revision=<40 hex>)`, then a sha256 per file (the Hub tree's LFS oid, read 2026-12-10). The parquet is read in batches of 64 rows and three columns, so a shard is never all in memory. 16-bit mono WAV is decoded with the stdlib, anything else (LibriSpeech's FLAC) with soundfile as int16, averaged to mono if it has more channels; the ASR resamples to 16 kHz as for the loop (D-17). A row with no reference words after the normaliser fails the set (nothing written). An ASR error scores the row as all deletions and fails the step (exit 3); 3 in a row stop it (exit 4), as for the loop (D-13).
- **Step order and budgets.** `prereg`, `question-audio` (15 min), `wer-heysquad` (60), `wer-librispeech` (60), then the snapshot and the vLLM start: nothing is measured before the prereg is recorded, and the WER sets have GPU 0 to themselves. The budgets add up to 484 min (8.1 h) under the 9 h deadline.
- **A test-only pin override.** The stand-in files cannot have the real sha256 values, so `land_voice.check/land(..., file_pins=...)` and `voice_verdict(..., file_pins=...)` take the pins as a test input, as `readings=` already does; the end-to-end test rewrites the clone's pin literals. No CLI flag exposes it, so a real landing always uses the committed pins.
- **The lock.** `uv pip compile` (uv 0.11.21) of the earlier inputs plus `piper-tts==1.9.0` and `pyarrow>=15`, with the N1.1 lock and the previous N2.1 lock both as constraints. A first resolve with only the N1.1 lock moved spacy, thinc and weasel, so the previous N2.1 lock was added as a constraint. It adds 5 packages (piper-tts 1.9.0 GPL-3.0-or-later, onnxruntime 1.32.0 MIT, pyarrow 26.0.1 Apache-2.0, flatbuffers 25.12.19 Apache-2.0, pathvalidate 3.3.1 MIT; read from PyPI 2026-12-10), moves no earlier pin, and makes 258 pins.
- **Laptop stand-ins.** pyarrow, soundfile, piper_tts and onnxruntime have stand-ins in `tests/fakes/mods`, as torch and kokoro do; the real packages run first in the pre-run review.
**Strongest argument against:** Piper's default noise makes the loop audio differ between runs, so a rerun does not hear byte-identical questions.
**Why it loses:** D-22 fixed the voice, not its settings, and tuning noise to 0 would be the builder choosing how the questions sound. The loop's WER is reported, not judged, and each run's manifest hashes and `repeat_identical` say exactly what was heard.
**Reopen if:** the pre-run review finds that Piper or onnxruntime 1.32.0 fails with the lock's numpy, that pyarrow cannot read the real audio struct, or that a WER set does not fit its 60 min budget on a T4; or the owner reopens OD-1 or OD-2 in specs/N2.1-voice-loop/spec.md.
**Addendum, 2026-12-10 (builder; pre-run review 3 of df8d944, after D-24).** These replace the step order and the test-only pin override above; nothing here changes an owner reading or a prereg threshold.
- **Step order (major 1).** The WER sets now run after `eval-v2` and before the verdict, on GPU 0 after the eval processes have left it. They are soft: a failure or a budget kill is recorded in the session's `wer_failed` (`{step: why}`), skips no later step, and lands as partial. They are skipped only when a setup step through `prereg` failed. A WER overrun (above all of the reported LibriSpeech set) can no longer cost the voice loop and its latency. The budgets are unchanged (484 min).
- **Checkpoints (major 1).** `wer-set` writes its record every 200 rows and on a failure, each write whole (a temporary file, then `os.replace`), marked `stopped: "incomplete: ..."`. The landing check accepts a stopped or missing record only when the session names its step (in `failed_step` or `wer_failed`).
- **What the verdict needs (minor 4, with D-24).** Only the judged HeySQuAD record's completeness gates the WER line. If it is missing, partial or not at its pins, the line is not judged (`pass` null, with why) and `prereg_pass` is null, while latency, the rerun and the reported WERs are still computed. The LibriSpeech record is reported with `complete` and why and never decides anything. The suspect-row WER is computed only from a complete judged record.
- **The suspect rule and count (D-24, L-12).** 52 of 4,158: distinct question words after `vrag.asr.normalise`, under 1/4 shared with the row's `transcription`. The reviewer's 48 is the same normaliser with the share over every question token (repeats counted). The tool prints both, and `<=` would give 64. The list is frozen by its sha256 in `vrag.wer_sets`, and the tool, run with no flag, rebuilds it from a cache of the dataset's text at the pinned commit and compares (it has no separate check flag; `--write` writes the list; corrected 2026-12-10 after run n21-20261210T160806Z).
- **Pins at the commit (minor 6).** The landing check reads `src/vrag/wer_sets.py` and the suspect list at the expected commit with `git show` (never the working tree) and parses the literals without running them. It refuses when the file cannot be read there, when `file_pins` are given and differ, or when this checkout's WER sets differ from the commit's. The test-only `file_pins` override is gone from the tests: the end-to-end fixture's commit holds the stand-in pins, so the default path is what is tested.
- **Speech smoke (minor 5).** `speech-smoke --with-backends` loads embed and rerank first and keeps them while Parakeet and Kokoro load, then records GPU 0's `max_memory_allocated` and its size. A backend that does not load fails the step. (The load order is replaced by D-25: the voice run's order, after run n21-20261210T160806Z.)
- **Question-audio budget (minor 7).** Kept at 15 min: Piper is about 2 to 5 min, the voice download under 1 min, and librosa's first import (numba) about 1 to 2 min in a fresh venv, which is not measured. A kill there skips the loop but not the WER sets.


## D-24: N2.1: judge HeySQuAD on all rows and report the suspect rows; LibriSpeech reported with no bound (owner, 2026-12-10)

**Date:** 2026-12-10 · **Decided by:** owner (answers in the question widget, 2026-12-10 at about 09:35Z, relayed by the orchestrating session; recorded by the builder). The questions were put from spec.md OD-1 and OD-2.
**Decision:**
- Asked "voice-rag N2.1: the builder checked the text of HeySQuAD's 4,158 spoken questions. 52 recordings may not match their question: at least one reads a different question, and others look cut off. If every word of those 52 were wrong, they'd add at most about 1.2 points to the error rate judged against your 8%. What should the run do?", the owner chose "Keep all, report the 52 (Recommended)". The option read: "Judge on all rows, as you chose in design A, and also report the error rate on the 52 as a separate number. This avoids an exclusion rule picked after looking at the data."
- Asked "voice-rag N2.1: LibriSpeech is a reported check that our setup reproduces Parakeet's published 1.93%. The model card's own label for that number is ambiguous (clean or other). Should a LibriSpeech result far from 1.93% stop the HeySQuAD error rate from being judged?", the owner chose "Report only, no bound (Recommended)". The option read: "As in design A: publish the number next to 1.93%, with no bound. A far-off number is called out in the write-up."
- So the 8% stays judged on every HeySQuAD_human validation row (D-22). The WER on the suspect rows is a reported number, never judged and never used to exclude a row. The rows are a fixed list frozen in the repo before the tag (`data/wer/heysquad_suspect_rows_v1.json`, made by `tools/heysquad_suspect_rows.py` with the rule in `vrag.wer_sets.suspect_row`). LibriSpeech test-clean is reported with no bound: its result, its completeness or its absence never decide whether the HeySQuAD WER is judged. Readings: `wer_suspect_rows: report`, `wer_check_bound: none`.
**Disclosure (the pre-run reviewer, 2026-12-10):** while checking the real ASR class on CPU, the reviewer of df8d944 scored 40 rows of the judged HeySQuAD set with Parakeet and reported a corpus WER of 7.2% on those 40. It said the errors were mostly real ASR errors plus SQuAD artefacts, such as "preform" and "____" read as "blank". The owner's answers above were given before this disclosure was shown to the owner; the orchestrating session is telling the owner now. Nothing is excluded, so the disclosure changes no rule. The 7.2% is the reviewer's figure, not reproduced by the builder and not a result of this repo (L-12); it is never quoted as one.
**Reopen if:** the owner changes an answer (a new dated line in docs/prereg.md before the measured run).

## D-25: N2.1 after the eval-v0 out-of-memory: free the precision check's fp32 copy; the smoke in the run's order; re-run at n21-measured-v2 (builder, 2026-12-10)

**Date:** 2026-12-10 · **Decided by:** builder (engineering, after run n21-20261210T160806Z, L-20). Nothing here changes an owner reading, a prereg threshold, a device or a precision. D-9's check (fp16 against fp32 on the GPU, on the same probes, with the same bars) is unchanged.
**Context:** eval-v0 ran out of memory on GPU 0 because the embedder's fp32 reference copy was still allocated when the reranker's loaded (L-20). The planned peak was 16.45 GiB, on a T4 that torch sees as 14.56 GiB.
**Options:**
- (A) Free the copy that the check discards before the next model loads.
- (B) Run the precision check on the CPU.
- (C) Move ASR and TTS, or embed and rerank, to GPU 1.
**Decision:** A. The copy's tensors go to the meta device. Every reference is dropped, then `gc.collect()` and `torch.cuda.empty_cache()` run, inside `pick_precision`, before it returns. The planned peak on GPU 0 is 11.85 GiB, during the reranker's check. The resident load is 7.25 GiB. Also:
- The speech smoke loads in the voice run's order and fails without 1 GiB of headroom (`vrag.gpu_plan.HEADROOM_BYTES`). This replaces D-23's addendum on the smoke's order.
- The notebook clones `n21-measured-v2`. The builder does not cut it.
- Two minors from pre-run review 3: `prereg_pass` is false when a judged line failed, even with the WER line not judged; the suspect-row tool can read the pinned parquet.
**Why not B:** it moves D-9's float32 reference from the T4 to the CPU, so the agreement it reports would be a different comparison. D-9 is a recorded decision, and A needs no change to it.
**Why not C:** vLLM at `--gpu-memory-utilization 0.85` caps itself at 12.38 GiB of GPU 1 (its log), which leaves about 2.2 GiB. That is less than Parakeet alone (2.34 GiB) or embed and rerank (4.60 GiB). It would also change the placement the spec's design and the latency are measured on (spec.md, "In-process stages"). That placement is part of what the voice-to-voice numbers describe, so it is not the builder's to move.
**Strongest argument against:** the meta move and the collect have never run on the real stack (torch 2.14, sentence-transformers 6.3, transformers 5.22.2, remote code).
**Why it loses:** if they do not free the copy, the speech smoke now loads in the run's order and hits the same out-of-memory, or the headroom bar, before the engine starts. That costs about 10 min of a free session, not the run. The smoke records the real peak, and the plan predicts about 12.1 GiB (11.85 GiB plus the probes).
**Reopen if:** the v2 smoke's peak is far from the plan (over 13 GiB), the meta move fails on a real model, or the owner wants a different placement or check.
**Checked, 2026-12-10 (builder, after run n21-20261210T190959Z):** not met. The v2 speech smoke loaded in the run's order and peaked at 12,172.7 of 14,911.7 MiB (11.89 GiB, against the plan's about 12.1), with fp16 kept for both backends, and eval-v0 to eval-v2 all ran.


## D-26: N2.1 re-run: re-measure both WER sets and judge the re-run's own HeySQuAD record (owner, 2026-12-10)

**Date:** 2026-12-10, about 18:05Z, before the re-run was launched · **Decided by:** owner, in the orchestrator's question widget.
**Context:** run n21-20261210T160806Z failed at eval-v0, after its two WER steps had run (HeySQuAD 5.54%, LibriSpeech 2.12%, measured and not judged; D-25, RUN-STATE). Pre-run review 4 of `n21-measured-v2` (READY) asked for this to be settled before launch, so that it was not chosen after seeing a result.
**Owner's answer, word for word:** "Re-measure, judge the re-run (Recommended)".
**Decision:** the re-run at `n21-measured-v2` runs as built. It measures both WER sets again, and its verdict judges its own HeySQuAD record. Run 1's WER records stay published as measured on run 1, and they are not judged.
**Reopen if:** the owner changes the answer before the re-run is launched.

## D-27: N3.1: speak each sentence once its citation passes; no quality drop beyond 2 points (owner, 2026-12-11)

**Date:** 2026-12-11, about 21:00Z, before node N3.1 started · **Decided by:** owner, in the orchestrator's question widget (relayed by the orchestrating session; recorded by the builder).
**Context:** N2.1 failed the latency line (voice-to-voice p50 4,878.058 ms against under 2,500, run n21-20261210T190959Z). Its answer is spoken only after the whole answer passes the citation check (D-20), so the whole LLM generation is on the path. N3.1 measures changes against it.
**Owner's answers, word for word:**
- Speak mode: "Allow per-sentence (Recommended)".
- Quality guard: "No drop beyond 2 points (Recommended)".
**Decision (as relayed with the answers):**
- For N3.1 the loop may speak each sentence once its own citation passes the check, while generation continues. A fail partway stops and falls back. Latency is measured to first audio.
- For every latency change, answer correctness and the citation pass rate may each fall at most 2 of 100 against N2.1's 73 correct / 66 grounded.
**Left open (spec.md OD-1 to OD-5, OWNER TO SET):** which counts "the citation pass rate" means, the guard's reference and repeat, whether the combined config's pass needs its guard, and how the seeded-rerun line applies. D-20's fallback line and scoring stand.
**Reopen if:** the owner changes an answer, before the measured N3.1 run.

## D-28: N3.1 design: five changes behind flags, values from the N1.1 and N2.1 records, one session in four engine groups (builder, 2026-12-11)

**Date:** 2026-12-11 · **Decided by:** builder (engineering), inside D-27 and the prereg. Nothing here sets a threshold or an owner reading; those are D-27, the prereg and OD-1 to OD-5.
**Decision:** the table and the evidence in specs/N3.1-optimisations/spec.md ("The five changes", "Evidence for the values"), reproduced by `tools/n31_evidence.py` and pinned by tests/test_n31_evidence.py:
- shorter answers: prompt `short-v1` (only the length rule changes, to "one or two sentences") and `max_tokens` 128, the longest first two sentences of any N2.1 answer being 120 tokens on the pinned tokenizer;
- vLLM ngram speculative decoding, `{"method": "ngram", "num_speculative_tokens": 4, "prompt_lookup_max": 4, "prompt_lookup_min": 2}`, flags read in the v0.34.0 source; one setting, no sweep;
- rerank the top 10 of the 20 search candidates in one batch of 10 (the records bound the effect on hit at k to at most 5 questions);
- 3 passages in the prompt (85 of 89 evidence-bearing questions have the evidence in the top 3) and prefix caching on, with `VLLM_SERVER_DEV_MODE=1` and the cache emptied after each repeat's warm-up so repeats and warm-ups never reuse each other's whole prompts (L-9);
- per-sentence speaking (D-27) with vrag.cite's rules applied claim by claim (`vrag.cite.check_claim`, a pure refactor of `check_citations`), so the turn passes exactly when the whole-answer check passes; a mismatch is a step failure (`speak_error`);
- the `baseline` config equals N2.1's request bodies, engine flags and speak mode; with no `--opt-config` the N2.1 code path is unchanged;
- one Kaggle session: four vLLM processes in turn on GPU 1 (`base`, `spec`, `prefix`, `both`), the in-session baseline and each change three repeats with two warm-ups, then combined; a failed engine group skips only its own configurations (`group_failed`);
- step budgets lowered from N2.1's measured step times (worst case 505 min, 8.4 h; expected 3.7 to 4.7 h).
**Strongest argument against:** the rerank depth and the passage count are chosen on records that cannot show ranks 6 to 20 or how a shorter prompt changes the answers, so either change can cost more than the 2-point guard.
**Why it loses:** the guard is measured per change and published either way; every N3.1 turn records the 20 search ids and their rerank scores, so the run shows exactly what moved; picking the values after a GPU run would choose them on the results.
**Reopen if:** the pre-run review finds a flag unsupported on the T4 stack, or the owner's OD answers change what is measured.

## D-29: N3.1 readings: the owner accepts every recommendation for OD-1 to OD-5; the run whenever it fits (owner, 2026-12-11)

**Date:** 2026-12-11, after the N3.1 CPU build and before any measured N3.1 run · **Decided by:** owner, in the orchestrator's question widget (relayed by the orchestrating session; recorded by the builder). This sets the readings D-28 and spec.md left OWNER TO SET. The thresholds in docs/prereg.md are unchanged.
**Owner's answers, word for word:**
- OD-1 to OD-5: "Accept all (Recommended)".
- Run timing: "Whenever it fits (Recommended)".
**The orchestrator's reading of these answers (the expansion is the orchestrator's, not the owner's words):**
- OD-1 `guard_metrics` = `correct+grounded+citation-check`;
- OD-2 `guard_reference` = `n21-published` (73, 66, 85);
- OD-3 `guard_repeats` = `v0`;
- OD-4 `overall_guard` = `required`;
- OD-5 `rerun_scope` = `combined`;
- run timing: after the pre-run review, as soon as a Kaggle slot is free and the quota covers the 8.4 h worst case.
**Recorded as** (builder, the mapping only): `vrag.optim_prereg.READINGS` holds those five values; the prereg's N3.1 amendment has a dated line naming them. Each is the recommendation spec.md put first.
**Reopen if:** the owner changes an answer, before the measured N3.1 run.

## D-30: N4.1 design: one call with the actions in the prompt, one action and two calls per turn, N1.1's call as the fallback, a scripted user, text-mode measurement (builder, 2026-12-11)

**Date:** 2026-12-11 · **Decided by:** builder (engineering), inside the PRD's agent step and the Tech Spec's M4. Nothing here sets a threshold or an owner reading; those are OD-1 to OD-8 in specs/N4.1-agent-step/spec.md, OWNER TO SET in `vrag.agent_prereg`.
**Context:** the PRD asks for "a simple agent step: the assistant can ask a clarifying question or call one tool (for example a document lookup by ID)", bounded, and M4 accepts it when "eval shows no quality regression". No decision covered how the step decides, what bounds it, which tool it has, who answers a clarifying question in a measured run, or how the regression is measured.
**Decision:** the design in specs/N4.1-agent-step/spec.md ("Design", "The trigger set", "Run plan"):
- one LLM call with the actions in the prompt (N1.1's prompt plus three rules); a reply that is exactly one `CLARIFY:` or `LOOKUP:` line is an action, anything else is an answer;
- at most one action and two LLM calls per turn; the second call uses N1.1's plain prompt, which offers no action; a clarifying question has at most 30 words and ends with "?"; a lookup adds at most 3 passages;
- a malformed action or an unknown page falls back to N1.1's call on the same passages, with the reason recorded;
- the tool is the PRD's document lookup by id, where the id is a page path;
- in the measured run the user is scripted and labelled simulated: a trigger-set question has its own reply, any other question gets one fixed reply;
- the trigger set is authored for this repo in N1.1's format, with the ambiguity of each clarify row shown by a second verbatim span;
- the measured run is text mode on N1.1's venv and engine flags: the 124 questions without the step, with it, and with it again as the seeded rerun.
**Strongest argument against:** putting the actions in the one prompt changes every answer's prompt, so the step can lower quality on questions that never needed it, where a separate router call would leave the answer prompt as N1.1's.
**Why it loses:** a router call adds a second LLM call to every turn, about 1 to 2 s on a voice loop already at 4.9 s p50 (N2.1); the regression the one-call design risks is exactly what the run measures, against a bar the owner sets before it, and published either way.
**Reopen if:** the pre-run review finds that Qwen3-4B does not emit the action lines through vLLM 0.34.0, or the owner's OD answers change what is measured.
**Note, 2026-12-11 (builder, after run n41-20261211T090649Z):** this reopen condition was never exercised before the run: the pre-run review (READY) did not run the step on the real engine, so nothing could find that Qwen3-4B writes no action line. The measured run found it (no action on any of the 124 questions; N4.1 published as FAIL). L-21 records the lesson and its control; the owner's "Redesign and re-run" is D-32.

## D-31: N4.1 readings: the owner accepts every recommendation for OD-1 to OD-8, and fixes both trigger-set issues (owner, 2026-12-11)

**Date:** 2026-12-11, after the N4.1 CPU build and before any measured N4.1 run · **Decided by:** owner, in the orchestrator's question widget (relayed by the orchestrating session; recorded by the builder). This sets the readings D-30 and specs/N4.1-agent-step/spec.md left OWNER TO SET. The thresholds in docs/prereg.md are unchanged.
**Owner's answers, word for word:**
- OD-1 to OD-8: "Accept all (Recommended)".
- The trigger-set issues (a04 and a09 shared a key fact; a15's key fact did not credit a correct negated answer under D-10): "Fix both (Recommended)".
**The orchestrator's reading of these answers (the expansion is the orchestrator's, not the owner's words):**
- OD-1 `max_drop` = `2`;
- OD-2 `guard_metrics` = `correct+grounded+citation-check`;
- OD-3 `guard_reference` = `in-session`;
- OD-4 `guard_set` = `original-100`;
- OD-5 `trigger_reading` = `report`;
- OD-6 `rerun_scope` = `step`;
- OD-7 `unneeded_actions` = `report`;
- OD-8 `voice_measure` = `text-only`;
- "Fix both": a09 is rewritten to test a different key fact from a04, with every quote verbatim in the pinned snapshot; a15's key fact is widened so that a correct negated answer ("not allowed egress traffic") is credited under D-10, with a test for that case; the trigger-set checkers are run again.
- With the answers, the orchestrator also relayed two changes: tests/test_n31_verdict.py reads the N3.1 amendment's own section (from its heading to the next amendment heading), and the N4.1 amendment moves to the end of docs/prereg.md, so the file stays in date order.
**Recorded as** (builder, the mapping only):
- `vrag.agent_prereg.READINGS` holds the eight values above; each is the recommendation spec.md put first. The prereg's N4.1 amendment names them, in place of OWNER TO SET.
- a09 now asks the same question with the reply "I mean a Job that keeps retrying its Pods after they fail.": the key fact is a Job's default backoffLimit, 6 (concepts/workloads/controllers/job.md, "The .spec.backoffLimit is set by default to 6"); the other reading is a probe's failureThreshold, 3 (concepts/workloads/pods/probes.md, "Defaults to 3. Minimum value is 1."), now a distractor. a15's key fact is `re:(?:\bnot allow(?:ed|s)? (?:any )?)?\begress\b`: a match that starts at "not allowed" is not inside a negation, so "not allowed egress traffic" is credited, while "does not block egress" is still negated. `python -m vrag.agent_eval verify-trigger` passes on all 24 rows.
- N3.1's run is unaffected by the prereg edit: its notebook records the sha256 of docs/prereg.md as cloned at n31-measured-v1, and vrag.land_opt compares it with the file read at the expected commit (`_git_show(repo, expect_commit, PREREG_REL)` in `check`), never the working tree.
**Reopen if:** the owner changes an answer, before the measured N4.1 run.
**Addendum, 2026-12-11 (builder; the pre-run review of d7b68d4 returned READY, and the coordinator relayed its findings on the trigger set as part of the owner's "Fix both (Recommended)").** These complete "Fix both"; the trigger set stays reported, not judged (OD-5).
- a15: the bare `egress` key credited wrong answers ("Egress traffic is allowed; only incoming connections are blocked.", "The default deny egress policy blocks incoming connections to the pods.", "It does not allow ingress traffic; egress is allowed.") and failed a right one ("It doesn't allow egress traffic"). The key fact now needs egress to be blocked: `re:(?:\b(?:not|never|(?:does|do|did|is|are)n't) (?:allow(?:ed|s)?|permit(?:ted|s)?) (?:any |all )?|\b(?:block(?:s|ed|ing)?|den(?:y|ies|ied)|drop(?:s|ped)?|disallow(?:s|ed)?|prevent(?:s|ed)?) (?:all |any )?(?:outgoing )?)egress\b|\begress(?: traffic)?(?: from (?:the |those |every |all )?pods?)? (?:is |are )?(?:blocked|denied|dropped|disallowed|not allowed|not permitted)\b`; the distractors are `re:\b(?:incoming|ingress) (?:traffic|connections?)\b`, `re:\b(?:block(?:s|ed|ing)?|den(?:y|ies|ied)) (?:all |any )?(?:incoming|ingress)\b` and `re:\begress(?: traffic)? (?:is |are )?(?:still )?(?:allowed|permitted)\b`; the gold answer is "It blocks all egress traffic from every pod in the namespace.".
- a09: the distractor `re:\b(1|5|10|one|five|ten)\b` would fail a correct answer that also quotes the gold chunk's "capped at ten minutes". It now counts only numbers next to a retry or failure word: `re:\b(?:1|5|10|one|five|ten) (?:retr(?:y|ies)|failures?|failed pods?|attempts?|times)\b|\b(?:retr(?:y|ies)|failures?|attempts?|backofflimit|backoff limit)(?: is| of| to| at| defaults to| is set to)? (?:1|5|10|one|five|ten)\b` (with `re:\b(3|three)\b` kept for the other reading).
- tests/test_n41_questions.py holds every case named above; `verify-trigger` passes on all 24 rows.


## D-32: N4.1 published as FAIL; the agent step is redesigned and re-run as N4.2 (owner, 2026-12-11)

**Date:** 2026-12-11, after run n41-20261211T090649Z was landed and published as FAIL · **Decided by:** owner, in the orchestrator's question widget (relayed by the orchestrating session; recorded by the builder).
**Context:** N4.1's step took no action on any of the 124 questions on Qwen3-4B-Instruct-2507, and its prompt change failed the guard (grounded-correct 68 to 63, citation-check passes 81 to 77, against at most 2; specs/N4.1-agent-step/RUN-STATE.md, L-21).
**Owner's answer, word for word:** "Redesign and re-run". The other option put was "Accept FAIL, move on".
**As relayed with the answer (the orchestrator's instructions, not the owner's words):** N4.1's run stays published as FAIL, exactly as landed; the redesign is a new node, N4.2 ("agent step v2"), depending on N4.1, with its own prereg amendment (every slot OWNER TO SET, defaulting to D-31's readings where they carry over), L-21's control built into its notebook (a real-engine action smoke whose bar is in the OD list), and the N1.1 answer prompt byte-identical on turns without an action.
**Reopen if:** the owner changes the answer.

## D-33: N4.2 design: a router call with a constrained output; N1.1's answer request unchanged without an action; an action smoke on the real engine first (builder, 2026-12-11)

**Date:** 2026-12-11 · **Decided by:** builder (engineering), inside D-32. The design actually measured is the owner's reading OD-1 (`design`, OWNER TO SET, recommended `router-call`); nothing here sets a threshold.
**Options and evidence (read 2026-12-11; specs/N4.2-agent-step-v2/spec.md, "The options"):**
- (a) A router call, recommended and built. vLLM v0.34.0 (commit 62d4bc3c) accepts `structured_outputs: {"json": ...}` and `response_format` `json_schema` on chat completions (`vllm/entrypoints/openai/chat_completion/protocol.py`), with no serve flag, so N1.1's engine flags stay word for word. The decision is forced every turn; a turn with no action sends N1.1's answer request byte for byte.
- (b) Native tool calling, not built. At v0.34.0 Qwen3's JSON tool calls go through the `hermes` parser (`qwen3_json` is an alias with a TODO, `vllm/tool_parsers/__init__.py`), which needs `--enable-auto-tool-choice --tool-call-parser hermes`. The model's chat template at cdbee75f writes a `# Tools` block with every function signature into the system prompt whenever `tools` is sent, so tools on the answer call change every answer's prompt (N4.1's failure); tools only on a separate forced call is (a) with engine flags added.
- (c) Another model, not built. N4.1 shows only that Qwen3-4B did not write an optional action line; a model change would change the answers and every baseline (D-8). It stays the fallback if the action smoke shows the router cannot act.
**Decision:** the design in spec.md: the router prompt `router-v1` and schema (`action`, `question`, `page`), at most 96 tokens out; N4.1's rules for clarifying questions and pages; fallback reasons N4.1's plus `ROUTER_JSON` and `CAP`; the caps drive the logic (one action, two calls: the router and the answer); the action smoke on the first 8 clarify trigger rows before the measured runs, its bar the owner's (OD-10); the same 124 questions and three runs as N4.1.
**Strongest argument against:** the router adds a call, and so latency, to every turn, where N4.1's design added none.
**Why it loses:** N4.1 measured that the one-call design changed answers without ever acting; the router's cost is time, which is reported, while the answer on a turn without an action cannot change.
**Reopen if:** the pre-run review finds structured outputs unsupported or wrong on the T4 stack, the action smoke fails, or the owner's OD-1 names another design.

## D-34: N4.2 readings: the owner accepts every recommendation for OD-1 to OD-10 (owner, 2026-12-11)

**Date:** 2026-12-11, after the N4.2 CPU build and before any measured N4.2 run · **Decided by:** owner, in the orchestrator's question widget (relayed by the orchestrating session; recorded by the builder). This sets the readings D-33 and specs/N4.2-agent-step-v2/spec.md left OWNER TO SET. The thresholds in docs/prereg.md are unchanged.
**Owner's answer, word for word:** "Accept all (Recommended)".
**The orchestrator's reading of this answer (the expansion is the orchestrator's, not the owner's words):**
- OD-1 `design` = `router-call`;
- OD-2 `max_drop` = `2`;
- OD-3 `guard_metrics` = `correct+grounded+citation-check`;
- OD-4 `guard_reference` = `in-session`;
- OD-5 `guard_set` = `original-100`;
- OD-6 `trigger_reading` = `report`;
- OD-7 `rerun_scope` = `step`;
- OD-8 `unneeded_actions` = `report`;
- OD-9 `voice_measure` = `text-only`;
- OD-10 `smoke_min_actions` = `1`.
**Recorded as** (builder, the mapping only): `vrag.agent2_prereg.READINGS` holds the ten values; the prereg's N4.2 amendment names them in place of OWNER TO SET. Each is the recommendation spec.md put first.
**Reopen if:** the owner changes the answer, before the measured N4.2 run.

## D-35: N3.1's FAIL stands; its changes are re-measured as N3.2, with the guard judged on the same audio (owner, 2026-12-12)

**Date:** 2026-12-12, after run n31-20261212T000812Z was published as FAIL and VR-03 turned green · **Decided by:** owner, in the orchestrator's question widget (relayed by the orchestrating session; recorded by the builder).
**Context:** N3.1's combined configuration met the 2.5 s target (2,236.842 ms), but every configuration failed the quality guard, the in-session baseline included, because the guard's reference (N2.1's published counts) was measured on question audio that Piper synthesises afresh each session (L-22).
**Owner's answer, word for word:** "Redesign and re-run (Recommended)". The option read: "New node N3.2 with a fresh prereg: the guard is judged on the same audio, either against an in-session baseline or with the earlier audio regenerated identically. One free Kaggle session (about 4 h, worst case 8.4 h), fitted around the inference-bench SGLang sweep sessions; may slip to the 19 Dec quota reset. The page then shows both runs."
**As relayed with the answer (the orchestrator's instructions, not the owner's words):** a new node N3.2 depending on N3.1, set up as N4.2 was; the open choices put to the owner as an OD list with recommendations; no prereg values drafted by the builder; tests first for what can be built before the prereg is filled.
**Reopen if:** the owner changes the answer.

## D-36: N3.2 readings: the owner accepts every recommendation for OD-1 to OD-10 (owner, 2026-12-12)

**Date:** 2026-12-12, before any measured N3.2 run · **Decided by:** owner, in the orchestrator's question widget (relayed by the orchestrating session; recorded by the builder). This sets the readings D-35 and specs/N3.2-optimisations-same-audio/spec.md left OWNER TO SET. The thresholds in docs/prereg.md above the N3.2 amendment are unchanged.
**Owner's answer, word for word:** "Accept all 10 (Recommended)".
**The preview the owner saw, as relayed:** 1. the same-session baseline as the quality bar; 2. a fixed, recorded seed for the question audio, checked on Kaggle in the pre-run review; 3. a fall of at most 2 of 100; 4. correct, grounded-correct and citation-check guarded; 5. all 7 configurations x 3 repeats (about 4.2 h expected, 8.4 h worst case); 6. the speed target kept: combined median under 2,500 ms; 7. a repeat check on combined, within 2; 8. every turn records its audio checksum; 9. quality read on the first repeat; 10. the first run's FAIL stays published, with N3.2 beside it.
**The orchestrator's reading of this answer (the expansion is the orchestrator's, not the owner's words):**
- OD-1 `guard_reference` = `in-session`;
- OD-2 `seeded_audio` = `seed`;
- OD-3 `max_drop` = `2`;
- OD-4 `guard_metrics` = `correct+grounded+citation-check`;
- OD-5 `configs` = `all-seven`;
- OD-6 `latency_bar` = `under-2500`;
- OD-7 `rerun_scope` = `combined`;
- OD-8 `same_audio_proof` = `per-turn`;
- OD-9 `guard_repeats` = `v0`;
- OD-10 `published` = `side-by-side`;
**Recorded as** (builder, the mapping only): `vrag.n32_prereg.READINGS` holds the ten values; the prereg's N3.2 amendment names them. The seed's value is the builder's (0, `vrag.tts_questions.AUDIO_SEED`); the owner chose a fixed, recorded seed, not its number. The relayed instructions also ask that the seed be checked on Kaggle's machine inside the run: a `seed-check` step before the question audio, which stops the run before any measured step if two fresh loads differ.
**Not from the ten answers, flagged (builder, after the pre-run review of 2026-12-12, findings 5 and 6; records only):** The prereg's meaning is unchanged; these lines say where each part of it comes from.
- **Carried from N3.1, not chosen in N3.2:** the prereg's N3.2 amendment (its OD-6 line and "The N3.2 pass" line) makes "combined's own quality guard must hold" part of the N3.2 pass. That condition is carried from N3.1's D-29, OD-4 `overall_guard` = `required` (`vrag.n32.opt_readings` passes it to `vrag.optim.opt_verdict`), not from the ten answers the owner saw here: OD-6 as put to the owner named only the speed target. It is enforced by tests/test_n32_verdict.py.
- **The seed check's size:** n = 3 questions (two fresh loads each say the first 3), `vrag.tts_questions.SEED_CHECK_N`, is the builder's call, as the seed value 0 is. The landing check and the notebook's `seed-match` step require exactly this n; a check of 0 questions fails.
- **OD-8's wording against the build:** OD-8 as put to the owner says "The result is refused unless every repeat of every configuration heard the same 100 files as the session's audio list". As the builder's reading, "refused" was built as "not judged, never PASS": a configuration any of whose repeats did not hear the session's audio (or has no turns to prove it) is marked not judged with why, the N3.2 pass is unjudged when that is combined or the baseline, and the run still lands and is published. Both fail closed: neither can publish a PASS on other audio.
**Reopen if:** the owner changes the answer, before the measured N3.2 run.

## D-37: N5.1 readings: the owner accepts every recommendation for OD-1 to OD-9 (owner, 2026-12-12)

**Date:** 2026-12-12, before the kit's content was written · **Decided by:** owner, in the orchestrator's question widget (relayed by the orchestrating session; recorded by the builder).
**Owner's answer, word for word:** "Accept all 9 (Recommended)".
**The preview the owner saw, as relayed:**
1. two compose profiles: a laptop CPU profile (stand-in models, labelled simulated) and a GPU profile (the same models and versions as the published runs);
2. the laptop profile started from scratch in review; the GPU profile config-checked and labelled "not yet run on a GPU"; $0;
3. engineers on laptops: about 25 minutes of slides and 3 hands-on exercises, with Docker installed as pre-work;
4. Markdown slides in the repo (Marp) with a PDF export, numbers and links auto-checked;
5. exactly the measured versions, images pinned by tag and content digest;
6. no price figures: the runs used free GPUs, and the kit gives the GPUs used and the measured time per question;
7. one results table, pass or fail as published, with the re-run marked "in progress" until it lands;
8. one licence table from the data card; users build the images and nothing is redistributed;
9. a mapping table to NVIDIA's packaged services, "not measured, no numbers".

**The orchestrator's reading (not the owner's words):** every OD takes option A, as put in specs/N5.1-reference-kit/RUN-STATE.md.
**Recorded as** (builder, the mapping only):
- `docker-compose.yml` has the profiles `laptop` and `gpu`. The laptop app is the demo's fake mode (`python -m vrag.demo --fake`), labelled simulated. The GPU profile runs `vllm/vllm-openai:v0.34.0` with the measured serve arguments (`llm_serve_args` of run n21-20261210T190959Z) and an app on the measured lock (`notebooks/kaggle/venv-n21-cuda13.txt`, which equals that run's pip freeze). Every image is pinned by tag and digest.
- The deployment guide says "not yet run on a GPU" for the GPU profile, and that the laptop profile's clean start is done in review.
- The deck is Marp Markdown in `docs/workshop/deck.md`, with three exercises and a pre-work note.
- The PDF comes from `make deck-pdf` (Marp CLI 4.5.1 through npx). It is not committed.
- The results table is on the architecture page and on a slide.
- The licence table copies the data card's cells.
- The NVIDIA mapping table says "Not measured" on every row.
- No price figures appear anywhere in the kit.

**The builder's calls inside the answers (flagged):**
- **The base image** is `python:3.11.18-slim-bookworm`. The measured venv was uv's Python 3.11 (`uv venv --python 3.11`), with the patch release not recorded. The lock was compiled for Python 3.11.
- **The official vLLM image** bundles its own PyTorch and CUDA build. This has not been compared with the measured install (vllm 0.34.0 from PyPI with torch 2.14.0+cu130). The guide says so.
- **GPU placement** is as in the runs: the LLM on GPU 1, the app (ASR, TTS, embed, rerank) on GPU 0.
- **The corpus** is fetched at image build, at the pinned commit (D-6). Git comes from Debian's packages, unpinned, as build tooling.
- **"The measured time per question"** is given as stored values only, with no division done:
  - one repeat's session time for 100 questions;
  - the per-question voice-to-voice median.

**Reopen if:** the owner changes the answer.

## D-38: GitHub Pages is on, deployed by a free Actions workflow (owner, 2026-12-12)

**Date:** 2026-12-12 · **Decided by:** owner, in the orchestrator's question widget (relayed by the orchestrating session; recorded by the builder at N6.1).
**Owner's answer, word for word:** "Enable, Actions workflow (Recommended)". Actions and Pages are free on a public repo.
**Decision:** Pages is on for biplob819/voice-rag-reference with build type workflow; the site is https://biplob819.github.io/voice-rag-reference/. `.github/workflows/pages.yml` deploys the committed `site/` folder on push to main and builds nothing. Turning Pages on was a repo setting the orchestrating session made; this repo holds only the workflow.
**Reopen if:** the owner withdraws the answer.

## D-39: N6.1 design: a dashboard that traces every number, derived numbers as sourced display strings, mean-based latency budget, multi-label error browser (builder, 2026-12-13)

**Date:** 2026-12-13 · **Decided by:** builder (N6.1), engineering call. The page rules, the headline and the pattern are the owner's or the orchestrator's (spec.md) and are not decided here.
**Context:** VR-06 asks for a dashboard, README, GIF, diagrams and portfolio.yml, and CLAUDE.md says every number traces to `results/`. CLAUDE.md also says dashboard components come from ibench by a pinned tag, but ibench's newest tag (v0.6.0) has no site or diagram module, and tagging inference-bench is outside this node (train-to-serve met the same gap in its D-24).
**Decision:**
- **Builder written here** (`vrag.site`, `vrag.docs`, `vrag.diagrams`, `vrag.summary`), after inference-bench's finished N6.1, not copied and not added to ibench; when ibench tags dashboard components, these move to them with a pin bump.
- **Every number names its source.** On the page, each sits in an element with `data-src` (a git-tracked file under `results/`), `data-ptr` (a JSON pointer; a `.jsonl` file reads as a list of rows), `data-fmt` and `data-scale`; tests/test_n61_site.py resolves each with its own reader and fails on any other digit. The README, case study and portfolio.yml quote only display strings in `results/n61-site/summary.json`, each naming its source file and pointer, and must equal a fresh render.
- **Latency budget as means.** Per-stage medians do not add up to the voice-to-voice median, so a stack of medians would draw a total that was never measured. Each turn's voice-to-voice time is split exactly into ASR, embed, search, rerank, LLM until speaking starts, citation check, TTS to first audio and the gaps between them (voice-to-voice = TTS start - ASR start + time to first audio, to within 0.07 ms on every committed turn of the re-run, the rounding of epoch-millisecond timestamps; the gaps part absorbs it, so the parts add up exactly); the bar stacks the means over the three repeats, which add up to the mean voice-to-voice time, and the judged median is marked on the same bar. Each stage's median and 95th percentile are in a table beside it.
- **Error browser: every stage that went wrong, in pipeline order.** For the headline configuration's first repeat (the repeat its quality guard is judged on), each question not grounded-correct is listed with the labels that apply: misheard (the transcript has at least one word wrong), wrong passage (the gold evidence was not among the passages the model saw), wrong answer (a key fact missing, an abstention or the fallback line), bad citation (correct, but the citation check failed or no cited passage holds the gold evidence). A word error is not proven to be the cause, so the page says so, and a question may carry several labels. Answer text is the open-weight model's, self-run (D-2).
- **Cost:** no price is quoted (D-37 OD-6); the GPU spend and hours are summed from the compute log.
**Strongest argument against:** the PRD names Plotly and a stack of per-stage p50s.
**Why it loses:** plain SVG keeps one small page with no outside request and every point checkable by a test (the owner chose this for inference-bench); a stack of means is the only stack whose total was measured, and the medians are still shown.
**Reopen if:** a verifier finds a number on the page the trace check misses, or ibench publishes dashboard components.
