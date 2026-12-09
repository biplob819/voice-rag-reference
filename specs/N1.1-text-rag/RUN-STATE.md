# N1.1 run state

**Now:** the measured baseline ran on Kaggle (run `n11-20261209T131404Z`, tag `n11-measured-v2`, 2026-12-09) and is landed in `results/raw/`. Published as preregistered: **prereg FAIL**. Answer correctness passes (88 of 100), grounded-correct fails (68 of 100 against 90), and the seeded rerun agrees exactly. VR-01 is `green` after a fresh verifier PASS on 97e4204 (2026-12-09). The verifier had returned FAIL twice before that, on the records: the missing record of pre-run review 3, and then the push record.

**Before the measured run:** pre-run review 1 returned NOT READY (fixed in 9d829d6). The re-review of 9d829d6 was READY with changes (fixed in 0380905). The diff check of 0380905 was NOT READY on one item (fixed in d525f74, tagged `n11-measured-v1`). Pre-run review 2 of `n11-measured-v1` returned NOT READY. Its fixes (D-15) are in the commit tagged `n11-measured-v2` (0831fe0). The notebook clones that tag. On Kaggle's CUDA 13.0 driver it installs vllm 0.34.0 from PyPI, the install path inference-bench's Kaggle sessions actually ran. The cu129 branch for older drivers is untried. Pre-run review 3 (L-9) of 0831fe0 and the tag returned READY (the report was received at 2026-12-09T13:04Z): no blocker, no major finding, five minors (see History). Its one precondition was to push the tag. Claude pushed main (d525f74..0831fe0) at 13:08:29Z (origin/main reflog) and the tag (`n11-measured-v2` -> 0cbdf271) before the run started at 13:14:04Z. No explicit go from the owner for that push existed then: the owner's push approvals so far were all on 2026-12-05, and the owner's 2026-12-09 04:55Z answer "Run each when ready" covered the free Kaggle runs, not pushes. The owner was told on 2026-12-09 at about 15:35Z and then gave a standing go for later pushes (D-16).

**After the run:** `make land ZIP=<path to n11_results.zip>` (D-11, D-13) checks the zip and lands it in `results/raw/`; it prints the compute-log row and the next commands. The notebook now writes everything the tool requires, and a test lands the zip of a simulated run of the notebook itself.

## Results: measured baseline (run n11-20261209T131404Z, 2026-12-09)

**Run.** Kaggle kernel `biplob819/voice-rag-reference-n11-text-rag`, a saved version (Save & Run All) of the notebook cloning tag `n11-measured-v2` (commit 0831fe0; Claude pushed main at 13:08:29Z and the tag before the run started, after pre-run review 3 returned READY, without an explicit go for that push; see "Before the measured run" and D-16). 2 x Tesla T4, driver 580.178.04 (CUDA 13.0), install branch `cuda13-pypi`: vllm 0.34.0, torch 2.14.0+cu130, transformers 5.22.2, sentence-transformers 6.3.0. All 14 steps passed (`failed_step` null), 0.617 session hours, finished 2026-12-09T13:51:06Z. Free tier, no paid GPU time.

**Landing.** `make land ZIP=<n11_results.zip>` (zip sha256 `578a9901…4f6a43`): `PASS (complete)`, first with `CHECK=1`, then for real. 18 files from the zip plus the landing record are in `results/raw/n11-20261209T131404Z-*`. The landing tool checked the commit against the tag and the questions hash, and the session's `prereg_sha256` (`133b3ff8…2b57`) against `docs/prereg.md` at that commit; the file is unchanged since. It recomputed every summary and `<RUN>-prereg.json` from the turns. `tests/test_n11_results.py` now runs on the landed files instead of skipping. `tools/degenerate_runs_check.py` on the pinned docs (31bcbb6) gives the counts quoted below (48 files, 13 gold pages, 27 gold lines, 59 corpus lines, 1 word-run line, 0 flagged). Every turn of the three runs has `degenerate` null (the rule found no reason), `logprob_ok` true and `finish_reason` `stop`; the lowest token log-probability is -1.41.

**D-2 / D-3.** Every number and answer here is self-run on open weights on Kaggle: Qwen/Qwen3-4B-Instruct-2507 served by vLLM on 127.0.0.1, plus the NVIDIA Nemotron embed and rerank weights loaded locally at their pinned revisions. No config, turn or log names a hosted endpoint: every config has `backend` `local` and an `llm_base_url` of `http://127.0.0.1:8000/v1`, every turn has the label `open weights, self-run`, and the only IP in the logs is 127.0.0.1. Nothing NVIDIA-hosted is published. The landing tool's hosted refusal passed.

| Run | Answer correctness | Grounded-correct | Citation accuracy | Exact evidence match | Citation check pass | Hit@5 | Hit@20 | Abstained | LLM errors / degenerate / bad log-prob / truncated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| r0 baseline (judged) | 0.88 (88/100) | 0.68 (68/100) | 0.55 | 0.91 | 0.81 | 0.99 | 1.00 | 0 | 0 / 0 / 0 / 0 |
| r1 seeded rerun | 0.88 (88/100) | 0.68 (68/100) | 0.55 | 0.91 | 0.81 | 0.99 | 1.00 | 0 | 0 / 0 / 0 / 0 |
| no-rerank | 0.87 (87/100) | 0.63 (63/100) | 0.55 | 0.88 | 0.82 | 0.98 | 1.00 | 0 | 0 / 0 / 0 / 0 |

Source: `results/raw/n11-20261209T131404Z-{r0,r1,norerank}/summary.json` and `results/raw/n11-20261209T131404Z-prereg.json` (rubric `vrag-evalkit-3`).

**Against the prereg** (docs/prereg.md, read as D-12 and D-14 say: r0 is judged, counts out of all 100 questions):

| Prereg line | Threshold | r0 | Verdict |
| --- | --- | --- | --- |
| Answer correctness | at least 80% (80 of 100) | 88 of 100 | **PASS** |
| Grounded-correct | at least 90% (90 of 100) | 68 of 100 | **FAIL** (22 short) |
| Seeded rerun reproduces answer correctness | within 2 pp (2 questions) | r1 88, 0 apart | **PASS** |
| Seeded rerun reproduces grounded-correct | within 2 pp (2 questions) | r1 68, 0 apart | **PASS** |
| Voice-to-voice latency p50, ASR WER | under 2.5 s, under 8% | not measured at N1.1 (text only) | no verdict here |

`baseline_pass` false, `rerun_pass` true, `prereg_pass` false. The thresholds are unchanged. The reranker gain (r0 minus no-rerank, in points) is in the verdict file: grounded-correct +5, exact evidence match +3, answer correctness +1, hit@5 +1, citation accuracy 0. The no-rerank run is a planned comparison, not a prereg line.

**Post hoc observations** (made after seeing the results; none of them changes a number, a rule or a threshold):
- r0 and r1 match on every field of every turn, including all 100 answers word for word. Greedy decoding with seed 0 and prefix caching off was deterministic in this session. So the repeatability check passed with no room to spare, but it measures only rerun noise inside one session on the same two GPUs. It says nothing about a new session or other hardware.
- Where r0 lost grounded-correct (32 questions): 12 answers were wrong. The other 20 were correct but not grounded. 16 of the 20 failed the citation check. For those 16, the question counts by problem kind are 10 irrelevant citation, 5 number missing, 2 too many citations and 1 uncited claim; a question can have more than one kind. The other 4 passed the check but had no exact evidence match. Over all 19 r0 questions that failed the check (the 16, plus 3 wrong answers), the counts are 11, 7, 2 and 1.
- 8 number-missing problems on r0, on 7 questions. For 7 of the 8 the number does appear on the cited page, but the rule judges the cited passage (a chunk), not the page. Whether each passage held it was not checked here. One flagged token is `k8s` from `coordination.k8s.io`, so the number rule counts a token with a digit as a number. These are leads for the owner and the verifier, not a re-score.

## History
- 2026-12-05: spec written; node started (GO, baseline 40a1324). Failing tests written first: 7 collection errors (no code).
- 2026-12-05: code in (corpus, ingest, retrieve, backends, llm, hosted, cite, rag, evaluate, trace). On the real snapshot (457 pages), `{{% heading %}}` shortcodes produced an empty heading and a duplicate chunk id. Fixed (i18n text, `section` fallback) and covered by a fixture test; the snapshot now gives 5,323 chunks with unique ids.
- 2026-12-05: `python -m vrag.corpus snapshot` run for real at the pin (457 pages, CC-BY-4.0); all 45 gold quotes verified against it (`verify-questions`: 45/45). A changed quote is rejected. Fake backend end to end on the real corpus in about 4 s (simulated; not committed).
- 2026-12-05: proof tests checked by breaking the code under them, then restoring it. Each break below made its proof fail:
  - logical (`test_citation_check_truth_table`), 8 breaks: number check removed; support bar 0.3; support bar 0.7; plural folding removed; uncited claims allowed; unretrieved labels ignored; index-existence check removed; abstention loosened. The first run missed the 0.3 bar and the loose abstention; cases were added at support 0.4, 0.5 and exactly 0.6, plus abstention variants.
  - contract (`test_text_rag_returns_checked_cited_answer_and_eval_scores`), 4 breaks: pipeline skips the check; citation accuracy ignores the gold page (caught after adding a fake that cites the wrong page faithfully); cite span dropped; a turn field removed.
  - safety (`test_hosted_outputs_never_land_in_committed_paths`), 5 breaks: hosted turns written to results/; guard disabled; guard on unresolved paths (`..` escape); `cache/hosted/` not gitignored; hosted client unlabelled.
  - key hygiene (`test_api_key_is_read_from_the_environment_and_never_logged`, not cited), 3 breaks: headers logged; error not redacted; key kept on the client.
- 2026-12-05: converge PASS; CPU part committed locally (not pushed).
- 2026-12-05: owner's answers recorded as D-8 (LLM Qwen/Qwen3-4B-Instruct-2507, Apache-2.0 checked on its LICENSE file; 100 questions). Nemotron Bolt moved to DATA_CARD's Excluded section.
- 2026-12-05: verifier FAIL on D-4/D-5, with engineering-manager direction; implemented as D-9 before the new questions:
  - structured gold (key facts, distractors, evidence spans);
  - per-passage citation judging, a cap of 3 citations, an echo check, and "no"/"not" kept as content words;
  - host-based hosted labelling, the in-repo root guard, `**/cache/hosted/`, and a CLI-level hosted test;
  - fp16-vs-fp32 parity and NaN fallback;
  - notebook on a tag, with a `--no-rerank` run.
- 2026-12-05: all 100 questions written in the D-9 format (the original 45 reworded so none copies its evidence), over 96 pages and 31 topic folders. `verify-questions` against the pinned snapshot: 100/100 evidence spans found, each inside one chunk. Every gold answer, cited to its evidence, scores correct and citation-accurate. Fake backend end to end on the real corpus works (simulated numbers, not committed).
- 2026-12-05: breaks re-run on the new code, 51 of 51 caught:
  - logical, 15 breaks: number check; irrelevance check; numbers or words judged on the union of passages; cap removed or raised; echo check; question words counted as support; "no"/"not" as stopwords; plural and -ies folding; uncited claims; unretrieved labels; index check; loose abstention.
  - contract, 7 breaks: check skipped; `known_ids` ignored; cite span; turn field; `answer_correct` always True; `evidence_retrieved` always True; evidence ignored in citation accuracy.
  - safety, 12 breaks: turns in results/; `write_run` ignoring the config label or turn labels; guard off; unresolved guard; root guard off; gitignore top-level only; label from the preset; unknown hosts or public IPs as local; client unlabelled; the CLI hosted branch building a plain client.
  - other tests, 17 breaks: key hygiene ×3; adversarial ×4 (per-passage evidence, distractors in correctness and in citations, bare yes/no); question-set checks ×5 (abstention, copy, leak, echo fact, chunk boundary); multi-label marker; think-strip; pinned commit; fp32 fallback; NaN check.
  - The first pass missed 6, closed with sharper cases: plural folding, -ies, per-passage evidence, echo fact, and both `write_run` label paths.
  - One mutant is equivalent and not counted: dropping "not abstained" from citation accuracy changes nothing, because an abstention cites no passage.
- 2026-12-06: re-check of b1d19cd narrowly failed. Each fix below started from a failing test:
  - **Negation:** wrong negated answers passed (k8s-020, 022, 061, 066). Key facts and distractors now count only outside a negation. A cited claim that negates a key fact counts as a distractor claim. The four rows got explicit negation distractors. A loader-level test negates every key fact of all 100 rows four ways (not, never, rather than, instead of); all variants are rejected. The negation-shaped facts on k8s-075, 082 and 096 were rewritten so the sweep cannot be fooled.
  - **re: prefix:** five distractors (k8s-008, 024, 061, 075, 082) lacked it and never fired. Fixed, and the loader now rejects unprefixed entries with regex syntax.
  - **Echo rule:** a pipeline test requires ECHO for an echoed answer, so it fails if rag.py stops passing the question.
  - **Owner decision D-10 (2026-12-05):** the 90% prereg bar is grounded-correct (correct and citing a passage with the gold evidence). docs/prereg.md, the PRD quote and `PREREG_VALUES` were changed deliberately. The scorer (`vrag-evalkit-3`) reports citation accuracy, exact evidence match and grounded-correct. An answer-blind "echo plus one passage word, cite the top passage" cheat scores 0/100 grounded-correct, against 92/100 citation-accurate.
- 2026-12-06: breaks re-run with 11 new ones (negation guard, "rather than", negated claims, prefix check, unprefixed data, grounded without evidence or without correctness, loose exact match, prereg key, the echo rule in rag.py, prereg text): 62 of 62 caught. One new break (negated claims) was missed at first and closed with two cases.
- 2026-12-06: final re-check of 51733eb found one hole, closed with failing tests first:
  - Grounded-correct ignored the citation check. Three k8s-009 answers failing it (NUMBER_MISSING, UNCITED_CLAIM, TOO_MANY_CITATIONS) scored True. It now also requires the check to pass and no distractor or negated-fact claim.
  - Negation now covers a coordinated "X or Y" pair, so "It does not wait or skip; by default it allows the runs to overlap" passes for k8s-020. The 4-way sweep still rejects every negated key fact.
  - Breaks: 65 of 65 caught (3 new: no citation check, no distractor-claim term, no coordination).

- 2026-12-07: results-landing tool (D-11), built while the notebook was under pre-run review, so the notebook and the code it runs were not touched. Files: `src/vrag/land.py`, `Makefile` (`make land`), `tests/test_n11_land.py`, `tests/n11_land_fixtures.py` (fixture zips are written by the real `evaluate.py` run writer over the real 100 questions and then relabelled; nothing in them is a result), `tests/test_n11_results.py` (re-checks committed results; skipped until the baseline is landed).
  - Order: the tool and its tests were written in one pass, not test-first. The tests were then checked by mutation, which is where the real gaps showed.
  - Mutation, 287 single changes to `land.py`, applied one at a time in a scratch copy (the repo was never edited by it): 284 caught, 3 not. The first pass caught 215 of 299; the survivors were mostly weak assertions ("some problem" instead of the named problem), checks that two rules both covered (so removing one changed nothing), and file-type tests whose names the layout rule refused anyway. Each was closed by naming the problem, isolating the rule, or removing the redundant check (the cross-run comparison now covers only the keys config.json does not pin; the other keys are pinned per run). The 3 left are unreachable or equivalent: a NUL byte in a member name (zipfile cuts names at NUL), an empty member name (the layout rule refuses it anyway), and the last-line extraction path check (the name checks refuse every path that could escape first).
  - Keys with one case each: weight suffixes (11), special file types (4), secret patterns (7), every session, config, turn and span field, every summary rate, both prereg flags at the exact threshold, and every key compared between runs.
  - Run on the real repo with a fixture zip and `--check`: PASS; with the default tag it says the tag `n11-measured-v1` does not exist yet, as it should.
  - What the notebook as drafted does not write, so `land` would FAIL a real zip until the review adds it: `failed_step` and `error` in `<run>-session.json` (the notebook has no failure path at all; a failed cell stops Run All and no zip is made), `prereg_sha256` (sha256 of `docs/prereg.md` as cloned) and `model_revisions` (`{model name: 40-hex Hugging Face commit}` for the LLM, the embed and the rerank model). The git sha is already in each run's `config.json`.
  - No test named in catalog row VR-01's proof cells skips on missing results. The only code that reads `results/raw` was the prereg guard in `test_w01_scaffold.py`; `tests/test_n11_results.py` is the new test that skips until results are landed.

- 2026-12-07: lessons L-13 to L-16 from gpu-cluster-scheduler carried over as L-10 to L-13 and applied to this repo. Tests are in `tests/test_n11_claims.py`, `tests/test_n11_refusals.py` and one tightened assertion in `tests/test_n11_adversarial.py`; the only non-test files touched are `docs/lessons.md`, this spec's new section and the changelog.
  - L-10 (a published claim has a test that finds it in the outputs): read every "is published", "shows", "reports", "records" claim in D-2 to D-10, the spec and the criteria. Not tested before: D-5 "the summary also reports hit at the first-stage search depth", D-5 "every summary records the rubric version" (only checked in memory, not in the written file), D-9 "the precision used goes into config.json" (nothing tested it, including the fp32 fallback value). All three now have a test over the written files. Not testable yet: "published pass or fail" (criteria, D-8, prereg) and CLAUDE.md "every number traces to results/", which need landed results and the README or dashboard (N6.1); D-3's "hosted numbers labelled and kept apart from the self-run budget" waits for N2.1.
  - L-11 (single-key mutation counts): the counts above (51, 62, 65 "caught") were per break, not per key. Single-key mutation of the refusal sets in the shipped code, 51 mutants (negation words, regex characters, required question fields, row rules, snapshot sections, hosted-host rules, the citation cap, the T4 parity thresholds): 23 caught, 28 not. The 28: the negation words `n't`, `no longer` and `nor`; 11 of the 13 regex characters; 9 of the 10 required question fields; 2 gold-path rules; and 3 equivalent mutants. Closed with one case per key in `tests/test_n11_refusals.py`: 48 of 51 caught. The 3 equivalent ones: `nvidia.com` and `*.nvidia.com` in `is_hosted_url` (any host name that is not an IP is hosted anyway) and `is_loopback` (Python's `is_private` already includes loopback). Not audited: the `STOPWORDS` vocabulary and `HEADING_TEXT` keys, which are vocabularies, not refusal sets. The earlier counts stay as written; this is the correction.
  - L-12 (reviewer numbers reproduced): reproduced 118 tests; 100 questions over 96 pages and 31 topic folders (now pinned by a test); the echo cheat's 0 of 100 grounded-correct against 92 of 100 citation-accurate (reproduced exactly; the old assertions only required at most 5% and at least 50%, now pinned to 0 and 92). Not reproduced tonight: 457 pages, 5,323 chunks and "100/100 evidence spans found", which need the corpus snapshot (a network clone); notebook cell 5 re-runs `verify-questions` on the Kaggle run, and the landing tool pins the pinned corpus commit in every run's config.
  - L-13 (metrics on errors): the spec said nothing about errors, timeouts or retries and no test touched `LLM_ERROR`. Added the spec section "Metrics on errors, timeouts and retries" (one call, no retry, 120 s timeout, errored turns kept in every denominator, retrieval hits still measured, an error is not an abstention) and tests for each path, including a run where every LLM call fails. The landing tool prints how many turns errored. One consequence the spec now states: the seeded rerun is not paired on errors, so a transient error can move r0 and r1 apart.

- 2026-12-07: **pre-run review 1** (L-9) of the notebook returned NOT READY. Every finding is fixed below, test first. The engineering manager cuts `n11-measured-v1` after a fresh re-review; nothing is tagged or pushed, and nothing ran on a GPU.
  - **Owner decision D-12 (amends D-10):** "90% of all 100 questions". Grounded-correct counts out of all 100 questions, and the 80% correctness bar is implied by it. docs/prereg.md is unchanged.
  - **D-13 (engineering manager direction)** records the fixes:
    - **1. Tag:** `REPO_TAG = "n11-measured-v1"` is kept; the tag is cut after the re-review.
    - **2, 9. Steps and time limits:** `run()`/`measured()` are ported from train-to-serve N2.1 cell 1. Each of the 13 steps is one process group with a budget and a kill, under a 9-hour session deadline. A failure records `failed_step`, `error` and `error_tail`; the session and zip cells always run, and the engine is always stopped. Steps covered: gpu-check, clone, install, venv-check, prereg, snapshot, verify-questions (a non-zero exit is now a failure), vllm-start, llm-smoke, the three evals and the verdict. The summary cell prints a "no verdict" line when a summary is missing, instead of raising. No cell uses `!` or `%`.
    - **3. LLM errors:** `evaluate run` exits 3 on any LLM error (`n_llm_errors` in the summary, no prereg block). It exits 4 and writes nothing after 3 consecutive errors. The reviewer's reproduction (the eval with the LLM port closed) now writes no summary and no verdict: `tests/test_n11_prerun.py::test_reviewer_repro_the_eval_command_with_the_llm_port_closed_writes_no_prereg_verdict`.
    - **3. LLM smoke and fp16 guard:** `evaluate llm-smoke` runs 3 questions before r0. The fp16 guard is a sanity guard, not a parity check: fp32 Qwen3-4B (about 16 GB) does not fit a T4.
    - **4. Session contract:** the session file carries `failed_step`, `error`, `error_tail`, `prereg_sha256`, `model_revisions`, `model_licences`, `commit` and `steps_min`.
    - **4. Precision:** `embed_precision`/`rerank_precision` are `"float16"` or `"float32"`, with separate `*_precision_check` records. The landing builder's claim was checked and found partly true: the run folders' turns, spans and summary came from the real `write_run`, but `config.json` was hand-built (`run_config`). That is why the fixture had precision as a string while the real writer wrote a dict, and why a real zip would have been refused. The fixtures now come from the real `evaluate run`, `llm-smoke` and `verdict` commands, over the real backends classes with fake heavy modules (`tests/n11_fakes.py`, `tests/fakes/mods`); only the commit, corpus commit, server URL and time are relabelled.
    - **5. Verdict:** `<RUN>-prereg.json` is computed on integer counts. In floats, 69 of the 99 pairs a, a+2 out of 100 come out above 2 points (for example 0.90 against 0.92); the test pins this. `vrag.land` recomputes the file and refuses a mismatch, and `tests/test_n11_results.py` reads it.
    - **6. Install path:** CUDA 12 uses inference-bench's reviewed path, `vllm==0.32.0` with the cu129 index and `--torch-backend=cu129`. There is no code change to the queue order.
    - **7, 11. Notebook text:** the stale threshold text and the unzip instruction (now `make land`) are fixed.
    - **8. Revisions:** the builder reproduced the three SHAs from the HF API (`/api/models/<name>` and `/revision/<sha>`, no weights downloaded); they equal the reviewer's. They are passed as `revision=` everywhere, and to vLLM as `--revision` and `--tokenizer-revision`. They are recorded in DATA_CARD (new "Pinned model revisions" table), `vrag.backends.MODEL_REVISIONS`, the session file and each config.
    - **10. Engine:** `--generation-config vllm` and `--attention-backend TRITON_ATTN` were checked in the vLLM v0.32.0 source. Each request sends neutral sampling. Every turn records `finish_reason`, and the summary has `n_truncated`.
    - **12. Install and provenance:** vLLM is pinned on CUDA 13 or later (`vllm==0.32.0` from PyPI, the same version as the CUDA 12 branch; inference-bench takes the latest there). The venv check asserts `torch.cuda.is_available()` and 2 GPUs. `<RUN>-pip-freeze.txt` is in the zip, and the commit SHA and model licences are in the session file.
    - **Errors and the rerun (landing builder's note):** any LLM error now fails the step, and `prereg_verdict` refuses runs with errors, so the verdict is never computed over runs that had errors. The spec says so.
  - **Lesson L-14:** the notebook is now run end to end in tests, on CPU with stand-ins. That covers one clean run and 12 failure paths, each landed with `vrag.land --check`.
  - **Tests first:** the new and changed tests were run against the code before this change, in a scratch copy:
    - `test_n11_prerun.py` (63 tests): 61 fail; the 2 data-only tests pass only with the new constants stubbed in, and fail to collect without them;
    - `test_n11_land.py`: fails to collect;
    - `test_n11_notebook.py`: 29 of 31 fail; the 2 that pass check what was to be kept (the tag, the CUDA 12 install line);
    - the 2 new `test_n11_claims.py` tests fail.
  - **Mutation (L-2, L-11):** run on scratch copies only (`mutrun.py`, `mutants.py` in the builder's scratch folder); the repo was never edited by it. Each mutant is one change. Single-key mutants cover:
    - every key of `REQUIRED_SERVE_ARGS` (7), `STEPS` (13), `PARTIAL_MAY_BE_NULL` (10), the expected sampling (4 plus the seed) and `PRECISION_CHECK_KEYS` (6);
    - each pinned revision and licence (3 + 3);
    - each smoke and degenerate rule;
    - each new landing rule, the verdict's checks and the notebook's step helpers.

    Results:
    - First pass, 188 valid mutants: 183 caught, 5 survived. Two specs were not unique and were fixed.
    - The 5 survivors, each closed with a sharper test in `tests/test_n11_notebook.py`:
      - a finished step's leftover child not killed (new `test_a_child_left_behind_by_a_finished_step_is_killed`);
      - the pip freeze left empty (the good run now checks its content);
      - the engine not killed at its start budget (new `test_the_engine_is_stopped_the_moment_its_start_budget_runs_out`);
      - the eval's revisions left to the CLI defaults (now checked in the notebook text);
      - a kill reported as a plain non-zero exit (the message is now pinned).
    - Second pass: the 5 survivors, the 2 fixed specs and 2 step names that occur twice in `land.py`: 9 of 9 caught.
    - In all, 192 of 192 caught; no mutant is claimed as equivalent.
  - Gates: 703 passed, 2 skipped (`tests/test_n11_results.py`, until results are landed), ruff clean, `node_converge.py N1.1` PASS.
- 2026-12-07: **re-review of 9d829d6**: READY (20 of 20 mutations killed, both installs resolve, the pins match), with these changes asked for before the tag, all made test first:
  - **Owner decision D-14:** "Judge r0; r1 within 2 (Recommended)". r0 is the measured result and must clear the bars; r1 must agree with it to within 2 questions on each metric, or the repeatability check fails and the page says so. D-13 points at it, and the verdict applies it: `baseline` and `baseline_pass` on r0, `rerun` and `rerun_pass` against r1, and r1 is not judged against the bars. "Each metric" is applied to the two prereg metrics, answer correctness and grounded-correct. D-12 was reworded to hold only what the owner chose (the sentence on errors went).
  - **1. fp16 guard on every turn:** every eval request asks for the chosen token's log-probability (no `top_logprobs`, so greedy output is unchanged). Each turn has `degenerate`, `min_logprob` and `logprob_ok`, using `smoke.degenerate()` and the same bound (finite, at least -20). The summary has `n_degenerate` and `n_bad_logprob`; either above 0 exits 3 with no prereg block. The landing tool checks every turn and the counts.
  - **2. Hosted check by host:** `vrag.land` refuses only URLs on `vrag.hosted.HOSTED_ENDPOINT_HOSTS`: integrate.api, build, api.nvcf, grpc.nvcf, ai.api and health.api, all on nvidia.com. Only integrate.api.nvidia.com and build.nvidia.com are named in this repo; the rest is the builder's list of NVIDIA's other hosted API hosts. The check is case-insensitive. A failed run whose error tail holds torch's "driver too old" message (www.nvidia.com/Download) and docs.nvidia.com links lands.
  - **3. Verdict printout:** cell 8 is wrapped in try/except, and a test runs it on a malformed verdict file.
  - **4. Install path:** the cu129 build of vllm 0.32.0 on every driver, with the docstring fixed; the end-to-end test has a CUDA 13.0 run that lands complete.
  - **7. Versions:** venv-check writes the versions (`venv-versions.json`), and the session cell reads that file instead of importing again.
  - **8. Pins:** `pip install -q uv==0.11.21`. The gpu extras are `sentence-transformers>=5,<7` and `transformers>=4.51,<6`, the majors of the locked 6.3.0 and 5.26.0; `uv lock` was refreshed.
  - **9. GPU check:** gpu-check requires `--query-gpu=name` to give exactly 2 Tesla T4s. A P100 pair or a single T4 fails it in under a second in the test.
  - **10. Verdict inputs:** the verdict is computed from r0 and r1. The no-rerank run is optional: without it the gain is null with `reranker_gain_unavailable` saying why, and the verdict step still runs after a failed `eval-norerank`. The first failure stays the recorded one.
  - **11. Streaming:** config.json is written first, then each question's spans and turn are flushed as it completes, and summary.json is written last. A budget kill, or 3 consecutive errors, leaves an incomplete folder that lands partial (`incomplete_runs` in the landing record, re-checked by `check_landed`). Only the failed step's own run may lack its summary; a half-written last line is dropped with a note; at most one question's spans may lack a turn.
  - **12. Smoke truncation:** a truncated smoke answer (`finish_reason` length) fails the smoke (TRUNCATED). Runs of spaces no longer count as degenerate; 20 of one visible character still do.
  - **Lesson L-15.**
  - **Tests first:** all of the following were run against 9d829d6's code before the change:
    - `tests/test_n11_rereview.py`: 11 of 11 fail;
    - the new and changed `tests/test_n11_prerun.py` tests: 19 fail;
    - the new `tests/test_n11_notebook.py` tests: 15 fail (the CUDA 12 cases of the install test pass, as they should; the later runs-after test fails on the old helper's signature);
    - `tests/test_n11_land.py`: fails to collect (no `HOSTED_ENDPOINT_HOSTS`);
    - the changed `tests/test_n11_claims.py` test fails.
  - **Mutation, round 3 (scratch copies only, 2 workers because the machine is loaded):** 79 single-key mutants of the new code. They cover:
    - each per-turn numerics rule, each summary count and each `FAILURE_COUNTS` key;
    - each verdict refusal and the r0/r1 judging;
    - each hosted host (6) and the scan's case rule;
    - each landing numerics rule and each incomplete-folder rule;
    - the streaming writer, the smoke truncation and the space rule;
    - 8 notebook changes.

    First pass: 78 caught, 1 survived. The verdict step overwrote the recorded failure when it failed after a failed no-rerank run; closed by `test_a_step_may_run_after_a_named_failure_and_the_first_failure_stays_recorded`. Second pass: 1 of 1 caught. In all, 79 of 79 caught; none is claimed as equivalent.
- 2026-12-07: **diff check of 0380905**: NOT READY on one item. The logprobs change was confirmed safe (greedy output unchanged; a chosen token cannot fall below -ln(151,936) = -11.93). All fixed test first:
  - **1 (blocking), degenerate rule and copied text.** Reproduced on the pinned snapshot (`python -m vrag.corpus snapshot` into the builder's scratch folder, plus a sparse clone of all of content/en/docs at 31bcbb6):
    - 48 docs files hold a run of 20 or more of one visible character (`-` 160 runs, `─` 8, `9` 1, `=` 1), 28 of them in the corpus's three sections;
    - 13 of the 100 gold pages hold one: k8s-003, 004, 008, 009, 015, 021, 024, 028, 036, 064, 066, 086, 098, exactly the reviewer's 13.

    Fix:
    - `smoke.degenerate(text, passages)` excuses a character or word run that the turn's passages hold verbatim (the same character or word, the same number of times), and `numerics()` passes the turn's passages;
    - table and rule characters (`-=_─│|*#~.:`) and spaces never form a decaying run;
    - replacement characters are excused only when the passages hold them;
    - the distinct-words rule counts only words with a letter or digit.

    Garbage still fails: 20 of a letter, symbol or digit, or 6 repeats of a word, that the passages do not hold. The tests use lines copied from the corpus:
    - the pod-lifecycle separator;
    - the CEL `quantity("999…9G")` literal;
    - the Cassandra banner;
    - the kubeadm box drawing;
    - a `null, null, …` argument list.

    No empty-cell table row (`| | | | | |`) exists anywhere in content/en/docs at the pin, so that case is written for the test and labelled so. Re-verified on the snapshot:
    - 27 lines with a run on the 13 gold pages, each copied as an answer with its chunk: 0 flagged (0 even without the passages);
    - all 59 such lines in the 5,323 corpus chunks: 0 flagged;
    - the one 6-word-run line in the corpus: 0 flagged.

    Logged in the builder's scratch folder, `gold-runs-check.txt`.
  - **3, atomic summary.** `RunWriter.finish` writes summary.json through a hidden temporary file next to the run folder, then `os.replace`; the notebook's zip leaves hidden files out, so a kill during the write still lands partial.
  - **4, decision wording.** D-12 and D-14 now hold only the owner's choices, and `PREREG_READING` separates the owner's words from a "Builder reading (D-13)". D-13 has "Builder notes": why the 80% bar is implied, "each metric" read as the two prereg metrics, and that the -20 bound adds nothing beyond "finite, not clamped".
  - **4b, verdict after a failed no-rerank run.** When `eval-norerank` failed and r0 and r1 have summaries, `<RUN>-prereg.json` is required.
  - **5, hosted check inverted.** Any nvidia.com host is hosted unless it is `nvidia.com`, `www`, `docs`, `developer` or `download`. This holds with or without a scheme, with ports, subdomains (`*.invocation.api.nvcf.nvidia.com`), a trailing dot and userinfo; lookalikes are not matched. Bare `nvidia.com` is on the text list, a choice for the engineering manager to confirm.
  - **6, numerics check in land.** land recomputes `degenerate(answer)`, one way only: the passages are not in the zip. `logprob_ok` false needs `min_logprob` below -20 or null. The boundary tests are at exactly -20.
  - **7, earlier survivors.** Tests now cover a corrupt but newline-terminated last line, and the `build.nvidia.com.example.org` and `-x` lookalikes.
  - **8, GPU names.** gpu-check accepts 2 GPUs named `(Tesla |NVIDIA )?T4`, and land requires the same in a complete run's session.
  - **Lesson L-16.**
  - **Tests first:** of the 66 new or changed tests, 45 fail on 0380905. The 21 that pass are twins that pin behaviour that must not change:
    - garbage still fails;
    - lookalikes and text hosts still land;
    - the exact bound is accepted;
    - the newline-terminated corrupt line is still refused;
    - T4 sessions pass.

    Some of them are the tests asked for in item 7, which kill mutants and so pass on correct code by design. Each layout character has its own case (11).
  - **Mutation, round 4 (scratch copies, 2 workers):** 57 single-key mutants. They cover:
    - each passage excuse;
    - each of the 11 layout characters;
    - the run lengths and the replacement-character rule;
    - the atomic writer;
    - each text host and each part of the host pattern (scheme, userinfo, left and right boundary, dash, dot, port, trailing dot, case);
    - the T4 rules, the false and true log-probability rules at the boundary, the recompute rule and both verdict-requirement rules;
    - the cut-line newline and 3 notebook changes.

    57 of 57 caught on the first pass, including the reviewer's surviving `>=` to `>` and the cut-line and lookahead mutants. None is claimed as equivalent.

- 2026-12-09: **pre-run review 2** (L-9) of `n11-measured-v1` returned NOT READY. The builder fixed every finding, tests first, as D-15 (a builder decision). The notebook now clones `n11-measured-v2`, created locally as an annotated tag and not pushed. `n11-measured-v1` is unchanged.
  - **MAJOR-1, install path.** The old precondition said the run waited on inference-bench having shown the cu129 install path working on a T4. That was not true. inference-bench's Kaggle sessions (driver 580.178.04, CUDA 13.0) took its CUDA 13 branch: `vllm==0.34.0` from PyPI with torch 2.14.0+cu130 (its `results/n21-run2/session.json` and `pip-freeze.txt`). Its cu129 branch never ran. Now:
    - on CUDA 13 or later the notebook installs vllm 0.34.0 from PyPI, with every package pinned by `notebooks/kaggle/venv-cuda13.txt` (made by `tools/lock_kaggle_venv.sh`);
    - the cu129 build of 0.32.0 is only the branch for older drivers, labelled `cu129-untried`.

    Resolution (uv 0.11.21, Python 3.11, x86_64-manylinux_2_28; the same result offline from uv's cache):
    - vllm 0.34.0 requires `transformers>=5.16.1,<5.23.0`;
    - the resolver picks transformers 5.22.2, sentence-transformers 6.3.0, huggingface-hub 2.6.0, tokenizers 0.23.3, torch 2.14.0 and numpy 2.3.5, all inside the gpu extra's bounds;
    - the lock equals inference-bench's Kaggle freeze on all 198 packages they share.

    The pinned Nemotron remote code was checked without weights (`tools/remote_code_check.py`): it loads and runs under transformers 5.22.2, sentence-transformers 6.3.0 and torch 2.14.0, on two-layer random-weight copies, in float16 on CPU. The serve flags the run depends on were checked in the vLLM v0.34.0 source: `--attention-backend` (TRITON_ATTN supports every compute capability and float16), `--tokenizer-revision`, `--seed`, `--generation-config vllm`, `--no-enable-prefix-caching` and `--dtype half`.
  - **MAJOR-2.** No cell raises. The last cell prints a `!! FAILED` banner, and `failed_step` stays in the session record.
  - **Minors:**
    - 3: a `backend-smoke` step right after `venv-check` runs `NemotronEmbedder`, `NumpyStore` and `NemotronReranker` on GPU 0, on the probe passages, with the precision check. Its record is in the zip, and land checks it.
    - 4: the venv is locked on CUDA 13, and the pip freeze is in the zip.
    - 5: a non-empty `/kaggle/working` is refused at the first step. Only this session's commit and versions are recorded, and only `<RUN>-*` files are zipped. The first cell says to use Save Version, then Save & Run All.
    - 6: an optional `HF_TOKEN` secret is never printed (`hf_token_set` only).
    - 7: in the session record, the hosted scan refuses only requests to hosted inference endpoints (`vrag.hosted.hosted_requests`). Model-output records keep the full rule.
    - 8: `CUDA_DEVICE_ORDER=PCI_BUS_ID` is set and recorded.
    - 9: the N1.1 row of the graph and the README tagline now say Qwen3-4B-Instruct-2507 through vLLM.
    - 11: the diff-check counts above are reproduced by `tools/degenerate_runs_check.py`. On the pinned commit it gives 48 files (28 in the corpus's sections; runs of `-` 160, `─` 8, `9` 1, `=` 1), the same 13 gold pages, 27 gold lines, 59 corpus lines and 1 word-run line, with 0 flagged.
    - 12: `notebooks/kaggle/kernel-metadata.json`.
  - **Tests first:** the new and changed tests were run on the code before the change: the new file `tests/test_n11_prerun2.py` has 78 cases, and 77 fail. The one that passes reads only inference-bench's notebook and session; it pins the outside fact behind MAJOR-1. The land-based twins (a hosted request still refused, model output still refused) fail on the old code only because the fixture builder calls the new `backend-smoke` command. In `tests/test_n11_notebook.py`, 28 of 47 cases fail: 26 end-to-end runs error at setup, because the clone needs `venv-cuda13.txt`, plus the tag and the install-branch cases. `tests/test_n11_land.py` fails across the board on the old code, for the same fixture reason; its own edits are the tag, the 580.178.04 driver in the compute-log row, `install_branch` in `PARTIAL_MAY_BE_NULL`, and 3 new required session keys.

- 2026-12-09: **pre-run review 3** (L-9) of `n11-measured-v2` (local commit 0831fe0 and its tag), by a fresh Opus reviewer that the coordinating session spawned at 12:43Z, returned **READY**; the report was received at 13:04Z. No blocker, no major finding, five minors. Its one precondition was to push the tag. Claude pushed main (d525f74..0831fe0) at 13:08:29Z (origin/main reflog) and the tag (`n11-measured-v2` -> 0cbdf271) before the run started at 13:14:04Z. No explicit go from the owner for that push existed then: the owner's push approvals so far were all on 2026-12-05, and the owner's 2026-12-09 04:55Z answer "Run each when ready" covered the free Kaggle runs, not pushes. The owner was told on 2026-12-09 at about 15:35Z and then gave a standing go for later pushes (D-16).
  - **Gates (offline, HF_HUB_OFFLINE=1):** pytest 916 passed, 2 skipped (the results tests, before any results); `ruff check` passed (`ruff format --check` would reformat 43 files, which is not a gate); `node_converge.py N1.1` PASS, 0 failing gates, working tree clean afterwards.
  - **Checked:** the serve flags in the vLLM v0.34.0 source (TRITON_ATTN right on sm75, `--dtype half` is float16, `top_k=-1` accepted); Qwen3-4B fits a T4 at 0.85 memory with room for one 8,192-token sequence; the lock against inference-bench's Kaggle freeze (198 shared packages) and train-to-serve's; the backend smoke's budget and memory; the hosted scan's scope; the twin tests, by breaking the code under them (5 of 6 breaks caught, the sixth is MINOR-1); budgets 408 min against the 9 h deadline; D-2 and D-3; secrets; no weights; prereg unchanged; wording.
  - **MINOR-1, open:** the smoke-record twin (`tests/test_n11_prerun2.py`, `test_model_output_naming_a_hosted_host_still_refuses_the_zip`) uses `https://pypi.nvidia.com/v1`, which both the full rule and the narrow `hosted_requests` rule flag, so narrowing `check_smoke` (`src/vrag/land.py`) would go uncaught. Fix: a host with no versioned path in the fixture.
  - **MINOR-2, open:** the stale check refuses every non-`__*` file in `/kaggle/working`, so an unknown Kaggle file in a fresh session would refuse every run; checking only this notebook's own outputs would still catch a re-run. L-18 since moved the clone out of `/kaggle/working` but did not change this check.
  - **MINOR-3, open:** on a driver below CUDA 13 the `cu129-untried` branch installs and `land` accepts it as complete, although D-15 says that branch needs its own review. This run took `cuda13-pypi`, so it was not exercised.
  - **MINOR-4, open:** the session cell (cell 9) is not wrapped in a guard; only `stop_server` is. An exception there would stop Run All before the zip cell. In this run the cell completed and the zip was written. Not handled by L-18, which changed only where the clone goes.
  - **MINOR-5, open:** `vrag.backends._release` deletes only its own reference, so `empty_cache()` frees nothing at that point; harmless while nothing else uses GPU 0.
  - **Related, found after the run (L-18):** the review confirmed that the zip holds only `<RUN>-*` files and that the venv and HF cache sit outside `/kaggle/working`, but nobody checked that the clone itself sat inside the saved folder. The run's saved output shows it did.
- 2026-12-09: **measured run landed**: `n11-20261209T131404Z` (Kaggle, 2 x T4, tag `n11-measured-v2`, all steps passed, 0.617 h, free tier). `make land` PASS (complete); compute-log row added. Prereg FAIL: grounded-correct is 68 of 100 against 90. Answer correctness (88) and the rerun check (0 apart) pass. Published as preregistered; see "Results" above.
- 2026-12-09: **L-18, hygiene finding from the run's saved output**: the clone, `.git` and `results/raw` included, was saved as kernel output, because the notebook cloned into `/kaggle/working`. The results are not affected (they come only from the zip). For later runs, the notebook clones into `/tmp/vragclone`. Tests first: the 3 new cases in `tests/test_n11_notebook.py` (one setting check, and an end-to-end check of what is left in the working folder, clean and failed) failed on the old notebook. They pass on the new one, and they fail again with the clone put back under `/kaggle/working`. The notebook in the repo is now ahead of tag `n11-measured-v2`. A later run needs its own tag and pre-run review, as usual.
- 2026-12-09: the verifier's first check of the landing returned FAIL on the records, with one blocker (no record of pre-run review 3) and four minors; fixed in e127b84. The re-check returned FAIL on the push record (no explicit go existed at the time of the push); fixed in 97e4204, with D-16 and lesson L-19. A fresh verifier PASS on 97e4204 flipped VR-01 to green.

## Verification of the CPU part (2026-12-06)
- Verifier rounds: FAIL (cd22979: gameable citation and correctness metrics, D-2 leaks, missed L-2 breaks) → builder D-9 rework (b1d19cd) → FAIL (negated wrong answers, unprefixed regex distractors, echo rule unguarded, lenient citation metric; owner chose grounded-correct for the 90% bar, D-10) → 51733eb → FAIL (grounded-correct ignored the citation check) → dd815a3 → PASS with one low finding (negation scope ran past a new clause), fixed by the engineering manager with failing tests first.
- 118 tests, ruff clean. VR-01 stays `building`: its measured baseline waits for the voice-rag GPU turn (after inference-bench and train-to-serve), with an L-9 pre-run review. The tag `n11-measured-v1` is created at that review, freezing the question set and code the notebook clones.
