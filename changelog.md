# Changelog

<!-- One entry per node, tagged with the node id: the records gate looks for [<node>]. -->

## [W0.1] Repository and harness

- Build Harness installed: graph, catalog, gates, specs, decisions and lessons.
- 2026-12-05: PRD, Tech Spec, build graph seeded from the Tech Spec milestones, prereg template, Apache-2.0 licence and project docs.
- 2026-12-05: Prereg thresholds set by the owner. Tests for the harness self-tests, the pre-push hook, a clean secret scan, CI running ruff and pytest, and an unconditional prereg check (carried over from inference-bench, L-2).
- 2026-12-05: L-4: the hook test now requires a runnable hook; new `proofs-run` gate fails runtime-skipped proofs; prereg pattern widened; CI checked for `shell:`/`PYTEST_ADDOPTS`; PRDs quote prereg values; DATA_CARD filled from the owner's data choices.
- 2026-12-05: L-5: the hook test runs the real hook; proofs-run overrides addopts and counts passes; the owner's thresholds are checked verbatim in prereg and PRD; LICENSE pinned; data-card rows need https, a known licence and no weights; CI bans GITHUB_ENV/defaults.
- 2026-12-05: L-6: proofs-run checks each cited test by name (JUnit); test command pinned to `-c pyproject.toml -o addopts=`; exact CI steps; exact licences.
- 2026-12-05: L-7: `conftest` gate pins every conftest.py by sha256; CI `runs-on` pinned; stricter licence notes.
- 2026-12-05: L-8: pytest plugin autoload off in every test command; pytest11 entry points banned.
- 2026-12-05: L-9 (pre-run review of GPU nodes; engine features set explicitly).

## [N1.1] Text RAG with citation check (CPU part)

- 2026-12-05: `vrag` text pipeline on CPU, with fakes for tests: corpus snapshot at a pinned kubernetes/website commit (D-6), heading chunker with Hugo anchors, embed/store/rerank interfaces, open-weight backends loaded lazily (`gpu` extra), OpenAI-compatible LLM client, citation check (D-4), EvalKit-style scorer (D-5), per-stage spans.
- 2026-12-05: hosted backend only behind `--backend hosted`, labelled "hosted, network included", with answers kept in gitignored `cache/hosted/` (D-2, D-7). API keys come from the environment and are never logged.
- 2026-12-05: 45 questions authored for this repo over 42 doc pages, each with a verbatim gold quote checked against the pinned snapshot. Kaggle notebook drafted for the measured baseline (not run; the LLM is the owner's choice, D-7).
- 2026-12-05: VR-01 proofs recorded (logical, contract, safety). Each was shown to fail under 20 deliberate breaks. The row stays `building` until the measured baseline.
- 2026-12-05: owner's answers (D-8): LLM Qwen/Qwen3-4B-Instruct-2507 (Apache-2.0), set in the notebook; Nemotron Bolt excluded (about 16 GB BF16, too big for one T4 in FP16); question set grown to 100.
- 2026-12-05: verifier FAIL follow-up (D-9, amends D-4/D-5):
  - structured gold per question (key facts, distractors, evidence spans), with checks for copying, duplicates, leaks and echoes;
  - citation accuracy judged per cited passage, citations capped at 3 per claim;
  - adversarial tests on the real question set;
  - hosted label taken from the URL host, hosted roots guarded, `**/cache/hosted/`, and a CLI-level hosted test;
  - fp16-vs-fp32 parity and NaN fallback for the T4;
  - the notebook clones a tag and adds a `--no-rerank` run;
  - CC-BY-4.0 attribution in the README and on every question row.
  Breaks re-run on the new code: 51 of 51 caught.
- 2026-12-06: re-check fixes and owner decision D-10:
  - negation-aware key facts and distractors, with a loader sweep over every key fact;
  - the `re:` prefix fixed on five distractors, and enforced by the loader;
  - a pipeline test for the echo rule;
  - the prereg's 90% bar moved to grounded-correct (docs/prereg.md, PRD, `PREREG_VALUES`); the scorer (`vrag-evalkit-3`) reports citation accuracy, exact evidence match and grounded-correct.
  Breaks: 62 of 62 caught.
- 2026-12-06: grounded-correct also requires a passing citation check and no distractor or negated-fact claim; negation covers "X or Y" pairs. Breaks: 65 of 65 caught.
- 2026-12-07: results-landing tool `python -m vrag.land` / `make land ZIP=...` (D-11): checks the Kaggle zip as untrusted input against the contract (100 questions, rubric, grounded-correct fields, provenance, `failed_step`), refuses hosted output (D-2), lands into `results/raw/` without overwriting, and prints the compute-log row and the next commands. Failed runs land labelled partial.
- 2026-12-07: lessons L-10 to L-13 carried over from gpu-cluster-scheduler (published claims have tests, single-key mutation counts, reviewer numbers reproduced, metrics on errors); the spec now says what each metric does on an LLM error, a timeout or a retry.
- 2026-12-07: pre-run review 1 fixes for `n11-measured-v1` (the review returned NOT READY; D-12, D-13, L-14):
  - owner decision D-12: grounded-correct counts out of all 100 questions, and the 80% correctness bar is implied by the 90% bar;
  - the notebook runs every step as its own process group with a time budget, a kill and a 9-hour deadline (ported from train-to-serve N2.1). A failed step is recorded (`failed_step`, `error`, `error_tail`), the engine is always stopped, and the session record and the zip are always written;
  - any LLM error fails the step instead of scoring as a wrong answer. `evaluate run` exits 3 with `n_llm_errors` and no prereg block, and exits 4 after 3 errors in a row. A 3-question LLM smoke with an fp16 sanity guard (finite token log-probabilities, no degenerate text) runs before the baseline;
  - the verdict is `<RUN>-prereg.json`, on integer counts (`evaluate verdict`);
  - every model load is pinned to its Hugging Face commit, recorded in DATA_CARD;
  - vLLM is pinned to 0.32.0 on both CUDA branches, with `--generation-config vllm`, `--attention-backend TRITON_ATTN` and explicit neutral sampling. Every turn records `finish_reason`, and the summary counts truncations;
  - precision is a name plus a separate check record;
  - the landing contract covers all of the above. Its fixtures come from the real writer, and a test runs the notebook on CPU with stand-ins and lands its zip.
- 2026-12-07: re-review fixes before `n11-measured-v1` (the re-review of 9d829d6 was READY, with changes asked for; D-13 amended, D-14, L-15):
  - owner decision D-14: r0 is judged against the bars, and r1 must agree with it within 2 questions on each metric. D-12 now holds only the owner's words;
  - the fp16 guard runs on every eval turn (log-probabilities asked for, greedy output unchanged). `n_degenerate` and `n_bad_logprob` are in the summary, and either above 0 fails the step (exit 3), never a prereg FAIL;
  - the hosted check matches NVIDIA's hosted-endpoint hosts only, so a failed run whose error names docs.nvidia.com still lands;
  - turns stream to disk, so a budget kill keeps the answers already given; such a run lands partial (`incomplete_runs`);
  - the verdict is computed from r0 and r1. The reranker gain is optional, and the verdict still runs after a failed no-rerank run;
  - one install path on every driver (vllm 0.32.0, cu129). uv is pinned, the gpu extras are bounded, and gpu-check requires 2 Tesla T4s;
  - venv-check records the versions once, the verdict printout cannot stop Run All, and a truncated smoke answer fails the smoke.
- 2026-12-07: diff-check fixes before `n11-measured-v1` (the diff check of 0380905 was NOT READY on one item; D-13, L-16):
  - the degenerate rule excuses a character or word run that the turn's passages hold verbatim, and never counts table or rule characters; checked over the pinned corpus (0 of 59 lines with a run flagged when copied);
  - summary.json is written atomically, through a hidden temporary file that the zip leaves out;
  - D-12 and D-14 now hold only the owner's choices, and the builder's readings are notes in D-13 (including that the -20 bound adds nothing beyond "finite, not clamped");
  - a failed no-rerank run still needs its verdict file;
  - the hosted check is inverted: any nvidia.com host except www, docs, developer and download counts as hosted, with or without a scheme, port, subdomain, trailing dot or userinfo;
  - land recomputes `degenerate` from the answer, and `logprob_ok` false needs a low or missing log-probability;
  - tests now cover the cut-line and lookalike-host mutants that had survived;
  - gpu-check accepts `(Tesla |NVIDIA )?T4`, and land requires 2 T4s in a complete run.
- 2026-12-09: pre-run review 2 fixes; the notebook clones `n11-measured-v2` (review 2 of `n11-measured-v1` was NOT READY; D-15, L-17):
  - on a CUDA 13 driver the notebook installs vllm 0.34.0 from PyPI, the path inference-bench's Kaggle sessions ran, with every package pinned by `notebooks/kaggle/venv-cuda13.txt` (`tools/lock_kaggle_venv.sh`). The cu129 build of 0.32.0 is kept only for older drivers, labelled `cu129-untried`; `install_branch` is in the session record and checked by land;
  - no cell raises: the last cell prints a `!! FAILED` banner;
  - a `backend-smoke` step (`python -m vrag.evaluate backend-smoke`) runs the real embed, store and rerank code on GPU 0 before the engine starts;
  - a non-empty `/kaggle/working` is refused, only this run's `<RUN>-*` files are zipped, and the first cell says to use Save Version, then Save & Run All;
  - an optional `HF_TOKEN` Kaggle secret is supported, never printed (`hf_token_set`);
  - `CUDA_DEVICE_ORDER=PCI_BUS_ID` is set and recorded;
  - land's D-2 scan of the session record refuses only requests to hosted inference endpoints (`vrag.hosted.hosted_requests`), so a pip or CUDA error that cites an nvidia.com page no longer refuses a failed run;
  - the N1.1 graph row and the README tagline name the open-weight LLM through vLLM (D-3, D-8);
  - `tools/degenerate_runs_check.py` and `tools/remote_code_check.py` reproduce the diff-check counts and the remote-code check;
  - `notebooks/kaggle/kernel-metadata.json` was added.
- 2026-12-09: measured baseline landed and published as preregistered: run `n11-20261209T131404Z` (Kaggle, 2 x T4, tag `n11-measured-v2`, vllm 0.34.0, all steps passed, 0.617 h, free tier), `make land` PASS (complete). r0 has answer correctness 0.88 (PASS against 0.80), grounded-correct 0.68 (FAIL against 0.90), citation accuracy 0.55 and hit@5 0.99. The seeded rerun r1 is identical (0 apart, PASS). The no-rerank run has 0.87 / 0.63 / 0.55 / 0.98. Prereg FAIL. Results, the per-line verdict and the post hoc observations are in the spec's RUN-STATE; the compute-log row is added. All outputs are self-run open weights (D-2, D-3).
- 2026-12-09: L-18: the measured run's saved Kaggle output held a copy of the cloned repo, `.git` included, because the notebook cloned into `/kaggle/working`. The notebook now clones into `/tmp/vragclone`, outside the saved folder. Tests check the setting and, end to end, that a run leaves no clone, `.git` or `results/` in the working folder. The fix is for later runs; the landed results came only from the zip.
- 2026-12-09: records fix after the verifier's check of the landing. Pre-run review 3 of `n11-measured-v2` (READY, report received at 13:04Z, five minors, all still open) is now recorded in RUN-STATE. The push record is corrected: Claude pushed main (13:08:29Z) and the tag before the run, with no explicit go from the owner for that push. The owner was told at about 15:35Z and then gave a standing go for later pushes (D-16). Also fixed: the problem-kind counts now say which group they cover, `degenerate` is described as null (as in the data), the spec reflects the run, and the catalog note for VR-01 is updated (still `building`).
- 2026-12-09 [N1.1]: VR-01 green after a fresh verifier PASS on 97e4204. Lesson L-19 (a push made without a go), and tasks.md item 8 now matches the push record.

## [N2.1] Voice loop (CPU part)

- 2026-12-09: node started; spec, criteria and tasks written (VR-02 `building`). Tests first: 157 cases in 9 files, all failing at import before the code.
- 2026-12-09: speech models checked and pinned from the Hugging Face API, no weights downloaded (D-17): ASR nvidia/parakeet-tdt-0.6b-v3 (CC-BY-4.0) through transformers 5.22.2, TTS hexgrad/Kokoro-82M (Apache-2.0) with kokoro 0.9.4. parakeet v2 excluded (NeMo only). DATA_CARD updated, with the speech packages' licences.
- 2026-12-09: `vrag.audio`, `vrag.asr` (WER normaliser and alignment), `vrag.tts`, the streaming LLM call with time to first token, `vrag.voice` (one span per stage, voice-to-voice on one clock), `vrag.voice_eval` (spoken set, question audio, voice run, summary, speech smoke, readings, verdict), `vrag.voice_prereg` (every reading OWNER TO SET), `vrag.land_voice`, and the local push-to-talk demo (`vrag.demo`, `web/index.html`).
- 2026-12-09: `data/questions/k8s_voice_v1.jsonl`, the spoken form of the 100 questions by a fixed rule (D-18).
- 2026-12-09: the owner's readings recorded (D-19): the owner records the questions, kept in a private Kaggle dataset with only a checksum manifest committed; Parakeet v3 and Kokoro; corpus WER, pooled p50, after-check, quality reported. `vrag.voice_prereg.READINGS` set; a dated readings line in docs/prereg.md (thresholds unchanged). Recording kit in `docs/recording/` (questions to read, guide, Kaggle dataset metadata), `voice_eval record-manifest` and `reading-list`, audio files gitignored and tested; the notebook checks the attached dataset against the committed manifest before the install, and `vrag.land_voice` checks the zip's audio manifest against it.
- 2026-12-10: the owner's answers recorded (D-20): an answer that fails the citation check is never spoken; the voice says one fixed line (`vrag.voice.FALLBACK_TEXT`) and the turn is scored as failed. Tests first. The tts span and the turn record `fallback`; the summary counts `n_fallback` and reports `voice_to_voice_answered` next to the pooled voice-to-voice, which runs to the first fallback audio on those turns (builder call, D-18). `speak_mode` is now `after-check-pass`, and `vrag.land_voice` refuses a spoken failed answer. The recordings' dataset licence is `copyright-authors` (no reuse granted).
- 2026-12-09: `notebooks/kaggle/n21_voice_loop.ipynb` drafted, not run, and its venv lock `notebooks/kaggle/venv-n21-cuda13.txt` (the N1.1 lock plus 49 speech packages; all 204 N1.1 pins unchanged; `tools/lock_kaggle_venv_n21.sh`). A test runs the notebook end to end on CPU with stand-ins and checks its zip with `vrag.land_voice`.
- 2026-12-10: rebuilt for the owner's design D-22 (D-21 withdrew the recordings). Tests first (8b0bb2a). A dated prereg amendment: the 8% WER line is judged on HeySQuAD_human validation (all 4,158 rows at a pinned commit, reference `question`, corpus WER), LibriSpeech test-clean and the loop's WER are reported, thresholds unchanged; readings `wer_set`, `wer_check` and `loop_audio` replace `question_audio`. New `vrag.wer_sets` (sets fetched at pinned Hub commits, a sha256 per file, records of ids and counts only) and `vrag.tts_questions` (Piper, piper-tts 1.9.0, voice `en_US-ljspeech-high` at a pinned commit, each file checked before load, CPU). `voice_eval wer-set` and `make-audio --tts piper`; the verdict judges WER on the HeySQuAD record only. The notebook attaches no input and gains the `question-audio`, `wer-heysquad` and `wer-librispeech` steps (worst case 8.1 session hours, spec.md). The lock adds piper-tts, onnxruntime, pyarrow, flatbuffers and pathvalidate with no earlier pin moved (258 pins). DATA_CARD gains both sets and the voice. The recording kit is retired (`docs/recording/`, `record-manifest`, `reading-list`, `tests/test_n21_recording.py`). Builder calls in D-23; OD-1 and OD-2 in spec.md for the owner to see.
- 2026-12-10: the owner's answers to OD-1 and OD-2 (D-24): every HeySQuAD row stays judged; the WER on a frozen list of 52 of 4,158 rows whose audio may not be their question is reported, not judged (data/wer/heysquad_suspect_rows_v1.json, made by tools/heysquad_suspect_rows.py; prereg amendment 2); LibriSpeech is reported with no bound. Pre-run review fixes: the WER sets run after the loop, are soft (a failure is recorded in `wer_failed` and skips nothing) and checkpoint every 200 rows; the WER line is gated only on the judged record, and is "not judged" rather than blocking the other lines; the speech smoke loads embed and rerank and records GPU 0's peak memory; the landing check reads the dataset pins at the expected commit. Builder calls in the D-23 addendum.
- 2026-12-10: measured run n21-20261210T160806Z (tag n21-measured-v1, Kaggle 2 x T4, 0.484 h, $0) landed as partial. eval-v0 ran out of memory on GPU 0 (L-20), so there are no repeats and no verdict. Both WER sets ran after the failure, complete and clean at their pins: HeySQuAD_human validation 5.54% corpus WER (2,378 of 42,916 words), LibriSpeech test-clean 2.12% (1,114 of 52,576; the card states 1.93%), and the 52 suspect rows 64.68% (337 of 521, reported). The fix (D-25), tests first: the precision check frees its fp32 copy before the next model loads; the speech smoke loads in the run's order and fails without 1 GiB of headroom; `vrag.gpu_plan` checks the notebook's devices and memory against a T4 next to vLLM; `prereg_pass` is false when a judged line failed even with WER not judged; the suspect-row tool can read the pinned parquet. The notebook clones n21-measured-v2 (not cut).
- 2026-12-10: re-run n21-20261210T190959Z (tag n21-measured-v2, D-26; Kaggle 2 x T4, 1.089 h, $0) landed complete and published as preregistered: **prereg FAIL** on latency, with voice-to-voice p50 4,878 ms pooled against under 2,500. WER PASS: HeySQuAD_human 5.54% (2,378 of 42,916) against under 8%. Seeded rerun PASS (0 apart). Quality is reported, not judged: correct 73, grounded-correct 66 of 100 (N1.1 text: 88 and 68). In each repeat, 15 answers failed the citation check and were spoken as the fallback line, scored as failed (D-20). Reported WERs: LibriSpeech 2.12%, the loop on Piper audio 6.76%, the suspect rows 64.68%. Where the time goes (means): LLM 73% (1.29 s to first token, 2.40 s after it), rerank 17%, TTS to first audio 7%, ASR 3%; `tools/n21_stage_breakdown.py`. The D-25 memory fix held on the real stack: speech smoke peak 12,172.7 of 14,911.7 MiB.

- 2026-12-11 [N2.1]: the verifier's nit: the n21 stage-breakdown tool's nearest-rank test gains [1,2,3,4,5] at p=50 (3, the ceil(2.5)th), which a round-for-ceil break fails without the run data.

## [N3.1] Optimisations (CPU part)

- 2026-12-11: node started; spec, criteria and tasks (VR-03 `building`). The owner's answers of 2026-12-11 recorded word for word as D-27: per-sentence speaking ("Allow per-sentence (Recommended)") and the quality guard ("No drop beyond 2 points (Recommended)"). The builder's design and values, with their evidence from the N1.1 and N2.1 records, as D-28 (`tools/n31_evidence.py`).
- 2026-12-11: tests first (8 files, all failing at collection or on the missing tool). Then: `vrag.optim` (five changes as flags, seven configurations, the engine flags per group, the extra records, the verdict), `vrag.optim_prereg` (OD-1 to OD-5 OWNER TO SET), `vrag.speak` (the sentence gate), the `per-sentence-pass` speak mode in `vrag.voice`, `vrag.cite.check_claim` (a pure refactor of `check_citations`), `voice_eval run --opt-config` (without it the N2.1 path is unchanged; the `baseline` config sends N2.1's requests), `vrag.land_opt`, `notebooks/kaggle/n31_optimisations.ipynb` (drafted, not run: four vLLM engines in turn, 21 repeats, worst case 505 min), `tools/n31_compare.py` (independent: own nearest rank, no vrag import).
- 2026-12-11: a dated prereg amendment for N3.1: one line per change (latency before → after reported, the quality guard applied), the combined voice-to-voice p50 against the unchanged 2.5 s; OD-1 to OD-5 OWNER TO SET, so no measured N3.1 run can start yet.
- 2026-12-11: the owner's answers recorded as D-29: OD-1 to OD-5 "Accept all (Recommended)" (guard on correct, grounded-correct and citation-check passes; against N2.1's 73, 66 and 85; on v0; the combined pass needs its guard; the rerun judged on the combined configuration), and the run "Whenever it fits (Recommended)". `vrag.optim_prereg.READINGS` set, the prereg amendment's readings line filled (no threshold changed); the notebook passes `owner-set`.

## [N4.1] Agent step (CPU part)

- 2026-12-11: node started; spec, criteria and tasks; the builder's design as D-30 (one call with the actions in the prompt, one action and two LLM calls per turn, N1.1's call as the fallback, the PRD's document lookup by id, a scripted user labelled simulated, a text-mode measurement).
- 2026-12-11: tests first (bcec184), then `vrag.agent` (the grammar, the caps, the fallback, clarify, lookup, the step in the text RAG and in the voice loop), `vrag.agent_prereg` (OD-1 to OD-8, every one OWNER TO SET), `vrag.agent_eval` (the run with and without the step, the per-turn record, the summary, the verdict, the backend smoke with the D-25 headroom bar), `vrag.land_agent` (the zip as untrusted input), `notebooks/kaggle/n41_agent_step.ipynb` (drafted, not run; N1.1's venv and engine; worst case 179 min) and `tools/n41_compare.py` (independent, no vrag import).
- 2026-12-11: the trigger set `data/questions/k8s_agent_v1.jsonl`, 24 questions authored for this repo (16 ambiguous, 8 naming a page), every quote verbatim in the pinned snapshot; DATA_CARD row; the prereg's dated N4.1 amendment with every reading OWNER TO SET. `vrag.gpu_plan` reads `agent_eval` commands; the fake engine (tests/n11_fakes.py) answers as `vrag.agent.AgentFakeLLM`, which is N1.1's extractive fake on every prompt but the step's.
- 2026-12-11: the owner's answers as D-31 ("Accept all (Recommended)" for OD-1 to OD-8, "Fix both (Recommended)" for the trigger set): `vrag.agent_prereg.READINGS` set; the prereg's N4.1 amendment filled and moved to the end of docs/prereg.md (tests/test_n31_verdict.py reads the N3.1 amendment's own section); a09 rewritten (a Job's backoffLimit), a15's key fact widened so a correct negated answer is credited under D-10.
- 2026-12-11: the pre-run review of d7b68d4 (READY): a15's key fact needs egress to be blocked, with distractors for egress allowed and for ingress or incoming traffic; a09's back-off distractor counts only numbers of retries or failures; these complete the owner's "Fix both" (D-31 addendum). The caps drive the step; land_agent refuses an unreadable prereg and an answer turn with two calls; the compare tool prints the rerun PASS or FAIL against 2; the notebook intro names D-31.
