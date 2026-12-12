# N3.1 run state

**Now:** the measured run n31-20261212T000812Z (Kaggle, 2 x T4, tag n31-measured-v1, 4.167 session hours, $0, every step passed) is landed complete and **published as FAIL**: the combined configuration's voice-to-voice p50 is 2,236.842 ms, under the 2.5 s target, but its quality guard fails against N2.1's published counts (correct 70, a drop of 3; grounded-correct 62, a drop of 4; at most 2), as does every configuration's, the in-session baseline included; the drift is in the freshly synthesised question audio (Results below). No push and no tag by the builder. VR-03 is `building`; only a fresh verifier flips it green.

## Results: run n31-20261212T000812Z (published as FAIL)
Kaggle, 2 x Tesla T4, vllm 0.34.0, tag n31-measured-v1 (d86b78c), kernel biplob819/voice-rag-reference-n31-optimisations, finished 2026-12-12T04:18:14Z, 4.167 session hours, $0. Every step passed: `failed_step` null, no engine group failed, nothing skipped. `python -m vrag.land_opt --tag n31-measured-v1`: complete, 120 files landed. The session's prereg sha256 is the file at the tag (69a471cb…), checked by the landing tool. `tools/n31_compare.py` (independent) agrees with every p50 and change below. Step times: setup 7.74 min (gpu-check through verify-questions, from session.json's steps_min), of which Piper's question audio 3.52 and install 1.66; 10.97 min with the first vLLM start and its LLM smoke; the four vLLM starts 3.17, 2.53, 1.10 and 1.97 min, the 21 repeats 7.95 to 12.63 min each.

**The overall bar (the prereg; D-27, D-29: `overall_guard` required, `rerun_scope` combined):**
- Latency: the combined voice-to-voice p50 2,236.842 ms, pooled over v0 to v2 (nearest rank), under 2,500 ms: **pass**.
- Quality guard on the combined configuration, v0 against N2.1's published 73, 66 and 85 (`guard_reference` n21-published, `guard_metrics` correct+grounded+citation-check, `guard_repeats` v0): correct 70 (drop 3), grounded-correct 62 (drop 4), citation-check passes 89 (a gain of 4), against at most 2: **FAIL**.
- Seeded rerun on the combined configuration (v1 against v0): 0 apart on correctness and grounded-correct: **pass**.
- **N3.1 overall: FAIL** (published either way, as preregistered): the latency target is met, the quality guard is not.

**Every configuration** (voice-to-voice p50 pooled over the three repeats, ms; v0 counts with the drop against N2.1's published 73, 66, 85 in brackets; the guard at most 2 on each):

| configuration | p50 ms | correct (drop) | grounded-correct (drop) | citation-check (drop) | guard |
| --- | --- | --- | --- | --- | --- |
| baseline | 4,820.0 | 68 (5) | 62 (4) | 86 (-1) | FAIL |
| combined | 2,236.8 | 70 (3) | 62 (4) | 89 (-4) | FAIL |
| o1-short | 4,422.3 | 69 (4) | 63 (3) | 87 (-2) | FAIL |
| o2-specdec | 4,263.1 | 67 (6) | 61 (5) | 85 (0) | FAIL |
| o3-rerank | 4,173.2 | 70 (3) | 62 (4) | 88 (-3) | FAIL |
| o4-ttft | 3,752.2 | 69 (4) | 60 (6) | 86 (-1) | FAIL |
| o5-sentence | 3,824.7 | 68 (5) | 62 (4) | 86 (-1) | FAIL |

**Each change's latency effect** (before = the in-session baseline 4,820.0 ms; N2.1's 4,878.058 ms next to it), reported, not judged; each change's quality guard as above:
  - per-sentence (o5-sentence): 4,820.0 → 3,824.7 ms (-995.3 ms, -20.7%); guard FAIL; rerun pass.
  - rerank-fewer (o3-rerank): 4,820.0 → 4,173.2 ms (-646.8 ms, -13.4%); guard FAIL; rerun pass.
  - short-answer (o1-short): 4,820.0 → 4,422.3 ms (-397.7 ms, -8.3%); guard FAIL; rerun pass.
  - spec-decode (o2-specdec): 4,820.0 → 4,263.1 ms (-557.0 ms, -11.6%); guard FAIL; rerun pass.
  - ttft (o4-ttft): 4,820.0 → 3,752.2 ms (-1,067.9 ms, -22.2%); guard FAIL; rerun pass.

### What the results show
- **Every change made the loop faster**, and all five together brought the voice-to-voice p50 from 4,820.0 ms to 2,236.8 ms, under the 2.5 s target. The largest single effects were 3 passages with prefix caching (−1,067.9 ms) and per-sentence speaking (−995.3 ms).
- **Every configuration failed the quality guard, the in-session baseline included.** The baseline is N2.1's configuration exactly, yet its v0 scored correct 68, grounded-correct 62 and citation-check 86, against N2.1's published 73, 66 and 85 (a drop of 5 and 4 on the guarded counts). The guard's reference is N2.1's published counts (OD-2, the owner's), so a change could pass it only by gaining back more than this session's own drift.
- **The evidence points to the audio, not the pipeline.** There was no same-audio control (no run of N2.1's configuration on N2.1's own audio in this session), so the audio's role is inferred through ASR. Piper says the questions afresh in each session, with noise (D-23), so none of the 100 question audio files matched N2.1's sha256 (`repeat_identical` false in both runs). Parakeet's transcripts differ on 61 of the 100 questions: the in-session baseline and N2.1 v0 share 39 of 100 transcripts. On every question with the same transcript the answer is the same word for word; all 9 correct answers lost against N2.1 had a different transcript. The loop's WER moved from 6.76% to 7.10% (1,465 reference words).
- **Against the in-session baseline** (reported, not judged; correct / grounded-correct / citation-check, v0): combined +2 / +0 / +3; o1-short +1 / +1 / +1; o2-specdec -1 / -1 / -1; o3-rerank +2 / +0 / +2; o4-ttft +1 / -2 / +0; o5-sentence +0 / +0 / +0. No change lost more than 2 on any count against the in-session baseline; the largest moves are o4-ttft's grounded-correct (−2) and the combined configuration's citation-check (+3).
- Every repeat reproduced its own v0 exactly (0 apart on every configuration), so the run-to-run noise within one session's audio is nil; the drift comes from new audio, which is a finding about the method (the guard's reference was recorded on other audio), not a fault of a change. It is not re-read after the result: the guard stays as preregistered, and N3.1 is published as FAIL. The lesson and its control are L-22.

## What is built (CPU part)
- **The five changes as flags** (`vrag.optim`, D-28): `short-answer` (prompt `short-v1`, `max_tokens` 128), `spec-decode` (vLLM `--speculative-config '{"method": "ngram", "num_speculative_tokens": 4, "prompt_lookup_max": 4, "prompt_lookup_min": 2}'`), `rerank-fewer` (the top 10 of the 20 candidates, one batch of 10), `ttft` (3 passages, `--enable-prefix-caching` with `VLLM_SERVER_DEV_MODE=1` and the cache emptied after each repeat's warm-up), `per-sentence` (speak mode `per-sentence-pass`, D-27). Seven configurations: `baseline`, `o1-short`, `o2-specdec`, `o3-rerank`, `o4-ttft`, `o5-sentence`, `combined`.
- **The baseline is N2.1.** `serve_args(baseline)` equals run n21-20261210T190959Z's `llm_serve_args` word for word; its `max_tokens`, `k_search`, `k_final`, sampling and speak mode equal the run's three config.json files; the prompt block equals the one at the run's commit (c4c1a2a); and on stand-ins `--opt-config baseline` sends byte-identical request bodies and gives the same turns as the N2.1 path (tests/test_n31_configs.py).
- **Per-sentence speaking** (`vrag.speak.SentenceGate`, `vrag.voice`): each claim is checked with `vrag.cite.check_claim`, the function `check_citations` now applies to every claim (a pure refactor: the N1.1 truth table and adversarial tests pass unchanged). A property test streams 400 seeded answers in random piece sizes: the gate passes exactly when `check_citations` passes, and what it spoke is always a prefix of the answer's claims (all of them on a pass). On stand-ins the first sentence is spoken before the LLM finishes, and voice-to-voice equals `speak_at_ms` + `ttfa_ms`.
- **Records**: every N3.1 turn adds `search_ids`, `rerank_scores`, `n_spoken`, `partial_spoken`, `speak_error`; each repeat adds `engine.json` (the engine's prefix-cache and speculative-decoding counters over the recorded turns, from `/metrics`); config.json adds `opt_config`, `opt_flags`, `system_prompt_sha256`, `serve_args`, `n31_readings` and the changed fields.
- **Verdict** (`python -m vrag.optim verdict`): per configuration the pooled and per-repeat p50, the counts, the answers identical to the baseline's; per change before → after (in-session baseline, N2.1's 4,878.058 ms next to it) with its guard; overall the combined p50 strictly under 2,500 ms, with the guard and rerun as OD-4 and OD-5 say. It refuses while any reading is unset.
- **Landing** (`python -m vrag.land_opt`): the zip as untrusted input (layout, sizes, links, encryption, special files, weights, audio, secrets, hosted output), the session (commit, both readings, engine flags per group, pins, failed and group-failed steps), every repeat's config field for field against its configuration, every turn's WER, fallback (D-20, D-27) and search and rerank records, the spans, `engine.json`, every summary recomputed, the verdict recomputed.
- **Notebook** `notebooks/kaggle/n31_optimisations.ipynb` (drafted, not run): N2.1's pattern (tag-pinned clone into `/tmp`, the venv lock, the speech smoke with all four GPU 0 models held in the run's order and 1 GiB of headroom (D-25), step budgets, the session record and zip always written, no raising cell, only the zip and four small files left in `/kaggle/working`, L-18). End-to-end tests on CPU: a clean run lands complete; a failed engine group, an LLM error in a repeat, a failed setup step and unset readings all land as partial with the right steps named; the devices and memory plan fit a T4 next to vLLM (`vrag.gpu_plan`).
- **Tools**: `tools/n31_compare.py` (independent: its own nearest rank, no vrag import, no dynamic import; reproduces the verdict's p50s, counts, identical answers and deltas on the notebook's stand-in output); `tools/n31_evidence.py` (reproduces every number in spec.md's "Evidence for the values").

## Gates (2026-12-11, judged by exit status)
- `python3 harness/node_converge.py N3.1`: exit 0, RESULT PASS at 2335708 plus the records (claims-work, eligibility, secrets, conftest, lint, tests (the full suite), changed-tests (34 files since 5a92717), records PASS; proofs and proofs-run SKIP, VR-03 not green).
- `uv run ruff check .`: exit 0.
- Dry run with VR-03 treated as green in memory only (the catalog not edited): proofs PASS ("1 green rows, every dimension proven"); proofs-run PASS ("3 proof tests ran and passed, each checked by name").
- `uv run --with tokenizers==0.23.3 python -m pytest tests/test_n31_evidence.py`, with the pinned snapshot and tokenizer present: exit 0, 3 passed (without them two of the three skip, shown as skipped).

## Mutation pass (L-11; one key per mutation, on copies of the repo, never the working tree)
- 128 single-key mutations of the new refusals and flags: 91 in `vrag.land_opt` (every audio suffix, weight list, member rule, session key, the 26 config keys, every file a complete run needs, the fallback, search, engine and summary rules), 37 in `vrag.optim`, `optim_prereg`, `speak`, `voice`, `voice_eval`, `cite`, `retrieve` (verdict refusals, guard and bar, reset, gate rules, the speak error, the flags reaching the engine).
- Pass 1 (one background command each): core 35 of 37 caught; landing 50 of 70 run caught before the pass was stopped to save time (the other 21 not yet run). The 22 survivors were tests whose needle matched a neighbouring refusal's message (the summary's, the hosted scan's, the read-size check's) or rules with no case of their own (per-sentence fallback rules, engine counters with every key present, duplicate search ids, too many passages, the unset-reading wording). Each got its own message or case (468a12c, 2335708).
- Pass 2 (fresh copies, the final tests): landing 40 of 41 (the 20 survivors and the 21 not run) caught; core 1 of 2 caught.
- **Result: 126 of 128 caught; 2 equivalent mutants survive**: the sentence gate's early return after a failure (without it the failed claim is checked again and fails again, so nothing changes), and `session.json` in the complete-run list (a missing session record is refused earlier, so that entry is never reached).

## The OD list (answered 2026-12-11, "Accept all (Recommended)", D-29; each reading is the recommendation)
- OD-1, `guard_metrics`: which counts the 2-point guard reads ("answer correctness and the citation pass rate"): `correct+grounded`, `correct+citation-check`, `correct+grounded+citation-check`. Recommended: `correct+grounded+citation-check`.
- OD-2, `guard_reference`: `n21-published` (73, 66, 85), `in-session-baseline`, `both`. Recommended: `n21-published`.
- OD-3, `guard_repeats`: `v0`, `every-repeat`. Recommended: `v0`.
- OD-4, `overall_guard`: does the combined pass need its own guard: `required`, `reported`. Recommended: `required`.
- OD-5, `rerun_scope`: the seeded-rerun line: `combined`, `every-config`, `report`. Recommended: `combined`.

## Run plan
One Kaggle session, 2 x T4, free tier, $0. Worst case 8.4 session hours (505 min of step budgets, under the 9 h deadline; about 16.8 T4 GPU-hours). Expected about 3.7 to 4.7 session hours (7.4 to 9.4 T4 GPU-hours). Details in spec.md, "Run plan".

## History
- 2026-12-11: spec, criteria and tasks written; node started with `node_start.py N3.1 --mark-building` (1b98217); D-27 (the owner's answers, word for word) and D-28.
- 2026-12-11: tests first (df3abb1): 8 new files, 7 failing at collection (no vrag.optim, optim_prereg, speak, land_opt) and test_n31_evidence failing on the missing tool. The fake engine gained `/metrics`, `POST /reset_prefix_cache` (dev mode only) and a failing-flag start.
- 2026-12-11: the code (206013f), the landing check and the notebook (a46533a), the tools (c8665b8); one refusal test per remaining key (L-11).
- 2026-12-11: two N2.1 assertions changed on purpose, not weakened (D-27): tests/test_n21_fallback.py pinned `SPEAK_MODES == ("after-check-pass",)`; it now pins both modes exactly and that N2.1's verdict still accepts only `after-check-pass`.
- 2026-12-11: the verifier's N2.1 nits fixed: the n21 tool's nearest-rank test has [1,2,3,4,5] at p=50 (3), and its import test also refuses imports by name (`__import__`, `importlib`, `runpy`); a break adding `__import__("vrag.voice_eval")` fails it.
- 2026-12-11: mutation passes 1 and 2 (above); converge PASS; records.
- 2026-12-11: the owner's answers recorded word for word as D-29 ("Accept all (Recommended)", "Whenever it fits (Recommended)"; the expansion marked as the orchestrator's reading). Tests first (e023b6f, 5 failing), then READINGS set and the prereg amendment's readings line filled.
- 2026-12-11: gates after D-29, at 9a3d3be (judged by exit status): `uv run ruff check .` exit 0; the full suite exit 0 (1532 passed, 1 skipped: the token-count test, which needs the `tokenizers` package); `python3 harness/node_converge.py N3.1` exit 0, RESULT PASS (proofs and proofs-run skip: VR-03 not green). docs/prereg.md sha256 at 9a3d3be: 69a471cb50d74f00e152e4dd5b456665e852dce18b9c119ee45401579f571efd. The notebook does not pin it as a literal: its `prereg` step records the cloned file's sha256 in the session, and vrag.land_opt compares that with the file at the tag's commit.
- 2026-12-12: run n31-20261212T000812Z (tag n31-measured-v1, d86b78c) landed complete with vrag.land_opt (120 files) and published as FAIL: combined p50 2,236.842 ms under 2,500 (pass), its guard against N2.1's published counts fails (drop 3 and 4), its rerun passes; every configuration's guard fails, the in-session baseline included, because the Piper question audio differs from N2.1's; compute log; tests/test_n31_results.py.
- 2026-12-12: the fresh verifier's PASS on 5c6f6d9 (every published number recomputed independently; it agrees with the published FAIL). Its findings fixed: the setup time now traces to session.json (7.74 min, 10.97 with the first engine start); the audio finding worded to the evidence, with no same-audio control named; L-22; the baseline proof asserts the rerank depth and batch. The landed files are byte-identical to the Kaggle zip (its sha256 ca116c65… equals landing.json's; 119 of 119 files equal byte for byte). VR-03 green.
