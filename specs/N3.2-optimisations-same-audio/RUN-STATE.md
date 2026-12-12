# N3.2 run state

**Now:** the measured run n32-20261212T112024Z (Kaggle, 2 x T4, tag n32-measured-v1 at f67ac21, 4.218 session hours, $0, every step passed) is landed complete and **published as PASS**: the combined configuration's voice-to-voice p50 is 2,312.150 ms, under 2,500 ms; on the same audio, no configuration's guarded counts fell below the in-session baseline's; and the combined repeat agreed exactly. N3.1's FAIL stands, unchanged, beside it (OD-10). No push and no tag by the builder. VR-08 is `green` after the fresh verifier's PASS on 2026-12-12 (on e06edfd, every criterion recomputed independently from the raw turns); its two low findings are fixed (the per-config hosted check proven on its own; the wording below).

## Results: run n32-20261212T112024Z (published as PASS)
**Run.**
- Kaggle kernel biplob819/voice-rag-reference-n32-optimisations-same-audio, cloning tag n32-measured-v1 (commit f67ac2168392adf17b1e09424efd4da5505f3a0b).
- 2 x Tesla T4, driver 580.178.04 (CUDA 13.0), vllm 0.34.0 (cuda13-pypi).
- Finished 2026-12-12T15:33:28Z: 4.218 session hours, $0. Every step passed (`failed_step` null, `group_failed` empty).

**Kernel versions** (as relayed by the orchestrating session):
- The kernel's version 1 was pushed at 10:45Z and stayed QUEUED with the quota flat. It never ran and measured nothing.
- The same notebook (sha256 fb8d3555…) was re-pushed as version 2 at 11:20Z. It was RUNNING within 30 s.
- This run is version 2's, and it is the only N3.2 landing.

**Saved kernel output:** n32_results.zip, readings.json, venv-versions.json, venv_check.py and the four vLLM logs. That is the expected set (L-18); the kernel's run log was fetched separately.

**Landing.** `python -m vrag.land_opt2 --tag n32-measured-v1 <zip>` checked first, then landed: complete, 120 files landed (zip sha256 47d96cc84eeef12a9af2afdf0ec504f11850b9df4b46ea78147056ce20af90a1).
- The landing tool recomputed every summary, and the verdict, from the turns, the audio manifest and the readings.
- The session's prereg sha256 is the file at the tag: 78399ef686ce524a350e497f412f71ee1f4859a22f63849c881a581f5504fd01.
- `tools/n32_compare.py` (independent, no vrag import) agrees with every p50, guard drop, rerun and the overall pass (tests/test_n32_results.py).

**Step times (min):**
- Setup is 8.02 (gpu-check through verify-questions), of which install 1.75, seed-check 0.31, question audio 3.46 and seed-match 0.0.
- The four vLLM starts took 3.27, 2.67, 1.57 and 1.23.
- The 21 repeats took 7.94 to 12.66 each.

**The seed check and the seed match (OD-2):**
- The `seed-check` step loaded Piper twice with seed 0. Both loads said the first 3 questions (k8s-001 to k8s-003) to the same bytes: `ok` true, no problems, onnxruntime 1.32.0.
- The `seed-match` step found the audio manifest's first 3 rows (ids and sha256) equal to the seed check's.
- The manifest records seed 0. Its `repeat_identical` is false: the first question said a second time in the same process (after the 100) differs. That is Piper's noise state moving on within one load, not a second load. The per-turn proof below is what shows every repeat heard the same files.

**The same-audio proof (OD-8):** every one of the 2,100 turns (7 configurations x 3 repeats x 100 questions) records the sha256 of the question audio it heard. All 2,100 turns equal the session's manifest, with 0 problems and no configuration left unjudged.

**The verdict** (the owner's readings, D-36): each configuration's v0 counts against the in-session baseline's v0. The drop is shown in brackets; a negative drop is a gain. At most 2 is allowed.

| configuration | voice-to-voice p50 (ms) | correct (drop) | grounded-correct (drop) | citation-check passes (drop) | guard | repeat |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | 4,913.4 | 68 (0) | 60 (0) | 86 (0) | pass | pass |
| combined | 2,312.2 | 71 (-3) | 65 (-5) | 89 (-3) | pass | pass |
| o1-short | 4,441.2 | 69 (-1) | 61 (-1) | 87 (-1) | pass | pass |
| o2-specdec | 4,435.8 | 68 (0) | 61 (-1) | 86 (0) | pass | pass |
| o3-rerank | 4,194.3 | 69 (-1) | 63 (-3) | 89 (-3) | pass | pass |
| o4-ttft | 4,032.8 | 71 (-3) | 65 (-5) | 90 (-4) | pass | pass |
| o5-sentence | 4,120.3 | 68 (0) | 60 (0) | 86 (0) | pass | pass |

- **Latency:** the combined voice-to-voice p50 2,312.150 ms, pooled over v0 to v2 (nearest rank), under 2,500 ms: **pass**.
- **Quality guard on combined,** against the same-session baseline on the same audio: correct 71 against 68, grounded-correct 65 against 60, citation-check passes 89 against 86. No fall: **pass**.
- **Seeded rerun on combined** (v1 against v0): 0 apart on correct and grounded-correct: **pass**. Every other configuration's repeat also agreed exactly (reported).
- **N3.2 overall: PASS** (published either way, as preregistered).
- **Each change alone, before -> after** against the in-session baseline of 4,913.373 ms:
  - shorter answers: 4,441.161 ms (472.2 ms faster);
  - speculative decoding: 4,435.756 ms (477.6 ms faster);
  - fewer reranked: 4,194.329 ms (719.0 ms faster);
  - 3 passages with prefix caching: 4,032.808 ms (880.6 ms faster);
  - per-sentence speaking: 4,120.261 ms (793.1 ms faster).
- **N2.1's numbers, reported only and never judged:** the reference p50 of 4,878.058 ms and the counts 73, 66 and 85 sit in the verdict's `reference` beside the in-session baseline.

### What the results show
- **On this take, no guarded count fell below the same-session baseline; the differences are one audio take's.** Every configuration kept or improved on the same-session baseline. Fewer passages with prefix caching, and the combined configuration, were 3 correct and 5 grounded-correct above it. On another take, N3.1's in-session comparison had o4-ttft 2 below its baseline on grounded-correct (60 against 62, run n31-20261212T000812Z, v0; reported there, not judged).
- **The speed result holds.** It was 2,236.842 ms in N3.1 and is 2,312.150 ms here, both under the 2,500 ms target.
- **N3.1's FAIL stands.** Its guard compared against N2.1's counts on other audio (L-22), and N3.1 is not re-read after its result (D-35, OD-10). The two results are published side by side.
- **This run's baseline differs from N2.1's.** It scored 68, 60 and 86, against N2.1's 73, 66 and 85, on another take of the same 100 questions. That is the drift L-22 named, which is why the guard here is judged in-session.

**For the pre-run review:**
- The seed's reproducibility was shown on the laptop only (macOS arm64, onnxruntime 1.32.0). On Kaggle it is checked inside the run: the `seed-check` step loads Piper twice with seed 0 and says the first 3 questions. If the two loads differ, the run stops there, before any measured step, and lands as partial. Right after the question audio (made in another process), the `seed-match` step compares the seed check's n, question ids and hashes with the manifest's first 3 and stops the run there if they differ; the landing check compares them again.
- The seed's value, 0, is the builder's; the owner chose a fixed, recorded seed, not its number (D-36).
- The ten readings are the recommendations; a reading other than the owner's answer refuses the verdict as "not built" (`vrag.n32.BUILT`).

## The OD list, as it is put to the owner
N3.2 re-runs the five speed changes after the first run. That first run met the speed target, but every quality check failed, including the unchanged baseline's, because the spoken test questions are re-synthesised with random noise each session and so differ from the audio the reference scores were measured on. The earlier result stays published. Each choice below is yours; the first option is recommended.

**OD-1. What each configuration's quality is compared with.**
- **A (recommended): a baseline measured in the same session, on the same audio.** It is the only reference heard on the same audio, so it isolates each change. Trade-off: the earlier published scores (73 correct, 66 grounded-correct, 85 citation-check passes) stop being the bar. If this session's audio makes the baseline worse, the changes are compared with that lower baseline.
- **B: the same-session baseline as the bar, with the earlier published scores shown next to it, not judged.** Pass or fail is the same as A, and the page keeps the earlier scores for context. Trade-off: two sets of numbers on the page.
- Not available: re-scoring against the earlier published scores on the earlier audio. That audio was made without a fixed random seed, so it cannot be regenerated identically. A laptop check confirmed that the voice's noise is random unless a seed is set before the voice loads.

**OD-2. Whether the spoken questions are made with a fixed, recorded random seed.**
- **A (recommended): yes.** A laptop check showed that the same seed gives the same audio, so a later run or a re-check can regenerate exactly this audio and compare like with like. Trade-off: a small code change. It also needs a check on Kaggle's machine that the seed reproduces there too, which was shown on the laptop only. The audio will still differ from both earlier runs.
- **B: no seed, as before.** Trade-off: the audio is the same only within this session, and no later run can reuse it.

**OD-3. How far each guarded score may fall.**
- **A (recommended): at most 2 of the 100 questions, as before.** The two runs stay comparable. Trade-off: in the first run, repeats within one session agreed exactly, so 2 is loose for noise but tight for a real change.
- **B: no fall at all (0).** Trade-off: a single changed answer fails a change.
- **C: at most 5.** Trade-off: lets real quality losses through.

**OD-4. Which scores are guarded.**
- **A (recommended): answer correctness, grounded-correct (correct and citing the gold evidence) and the citation-check pass count, as before.** The runs stay comparable. Trade-off: three ways to fail.
- **B: answer correctness and grounded-correct only.** Trade-off: a change that breaks citations without changing answers would pass.

**OD-5. Which configurations run.** The hours come from the first run's measured step times.
- **A (recommended): all seven again: the baseline, each of the five changes alone, and all five combined, three repeats each.** Every change gets its own same-audio quality check, and the page can show a full per-change table. This matches the time you were quoted. Trade-off: about 4.2 hours expected (the first run took 4.17 h), worst case 8.4 hours, so it needs a full free-quota window.
- **B: the baseline and the combined configuration only, three repeats each.** The overall pass needs only these two. Trade-off: about 1.3 hours expected, worst case 3.75 hours. The five changes' individual speed effects stay as the first run measured them, with no same-audio quality check of their own.

**OD-6. The speed target.**
- **A (recommended): keep it.** The combined configuration's median voice-to-voice time, over all three repeats, must be strictly under 2,500 ms; each change's effect is reported. N3.2 then answers the same question as the first run. Trade-off: none new; the first run measured 2,237 ms.
- **B: report the time, with no target.** Trade-off: the run can no longer pass or fail on the product's 2.5-second target.

**OD-7. The repeatability check.**
- **A (recommended): the combined configuration's second repeat must agree with its first within 2 questions on correctness and grounded-correct, as before.** The runs stay comparable. Trade-off: in the first run every repeat agreed exactly, so this rarely bites.
- **B: every configuration must pass it.** Trade-off: more ways to fail on noise.
- **C: report only.** Trade-off: no repeatability claim in the result.

**OD-8. How "the same audio" is proven.**
- **A (recommended): every question turn records the checksum of the audio it heard.** The result is refused unless every repeat of every configuration heard the same 100 files as the session's audio list. This proves the comparison was like with like; the first run recorded only the audio list. Trade-off: a small change to what each turn records, tested first.
- **B: the session's audio list only, as before.** Trade-off: it shows the audio was made once, not that every repeat heard it.

**OD-9. Which repeat the quality check reads.**
- **A (recommended): the first repeat, as before.** The others are reported, and the repeatability check covers them. Trade-off: one repeat decides.
- **B: every repeat must pass.** Trade-off: stricter; with identical repeats it changes nothing, but with differing ones it adds ways to fail.

**OD-10. How the result is shown next to the first run's.**
- **A (recommended): the first run's FAIL stays published unchanged, and N3.2's result is shown beside it, each with its own reference.** As your answer said, nothing is re-read after a result. Trade-off: two results for the same changes on the page.
- **B: N3.2's result leads, with the first run linked below it.** Trade-off: the first run's FAIL is less visible.

## What is built
- `vrag.n32_prereg`: the ten readings, set to the owner's answer (D-36), with their choices (the recommendation first). `run_problems()` refuses a measured N3.2 run while any reading is unset or while docs/prereg.md has no filled N3.2 amendment (tests/test_n32_prereg.py).
- `vrag.same_audio.problems(manifest, repeats)`: every repeat heard each of the manifest's question files once, by sha256. A changed file, a missing or repeated question, a question outside the manifest, or a turn without its checksum is named.
- Seeded audio (OD-2): `voice_eval make-audio --seed 0` sets onnxruntime's seed before Piper loads and records `seed` in the manifest; `voice_eval seed-check` (two fresh loads, the first n questions) exits 1 with "do not reproduce" when they differ (tests/test_n32_build.py).
- Per-turn checksums (OD-8): `voice_eval run --record-audio-sha` writes `question_audio_sha256` on every turn and `record_audio_sha` in the config; without the flag, N2.1's and N3.1's records are unchanged.
- `vrag.n32`: `readings` (the run's owner-set step) and `verdict` (N3.1's `opt_verdict` with the in-session baseline as the reference, guard on v0, at most 2 of 100 on three counts, combined p50 under 2,500 ms with its guard and rerun required). A configuration with a same-audio problem is not judged.
- `vrag.land_opt2`: N3.1's landing checks plus the N3.2 readings in the session, the manifest's seed, the seed check's record, every turn's checksum, `record_audio_sha` in every config, and the verdict recomputed with `vrag.n32` (tests/test_n32_land.py).
- `tools/n32_compare.py`: independent of vrag; it recomputes p50s, counts, before -> after, the same-audio check and the in-session guard (tests/test_n32_compare.py).
- The notebook, generated from N3.1's by the committed `tools/make_nb_n32.py` (byte-for-byte reproducible; a test checks the notebook is its output): the `seed-check` step (5 min budget) before `question-audio --seed 0`, the `seed-match` step (1 min) right after it, every repeat with `--record-audio-sha`, `vrag.n32` for owner-set and the verdict, `n32_results.zip`. Budgets total 511 min (8.5 h) under the 9 h deadline (tests/test_n32_notebook.py, run end to end on CPU with stand-ins).
- The verdict's N2.1 numbers are reported only: `verdict.json`'s `reference` (N2.1's published 73 correct, 66 grounded-correct, 85 citation-check passes, run n21-20261210T190959Z) and each change's `n21_before_ms` (4,878.058 ms) are carried in N3.1's verdict format and judge nothing in N3.2; the guard reads only the in-session baseline (OD-1). Test: tests/test_n32_verdict.py::test_n21s_reference_and_before_ms_are_reported_only.

## Mutation pass (2026-12-12)
20 one-line mutations, each on a fresh copy of HEAD, the targeted tests with -x (L-11): the seed set before the load, the manifest's seed, each turn's checksum, the config flag, the seed check's comparison, the verdict's reference, the not-judged exclusion, the not-built refusal, the landing check's seed, seed-check (ok, seed, the two loads, the manifest's first files), per-turn checksum, config-flag and needed-file rules, the notebook's --record-audio-sha and --seed, and the compare tool's guard bound and checksum comparison. 17 were caught on the first pass. 3 survived: the verdict's reference (only the notebook test asserted it), the not-built refusal (untested) and the compare tool's guard bound at a fall of exactly 2 (the stand-ins never reach it). Tests were added for each (9c00870), and all 3 are now caught: 20 of 20.

## The pre-run review's findings 1 to 7 (2026-12-12)
The fresh pre-run review said READY and asked for findings 1 and 2 before the tag. Each was done tests first: the new test fails on the code before the fix, or, where the code was already right, on a one-line mutation (L-2, L-11).
1. **The combined pass's own guard and its rerun** (tests/test_n32_verdict.py, fabricated summaries through `vrag.n32.verdict`): combined 3 below the in-session baseline on any guarded count fails the pass, 2 does not; combined's v1 3 below its v0 fails it. `overall_guard` "required" -> "reported" and `rerun_scope` forced to "report", both survivors of every earlier N3.2 test, are now caught.
2. **The bad-manifest rule**: a duplicate or malformed manifest row means nothing is judged. `if any(p.startswith("manifest:"))` -> `if False:` is now caught.
3. **The compare tool and the verdict agree** (tests/test_n32_compare.py, tests/test_n32_verdict.py). With one baseline v1 turn on other audio the old tool said PASS where vrag says None (reproduced on the stand-in run before the fix). The tool now judges a configuration only when every repeat heard the session's audio, the N3.2 pass needs combined and its baseline judged, and the guard, rerun and before -> after are reported only for judged configurations. `vrag.n32.verdict` asks every summarised (configuration, repeat) for its turns, so a summary with no turns is not judged; an empty manifest judges nothing in both. The tool still imports nothing from vrag.
4. **The seed match before any measured step** (tests/test_n32_notebook.py, test_n32_land.py, test_n32_build.py): the `seed-match` setup step (1 min) after `question-audio`; on the old notebook a seed check that was not the question audio ran every step and was found only by the landing check. The seed check and landing refuse n = 0 and check n, each load's length and the question ids (`vrag.tts_questions.SEED_CHECK_N` = 3). The notebook is regenerated by the committed `tools/make_nb_n32.py` (it first reproduced the old notebook byte for byte), cell 7 prints "N3.2 overall:", and the budgets total 511 min (8.5 h), under the 9 h deadline.
5. and 6. **Records only** (D-36): the combined pass's own guard is named as carried from N3.1's D-29 (OD-4 `overall_guard` = `required`), not from the ten answers; the seed check's n = 3 is named as the builder's call; OD-8's "refused" is recorded, as the builder's reading, as built "not judged, never PASS". docs/prereg.md is unchanged. Test: tests/test_n32_prereg.py::test_d36_flags_the_carried_conditions_and_the_builders_readings.
7. **N2.1's numbers in verdict.json are reported only** (above, "What is built").

Mutation pass for these findings, each one line on a fresh copy of HEAD with the targeted tests and -x (L-11): 27 of 27 caught, and a no-op control survives. Findings 1 and 2: `overall_guard` "reported", `rerun_scope` "report", the manifest rule. Finding 3: vrag's no-turns rule; the tool's no-turns rule, judged set, manifest-judges-nothing rule, empty-manifest rule (and same_audio's), guard, baseline and after for not-judged configurations. Finding 4: the notebook's seed-match n, ids and hash checks, its raise, the step itself and the N3.2 printout (the generator-equality test excluded, so the behaviour tests catch each); seed-check's n < 1 refusal and `SEED_CHECK_N`; landing's n, load-length, id-count and manifest-id rules and its partial seed-match exception. Finding 5: one D-36 phrase. Finding 7: `guard_reference` "both" in `vrag.n32.opt_readings`. The script and its log are in the builder's scratch folder (not committed).

## History
- 2026-12-12: planned and started: graph row, VR-08, spec (the options' evidence), criteria, tasks, D-35; node_start GO (N3.1 green); tests first, then `vrag.n32_prereg` and `vrag.same_audio`.
- 2026-12-12: the owner answered "Accept all 10 (Recommended)" (D-36). Readings set; the dated N3.2 amendment appended to docs/prereg.md; N4.2's amendment test now reads its own section. Tests first, then the seeded audio, the seed check, the per-turn checksums, `vrag.n32`, `vrag.land_opt2`, `tools/n32_compare.py` and the notebook. Ready for the pre-run review.
- 2026-12-12: the pre-run review said READY with findings 1 to 7; all seven done tests first (above). Ready for the tag; no tag, push or Kaggle session by the builder.
