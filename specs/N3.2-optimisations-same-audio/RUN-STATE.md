# N3.2 run state

**Now:** built and ready for the pre-run review (L-9). The owner answered the OD list "Accept all 10 (Recommended)" (D-36, 2026-12-12); the readings are set and the dated N3.2 amendment is in docs/prereg.md. The run is built, tests first: the seeded question audio, the seed check inside the run, every turn's question-audio checksum, the verdict on the in-session baseline, the landing check, the compare tool and the notebook `notebooks/kaggle/n32_optimisations_same_audio.ipynb` (worst case 510 min, 8.5 h; expected about 4.2 h). No GPU run, no tag (`n32-measured-v1` is named, not created), no push and no Kaggle session by the builder.

**For the pre-run review:**
- The seed's reproducibility was shown on the laptop only (macOS arm64, onnxruntime 1.32.0). On Kaggle it is checked inside the run: the `seed-check` step loads Piper twice with seed 0 and says the first 3 questions. If the two loads differ, the run stops there, before any measured step, and lands as partial. The landing check also compares what the seed check heard with the manifest's first 3 files, made in another process.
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
- The notebook, generated from N3.1's by a fixed transformation (scratch generator, byte-for-byte reproducible): the `seed-check` step (5 min budget) before `question-audio --seed 0`, every repeat with `--record-audio-sha`, `vrag.n32` for owner-set and the verdict, `n32_results.zip`. Budgets total 510 min under the 9 h deadline (tests/test_n32_notebook.py, run end to end on CPU with stand-ins).

## Mutation pass (2026-12-12)
20 one-line mutations, each on a fresh copy of HEAD, the targeted tests with -x (L-11): the seed set before the load, the manifest's seed, each turn's checksum, the config flag, the seed check's comparison, the verdict's reference, the not-judged exclusion, the not-built refusal, the landing check's seed, seed-check (ok, seed, the two loads, the manifest's first files), per-turn checksum, config-flag and needed-file rules, the notebook's --record-audio-sha and --seed, and the compare tool's guard bound and checksum comparison. 17 were caught on the first pass. 3 survived: the verdict's reference (only the notebook test asserted it), the not-built refusal (untested) and the compare tool's guard bound at a fall of exactly 2 (the stand-ins never reach it). Tests were added for each (9c00870), and all 3 are now caught: 20 of 20.

## History
- 2026-12-12: planned and started: graph row, VR-08, spec (the options' evidence), criteria, tasks, D-35; node_start GO (N3.1 green); tests first, then `vrag.n32_prereg` and `vrag.same_audio`.
- 2026-12-12: the owner answered "Accept all 10 (Recommended)" (D-36). Readings set; the dated N3.2 amendment appended to docs/prereg.md; N4.2's amendment test now reads its own section. Tests first, then the seeded audio, the seed check, the per-turn checksums, `vrag.n32`, `vrag.land_opt2`, `tools/n32_compare.py` and the notebook. Ready for the pre-run review.
