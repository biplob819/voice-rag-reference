# N3.2 run state

**Now:** started (node_start GO; VR-08 building) after the owner chose "Redesign and re-run (Recommended)" (D-35). Before the owner's answers, the readings (`vrag.n32_prereg`, every one OWNER TO SET, with the refusal of a measured run while they or the prereg amendment are unfilled) and the same-audio check (`vrag.same_audio`) are built, tests first. The OD list below waits for the owner. No prereg value is drafted; no measured run, no tag, no push and no Kaggle session by the builder.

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
- `vrag.n32_prereg`: the ten readings, OWNER TO SET, with their choices (the recommendation first). `run_problems()` refuses a measured N3.2 run while any reading is unset or while docs/prereg.md has no filled N3.2 amendment (tests/test_n32_prereg.py).
- `vrag.same_audio.problems(manifest, repeats)`: every repeat heard each of the manifest's question files once, by sha256. A changed file, a missing or repeated question, a question outside the manifest, or a turn without its checksum is named.

## History
- 2026-12-12: planned and started: graph row, VR-08, spec (the options' evidence), criteria, tasks, D-35; node_start GO (N3.1 green); tests first, then `vrag.n32_prereg` and `vrag.same_audio`.
