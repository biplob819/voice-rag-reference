# Pre-registration

Written and committed before the first measured run. Values are filled by the owner; the build does not start measured runs until every threshold below is a number.

- End-to-end voice-to-voice latency p50 under 2.5 seconds.
- Answer correctness at least 80% and grounded-correct (correct and citing a passage that contains the gold evidence) at least 90% on the question set.
- ASR word error rate under 8% on the recorded questions.
- A seeded rerun on the same question set reproduces answer correctness and grounded-correct within 2 percentage points.
- If a threshold fails, the page says so.

Committed on: 2026-12-05 (repeatability line added 2026-12-05; the 90% bar moved from citation accuracy to grounded-correct by the owner on 2026-12-05, D-10; all before any measured run) · git SHA of this commit is the prereg reference.

N2.1 readings, set by the owner on 2026-12-09 before any measured voice run (D-19; the thresholds above are unchanged): the word error rate line is judged on the owner's own recordings of the 100 questions, kept in a private Kaggle dataset, with only their checksums committed; word error rate is total word errors over total reference words across all questions; the 2.5-second p50 is one median over the turns of all three repeats pooled; the answer is spoken only after it passes the citation check, and an answer that fails it is never spoken: one fixed fallback line is said instead and the turn counts as failed (D-20, 2026-12-10); voice answer correctness and grounded-correct are reported next to N1.1's text results and not judged again against the 80% and 90% bars.
