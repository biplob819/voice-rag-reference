# Pre-registration

Written and committed before the first measured run. Values are filled by the owner; the build does not start measured runs until every threshold below is a number.

- End-to-end voice-to-voice latency p50 under 2.5 seconds.
- Answer correctness at least 80% and grounded-correct (correct and citing a passage that contains the gold evidence) at least 90% on the question set.
- ASR word error rate under 8% on the recorded questions.
- A seeded rerun on the same question set reproduces answer correctness and grounded-correct within 2 percentage points.
- If a threshold fails, the page says so.

Committed on: 2026-12-05 (repeatability line added 2026-12-05; the 90% bar moved from citation accuracy to grounded-correct by the owner on 2026-12-05, D-10; all before any measured run) · git SHA of this commit is the prereg reference.
