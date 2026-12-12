# N6.1 run state

**Now:** green (2026-12-13), after the fresh verifier's PASS at e3c0192 and its minors fixed. Nothing is measured in this node; every number comes from the landed runs.

## History
- 2026-12-13: spec, criteria and tasks written from the graph row, the PRD, the Tech Spec and inference-bench's finished
  N6.1. Pages is on (D-38: "Enable, Actions workflow (Recommended)"). The design is D-39. No owner decision is open:
  the page rules, the headline and the pattern were relayed with the task, and the PRD's cost metric follows D-37 OD-6
  (no price figures; free GPUs).
- 2026-12-13: tests first (7ae3da2, failing with no builder), then the build:
  - `vrag.summary` writes `results/n61-site/summary.json`: the latency budget (each turn split exactly into its stages;
    the means add up to the mean voice-to-voice time), the error browser (the 35 questions all five changes together did
    not answer grounded-correct in the same-audio re-run, first repeat, each with every stage that went wrong), every
    verdict as its file publishes it, the GPU totals from the compute log, and the display strings; any run labelled
    hosted, or with no record that it was self-run, is refused (D-2).
  - `vrag.site` builds `site/index.html`: headline (the same-audio re-run, PASS), the four failures right after it,
    what the results show a platform owner should do, every pre-registered verdict as published (the partial first
    voice attempt shown partial), the latency budget, before and after (every failed check outlined and marked FAIL),
    quality, the optimisation log, the agent step (the scripted user said once), the error browser, cost ($0, no price),
    raw data and limits. No script, no outside request.
  - `vrag.docs` renders README.md, docs/case-study.md and portfolio.yml from the display strings; `vrag.diagrams` the
    system design (decision view, first), the architecture (build view) and the data flow.
  - docs/how-i-built-it.md and docs/walkthrough.md written by hand; `make screenshots` (headless Chrome, pillow==13.0.0)
    cut dashboard.png, result-budget.png and result-runs.png; `make walkthrough` recorded the GIF on the laptop: a
    simulated turn on the demo's stand-in models (audio and answer text left out), `make -s site docs diagrams`,
    `make -s check`; local paths replaced, no GPU, $0.
  - `.github/workflows/pages.yml` deploys `site/` only (D-38); CI runs `make check` (the W0.1 step list updated, test
    first).
  - No owner decision was needed. Open for the orchestrator, not the owner: when ibench tags its dashboard components,
    these modules move to them with a pin bump (D-39).
- 2026-12-13: a fresh verifier PASSED VR-06 and the CI fix at e3c0192:
  - 411 traced page elements, 0 mismatches;
  - every derived number recomputed;
  - every verdict as published;
  - 7 of its own mutations caught;
  - 2473 tests passed;
  - converge with VR-06 green passed in a copy.

  Its minors were fixed tests first (e2f55d7 failing on the old text, then the fix):
  - no make targets in the page, the case study or portfolio.yml; how-i-built-it gives the commands;
  - the scale-and-speech caveat once per document, the second place linking back;
  - the scripted user said once in the case study;
  - the later runs' seeded-repeat bars read from each run's own amendment in docs/prereg.md, linked to its line.

  The dashboard screenshot was re-cut (the results table's target column changed width). The GIF's scenes did not
  change and were not re-recorded.
- 2026-12-13: VR-06 flipped green after the verifier PASS; `node_converge.py N6.1` run, and again from a fresh clone of this commit.
