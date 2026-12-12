# N6.1 acceptance criteria

<!-- Name every capability id of this node; node_start.py checks they all appear. -->

- VR-06: Dashboard and docs: a Pages dashboard, the README, a walkthrough GIF, the diagrams and portfolio.yml, built only
  from the published runs.
  - **Numbers trace (logical).** `make site` builds `site/index.html` from git-tracked results only, with no external
    request; the committed page equals a fresh build. Every number in its visible text sits in an element naming its
    source file and pointer; a test resolves each with its own reader and fails on any other digit.
  - **Derived numbers.** `results/n61-site/summary.json` holds the latency budget, the error browser and the GPU totals; a
    test recomputes each from the raw files without vrag, and the committed file equals a fresh build.
  - **Rendered docs (contract).** README.md, docs/case-study.md and portfolio.yml are rendered from display strings that
    name their source; a test fails on any number that is not one, and on any drift from a fresh render.
  - **Every verdict as published.** Every pre-registered verdict file appears on the page with its own verdict, pass and
    fail (each part read from the file); the partial first voice-loop attempt is shown as partial. The README and the
    case study carry the same verdicts.
  - **Failures flagged where they occur**, in charts and tables; true/false shown as PASS/FAIL, never True/False.
  - **Charts.** Axes fit the data; labels do not collide; each point re-derived by a test from its source.
  - **Page rules.** No D-/L-/OD- ids, node, capability or session names, repo paths or module names in rendered text or
    SVG text; synthetic said once at the top; the scripted user said once; the headline is the same-audio re-run; a
    "what the results show a platform owner should do" line; every YAML label quoted; no hiring or job wording. Each rule
    has a test that catches its own breach.
  - **No hosted output (safety, D-2).** A run labelled hosted, or with no record that it was self-run, is refused by the
    builder.
  - **Diagrams.** System design (decision view, first), architecture (build view), data flow: committed, valid SVG, a
    fresh build, every line fitting its box.
  - **Walkthrough.** A real recording on the laptop, no GPU, $0, no local paths; docs/walkthrough.md says how.
  - **portfolio.yml** has the portfolio site's shape (kind case-study), images (system design first, architecture, data
    flow, a dashboard screenshot, result charts, the GIF), datasets with licences and links, proof links,
    built/cut/later priorities, evals with pass and fail, improvements, monitoring, lessons and next steps.
  - **Pages.** `.github/workflows/pages.yml` deploys the committed `site/` and nothing else, with least permissions;
    `make check` runs in CI.
  - **Verifier.** A fresh verifier tries to refute every number and claim before VR-06 turns green.
