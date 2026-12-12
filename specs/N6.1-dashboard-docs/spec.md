# N6.1: Dashboard and docs

## Problem
The graph row asks for a Pages dashboard, the README, a walkthrough GIF, the diagrams and portfolio.yml. The PRD's
"Dashboard" and "Metrics on the page" sections and Tech Spec §6 and M6 name the page's sections: overview, latency
budget (stacked by stage, before and after), quality, optimisation log, error browser (failed questions labelled by the
stage that failed) and cost. CLAUDE.md adds docs/case-study.md, docs/how-i-built-it.md, docs/walkthrough.md with
docs/assets/walkthrough.gif, and docs/assets/architecture.svg and dataflow.svg, and the rule that every number a reader
sees traces to `results/`.

Every result is already landed and published: N1.1 (FAIL), N2.1 (FAIL on latency; its first attempt landed partial),
N3.1 (FAIL on its quality guard), N3.2 (PASS), N4.1 (FAIL), N4.2 (PASS); N5.1's kit is green. This node presents them
and measures nothing new.

## What is decided already (not open)
- **Pages** (D-38): the owner's answer "Enable, Actions workflow (Recommended)". Pages is on (build type workflow); the
  workflow deploys the committed `site/` and builds nothing. Free on a public repo.
- **The pattern** is inference-bench's finished N6.1 (owner's answers there, D-26 of that repo): charts as plain SVG
  drawn by our own code, one self-contained page with no external request; derived numbers as display strings that name
  their source file and pointer; README, case study and portfolio.yml rendered from them; the GIF a terminal recording on
  the laptop with no GPU and $0; screenshots cut from the built page with headless Chrome.
- **The page rules** (the owner's, relayed by the orchestrating session; also the owner's 2026-12-11 portfolio review):
  - no D-/L-/OD- ids, node or capability names, session names, repo paths or module names in rendered text or SVG text;
    run ids are allowed where useful;
  - "synthetic" said clearly once at the top, then in lowercase; the laptop profile is simulated; the agent step's
    scripted user is said plainly once;
  - lead with the most useful true result: the same-audio re-run met the 2.5 s voice-to-voice target with quality held;
    the failures stay prominent;
  - a "what the results show a platform owner should do" line, plain lessons, docs/how-i-built-it.md;
  - the system design diagram leads (decision view: users, problems, levers, trade-offs; solid built, dashed not built),
    then the architecture (build view) and the data flow;
  - every YAML label quoted; no employer, hiring or job wording.
- **No hosted output, no NIM numbers** (D-2, D-3): every run quoted is labelled self-run open weights; the page refuses
  any run labelled hosted.
- **No price figures** (D-37, OD-6, carried to the page): every run used free GPUs. The PRD's "cost per 1,000 questions
  at the hosted prices used" has no hosted price to use: the page gives the $0 GPU spend and the measured session time.
- **Shared code**: ibench's newest tag (v0.6.0) has no site or diagram module, and tagging inference-bench is outside
  this node; the builder is written here after the pattern, not copied (as train-to-serve's D-24). D-39.

## Deliverables
- `python -m vrag.summary`-style derived numbers in `results/n61-site/summary.json`: the latency budget's per-stage means
  (they add up to the mean voice-to-voice time; medians do not), the error browser's rows and stage counts, the GPU hours
  and spend summed from the compute log, and `display`: every number the rendered docs quote, as text with its source
  file, pointer and format. A test recomputes every derived value without vrag.
- `vrag.site` / `make site`: `site/index.html`, built only from git-tracked results; sections: headline, what the results
  show, pre-registered results as published, latency budget, before and after, quality, optimisation log, agent step,
  error browser, cost, raw data, limits. Every number names its source; a test resolves each and fails on any other
  digit. Failures flagged where they occur, PASS/FAIL words for true/false.
- `vrag.docs` / `make docs`: README.md, docs/case-study.md and portfolio.yml rendered from the display strings.
- `vrag.diagrams` / `make diagrams`: docs/assets/system-design.svg, architecture.svg, dataflow.svg.
- docs/how-i-built-it.md, docs/walkthrough.md and docs/assets/walkthrough.gif (`make walkthrough`), the screenshots
  (`make screenshots`): docs/assets/dashboard.png and two result charts.
- `.github/workflows/pages.yml`; `make check` (every generated file equals a fresh build) in CI.

Does not deliver: a push, a tag, the portfolio page's publication, any measured run, any paid resource, the owner-written
decisions.
