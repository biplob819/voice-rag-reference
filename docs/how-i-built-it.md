# How I built it

Voice RAG Reference was built one piece at a time with [Build Harness](https://github.com/biplob819/build-harness):
each piece started only when the pieces it depends on were finished and checked, and closed only after a fresh
verifier tried to refute it.

## The method

- **Write it down first.** Every threshold (the voice-to-voice target, the word error rate, the grounded-correct bar,
  the quality guard) was committed before any measured run. Each run carries the exact pre-registration it ran under,
  and a results zip from any other one is refused when it lands.
- **Tests first.** Every capability has a failing test before its code, and a break check changes one thing at a time
  to prove each test notices.
- **Review the run before spending GPU hours.** Every measured run had a fresh pre-run review of its notebook, its
  pinned packages and its failure paths on the laptop, then one free Kaggle session.
- **A fresh verifier for every piece.** The verifier recomputed the published numbers from the raw turns and found real
  gaps; each piece stayed open until they were fixed.
- **Publish pass or fail.** Failed runs stay on the dashboard and in the README next to the passes, each with the
  verdict its own file records.

## Lessons worth keeping

- Judge a guard on the same input as its reference. The first speed run's quality guard compared against scores from
  question audio synthesised in another session, so even the unchanged baseline failed. The re-run fixed the audio by
  seed and recorded a checksum for every turn.
- A step the model may take is not proven until it fires on the real engine. The first agent step passed every test
  on stand-in models that act by construction, and never acted on the real one. The redesign ran a short action check
  on the real engine before the measured run.
- Free memory you no longer need, and test in the run's own order. The first voice-loop attempt ran out of GPU memory
  because a reference copy kept for a precision check stayed allocated; the check before the run loaded the models in
  another order and missed it.
- A lint cache can hide errors. A stale cache passed locally while the clean checks failed; every lint gate now runs
  without it.

## Rebuild it

Everything a reader sees rebuilds on a laptop from the committed results, with no GPU and no network:

```bash
uv sync
make all-local      # the dashboard, the README, the case study, portfolio.yml and the diagrams
make check          # every generated file equals a fresh build, and the reference kit's numbers trace
make test           # the full test suite
```

## Tools

Python with uv, pytest and ruff; vLLM, transformers and the speech models on Kaggle notebooks; plain SVG for the charts
and diagrams; docker compose for the reference deployment; GitHub Actions for CI and the Pages deploy.
