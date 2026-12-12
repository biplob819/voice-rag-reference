# N5.1: Reference architecture and workshop kit

## Problem
The PRD's users are a customer's technical team, who want "a reference architecture it can deploy and tune", and a solutions architect, who wants "a demo, a workshop kit and numbers to defend design choices". Goal 5 asks to "package it for a customer: a one-page reference architecture, a deployment guide (docker compose), and a 60-minute workshop deck with exercises". The graph row for N5.1 (VR-05) lists the same three deliverables: "Reference architecture, deployment guide (docker compose), workshop deck". The Tech Spec places them at `docs/reference-architecture.md`, `docs/workshop/` (deck and exercises), `docker-compose.yml` and `.env.example`, and its M5 acceptance is: "a clean machine runs `docker compose up` from the guide."

Everything the kit says about the system's behaviour has to come from the runs already landed and published, failures included. The kit adds no new measurement.

## Scope
**Deliverables (from the graph row, the PRD and the Tech Spec):**
- **Reference architecture**, `docs/reference-architecture.md`, one page. It covers the stages (ASR, embed, search, rerank, LLM, citation check, TTS), the latency budget per stage as measured, the citation check, the agent step, and where NIM fits as the production packaging, with no NIM numbers (D-3).
- **Deployment guide**, `docs/deployment-guide.md`, with `docker-compose.yml` and `.env.example`. Any key comes from the user's environment and is never committed (CLAUDE.md, Secrets). The stack is the two profiles of OD-1 (D-37); how the guide is proven is OD-2's option A.
- **Workshop deck with exercises**, under `docs/workshop/`. The PRD fixes 60 minutes. The audience and shape (OD-3) and the format (OD-4) are set by D-37.

**Built now, before the owner's answers (tests first):** the checks the kit must pass (`vrag.kit`, `tests/test_n51_kit.py`), the empty fact registry `docs/kit-facts.json`, and a skeleton of each kit file holding only its outline:
- **Numbers trace to `results/`.** Every number in a kit file is either a fact in the registry or a declared non-measured number. A fact names the committed results file, the JSON path and the exact value; a non-measured number (a port, a duration) carries its reason. Each number must sit on a line with its fact's context phrase, so it cannot borrow another fact's trace. The following are refused:
  - a fact from a run without a landing record, or one that did not land;
  - a fact from a partial run that does not say so;
  - a fact from another run's file;
  - a fact from a file outside `results/raw/`;
  - a fact from output labelled hosted (D-2);
  - a fact from a run marked pending (the same-audio re-run was, until it landed);
  - a shown value that is not the stored value rounded;
  - an unused fact, or a stale declaration.
- **Links resolve.** Relative links must point at tracked files, and anchors at real headings (GitHub's slugs). External links must be https only. Nothing may link into folders that are never committed (`cache/hosted`, `results/cache`, `data/corpus`, `.env`).
- **The compose file is valid YAML naming pinned images.** It needs at least one service. Every `image:`, and every `FROM` in a Dockerfile that a service builds, must be on a version tag with a digit or on a `sha256` digest. `latest` and other moving tags, missing tags and variable image refs are refused. A variable shaped like a secret takes its value only from `${VAR}`.
- **Plain words.** Kit text holds no decision, lesson, OD, node or capability ids, no run id of a run marked pending, and no employer or job context (CLAUDE.md, Public repo). The no-ids rule is the builder's editorial call, following the owner's readability rule for portfolio pages. Run ids stay allowed, because CLAUDE.md asks for numbers "with the run IDs behind them".
- **The OD list is put in plain words.** A test reads the OD list in RUN-STATE.md. It requires 2 to 4 options per OD, the first recommended, and a trade-off on every option. It refuses D-/L- ids, backticks, file paths and module names.

**Written after the owner's answers (D-37):** the kit's content, its facts, the compose services and Dockerfile(s), `.env.example`, the deck, and the clean-machine check (OD-2).

**Does not deliver:**
- the dashboard, README, walkthrough GIF, diagrams and portfolio.yml (N6.1);
- any new measured run;
- any NIM or Riva container benchmark (D-3);
- any NVIDIA-hosted output (D-2);
- the owner-written decisions in `docs/decisions.md`. The kit may later link them; it never drafts them.

## What the kit may say: the landed results
Only these runs, as published, may be quoted. Each value below is the committed file's value; the registry pins each one the kit quotes.

| Node | Run | Published | What it gives the kit | Source files |
| --- | --- | --- | --- | --- |
| N1.1 text baseline | n11-20261209T131404Z | prereg **FAIL** | Correct 88 of 100 (the 80% bar passes). Grounded-correct 68 of 100 against 90 (fails). Seeded rerun 0 apart (passes). | `n11-…-r0/summary.json` (`counts`), `-r1` |
| N2.1 voice loop | n21-20261210T190959Z | prereg **FAIL** on latency | Voice-to-voice p50 4,878 ms, pooled over v0 to v2 (nearest rank), against under 2,500 (fails). HeySQuAD_human corpus WER 5.54% against under 8% (passes). LibriSpeech test-clean reported. Seeded rerun 0 apart. Quality reported, not judged: correct 73, grounded-correct 66. Per-stage p50 and p95 for the latency budget. | `n21-…-v{0,1,2}/summary.json` (`latency_ms`, `voice_to_voice_values_ms`, `counts`), `n21-…-wer-heysquad.json`, `n21-…-wer-librispeech.json` |
| N2.1 first run | n21-20261210T160806Z | landed **partial** (out of memory at eval-v0, L-20) | Only as the record of a failed run, flagged `"landing": "partial"` in the registry. | `n21-…-landing.json` |
| N3.1 optimisations | n31-20261212T000812Z | **FAIL** | Combined p50 2,236.842 ms, under 2,500 (passes). Its quality guard fails against N2.1's 73, 66 and 85: correct 70, grounded-correct 62. Seeded rerun passes. Every configuration's guard fails, the in-session baseline (68, 62, 86) included, because the question audio differed (L-22). Each change alone against the in-session baseline's 4,820.023 ms: short answers 4,422.292, speculative decoding 4,263.054, fewer reranked 4,173.245, 3 passages with prefix caching 3,752.165, per-sentence speaking 3,824.677. | `n31-…-verdict.json` (`overall`, `changes`, `configs`) |
| N4.1 agent step | n41-20261211T090649Z | **FAIL** | On N1.1's 100: grounded-correct 68 to 63 and citation-check passes 81 to 77, against at most 2 (fails). Correct 88 to 86 and the rerun pass. The model took no action on any question (L-21). | `n41-…-verdict.json` (`guard`, `actions`) |
| N4.2 agent step v2 | n42-20261211T154853Z | **PASS** | Correct 88, grounded-correct 68 and citation-check passes 81, with and without the step (drop 0). Rerun 0 apart. The gain is from clarification on the trigger set (reported). Lookup fired once, so the lookup path is unproven. The router call costs time on every turn. | `n42-…-verdict.json` |
| N3.2 same-audio re-run | n32-20261212T112024Z | **PASS** (landed 2026-12-12, after this spec was first written) | Combined p50 2,312.150 ms, under 2,500 (passes). Every configuration's guard against the same-session baseline holds: combined has 71 correct, 65 grounded-correct and 89 citation-check passes, against the baseline's 68, 60 and 86. Seeded rerun 0 apart. Each change alone against the in-session baseline's 4,913.373 ms: 4,441.161, 4,435.756, 4,194.329, 4,032.808 and 4,120.261. Shown beside N3.1's FAIL, which stands. Until it landed, the kit marked it "in progress" and the checks refused any n32 fact or run id. | `n32-…-verdict.json` (`overall`, `changes`, `configs`) |

Limits the kit must state, from the same records:
- Scale is a single node with 2 x T4 on Kaggle's free tier, synthetic load, and $0 of compute (docs/compute-log.md; CLAUDE.md, Honest scale).
- The loop's questions are Piper-synthesised, not recorded speech (D-22).
- The agent step's user is scripted and labelled simulated (D-31, D-34).
- The runs recorded no token counts, so the PRD's "cost per 1,000 questions at the hosted prices used" cannot be computed from these results (OD-6).

## Binding decisions and rules
- **D-2:** no NVIDIA-hosted output is published. Any answer, transcript or audio in the kit (slides, GIF, exercises) comes from open weights.
- **D-3:** no NIM-container benchmarks. The architecture may name NIM as the production packaging but quotes no NIM numbers.
- **D-7:** a hosted LLM only behind an explicit flag, labelled "hosted, network included", keys from the environment.
- **CLAUDE.md:** every number traces to `results/` with its run ID; publish pass or fail; honest scale; licences recorded; no secrets; no employer, job-application or interview context; never commit weights.
- **DATA_CARD:** "Packaging [the GPL and LGPL packages] into an image others download (N5.1) would distribute them, so their licences need a look before that" (OD-8).

## The owner's answers (D-37)
OD-1 to OD-9 were put in plain words (RUN-STATE.md). The owner answered "Accept all 9 (Recommended)", so every OD takes option A. What that builds:
- **OD-1. Two compose profiles.**
  - `laptop`: the demo's fake mode on any CPU, labelled simulated.
  - `gpu`: `vllm/vllm-openai:v0.34.0` with run n21-20261210T190959Z's serve arguments, and an app on the measured lock (`notebooks/kaggle/venv-n21-cuda13.txt`, equal to that run's pip freeze). The LLM is on GPU 1 and the app on GPU 0, as in the runs.
- **OD-2. How the guide is proven.** The laptop profile is started from scratch on a clean machine in review. The GPU profile is configuration-checked only and labelled "not yet run on a GPU". No spend.
- **OD-3. The workshop.** For engineers on their own laptops: about 25 minutes of slides and three hands-on exercises, with Docker installed as pre-work.
- **OD-4. The deck.** Marp Markdown (`docs/workshop/deck.md`), which the number and link checks read. The PDF is made by `make deck-pdf` (Marp CLI 4.5.1 through npx, with a local Chrome, Edge or Firefox). It is not committed (gitignored).
- **OD-5. Pinning.** Exactly the measured versions; every image is pinned by tag and digest.
- **OD-6. No price figures.** The kit names the GPUs used and gives the measured time per question (stored values only).
- **OD-7. One results table,** pass or fail as published, on the architecture page and on a slide. The same-audio re-run was marked "in progress" until it landed; it now shows its published PASS.
- **OD-8. One licence table,** copied from the data card's cells. Users build the images; nothing is redistributed.
- **OD-9. A mapping table** to NVIDIA's packaged services, "Not measured" on every row, with no numbers.

The builder's calls inside these answers are flagged in D-37: the Python base image, the vLLM image's own PyTorch build, GPU placement, the corpus fetched at build, and how the time per question is given.

## Metrics on errors, timeouts and retries
N5.1 computes no new metric. Every number it shows is a stored value or a nearest-rank p50 recomputed from stored values (`derive: pooled_p50`, the runs' own rule, D-18). Those values carry the error, timeout and retry handling of the node that measured them.
