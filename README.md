# Voice RAG Reference

A voice assistant that answers questions about the Kubernetes documentation out loud, on NVIDIA's open speech and retrieval models (Parakeet ASR, NeMo Retriever embed and rerank), an open-weight LLM (Qwen/Qwen3-4B-Instruct-2507, served by vLLM) and Kokoro TTS. Every answer's citations are checked against the passages it was given before it is spoken, and every stage is timed. Measured on two of Kaggle's free T4 GPUs: a single node under synthetic load, where the spoken questions were synthesised by a speech model rather than recorded from callers. Every threshold was written down before its run, and every result is published pass or fail.

**Headline:** the re-run on the same audio met the 2.5 s voice-to-voice target with quality held: a median of 2,312 ms from the end of a spoken question to the first audio of its answer (target under 2,500 ms), with 71 correct, 65 grounded-correct and 89 citation-check passes of 100, against 68, 60 and 86 for the unchanged pipeline measured in the same session on the same audio (PASS).

**What failed, and stays published:**

- The text baseline grounded 68 of 100 answers in the gold evidence, against a target of 90 (FAIL), though it answered 88 correctly.
- The voice loop's first attempt ran out of GPU memory and landed partial, with no verdict; its re-run took a median of 4,878 ms against the target of under 2,500 ms (FAIL), while its word error rate on human speech, 5.54%, met the target of under 8%.
- The first speed run met the speed target (2,237 ms) but failed its quality guard (70 correct and 62 grounded-correct against the voice loop's 73 and 66), because it compared against scores measured on other audio (FAIL).
- The first agent step design never acted and cost answers: grounded-correct 68 to 63 and citation-check passes 81 to 77 (FAIL). Its redesign lost none (PASS).

**Dashboard:** https://biplob819.github.io/voice-rag-reference/ (built only from the committed results; a test traces every number on it to its file).

![System design: a voice assistant over a team's own documents, the levers measured and the evidence behind each](docs/assets/system-design.svg)

## What the results show a platform owner should do

- **Cut the wait before the first word.** The largest single savings came from sending fewer passages with prefix caching (881 ms faster) and speaking each sentence once its citation passes (793 ms), off a 4,913 ms baseline; all five changes together reached 2,312 ms.
- **Check grounding, not only correctness.** The text baseline answered 88 of 100 questions correctly, but only 68 cited a passage holding the gold evidence.
- **Judge a quality guard on the same input.** The first speed run compared its answers with scores measured on audio synthesised in another session, so even its unchanged baseline failed; a baseline in the same session, on the same audio, made the comparison fair.
- **Make an agent's choice a separate, forced call.** Offered inside the answer prompt, the model never acted and lost answers; a separate router call acted, lost none, and cost 2,295 ms per turn at the median.

## What it is

- A voice loop: speech in (Parakeet, batch), retrieval (NeMo Retriever embed, an in-process vector search, NeMo Retriever rerank), the LLM answering from labelled passages with citations, a fixed citation check, and speech out (Kokoro). A failed answer is never spoken; the caller hears one fixed fallback line.
- A latency budget per stage, from a timing span for every stage of every turn, and a quality score per question (answer correctness, grounded-correct, citation accuracy), with the word error rate judged on human speech.
- Five speed changes, each measured alone against a baseline in the same session and then together: shorter answers, speculative decoding, reranking fewer candidates in one batch, fewer passages with prefix caching, and speaking each sentence once its citation passes.
- An agent step: one clarifying question or one page lookup per turn, decided by a separate router call.
- A reference kit: a [reference architecture](docs/reference-architecture.md), a [deployment guide](docs/deployment-guide.md) with docker compose, and a [workshop](docs/workshop/README.md).

![Architecture: how the measured stack is built](docs/assets/architecture.svg)

## Results, as published

| Pre-registered check | Result | Run |
| --- | --- | --- |
| Text baseline: answer correctness at least 80 of 100; grounded-correct at least 90 | FAIL: 88 correct, 68 grounded-correct | n11-20261209T131404Z |
| Voice loop, first attempt | partial: out of GPU memory in the first repeat; no verdict | n21-20261210T160806Z |
| Voice loop: voice-to-voice median under 2,500 ms; word error rate under 8% | FAIL: 4,878 ms (fail); 5.54% (pass) | n21-20261210T190959Z |
| Speed changes, first run: all five under 2,500 ms, quality at most 2 below the voice loop's | FAIL: 2,237 ms (pass); 70 correct, 62 grounded-correct against 73 and 66 (fail) | n31-20261212T000812Z |
| Speed changes, re-run on the same audio: all five under 2,500 ms, quality at most 2 below the same session's baseline | PASS: 2,312 ms; 71, 65 and 89 against 68, 60 and 86 | n32-20261212T112024Z |
| Agent step, first design: at most 2 below the same questions without it | FAIL: grounded-correct 68 to 63, citation-check passes 81 to 77 | n41-20261211T090649Z |
| Agent step, redesign: at most 2 below the same questions without it | PASS: 88 correct, 68 grounded-correct and 81 citation-check passes with and without it | n42-20261211T154853Z |

Grounded-correct means correct and citing a passage that holds the gold evidence. The [dashboard](https://biplob819.github.io/voice-rag-reference/) has the latency budget per stage, the optimisation log, the quality table and an error browser of every failed question. The [pre-registered thresholds](docs/prereg.md), [decisions](docs/decisions.md), [lessons](docs/lessons.md) and the [compute log](docs/compute-log.md) are in the repo.

![Data flow: from a spoken question to the published page](docs/assets/dataflow.svg)

## How to run it

Everything a reader sees rebuilds from the committed results on a laptop, with no GPU:

```bash
uv sync
make all-local      # the dashboard, these docs and the diagrams
make check          # every generated file equals a fresh build
make test           # the full test suite
```

The laptop deployment in the [deployment guide](docs/deployment-guide.md) runs the whole loop with stand-in models, labelled simulated (`docker compose --profile laptop up`). The measured runs ran in the Kaggle notebooks under `notebooks/kaggle/`, one session at a time.

![Walkthrough](docs/assets/walkthrough.gif)

The [walkthrough](docs/walkthrough.md) says how the GIF was recorded.

## Limits

- One node with two T4 GPUs on Kaggle's free tier; see [the note at the top](#voice-rag-reference) on load and speech. Nothing here speaks to production scale.
- GPU spend: $0. All 7 sessions ran on Kaggle's free tier (12.2 hours), so no price is quoted.
- NVIDIA's packaged services (NIM, Riva) were not measured; their licence forbids publishing benchmark results without NVIDIA's permission. No hosted endpoint's output is published.
- The agent step's user is scripted.

Read [the case study](docs/case-study.md) and [how it was built](docs/how-i-built-it.md). PRD: [Voice RAG Reference PRD](Voice%20RAG%20Reference%20PRD.md); Tech Spec: [Voice RAG Reference Tech Spec](Voice%20RAG%20Reference%20Tech%20Spec.md).

Licence: Apache-2.0.

## Third-party content

The retrieval corpus and the `evidence` excerpts in `data/questions/` come from the Kubernetes documentation (https://kubernetes.io/docs/, source: https://github.com/kubernetes/website), by The Kubernetes Authors, licensed under CC-BY-4.0 (https://creativecommons.org/licenses/by/4.0/). The excerpts are short and verbatim; each question names its source page. The corpus itself is fetched at a pinned commit and not committed. Details are in [DATA_CARD.md](DATA_CARD.md).
