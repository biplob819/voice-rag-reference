"""N6.1: the reader's documents rendered from committed results: README.md, docs/case-study.md and portfolio.yml.

Every number in them is a display string from results/n61-site/summary.json, each naming its source file and pointer
(tests/test_n61_summary.py resolves them; tests/test_n61_docs.py fails on a number that is not one of them). The
committed files must be the fresh render, so a number changed by hand fails too.

    python -m vrag.docs build    # README.md, docs/case-study.md, portfolio.yml
    python -m vrag.docs check    # exit 1 if any differs from a fresh render
"""
from __future__ import annotations

import sys
from pathlib import Path

from vrag import summary

README = "README.md"
CASE = "docs/case-study.md"
PORTFOLIO = "portfolio.yml"
REPO = "https://github.com/biplob819/voice-rag-reference"
SITE = "https://biplob819.github.io/voice-rag-reference/"
BLOB = f"{REPO}/blob/main"
RAW = f"{BLOB}/results/raw"


def _q(s: dict) -> dict[str, str]:
    return {k: v["text"] for k, v in s["display"].items()}


def word(v: str) -> str:
    return {"PASS": "passed", "FAIL": "failed", "partial": "landed partial"}[v]


def headline(q: dict[str, str]) -> str:
    return (f"the re-run on the same audio met the {q['target_s']} s voice-to-voice target with quality held: a median "
            f"of {q['n32_p50']} ms from the end of a spoken question to the first audio of its answer (target under "
            f"{q['target_ms']} ms), with {q['n32_combined_correct']} correct, {q['n32_combined_grounded_correct']} "
            f"grounded-correct and {q['n32_combined_citation_check_ok']} citation-check passes of "
            f"{q['n_questions']}, against {q['n32_baseline_correct']}, {q['n32_baseline_grounded_correct']} and "
            f"{q['n32_baseline_citation_check_ok']} for the unchanged pipeline measured in the same session on the "
            f"same audio ({q['verdict_n32']})")


def failures(q: dict[str, str]) -> list[str]:
    return [
        (f"The text baseline grounded {q['n11_grounded']} of {q['n_questions']} answers in the gold evidence, against a "
        f"target of {q['n11_grounded_min']} ({q['verdict_n11']}), though it answered {q['n11_correct']} correctly."),
        (f"The voice loop's first attempt ran out of GPU memory and landed {q['verdict_n21_first']}, with no verdict; "
        f"its re-run took a median of {q['n21_p50']} ms against the target of under {q['target_ms']} ms "
        f"({q['verdict_n21']}), while its word error rate on human speech, {q['n21_wer']}%, met the target of under "
        f"{q['n21_wer_max']}%."),
        (f"The first speed run met the speed target ({q['n31_p50']} ms) but failed its quality guard "
        f"({q['n31_combined_correct']} correct and {q['n31_combined_grounded_correct']} grounded-correct against "
        f"the voice loop's {q['n31_reference_correct']} and {q['n31_reference_grounded_correct']}), because it "
        f"compared against scores measured on other audio ({q['verdict_n31']})."),
        (f"The first agent step design never acted and cost answers: grounded-correct "
        f"{q['n41_grounded_correct_without']} to {q['n41_grounded_correct_with']} and citation-check passes "
        f"{q['n41_citation_check_ok_without']} to {q['n41_citation_check_ok_with']} ({q['verdict_n41']}). Its "
        f"redesign lost none ({q['verdict_n42']})."),
    ]


def owner_lessons(q: dict[str, str]) -> list[str]:
    return [
        (f"**Cut the wait before the first word.** The largest single savings came from sending fewer passages with prefix "
        f"caching ({q['n32_o4-ttft_faster']} ms faster) and speaking each sentence once its citation passes "
        f"({q['n32_o5-sentence_faster']} ms), off a {q['n32_baseline_p50']} ms baseline; all five changes together "
        f"reached {q['n32_p50']} ms."),
        (f"**Check grounding, not only correctness.** The text baseline answered {q['n11_correct']} of "
        f"{q['n_questions']} questions correctly, but only {q['n11_grounded']} cited a passage holding the gold "
        "evidence."),
        ("**Judge a quality guard on the same input.** The first speed run compared its answers with scores measured on "
        "audio synthesised in another session, so even its unchanged baseline failed; a baseline in the same session, "
        "on the same audio, made the comparison fair."),
        (f"**Make an agent's choice a separate, forced call.** Offered inside the answer prompt, the model never acted "
        f"and lost answers; a separate router call acted, lost none, and cost {q['n42_router_p50']} ms per turn at the "
        "median."),
    ]


def results_table(q: dict[str, str]) -> str:
    rows = [
        (("Text baseline: answer correctness at least {n11_correct_min} of {n_questions}; grounded-correct at least "
         "{n11_grounded_min}"), "{verdict_n11}: {n11_correct} correct, {n11_grounded} grounded-correct",
         "n11-20261209T131404Z"),
        ("Voice loop, first attempt", "{verdict_n21_first}: out of GPU memory in the first repeat; no verdict",
         "n21-20261210T160806Z"),
        ("Voice loop: voice-to-voice median under {target_ms} ms; word error rate under {n21_wer_max}%",
         "{verdict_n21}: {n21_p50} ms (fail); {n21_wer}% (pass)", "n21-20261210T190959Z"),
        ("Speed changes, first run: all five under {target_ms} ms, quality at most {max_drop} below the voice loop's",
         ("{verdict_n31}: {n31_p50} ms (pass); {n31_combined_correct} correct, {n31_combined_grounded_correct} "
         "grounded-correct against {n31_reference_correct} and {n31_reference_grounded_correct} (fail)"),
         "n31-20261212T000812Z"),
        (("Speed changes, re-run on the same audio: all five under {target_ms} ms, quality at most {max_drop} below "
         "the same session's baseline"), ("{verdict_n32}: {n32_p50} ms; {n32_combined_correct}, "
         "{n32_combined_grounded_correct} and {n32_combined_citation_check_ok} against {n32_baseline_correct}, "
         "{n32_baseline_grounded_correct} and {n32_baseline_citation_check_ok}"), "n32-20261212T112024Z"),
        ("Agent step, first design: at most {max_drop} below the same questions without it",
         ("{verdict_n41}: grounded-correct {n41_grounded_correct_without} to {n41_grounded_correct_with}, "
         "citation-check passes {n41_citation_check_ok_without} to {n41_citation_check_ok_with}"),
         "n41-20261211T090649Z"),
        ("Agent step, redesign: at most {max_drop} below the same questions without it",
         ("{verdict_n42}: {n42_correct_with} correct, {n42_grounded_correct_with} grounded-correct and "
         "{n42_citation_check_ok_with} citation-check passes with and without it"), "n42-20261211T154853Z"),
    ]
    out = ["| Pre-registered check | Result | Run |", "| --- | --- | --- |"]
    out += [f"| {a.format(**q)} | {b.format(**q)} | {run} |" for a, b, run in rows]
    return "\n".join(out)


# ---------------------------------------------------------------- the README

def readme(s: dict) -> str:
    q = _q(s)
    fails = "\n".join(f"- {f}" for f in failures(q))
    lessons = "\n".join(f"- {x}" for x in owner_lessons(q))
    return f"""# Voice RAG Reference

A voice assistant that answers questions about the Kubernetes documentation out loud, on NVIDIA's open speech and retrieval models (Parakeet ASR, NeMo Retriever embed and rerank), an open-weight LLM (Qwen/Qwen3-4B-Instruct-2507, served by vLLM) and Kokoro TTS. Every answer's citations are checked against the passages it was given before it is spoken, and every stage is timed. Measured on two of Kaggle's free T4 GPUs: a single node under synthetic load, where the spoken questions were synthesised by a speech model rather than recorded from callers. Every threshold was written down before its run, and every result is published pass or fail.

**Headline:** {headline(q)}.

**What failed, and stays published:**

{fails}

**Dashboard:** {SITE} (built only from the committed results; a test traces every number on it to its file).

![System design: a voice assistant over a team's own documents, the levers measured and the evidence behind each](docs/assets/system-design.svg)

## What the results show a platform owner should do

{lessons}

## What it is

- A voice loop: speech in (Parakeet, batch), retrieval (NeMo Retriever embed, an in-process vector search, NeMo Retriever rerank), the LLM answering from labelled passages with citations, a fixed citation check, and speech out (Kokoro). A failed answer is never spoken; the caller hears one fixed fallback line.
- A latency budget per stage, from a timing span for every stage of every turn, and a quality score per question (answer correctness, grounded-correct, citation accuracy), with the word error rate judged on human speech.
- Five speed changes, each measured alone against a baseline in the same session and then together: shorter answers, speculative decoding, reranking fewer candidates in one batch, fewer passages with prefix caching, and speaking each sentence once its citation passes.
- An agent step: one clarifying question or one page lookup per turn, decided by a separate router call.
- A reference kit: a [reference architecture](docs/reference-architecture.md), a [deployment guide](docs/deployment-guide.md) with docker compose, and a [workshop](docs/workshop/README.md).

![Architecture: how the measured stack is built](docs/assets/architecture.svg)

## Results, as published

{results_table(q)}

Grounded-correct means correct and citing a passage that holds the gold evidence. The [dashboard]({SITE}) has the latency budget per stage, the optimisation log, the quality table and an error browser of every failed question. The [pre-registered thresholds](docs/prereg.md), [decisions](docs/decisions.md), [lessons](docs/lessons.md) and the [compute log](docs/compute-log.md) are in the repo.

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
- GPU spend: ${q['gpu_usd']}. All {q['gpu_sessions']} sessions ran on Kaggle's free tier ({q['gpu_hours']} hours), so no price is quoted.
- NVIDIA's packaged services (NIM, Riva) were not measured; their licence forbids publishing benchmark results without NVIDIA's permission. No hosted endpoint's output is published.
- The agent step's user is scripted.

Read [the case study](docs/case-study.md) and [how it was built](docs/how-i-built-it.md). PRD: [Voice RAG Reference PRD](Voice%20RAG%20Reference%20PRD.md); Tech Spec: [Voice RAG Reference Tech Spec](Voice%20RAG%20Reference%20Tech%20Spec.md).

Licence: Apache-2.0.

## Third-party content

The retrieval corpus and the `evidence` excerpts in `data/questions/` come from the Kubernetes documentation (https://kubernetes.io/docs/, source: https://github.com/kubernetes/website), by The Kubernetes Authors, licensed under CC-BY-4.0 (https://creativecommons.org/licenses/by/4.0/). The excerpts are short and verbatim; each question names its source page. The corpus itself is fetched at a pinned commit and not committed. Details are in [DATA_CARD.md](DATA_CARD.md).
"""


# ---------------------------------------------------------------- the case study

def case_study(s: dict) -> str:
    q = _q(s)
    fails = "\n".join(f"- {f}" for f in failures(q))
    lessons = "\n".join(f"- {x}" for x in owner_lessons(q))
    return f"""# Case study: Voice RAG Reference

A voice assistant over a team's own documents, measured stage by stage on two of Kaggle's free T4 GPUs: a single node under synthetic load, with the spoken questions synthesised rather than recorded. Every number here comes from a committed results file in the [repository]({REPO}), and the [dashboard]({SITE}) traces each one to its file.

The headline: {headline(q)}.

What the results show a platform owner should do:

{lessons}

## What I built

A voice loop on open models: Parakeet for speech in, NeMo Retriever embed and rerank over the Kubernetes documentation, Qwen3-4B-Instruct served by vLLM answering from labelled passages with citations, a fixed citation check, and Kokoro for speech out. An answer is spoken only once its citations pass; otherwise the caller hears one fixed line. Every stage writes a timing span, and every question is scored for correctness, grounding and citations. Five speed changes were measured alone and together, an agent step was built twice (the user who answers its clarifying questions is scripted), and a reference architecture, a docker compose deployment and a workshop package the result. A static dashboard is built only from the committed results.

## Decisions and trade-offs

- **Thresholds before runs** (the [pre-registration]({BLOB}/docs/prereg.md)): a voice-to-voice median under {q['target_ms']} ms, a word error rate under {q['n21_wer_max']}%, {q['n11_grounded_min']} of {q['n_questions']} answers grounded-correct, and every change at most {q['max_drop']} below its baseline on each quality count. Results are published pass or fail.
- **Open weights, run directly.** NVIDIA's packaged containers forbid publishing benchmark results without permission, so the same kinds of models ran directly; the reference architecture maps each stage onto the packaged service without numbers.
- **Check before speaking.** Speaking only checked answers made the loop slow ({q['n21_p50']} ms); speaking each sentence once its own citation passes kept the check and cut {q['n32_o5-sentence_faster']} ms.
- **Human speech for the error rate.** The word error rate is judged on {q['n21_wer_rows']} questions read by people (HeySQuAD), while the error rate of the loop's own Kubernetes questions, {q['n21_k8s_wer']}%, is reported beside it.
- **A guard on the same audio.** After the first speed run failed its guard on audio synthesised afresh, the re-run fixed the audio by seed and judged against a baseline in the same session; {q['n32_turns_checked']} turns were checked to have heard the same audio.

## What failed

{fails}

## Cost and how to reproduce

GPU spend: ${q['gpu_usd']}. All {q['gpu_sessions']} sessions ran on Kaggle's free tier, {q['gpu_hours']} hours in all, and are in the [compute log]({BLOB}/docs/compute-log.md); no price is quoted. Everything a reader sees rebuilds on a laptop from the committed results, and a check confirms each generated file is a fresh build; [how it was built]({BLOB}/docs/how-i-built-it.md) gives the commands.
"""


# ---------------------------------------------------------------- portfolio.yml

def _y(text: str) -> str:
    """A double-quoted YAML scalar."""
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _strip(md: str) -> str:
    return md.replace("**", "")


def images(q: dict[str, str]) -> str:
    rows = [
        ("docs/assets/system-design.svg", ("System design, the decision view: who the assistant serves, what goes wrong, "
         "the levers measured and the evidence behind each, with what was not built dashed"), "system",
         ("The decision view, for a PM or AI architect: each column follows a problem to the lever that answers it and "
          "the evidence. Dashed boxes are not built.")),
        ("docs/assets/architecture.svg", ("How it is built: the voice loop's stages on the Kaggle session's two GPUs, "
         "and the CPU steps that turn committed results into the dashboard"), "architecture",
         "The build view, for engineers: components, boundaries and pinned models."),
        ("docs/assets/dataflow.svg", "Data flow from a spoken question to the published page", "dataflow", ""),
        ("docs/assets/dashboard.png", "The top of the live dashboard: the headline, the failures and what to do",
         "screenshot", ("The live dashboard leads with the same-audio re-run's pass, then every failure as published.")),
        ("docs/assets/result-budget.png", ("Where the voice-to-voice time goes, stacked by stage for each configuration, "
         "with the median and the target"), "result",
         (f"Means per stage over three repeats; the dark tick is the judged median and the red line the "
          f"{q['target_ms']} ms target. Only all five changes together cross it ({q['n32_p50']} ms).")),
        ("docs/assets/result-runs.png", ("Median voice-to-voice time before and after each change, in both speed runs, "
         "with every failed check flagged"), "result",
         (f"Every configuration of the first run is flagged FAIL: its quality guard compared against other audio. "
          f"The re-run on the same audio passed ({q['n32_p50']} ms).")),
        ("docs/assets/walkthrough.gif", ("Walkthrough: a simulated turn on the laptop, then the dashboard and docs rebuilt "
         "from committed results"), "walkthrough", ""),
    ]
    out = []
    for src, alt, kind, caption in rows:
        cap = f", caption: {_y(caption)}" if caption else ""
        out.append(f'  - {{ src: "{src}", alt: {_y(alt)}, kind: {kind}{cap} }}')
    return "\n".join(out) + "\n"


def portfolio(s: dict) -> str:
    q = _q(s)
    impact = "\n".join(f"    - {_y(_strip(x))}" for x in owner_lessons(q))
    return f"""# portfolio.yml: this project's card and page on the portfolio site. Rendered by `make docs` from the display
# strings in results/n61-site/summary.json, each of which names its source file and pointer; do not edit by hand.
# The load and speech are synthetic and the GPUs are Kaggle's free T4s: the tagline says so once, plainly.

slug: voice-rag-reference
title: Voice RAG Reference
tagline: {_y("A voice assistant over a team's own documents, its citations checked before it speaks, measured stage by stage on free T4 GPUs under synthetic load and speech.")}
kind: case-study
status: shipped
role: Product and build
year: 2026
featured: false
order: 20
tags: [voice, rag, speech, latency, evaluation, vllm]
harness: true
license: Apache-2.0

headline:
  value: {_y(q['n32_p50'] + " ms")}
  label: {_y(f"median voice-to-voice time with all five speed changes, re-run on the same audio, against a pre-registered target of under {q['target_ms']} ms, with quality held ({q['verdict_n32'].lower()})")}
  note: {_y(f"{q['n32_combined_grounded_correct']} grounded-correct of {q['n_questions']} against {q['n32_baseline_grounded_correct']} for the same session's baseline on the same audio, on Kaggle's free T4s.")}

metrics:
  - {{ value: {_y(q['n21_p50'] + " ms")}, label: {_y(f"voice-to-voice median before the speed changes, against under {q['target_ms']} ms ({q['verdict_n21'].lower()})")} }}
  - {{ value: {_y(f"{q['n11_grounded']} of {q['n_questions']}")}, label: {_y(f"text answers grounded in the gold evidence, against a target of {q['n11_grounded_min']} ({q['verdict_n11'].lower()})")} }}
  - {{ value: {_y(q['n21_wer'] + "%")}, label: {_y(f"word error rate on human speech, against under {q['n21_wer_max']}% (pass)")} }}
  - {{ value: {_y("$" + q['gpu_usd'])}, label: {_y(f"GPU spend: all {q['gpu_sessions']} sessions on Kaggle's free tier")} }}

links:
  repo: {REPO}
  site: {SITE}
  prd: {BLOB}/Voice%20RAG%20Reference%20PRD.md
  techspec: {BLOB}/Voice%20RAG%20Reference%20Tech%20Spec.md
  architecture: {BLOB}/docs/assets/system-design.svg
  dataflow: {BLOB}/docs/assets/dataflow.svg
  methodology: {BLOB}/docs/prereg.md
  howBuilt: {BLOB}/docs/how-i-built-it.md

stack: [Python, Parakeet, NeMo Retriever, Qwen3-4B-Instruct, vLLM, Kokoro, Piper, docker compose, Kaggle notebooks, GitHub Actions]
cost: {_y(f"${q['gpu_usd']} GPU spend (Kaggle free tier, {q['gpu_hours']} hours); no price quoted")}

images:
{images(q)}
datasets:
  - name: "Kubernetes documentation (kubernetes/website)"
    url: https://github.com/kubernetes/website
    note: "CC-BY-4.0, by The Kubernetes Authors. The retrieval corpus: concepts, tasks and tutorials at a pinned commit; fetched, not committed."
  - name: "Kubernetes question set v1"
    url: {BLOB}/data/questions/k8s_text_v1.jsonl
    note: {_y(f"Apache-2.0 and CC-BY-4.0 (this repo, with short verbatim excerpts from the docs). {q['n_questions']} questions written for this repo, each grounded in one page; spoken for the voice loop by a speech synthesiser.")}
  - name: "HeySQuAD_human, validation split"
    url: https://huggingface.co/datasets/yijingwu/HeySQuAD_human
    note: {_y(f"CC-BY-4.0, question text from SQuAD 2.0 under CC-BY-SA-4.0. {q['n21_wer_rows']} questions read aloud by people; the judged word error rate. Not redistributed.")}
  - name: "LibriSpeech ASR corpus, test-clean"
    url: https://huggingface.co/datasets/openslr/librispeech_asr
    note: "CC-BY-4.0. A reported check that the speech recogniser matches its published error rate. Not redistributed."

proof:
  - {{ label: "Same-audio re-run: verdict (JSON)", url: {RAW}/n32-20261212T112024Z-verdict.json }}
  - {{ label: "First speed run: verdict, fail (JSON)", url: {RAW}/n31-20261212T000812Z-verdict.json }}
  - {{ label: "Voice loop: verdict and word error rates (JSON)", url: {RAW}/n21-20261210T190959Z-prereg.json }}
  - {{ label: "Text baseline: verdict (JSON)", url: {RAW}/n11-20261209T131404Z-prereg.json }}
  - {{ label: "Agent step, first design and redesign: verdicts (JSON)", url: {RAW}/n42-20261211T154853Z-verdict.json }}
  - {{ label: "Compute log", url: {BLOB}/docs/compute-log.md }}
  - {{ label: "Pre-registered thresholds", url: {BLOB}/docs/prereg.md }}
  - {{ label: "Live dashboard", url: {SITE} }}

story:
  overview: >-
    A voice assistant that answers questions about the Kubernetes documentation out loud, measured stage by stage on
    two of Kaggle's free T4 GPUs on a single node. Open models run directly: Parakeet for speech in, NeMo Retriever embed and rerank, Qwen3-4B-Instruct on
    vLLM, and Kokoro for speech out. Every answer's citations are checked before it is spoken. Five speed changes were
    measured alone and together, an agent step was built twice, and a reference architecture, a docker compose
    deployment and a workshop package the result. Thresholds were committed before every run, and every result is
    published pass or fail.
  impact:
    - {_y("Headline: " + headline(q) + ".")}
{impact}
    - "A static dashboard and these pages, built only from committed results, with a test that traces each number."
  pain:
    who: {_y("A support or field team that wants to ask its own documents a question out loud, and the architect who has to deploy it")}
    problem: >-
      Every stage of a voice assistant adds time and its own errors: speech recognition, retrieval, reranking,
      generation and speech synthesis. Teams rarely see the latency budget and the error rate per stage, so they
      cannot tell which stage to fix first, or whether a fast answer is still a grounded one.
    evidence:
      - text: {_y(f"Before any speed change, the median time from the end of a question to the first audio of the answer was {q['n21_p50']} ms.")}
        source: "Voice loop verdict"
        url: {RAW}/n21-20261210T190959Z-prereg.json
      - text: {_y(f"The text baseline answered {q['n11_correct']} of {q['n_questions']} correctly but grounded only {q['n11_grounded']} in the gold evidence.")}
        source: "Text baseline verdict"
        url: {RAW}/n11-20261209T131404Z-prereg.json
  bet: >-
    If every stage is timed and every answer's citations are checked before it is spoken, under thresholds fixed in
    advance, a team can see which stage to fix first and make the assistant fast enough to feel like a conversation
    without letting its answers drift from the documents.
  priorities:
    - item: "Text retrieval and answering with a fixed citation check and a versioned scorer"
      call: built
      why: "Grounding is what makes a spoken answer trustworthy, so it was measured before any speech was added."
      source: "D-4; D-5; D-9"
    - item: "The voice loop on open models, with a span per stage and the word error rate judged on human speech"
      call: built
      why: "The latency budget per stage is the core deliverable; human speech keeps the error rate honest."
      source: "D-17; D-22"
    - item: "Five speed changes measured alone and together, re-run on the same audio after the first guard failed"
      call: built
      why: "A speed change is only worth having if the answers stay as good."
      source: "D-27; D-35"
    - item: "An agent step: one clarifying question or one page lookup, by a separate router call"
      call: built
      why: "The first design never acted; a forced decision did, without costing answers."
      source: "D-30; D-32; D-33"
    - item: "Benchmarking NVIDIA's packaged containers (NIM, Riva)"
      call: cut
      why: "Their licence forbids publishing benchmark results without permission; the same models ran directly."
      source: "D-3"
    - item: "Production telephony and real customer data"
      call: cut
      why: "Out of scope for a reference; open documents only."
      source: "Voice RAG Reference PRD.md"
    - item: "Hindi and one more Indian language for speech in and out"
      call: later
      why: "English only was measured; other languages need their own question sets and error rates."
      source: "Voice RAG Reference PRD.md"
    - item: "The GPU deployment profile run on a real GPU"
      call: later
      why: "The laptop profile was started from scratch; the GPU profile is configuration-checked only."
      source: "D-37"
  evals:
    - name: "Speed changes re-run on the same audio"
      data: {_y(f"{q['n_questions']} questions, seven configurations, three repeats each, the same audio checked per turn")}
      method: {_y(f"All five together under {q['target_ms']} ms at the median; each quality count at most {q['max_drop']} below the same session's baseline")}
      result: {_y(f"{q['n32_p50']} ms; {q['n32_combined_correct']}, {q['n32_combined_grounded_correct']} and {q['n32_combined_citation_check_ok']} against {q['n32_baseline_correct']}, {q['n32_baseline_grounded_correct']} and {q['n32_baseline_citation_check_ok']}")}
      status: {q['verdict_n32'].lower()}
      url: {RAW}/n32-20261212T112024Z-verdict.json
    - name: "Speed changes, first run"
      data: "The same changes, with question audio synthesised afresh in that session"
      method: "The same speed target; quality against the voice loop's published counts"
      result: {_y(f"{q['n31_p50']} ms; {q['n31_combined_correct']} correct and {q['n31_combined_grounded_correct']} grounded-correct against {q['n31_reference_correct']} and {q['n31_reference_grounded_correct']}")}
      status: {q['verdict_n31'].lower()}
      url: {RAW}/n31-20261212T000812Z-verdict.json
    - name: "Voice loop"
      data: {_y(f"{q['n_questions']} questions spoken by a synthesiser, three repeats; {q['n21_wer_rows']} human-read questions for the error rate")}
      method: {_y(f"Voice-to-voice median under {q['target_ms']} ms; word error rate under {q['n21_wer_max']}%")}
      result: {_y(f"{q['n21_p50']} ms (fail); {q['n21_wer']}% (pass)")}
      status: {q['verdict_n21'].lower()}
      url: {RAW}/n21-20261210T190959Z-prereg.json
    - name: "Text baseline"
      data: {_y(f"{q['n_questions']} questions over the Kubernetes documentation")}
      method: {_y(f"At least {q['n11_correct_min']} correct and {q['n11_grounded_min']} grounded-correct")}
      result: {_y(f"{q['n11_correct']} correct (pass); {q['n11_grounded']} grounded-correct (fail)")}
      status: {q['verdict_n11'].lower()}
      url: {RAW}/n11-20261209T131404Z-prereg.json
    - name: "Agent step, first design"
      data: {_y(f"{q['n41_questions']} questions plus {q['n41_trigger_n']} written to need an action; a scripted user")}
      method: {_y(f"Each quality count at most {q['max_drop']} below the same questions without the step")}
      result: {_y(f"grounded-correct {q['n41_grounded_correct_without']} to {q['n41_grounded_correct_with']}; citation-check passes {q['n41_citation_check_ok_without']} to {q['n41_citation_check_ok_with']}; no action taken")}
      status: {q['verdict_n41'].lower()}
      url: {RAW}/n41-20261211T090649Z-verdict.json
    - name: "Agent step, redesign"
      data: "The same questions and the same user script"
      method: "The same guard"
      result: {_y(f"no loss ({q['n42_grounded_correct_with']} grounded-correct with and without); on the second set grounded-correct {q['n42_trigger_grounded_correct_without']} to {q['n42_trigger_grounded_correct_with']}")}
      status: {q['verdict_n42'].lower()}
      url: {RAW}/n42-20261211T154853Z-verdict.json
  improvements:
    - metric: "Voice-to-voice median, the re-run on the same audio"
      before: {_y(q['n32_baseline_p50'] + " ms")}
      after: {_y(q['n32_p50'] + " ms")}
      change: "All five speed changes together, quality held"
      url: {RAW}/n32-20261212T112024Z-verdict.json
    - metric: "Voice-to-voice median, one change alone"
      before: {_y(q['n32_baseline_p50'] + " ms")}
      after: {_y(q['n32_o4-ttft_p50'] + " ms")}
      change: "Fewer passages, with prefix caching"
      url: {RAW}/n32-20261212T112024Z-verdict.json
    - metric: "Grounded-correct on the questions written to need an action"
      before: {_y(q['n42_trigger_grounded_correct_without'] + " of " + q['n42_trigger_n'])}
      after: {_y(q['n42_trigger_grounded_correct_with'] + " of " + q['n42_trigger_n'])}
      change: "The agent step's router call"
      url: {RAW}/n42-20261211T154853Z-verdict.json
  monitoring:
    - metric: "Voice-to-voice median, from the end of a question to the first answer audio"
      kind: north-star
      target: {_y("under " + q['target_ms'] + " ms")}
      current: {_y(q['n32_p50'] + " ms")}
      how: "A timing span per stage of every turn, pooled over repeats"
    - metric: "Grounded-correct answers"
      kind: quality
      how: "The versioned scorer per question: correct and citing a passage that holds the gold evidence"
    - metric: "Answers that failed the citation check and were never spoken"
      kind: guardrail
      how: "The fixed citation check before speech; the fallback line is counted"
    - metric: "GPU spend"
      kind: cost
      how: "Every session in the compute log"
  learnings:
    - lesson: "A quality guard compared with scores from different input fails even when nothing changed."
      now: "The baseline runs in the same session on the same audio, proven by a checksum per turn."
      url: {BLOB}/docs/lessons.md
    - lesson: "A step the model may take is not proven until it fires on the real engine."
      now: "A short action check on the real engine runs before any measured run."
      url: {BLOB}/docs/lessons.md
    - lesson: "Reviewing a run before spending GPU hours catches what a dry run on the laptop cannot."
      now: "Every measured run had a fresh pre-run review; the out-of-memory attempt was fixed and re-run."
      url: {BLOB}/docs/lessons.md
  next:
    - "Run the GPU deployment profile on a real GPU and record its clean start."
    - "Prove the lookup path: the redesign's lookup fired only once."
    - "Add a second language for speech in and out, with its own question set and error rate."
"""


def build(root: Path) -> dict[str, str]:
    s = summary.build(Path(root))
    return {README: readme(s), CASE: case_study(s), PORTFOLIO: portfolio(s)}


def main(argv: list[str] | None = None, root: Path | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    root = Path(root or Path(__file__).resolve().parents[2])
    cmd = argv[0] if argv else "build"
    bad = 0
    for rel, text in build(root).items():
        if cmd == "build":
            (root / rel).write_text(text, encoding="utf-8")
            print(f"wrote {rel}")
        elif not (root / rel).is_file() or (root / rel).read_text(encoding="utf-8") != text:
            print(f"{rel} differs from a fresh render: run make docs", file=sys.stderr)
            bad = 1
    if cmd != "build" and not bad:
        print("README, case study and portfolio.yml are a fresh render")
    return bad


if __name__ == "__main__":
    sys.exit(main())
