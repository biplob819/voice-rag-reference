---
marp: true
title: Voice RAG you can measure
paginate: true
style: |
  section.dense { font-size: 18px; padding-top: 30px; }
  section.dense table { font-size: 14px; }
  section.dense h2 { margin-bottom: 8px; }
---

# Voice RAG you can measure

A voice assistant over your own documents. Every answer is cited and checked, and every stage is timed.

Open models, run on two free Tesla T4 GPUs. Every number here comes from a published run, pass or fail.

---

## Agenda

- About 25 minutes: the pipeline, where the time goes, what was measured, pass and fail
- About 30 minutes: three hands-on exercises on your laptop
- About 5 minutes: wrap-up and questions

Before you come: [pre-work](pre-work.md), which installs Docker and builds the laptop profile.

---

## The problem

- A support or field team asks questions about its own documents, by voice.
- It wants a grounded, cited answer, fast enough to feel like a conversation.
- Every stage adds time and its own errors: speech recognition, retrieval, reranking, generation, speech output.
- Teams rarely see the time and the error rate per stage, so they cannot tell which stage to fix first.

---

## The pipeline

```
browser --audio--> ASR --> embed --> search --> rerank --> LLM --> citation check --> TTS --audio--> browser
```

- **ASR:** Parakeet TDT, through transformers.
- **Embed and rerank:** NeMo Retriever's open models.
- **LLM:** Qwen3-4B-Instruct, served by vLLM.
- **TTS:** Kokoro.
- **The citation check** is a fixed rule. An answer is spoken only after it passes; otherwise the caller hears one fixed line.

---

## Where the time goes

| Stage | Median (ms) |
| --- | --- |
| ASR | 141 |
| Rerank | 810 |
| LLM, whole answer | 3,462 |
| TTS, first audio | 340 |

Voice-to-voice median: 4,878 ms, against a voice-to-voice target of under 2,500 ms (run n21-20261210T190959Z). The caller waits for the whole answer, because it is checked before it is spoken.

---

<!-- _class: dense -->

## Five speed changes, each alone, then together

| Change | First run (ms) | Re-run on identical audio (ms) |
| --- | --- | --- |
| None: the in-session baseline | 4,820 | 4,913 |
| Shorter answers | 4,422 | 4,441 |
| Speculative decoding (n-gram) | 4,263 | 4,436 |
| Rerank fewer candidates, in one batch | 4,173 | 4,194 |
| Fewer passages, with prefix caching | 3,752 | 4,033 |
| Speak each sentence once its citation passes | 3,825 | 4,120 |
| All five together | 2,237 | 2,312 |

Runs n31-20261212T000812Z and n32-20261212T112024Z: the target was met both times, yet the first run failed and the re-run passed. Why? See the next two slides.

---

<!-- _class: dense -->

## What was measured, pass and fail

| What was checked | Target | Measured | Result | Run |
| --- | --- | --- | --- | --- |
| Answer correctness, text | at least 80 of 100 | 88 of 100 | PASS | n11-20261209T131404Z |
| Grounded-correct, text | at least 90 of 100 | 68 of 100 | FAIL | n11-20261209T131404Z |
| Voice-to-voice median | under 2,500 ms | 4,878 ms | FAIL | n21-20261210T190959Z |
| Word error rate | under 8% | 5.54% | PASS | n21-20261210T190959Z |
| Speed changes, all five together | under 2,500 ms, and at most 2 below the voice loop's 73 correct, 66 grounded-correct and 85 citation check passes | 2,237 ms; 70 correct, 62 grounded-correct, 89 citation check passes | FAIL | n31-20261212T000812Z |
| Agent step, first design | at most 2 below the same questions without it | grounded-correct 68 to 63, citation check 81 to 77 | FAIL | n41-20261211T090649Z |
| Agent step, redesign | at most 2 below the same questions without it | 88 correct, 68 grounded-correct and 81 citation check passes with it, a drop of 0 | PASS | n42-20261211T154853Z |
| Speed changes re-run on identical audio | under 2,500 ms, and at most 2 below a baseline measured in the same session on the same audio | 2,312 ms; 71 correct, 65 grounded-correct, 89 citation check passes, against the baseline's 68, 60 and 86 | PASS | n32-20261212T112024Z |

---

## Why the first speed run failed its quality check

- Its quality reference was a set of scores measured in an earlier session.
- The spoken test questions are synthesised afresh each session, so the audio differed.
- Even the unchanged baseline failed the check. The comparison was not like with like.
- The lesson: judge a change against a baseline on the same input, in the same session.
- The re-run on identical audio, against a baseline in the same session: 2,312 ms and no loss of quality, so it passed.

---

## The citation check

- The LLM sees passages labelled [P1], [P2], and cites them.
- **Every claim must cite a passage it was given.** An unknown label fails.
- **Every number in a claim must appear in the passage it cites.**
- **Most of a claim's words must appear there too.**
- It is a fixed, auditable rule with no second model, so the same answer always gets the same verdict.

---

## The agent step

- **The first design** put "ask or look up" options into the answer prompt. The model never acted, and the longer prompt alone cost answers: published as a failure.
- **The redesign** is a separate, short router call with a constrained JSON output: answer, clarify, or look up. A turn without an action sends the plain answer request unchanged: published as a pass.
- Clarification helped on ambiguous questions. Lookup fired once, so it is still unproven.

---

## Production packaging

- NVIDIA packages the same kinds of models as containers (NIM and Riva).
- Each stage maps onto one: speech recognition, retrieval embedding and reranking, the LLM, and text-to-speech.
- Those containers were **not measured** here. Their licence forbids publishing benchmark results without permission, so no numbers are given.
- The mapping table is in the [reference architecture](../reference-architecture.md#production-packaging).

---

## Limits

- One node, two Tesla T4 GPUs on a free tier, synthetic load: no claim about scale.
- The voice loop's questions were synthesised, not recorded. Word error rate is judged on human speech.
- The agent step's user is scripted and labelled simulated.
- The laptop deployment uses stand-in models, labelled simulated. The GPU deployment has not yet been run on a GPU.

---

# Exercise one: follow one question through every stage

Start the laptop profile and ask "What port range does a NodePort Service use?". Read the stage table under the answer.

Which stage takes the most time in the measured stack, and why does the caller wait for all of it?

Steps and answers: [exercises](exercises.md).

---

# Exercise two: break a citation and watch the check catch it

Run the citation check on three answers about one passage: one right, one with a wrong number, one citing a passage it was never given.

Predict which pass before you run it. What does the caller hear when an answer fails?

---

# Exercise three: predict which speed change matters most

Rank the five speed changes from most to least time saved, then compare with the measured table.

All five together met the target in the first run. Why is that run published as a failure, when the re-run passed?

---

## Wrap-up

- Time every stage. The slowest stage here was the LLM's whole answer, because answers are checked before they are spoken.
- Check every citation, and never speak an answer that fails.
- Judge a change against a baseline on the same input, in the same session.
- Publish the failures. They taught the most.

The [reference architecture](../reference-architecture.md), the [deployment guide](../deployment-guide.md), and the [exercises](exercises.md).
