# Case study: Voice RAG Reference

A voice assistant over a team's own documents, measured stage by stage on two of Kaggle's free T4 GPUs: a single node under synthetic load, with the spoken questions synthesised rather than recorded. Every number here comes from a committed results file in the [repository](https://github.com/biplob819/voice-rag-reference), and the [dashboard](https://biplob819.github.io/voice-rag-reference/) traces each one to its file.

The headline: the re-run on the same audio met the 2.5 s voice-to-voice target with quality held: a median of 2,312 ms from the end of a spoken question to the first audio of its answer (target under 2,500 ms), with 71 correct, 65 grounded-correct and 89 citation-check passes of 100, against 68, 60 and 86 for the unchanged pipeline measured in the same session on the same audio (PASS).

What the results show a platform owner should do:

- **Cut the wait before the first word.** The largest single savings came from sending fewer passages with prefix caching (881 ms faster) and speaking each sentence once its citation passes (793 ms), off a 4,913 ms baseline; all five changes together reached 2,312 ms.
- **Check grounding, not only correctness.** The text baseline answered 88 of 100 questions correctly, but only 68 cited a passage holding the gold evidence.
- **Judge a quality guard on the same input.** The first speed run compared its answers with scores measured on audio synthesised in another session, so even its unchanged baseline failed; a baseline in the same session, on the same audio, made the comparison fair.
- **Make an agent's choice a separate, forced call.** Offered inside the answer prompt, the model never acted and lost answers; a separate router call acted, lost none, and cost 2,295 ms per turn at the median.

## What I built

A voice loop on open models: Parakeet for speech in, NeMo Retriever embed and rerank over the Kubernetes documentation, Qwen3-4B-Instruct served by vLLM answering from labelled passages with citations, a fixed citation check, and Kokoro for speech out. An answer is spoken only once its citations pass; otherwise the caller hears one fixed line. Every stage writes a timing span, and every question is scored for correctness, grounding and citations. Five speed changes were measured alone and together, an agent step was built twice (the user who answers its clarifying questions is scripted), and a reference architecture, a docker compose deployment and a workshop package the result. A static dashboard is built only from the committed results.

## Decisions and trade-offs

- **Thresholds before runs** (the [pre-registration](https://github.com/biplob819/voice-rag-reference/blob/main/docs/prereg.md)): a voice-to-voice median under 2,500 ms, a word error rate under 8%, 90 of 100 answers grounded-correct, and every change at most 2 below its baseline on each quality count. Results are published pass or fail.
- **Open weights, run directly.** NVIDIA's packaged containers forbid publishing benchmark results without permission, so the same kinds of models ran directly; the reference architecture maps each stage onto the packaged service without numbers.
- **Check before speaking.** Speaking only checked answers made the loop slow (4,878 ms); speaking each sentence once its own citation passes kept the check and cut 793 ms.
- **Human speech for the error rate.** The word error rate is judged on 4,158 questions read by people (HeySQuAD), while the error rate of the loop's own Kubernetes questions, 6.76%, is reported beside it.
- **A guard on the same audio.** After the first speed run failed its guard on audio synthesised afresh, the re-run fixed the audio by seed and judged against a baseline in the same session; 2,100 turns were checked to have heard the same audio.

## What failed

- The text baseline grounded 68 of 100 answers in the gold evidence, against a target of 90 (FAIL), though it answered 88 correctly.
- The voice loop's first attempt ran out of GPU memory and landed partial, with no verdict; its re-run took a median of 4,878 ms against the target of under 2,500 ms (FAIL), while its word error rate on human speech, 5.54%, met the target of under 8%.
- The first speed run met the speed target (2,237 ms) but failed its quality guard (70 correct and 62 grounded-correct against the voice loop's 73 and 66), because it compared against scores measured on other audio (FAIL).
- The first agent step design never acted and cost answers: grounded-correct 68 to 63 and citation-check passes 81 to 77 (FAIL). Its redesign lost none (PASS).

## Cost and how to reproduce

GPU spend: $0. All 7 sessions ran on Kaggle's free tier, 12.2 hours in all, and are in the [compute log](https://github.com/biplob819/voice-rag-reference/blob/main/docs/compute-log.md); no price is quoted. Everything a reader sees rebuilds on a laptop from the committed results, and a check confirms each generated file is a fresh build; [how it was built](https://github.com/biplob819/voice-rag-reference/blob/main/docs/how-i-built-it.md) gives the commands.
