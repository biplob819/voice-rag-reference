# Reference architecture: voice RAG on open models

A voice assistant that answers questions about a team's own documents, out loud, with every answer cited and checked against the passages it was given. This page describes the system as built and measured in this repository: open-weight models run directly on two Tesla T4 GPUs on Kaggle's free tier, one node, synthetic load. It is a reference to deploy and tune, not a production benchmark.

Every number below comes from a committed results file, and the run behind it is named. The [deployment guide](deployment-guide.md) starts the system; the [workshop](workshop/README.md) teaches it.

## The pipeline, stage by stage

```
browser (push-to-talk) --audio--> ASR --text--> embed --> search --> rerank --> LLM --> citation check --> TTS --audio--> browser
                                                                    optional agent step: ask one clarifying question or look up one page
every stage writes a timing span; the demo page shows them for each turn
```

| Stage | Open model, as measured | What it does |
| --- | --- | --- |
| ASR | nvidia/parakeet-tdt-0.6b-v3 through transformers | Speech to text, in batch mode once the question ends |
| Embed | nvidia/llama-nemotron-embed-1b-v2 | Turns the question into a vector |
| Search | an in-process vector index over the Kubernetes docs | Finds candidate passages |
| Rerank | nvidia/llama-nemotron-rerank-1b-v2 | Orders the candidates; the best few go to the LLM |
| LLM | Qwen/Qwen3-4B-Instruct-2507, served by vLLM | Answers from the passages, citing each one it uses as [P1], [P2] |
| Citation check | a fixed rule, no model | Every claim must cite a passage it was given; its numbers must appear in that passage, and most of its words too |
| TTS | hexgrad/Kokoro-82M | Speaks the answer once the check passes |

Design choices that matter:
- **An answer is spoken only after its citations pass.** A failed answer is never spoken; the caller hears one fixed line, "I couldn't find a supported answer in the docs."
- **Everything is pinned.** Every model loads at a fixed revision, and each run records the LLM's serve settings and the installed packages.
- **The agent step is a separate, forced decision.** A short router call with a constrained JSON output decides whether to answer, ask one clarifying question, or look up one page. A turn without an action sends the plain answer request unchanged.

## Where the time goes

The voice loop as built, per stage, over the first repeat of 100 questions (run n21-20261210T190959Z):

| Stage | Median (ms) | 95th percentile (ms) |
| --- | --- | --- |
| ASR | 141 | 178 |
| Embed | 23 | 25 |
| Search | 2.6 | 2.7 |
| Rerank | 810 | 1,075 |
| LLM, first token | 1,194 | 2,221 |
| LLM, whole answer | 3,462 | 6,320 |
| Citation check | 1.0 | 1.9 |
| TTS, first audio | 340 | 618 |

Voice-to-voice time runs from the end of the question to the first audio of the answer. Its median over all three repeats was 4,878 ms, against the voice-to-voice target of under 2,500 ms. Most of it is the LLM's whole answer, because the answer is checked before it is spoken. The reranker comes next.

Five speed changes were each measured alone against a baseline in the same session, then all together, twice: in the first run (n31-20261212T000812Z) and in a re-run on identical audio (n32-20261212T112024Z). Median voice-to-voice over three repeats:

| Change | First run (ms) | First run, faster by (ms) | Re-run on identical audio (ms) | Re-run, faster by (ms) |
| --- | --- | --- | --- | --- |
| None: the in-session baseline | 4,820 | | 4,913 | |
| Shorter answers | 4,422 | 398 | 4,441 | 472 |
| Speculative decoding (n-gram) | 4,263 | 557 | 4,436 | 478 |
| Rerank fewer candidates, in one batch | 4,173 | 647 | 4,194 | 719 |
| Fewer passages, with prefix caching | 3,752 | 1,068 | 4,033 | 881 |
| Speak each sentence once its citation passes | 3,825 | 995 | 4,120 | 793 |
| All five together | 2,237 | | 2,312 | |

All five together met the speed target both times. The first run failed its quality check and the re-run passed: see the next section.

## What was measured, pass and fail

Each target was written down before its run, and every run is published as it came out, pass or fail. Each run's seeded repeat agreed exactly with its first.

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

Grounded-correct means correct and citing a passage that holds the gold evidence. Word error rate is judged on HeySQuAD, a public set of human-spoken questions.

What the failures teach:
- **The text baseline** answers most questions correctly but cites the gold evidence less often than the target asks.
- **The voice loop is slow** because the whole answer is checked before any of it is spoken. Speaking each sentence once its citation passes, and giving the model fewer passages, cut the most time.
- **The speed run's quality check** compared against scores measured on different audio. The spoken questions were synthesised afresh each session, so even the unchanged baseline failed it. The re-run on identical audio, judged against a baseline in the same session, passed with no loss of quality: the comparison had failed, not the changes.
- **The first agent step never acted.** The model ignored the option, and the longer prompt alone cost answers. A separate, forced decision fixed that. Lookup fired once, so it is still unproven.

## Production packaging

The measured stack runs open-weight models directly. NVIDIA packages the same kinds of models as containers (NIM and Riva). This table maps each stage onto that packaging. Those containers were not measured here, and their licence forbids publishing benchmark results without NVIDIA's permission, so no numbers are given for them.

| Stage | Open model, as measured here | NVIDIA packaged service it maps onto | Measured here |
| --- | --- | --- | --- |
| ASR | nvidia/parakeet-tdt-0.6b-v3 | Riva speech recognition with a Parakeet model, as a NIM | Not measured |
| Embed | nvidia/llama-nemotron-embed-1b-v2 | NeMo Retriever text embedding NIM | Not measured |
| Rerank | nvidia/llama-nemotron-rerank-1b-v2 | NeMo Retriever text reranking NIM | Not measured |
| LLM | Qwen/Qwen3-4B-Instruct-2507 on vLLM | NIM for large language models | Not measured |
| TTS | hexgrad/Kokoro-82M | Riva text-to-speech with a Magpie TTS model, as a NIM | Not measured |

## Limits of these results

- **Scale.** One node with two Tesla T4 GPUs on Kaggle's free tier, under synthetic load. Nothing here speaks to production scale.
- **Speech.** The voice loop's spoken questions were synthesised with Piper, not recorded. Word error rate is judged on human speech (HeySQuAD).
- **The agent step's user** is scripted, and labelled simulated.
- **The deployment.** The laptop deployment runs stand-in models and is labelled simulated. The GPU deployment has not yet been run on a GPU.

## What it costs to run

No price is quoted. Every measured run used free GPUs: two Tesla T4s on Kaggle's free tier. One repeat of the voice loop's 100 questions took 11.98 minutes of GPU session time, including two warm-up turns and model loading (run n21-20261210T190959Z), and the median voice-to-voice time was 4,878 ms per question. Price it on your own hardware from those figures.

## Licences

| Component | Licence | Source |
| --- | --- | --- |
| nvidia/parakeet-tdt-0.6b-v3 | CC-BY-4.0 | https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3 |
| nvidia/llama-nemotron-embed-1b-v2 | NVIDIA Open Model License + Llama 3.2 Community Licence ("Built with Llama") | https://huggingface.co/nvidia/llama-nemotron-embed-1b-v2 |
| nvidia/llama-nemotron-rerank-1b-v2 | OpenMDW-1.1 + "Built with Llama" | https://huggingface.co/nvidia/llama-nemotron-rerank-1b-v2 |
| Qwen/Qwen3-4B-Instruct-2507 | Apache-2.0 | https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507 |
| hexgrad/Kokoro-82M | Apache-2.0 | https://huggingface.co/hexgrad/Kokoro-82M |
| kokoro | Apache-2.0 | https://pypi.org/project/kokoro/ |
| misaki | Apache-2.0 | https://pypi.org/project/misaki/ |
| phonemizer-fork | GPL-3.0-or-later | https://pypi.org/project/phonemizer-fork/ |
| espeakng-loader | no licence field on PyPI; it loads the espeak-ng library, which is GPL-3.0 (not verified for this wheel) | https://pypi.org/project/espeakng-loader/ |
| num2words | LGPL | https://pypi.org/project/num2words/ |
| en-core-web-sm | not read in this session (spaCy's model releases page) | https://github.com/explosion/spacy-models/releases |
| Kubernetes documentation | CC-BY-4.0 | https://github.com/kubernetes/website |

The images are built on your machine. This project publishes no image and redistributes no model weights. The GPL and LGPL packages run inside the image you build. The full record, with the dates each licence was read, is the [data card](../DATA_CARD.md).
