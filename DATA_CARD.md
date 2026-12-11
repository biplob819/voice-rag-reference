# Data card

Licences checked against each source page on 2026-12-05, before any download. Weights are never committed.

## Datasets
| Name | Source URL | Licence | Date pulled | Filtering |
| --- | --- | --- | --- | --- |
| Kubernetes documentation (content/en/docs: concepts, tasks, tutorials) | https://github.com/kubernetes/website | CC-BY-4.0 (https://github.com/kubernetes/website/blob/main/LICENSE) | snapshot commit 31bcbb60202f8148265e25efcbba08bf9c0596b5 (main on 2026-12-05), pinned at N1.1; fetched with `python -m vrag.corpus snapshot` into gitignored `data/corpus/` (D-6) | English only; `reference/` excluded unless a question needs it |
| Text question set v1 (`data/questions/k8s_text_v1.jsonl`; authored for this repo) | https://github.com/biplob819/voice-rag-reference | Apache-2.0 + CC-BY-4.0 | authored 2026-12-05 | 100 questions written for this repo (D-8) over 96 pages, each grounded in one page at the pinned commit, in the D-9 format (key facts, distractors, evidence spans). The questions, answers, key facts and distractors are Apache-2.0. The short verbatim `evidence` excerpts are Kubernetes documentation text under CC-BY-4.0 (attribution: The Kubernetes Authors, https://kubernetes.io/docs/; each row names its source page in `evidence_source`) |
| Agent-step trigger set v1 (`data/questions/k8s_agent_v1.jsonl`; authored for this repo, N4.1, D-30) | https://github.com/biplob819/voice-rag-reference | Apache-2.0 + CC-BY-4.0 | authored 2026-12-11 | 24 questions (16 clarify, 8 lookup) written for this repo in the D-9 format, each grounded in one page at the pinned commit: ambiguous questions with the scripted user's reply (`clarify_reply`) and a second verbatim span showing the other reading (`alt_path`, `alt_evidence`), and questions that name a page by its path (`lookup_page`). The questions, replies, answers, key facts and distractors are Apache-2.0; the verbatim `evidence` and `alt_evidence` excerpts are Kubernetes documentation text under CC-BY-4.0 (attribution: The Kubernetes Authors, https://kubernetes.io/docs/; each row names its source page in `evidence_source`). The replies are scripted, so every turn that uses one is labelled simulated (`user_simulated`) |
| HeySQuAD_human, validation split (the N2.1 judged WER set, D-22: 4,158 questions read aloud by people, Wu et al., 2023, arXiv:2304.13689; the dataset is CC-BY-4.0 per its card, and its question text is from SQuAD 2.0, CC-BY-SA-4.0, Rajpurkar et al., 2018) | https://huggingface.co/datasets/yijingwu/HeySQuAD_human | CC-BY-4.0 + CC-BY-SA-4.0 | commit `2a9aff6032a76185b98eff703144a2a896313e49`, read from the HF API on 2026-12-10; fetched in the Kaggle session only, by `hf_hub_download(revision=...)`, each file checked against its sha256 (`src/vrag/wer_sets.py`) | all rows of `data/validation-00000-of-00002.parquet` (sha256 `c49d31ab316824d8bdb4ed377fbefc40fa8aa5038f60e57ad0ff0f0787f7466f`) and `data/validation-00001-of-00002.parquet` (`23305f46f551cf0e27c5a90888d029634f0a48f8cf7158e2ca6f8d0dcc66c3ce`); the reference is each row's `question`, never its `transcription`. A text probe on 2026-12-10 (dataset text only, no audio; tools/heysquad_suspect_rows.py) lists 52 of 4,158 rows whose own `transcription` shares under a quarter of the question's distinct words, frozen in data/wer/heysquad_suspect_rows_v1.json (ids only, no text); some SQuAD questions also have typos. Every row stays judged; the WER on the 52 is reported, not judged (D-24) |
| LibriSpeech ASR corpus, test-clean (N2.1 reported WER set, not judged, D-22: 2,620 utterances, Panayotov et al., 2015) | https://huggingface.co/datasets/openslr/librispeech_asr | CC-BY-4.0 | commit `71cacbfb7e2354c4226d01e70d77d5fca3d04ba1`, read from the HF API on 2026-12-10; fetched the same way | `clean/test/0000.parquet` (sha256 `7113aa4c3cf963fb54697145719a7725f984c8836d1c494a554cbb9f1a017df0`), all rows; reference `text` |

Neither set is redistributed. A run's results hold only row ids, word counts (substitutions, deletions, insertions, reference words), aggregates and the attribution above: no audio, no reference text, no transcripts of these sets.

## Models
| Model | Source | Licence | Weights redistributed? |
| --- | --- | --- | --- |
| nvidia/parakeet-tdt-0.6b-v3 (ASR, D-17: 0.6B params, English among 25 European languages; loaded through transformers 5.22.2 `AutoModelForTDT`, no NeMo; licence read from the HF API and model card on 2026-12-09) | https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3 | CC-BY-4.0 | No |
| nvidia/llama-nemotron-embed-1b-v2 (embed NIM) | https://huggingface.co/nvidia/llama-nemotron-embed-1b-v2 | NVIDIA Open Model License + Llama 3.2 Community Licence ("Built with Llama") | No |
| nvidia/llama-nemotron-rerank-1b-v2 (rerank NIM) | https://huggingface.co/nvidia/llama-nemotron-rerank-1b-v2 | OpenMDW-1.1 + "Built with Llama" | No |
| Qwen/Qwen3-4B-Instruct-2507 (LLM; chosen by the owner on 2026-12-05, D-8: 4B params, about 8 GB in fp16, fits one T4 next to embed and rerank; no thinking mode; licence checked 2026-12-05) | https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507 | Apache-2.0 (https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/blob/main/LICENSE) | No |
| hexgrad/Kokoro-82M (TTS, D-17: 82M params, 24 kHz, voice `af_heart`; run with the `kokoro` 0.9.4 package, Apache-2.0; licence read from the HF API and model card on 2026-12-09) | https://huggingface.co/hexgrad/Kokoro-82M | Apache-2.0 | No |
| rhasspy/piper-voices `en_US-ljspeech-high` (the k8s loop's question audio, D-22; VITS voice, 22.05 kHz, resampled to 16 kHz; run on the CPU with piper-tts 1.9.0 (GPL-3.0-or-later, OHF-Voice/piper1-gpl); trained on the LJ Speech Dataset, public domain, per the voice's MODEL_CARD; licence read from the HF API on 2026-12-10; the voice is MIT, its training data LJ Speech is public domain) | https://huggingface.co/rhasspy/piper-voices | MIT | No. Fetched in the session, each file checked against its sha256 |
| nvidia/magpie_tts_multilingual_357m (Riva TTS, if the hosted free tier works; not used by N2.1, D-17) | https://huggingface.co/nvidia/magpie_tts_multilingual_357m | NVIDIA Open Model License | No |

## Pinned model revisions
The N1.1 measured run loads each model at a fixed Hugging Face commit (`revision=` on every load, `--revision` and `--tokenizer-revision` for vLLM; D-13). Each commit is the `sha` that the Hugging Face API (`https://huggingface.co/api/models/<name>`, and `/revision/<sha>`) returned on 2026-12-07; no weights were downloaded to read it. The same commits are in `src/vrag/backends.py` (`MODEL_REVISIONS`), the notebook and every run's `model_revisions`; each run's session file also carries the licences from the Models table above (`model_licences`).

| Model | Hugging Face commit | Read on | Licence in the HF metadata |
| --- | --- | --- | --- |
| Qwen/Qwen3-4B-Instruct-2507 | `cdbee75f17c01a7cc42f958dc650907174af0554` | 2026-12-07 | apache-2.0 |
| nvidia/llama-nemotron-embed-1b-v2 | `113abe4acafa848e77ead9c0623205e511932348` | 2026-12-07 | other: nvidia-open-model-license |
| nvidia/llama-nemotron-rerank-1b-v2 | `828765652b05bd439c9789d2a6d093db1caa1443` | 2026-12-07 | other: openmdw-1.1 |
| nvidia/parakeet-tdt-0.6b-v3 | `541d1f99c6b0c3cd0b11a95167540bb8edefd82b` | 2026-12-09 (HF API; lastModified 2026-08-05) | cc-by-4.0 |
| hexgrad/Kokoro-82M | `f3ff3571791e39611d31c381e3a41a3af07b4987` | 2026-12-09 (HF API; lastModified 2025-04-10) | apache-2.0 |
| rhasspy/piper-voices | `3aa81dc90fa03bbac332095ba85e1f705d495d13` | 2026-12-10 (HF API) | mit |

The N2.1 speech models (D-17) are pinned the same way, read from the same API on 2026-12-09, in `src/vrag/asr.py` (`ASR_REVISION`) and `src/vrag/tts.py` (`TTS_REVISION`). Kokoro's three files (`config.json`, `kokoro-v1_0.pth`, `voices/af_heart.pt`) are fetched at that commit with `hf_hub_download(revision=...)`. The parakeet v3 repo holds transformers weights (`model.safetensors`, about 2.5 GB in fp32), which is why v3 is used rather than v2.

The Piper voice's three files are fetched at the piper-voices commit and checked against these sha256 values before the voice loads (`src/vrag/tts_questions.py`, `PIPER_VOICE_FILES`): `en/en_US/ljspeech/high/en_US-ljspeech-high.onnx` `5d4f08ba6a2a48c44592eed3ce56bf85e9de3dd4e20df90541ae68a8310c029a`, `en_US-ljspeech-high.onnx.json` `7e1f4634af596d83cca997fb7a931ba80b70f8a316a2655ee69c55365e0ace14`, `MODEL_CARD` `289f7421072d689a3d91f6c632f486af46f9b8b04417536104a4ea667b8a394b`.

The Parakeet v3 model card's results table at the pinned commit (README.md line 1231, the Hugging Face Open ASR Leaderboard table) gives 1.93% WER on LibriSpeech test-clean. The card's machine-readable YAML entry lists that number with config `other`, which is a metadata slip, not a second figure. The real difference is the normaliser: the leaderboard scores after the Whisper English text normaliser, and this repo after its own (D-18), so the two numbers are close but not the same measure. The repo reports its LibriSpeech test-clean number next to 1.93%, with no bound, and judges nothing on it (D-22, D-24).

Speech packages installed on Kaggle by the N2.1 notebook (pinned in `notebooks/kaggle/venv-n21-cuda13.txt`; installed at run time, never committed or redistributed). Licences read from PyPI on 2026-12-09 (piper-tts and its dependencies on 2026-12-10):

| Package | Version | Licence |
| --- | --- | --- |
| kokoro | 0.9.4 | Apache-2.0 |
| misaki (with the `en` extra) | 0.9.4 | Apache-2.0 |
| phonemizer-fork | 3.3.2 | GPL-3.0-or-later |
| espeakng-loader | 0.2.4 | no licence field on PyPI; it loads the espeak-ng library, which is GPL-3.0 (not verified for this wheel) |
| num2words | 0.5.14 | LGPL |
| spacy-curated-transformers | 0.3.1 | MIT |
| en-core-web-sm | 3.8.0 | not read in this session (spaCy's model releases page) |
| piper-tts | 1.9.0 | GPL-3.0-or-later (installed from PyPI, never vendored) |
| onnxruntime | 1.32.0 | MIT |
| flatbuffers | 25.12.19 | Apache-2.0 |
| pathvalidate | 3.3.1 | MIT |
| pyarrow | 26.0.1 | Apache-2.0 |

The GPL and LGPL packages are used at run time only. Packaging them into an image others download (N5.1) would distribute them, so their licences need a look before that.

## Private data
None. The owner's own recordings (D-19, D-20) were retired by D-22 before any were made: no private dataset, no owner recordings and no recording manifest are used or kept.

## Excluded
| Model | Source | Licence | Why excluded |
| --- | --- | --- | --- |
| nvidia/parakeet-tdt-0.6b-v2 (ASR; HF API read 2026-12-09: commit `c00e38779b028d48624b08ab3d9909952db43901`, lastModified 2026-11-19) | https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2 | CC-BY-4.0 | The repo holds only a `.nemo` checkpoint, so it needs NeMo, a second dependency stack next to vLLM (L-17); v3 has the same licence and loads through transformers (D-17) |
| nvidia/Nemotron-3.5-Bolt-E4B (LLM; card body read 2026-12-05: Gemma 4 base under Apache-2.0, 8B total / 4B effective params, thinking on by default) | https://huggingface.co/nvidia/Nemotron-3.5-Bolt-E4B | OpenMDW-1.1 (https://github.com/OpenMDW/OpenMDW/blob/main/1.1/LICENSE.OpenMDW-1.1) | About 16 GB in BF16, so it does not fit one T4 in FP16 (owner, D-8) |

## Service terms
Checked on 2026-12-05 against the documents linked below. This is a reading of the terms, not legal advice.
- **Hosted endpoints** (build.nvidia.com, integrate.api.nvidia.com) are covered by the NVIDIA API Trial Terms of Service, v. 19 Sep 2025: https://assets.ngc.nvidia.com/products/api-catalog/legal/NVIDIA%20API%20Trial%20Terms%20of%20Service.pdf
  - Use is for trial and evaluation only, not production (§1.2).
  - §4.2 forbids distributing or making available any Generated Content.
  - §4.12 forbids using outputs to build competing services.
  - The terms contain no clause on publishing benchmarks.
  - Rate limits are unpublished, so eval responses are cached.
  - Under D-2, hosted answers, transcripts and audio are never committed or shown. Only aggregate numbers from hosted runs are published, labelled "hosted, network included".
- **Self-hosted NIM containers** are covered by the NVIDIA Software License Agreement (last modified 2026-05-07): https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-software-license-agreement/
  - §8.9 forbids disclosing benchmark or performance results without NVIDIA's written permission, except for the products on NVIDIA's benchmarking list (https://docs.nvidia.com/nvidia-containers-benchmarking.pdf). NIM and Riva are not on that list.
  - Under D-3, no NIM-container numbers are published.
- **Developer use of NIM** is covered by the Product Specific Terms for NVIDIA AI Products (last modified 2026-04-15): https://www.nvidia.com/en-us/agreements/enterprise-software/product-specific-terms-for-ai-products/
  - Use is for internal evaluation, development and testing, not production.
  - The NIM FAQ (https://docs.api.nvidia.com/nim/docs/product) allows free use on up to 16 GPUs for Developer Program members.
- **Speech NIM** (the current Riva ASR/TTS containers) falls under the same NSLA plus the Product Specific Terms: https://docs.nvidia.com/nim/speech/latest/resources/eula.html
  - Its model licence (the AI Foundation Models Community License) could not be fetched, so it is UNVERIFIED.
- **Legacy Riva** is covered by the NVIDIA Riva License Agreement, v. 30 Mar 2022: https://developer.download.nvidia.com/assets/riva/NVIDIA_Riva_License_Agreement_30Mar2022.pdf
  - The community tier caps use at 1,000 ASR hours and 25M TTS characters per day.
  - This repo does not use Riva containers (D-3).
- **Open-weight models** run directly (NeMo or Hugging Face, no NIM container) under their own model licences (Models table above). For NVIDIA's own models that is mainly the NVIDIA Open Model License: https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/
  - Its §2.4 says NVIDIA claims no ownership of outputs.
  - Under D-2, every publicly shown answer, transcript or audio clip comes from these models.
