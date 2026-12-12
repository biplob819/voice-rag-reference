# Deployment guide: docker compose

The system runs with one docker compose command, in one of two profiles. A bare `docker compose up` starts nothing, because every service belongs to a profile, so always name one:
- **`laptop`** runs on any CPU with stand-in models. Everything it shows is labelled simulated. Use it to learn the plumbing and for the [workshop](workshop/README.md).
- **`gpu`** runs the open-weight stack with the same models and versions as the published runs. It needs an NVIDIA GPU machine. It has **not yet run on a GPU**; see [What has and has not been proven](#what-has-and-has-not-been-proven).

The [reference architecture](reference-architecture.md) describes the system and its measured results.

## What you need

- **For the laptop profile:** Docker with Compose v2 (Docker Desktop, colima on macOS, or Docker Engine on Linux), Git, and a few GB of free disk. No GPU is needed.
- **For the GPU profile:**
  - Linux on x86-64, with Docker, Compose v2 and the NVIDIA Container Toolkit.
  - An NVIDIA driver new enough for CUDA 13. The runs used driver 580.178.04.
  - Two NVIDIA GPUs with at least a Tesla T4's memory each. The runs used two Tesla T4s: the LLM on the second GPU, everything else on the first.
  - Room for the model downloads in a Docker volume.

## Configure

```
git clone https://github.com/biplob819/voice-rag-reference
cd voice-rag-reference
cp .env.example .env
```

[`.env.example`](../.env.example) names the only variable the compose file reads, `HF_TOKEN`. Leave it empty unless a model download asks for a Hugging Face token. `.env` is gitignored; never commit it.

## The laptop profile

```
docker compose --profile laptop up --build
```

Open http://127.0.0.1:8765/ and type a question, for example "What port range does a NodePort Service use?". The page shows the answer, its citations, whether the citation check passed, and the time of each stage. The models are stand-ins: an ASR that understands only the page's typed text (a real microphone is not transcribed), word-hashing retrieval, an LLM that copies the best passage with its citation, and a TTS that writes the answer as simulated audio. They run over a small set of sample docs, so the answers, the timings and the page are all labelled simulated. Stop with Ctrl-C.

## The GPU profile

```
docker compose --profile gpu up --build
```

The first build installs the measured Python packages and fetches the Kubernetes docs at the pinned commit. The first start downloads the models into the `hf-cache` volume, so later starts reuse them. The app waits until the LLM server reports healthy. Then open http://127.0.0.1:8765/ and hold the button to speak. Only the app's page is published, on the loopback address. The LLM server is reachable only inside the compose network.

## Check it works

On the laptop profile, the same turn without the browser:

```
curl -s http://127.0.0.1:8765/api/turn-text -H 'Content-Type: application/json' -d '{"text": "What port range does a NodePort Service use?"}'
```

The JSON reply carries `answer`, `citations`, `citation_check_ok`, `spans` (one per stage) and `"simulated": true`. On the GPU profile, the page takes spoken questions only.

## What has and has not been proven

- **The laptop profile was started from scratch on 2026-12-12**, at commit 20d7d61, on a clean machine: a new colima VM with no images, from a fresh clone, following this guide.
  - `docker compose --profile laptop build --no-cache`, then `up -d`: built and started.
  - The curl turn in [Check it works](#check-it-works) returned `citation_check_ok` true, one span for each of the seven stages (ASR, embed, search, rerank, LLM, citation check, TTS), and `"simulated": true`.
  - The page loaded.
  - The second workshop exercise's command printed the three results the exercises give.
  - That machine was an Apple Silicon Mac (arm64); the image is not yet tried on x86-64.
- **The GPU profile is not yet run on a GPU.** Its configuration is checked automatically on every change:
  - every image is pinned by tag and digest;
  - the LLM's serve arguments are word for word those of the measured run;
  - the app installs the measured run's package pins;
  - the model revisions are the measured run's.
- **Known differences from the measured runs:**
  - the vLLM container bundles its own PyTorch and CUDA build, which has not been compared with the measured install (vllm 0.34.0 from PyPI with torch 2.14.0+cu130);
  - the runs ran in a Kaggle notebook, not in containers;
  - the docs are fetched while the image builds.

## Versions

| Part | Pinned to |
| --- | --- |
| LLM server | `vllm/vllm-openai:v0.34.0@sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1`, with the serve arguments of run n21-20261210T190959Z |
| App base image | `python:3.11.18-slim-bookworm@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1` |
| App packages | [the measured lock](../notebooks/kaggle/venv-n21-cuda13.txt), installed by uv 0.11.21 as constraints: the same pins as the run's pip freeze |
| Qwen/Qwen3-4B-Instruct-2507 | commit `cdbee75f17c01a7cc42f958dc650907174af0554` |
| nvidia/llama-nemotron-embed-1b-v2 | commit `113abe4acafa848e77ead9c0623205e511932348` |
| nvidia/llama-nemotron-rerank-1b-v2 | commit `828765652b05bd439c9789d2a6d093db1caa1443` |
| nvidia/parakeet-tdt-0.6b-v3 | commit `541d1f99c6b0c3cd0b11a95167540bb8edefd82b` |
| hexgrad/Kokoro-82M | commit `f3ff3571791e39611d31c381e3a41a3af07b4987` |
| Kubernetes docs | kubernetes/website commit `31bcbb60202f8148265e25efcbba08bf9c0596b5` |

## Licences

The images are built on your machine, and nothing is redistributed. The licences of the models, the speech packages and the documents are in the [reference architecture's licence table](reference-architecture.md#licences). The other Python packages are pinned in the measured lock; their licences are not tabulated.
