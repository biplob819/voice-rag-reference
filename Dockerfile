# The reference kit's app image. Two targets, chosen by the compose profiles:
#   laptop  the simulated demo: stand-in ASR, retrieval, LLM and TTS on the test fixture docs (standard library only)
#   gpu     the open-weight stack as measured: Parakeet ASR, NeMo Retriever embed and rerank, Kokoro TTS, on the measured
#           lock (notebooks/kaggle/venv-n21-cuda13.txt, the same pins as the measured run's pip freeze); the LLM runs in
#           its own vLLM container
# Built on your machine; this project publishes no image. The models' weights (ASR, embed, rerank, TTS and the LLM) are
# downloaded at run time into a cache volume, not built into the image. The one model the GPU image does hold is
# spaCy's small English pipeline, en_core_web_sm 3.8.0, which the speech output needs and which installs as a package.
FROM python:3.11.18-slim-bookworm@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1 AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src
WORKDIR /app
COPY src ./src
COPY web ./web

FROM base AS laptop
COPY tests/fixtures/k8s_docs ./tests/fixtures/k8s_docs
EXPOSE 8765
CMD ["python", "-m", "vrag.demo", "--fake", "--host", "0.0.0.0", "--port", "8765"]

FROM base AS gpu
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates && rm -rf /var/lib/apt/lists/*
COPY notebooks/kaggle/venv-n21-cuda13.txt ./notebooks/kaggle/venv-n21-cuda13.txt
# The measured run's install, as constraints: the app's packages only (vLLM serves the LLM from its own image).
RUN pip install --no-cache-dir uv==0.11.21 && \
    uv pip install --system --no-cache -c notebooks/kaggle/venv-n21-cuda13.txt \
      "numpy>=1.26" "sentence-transformers>=5,<7" "transformers>=4.51,<6" \
      "kokoro==0.9.4" "misaki[en]==0.9.4" "librosa>=0.10" "soundfile>=0.12" \
      "en-core-web-sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"
# The Kubernetes docs at the pinned commit (CC-BY-4.0), fetched while the image builds.
RUN python -m vrag.corpus snapshot --dest /app/data/corpus/k8s
EXPOSE 8765
CMD ["python", "-m", "vrag.demo", "--docs", "/app/data/corpus/k8s/content/en/docs", "--llm-base-url", "http://llm:8000/v1", \
     "--llm-model", "Qwen/Qwen3-4B-Instruct-2507", "--asr", "parakeet", "--tts", "kokoro", "--device", "cuda:0", \
     "--host", "0.0.0.0", "--port", "8765"]
