#!/bin/sh
# Rebuild notebooks/kaggle/venv-n21-cuda13.txt, the lock the N2.1 notebook installs its venv against on a CUDA 13 driver
# (D-17). It is the N1.1 lock (notebooks/kaggle/venv-cuda13.txt) plus the speech packages, resolved with the N1.1 lock as
# constraints, so every N1.1 pin keeps its version (tests/test_n21_notebook.py checks it). Since D-22 it also takes the
# lock it replaces as constraints, so adding piper-tts and pyarrow moves no earlier N2.1 pin (D-23). Python 3.11 on
# x86_64 Linux, as on Kaggle. Resolves only; downloads no model weights.
#
#     sh tools/lock_kaggle_venv_n21.sh            # online, or with UV_OFFLINE=1 from uv's cache
set -eu
cd "$(dirname "$0")/.."
in=$(mktemp)
trap 'rm -f "$in"' EXIT
# The N1.1 inputs, then the speech packages the notebook installs (its SPEECH_PACKAGES, in the same order).
printf '%s\n' "vllm==0.34.0" "numpy>=1.26" "sentence-transformers>=5,<7" "transformers>=4.51,<6" \
    "librosa>=0.10" \
    "soundfile>=0.12" \
    "kokoro==0.9.4" \
    "misaki[en]==0.9.4" \
    "en-core-web-sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl" \
    "piper-tts==1.9.0" \
    "pyarrow>=15" \
    > "$in"
uv pip compile "$in" -c notebooks/kaggle/venv-cuda13.txt -c notebooks/kaggle/venv-n21-cuda13.txt --python-version 3.11 --python-platform x86_64-manylinux_2_28 \
    --no-header --no-annotate --quiet -o notebooks/kaggle/venv-n21-cuda13.txt.new
{
    echo "# The N2.1 Kaggle venv on a CUDA 13 driver: every package pinned (D-17). The N1.1 lock (venv-cuda13.txt) plus"
    echo "# kokoro 0.9.4, misaki[en] 0.9.4, librosa, soundfile, the spaCy English model, piper-tts 1.9.0 and pyarrow (D-22),"
    echo "# resolved with the N1.1 lock and the previous N2.1 lock as constraints. Made by tools/lock_kaggle_venv_n21.sh (uv pip compile, Python 3.11, x86_64-manylinux_2_28)."
    echo "# The notebook installs with -c this file; the run's pip freeze is in its zip."
    cat notebooks/kaggle/venv-n21-cuda13.txt.new
} > notebooks/kaggle/venv-n21-cuda13.txt
rm -f notebooks/kaggle/venv-n21-cuda13.txt.new
grep -E '^(vllm|torch|transformers|kokoro|misaki|librosa|soundfile|spacy|en-core-web-sm|piper-tts|pyarrow|onnxruntime)( @ |==)' notebooks/kaggle/venv-n21-cuda13.txt
