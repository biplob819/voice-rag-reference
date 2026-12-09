#!/bin/sh
# Rebuild notebooks/kaggle/venv-cuda13.txt, the lock the N1.1 notebook installs its venv against on a CUDA 13 driver
# (pre-run review 2, D-15). The Kaggle venv is Python 3.11 on x86_64 Linux; vllm 0.34.0 comes from PyPI (its CUDA 13
# build, with torch 2.14.0+cu130), as in inference-bench's Kaggle sessions. Resolves only; downloads no model weights.
#
#     sh tools/lock_kaggle_venv.sh            # online, or with UV_OFFLINE=1 from uv's cache
set -eu
cd "$(dirname "$0")/.."
in=$(mktemp)
trap 'rm -f "$in"' EXIT
# The gpu extra of pyproject.toml, with the vLLM the notebook installs on CUDA 13.
printf '%s\n' "vllm==0.34.0" "numpy>=1.26" "sentence-transformers>=5,<7" "transformers>=4.51,<6" > "$in"
uv pip compile "$in" --python-version 3.11 --python-platform x86_64-manylinux_2_28 --no-header --no-annotate \
    --quiet -o notebooks/kaggle/venv-cuda13.txt.new
{
    echo "# The N1.1 Kaggle venv on a CUDA 13 driver: every package pinned (pre-run review 2, D-15)."
    echo "# Made by tools/lock_kaggle_venv.sh (uv pip compile, Python 3.11, x86_64-manylinux_2_28) from vllm==0.34.0 and"
    echo "# the gpu extra of pyproject.toml. The notebook installs with -c this file; the run's pip freeze is in its zip."
    cat notebooks/kaggle/venv-cuda13.txt.new
} > notebooks/kaggle/venv-cuda13.txt
rm -f notebooks/kaggle/venv-cuda13.txt.new
grep -E '^(vllm|torch|transformers|sentence-transformers|huggingface-hub)==' notebooks/kaggle/venv-cuda13.txt
