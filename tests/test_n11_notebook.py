"""N1.1 Kaggle notebook: drafted for the measured run on open weights (D-3), not run, LLM left to the owner."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "kaggle" / "n11_text_rag_baseline.ipynb"


def test_kaggle_notebook_is_drafted_for_open_weights():
    nb = json.loads(NB.read_text())
    assert nb["nbformat"] == 4
    assert nb["metadata"]["kaggle"]["accelerator"] == "nvidiaTeslaT4"
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert code and all(not c.get("outputs") and c.get("execution_count") is None for c in code), "never run"
    src = "\n".join("".join(c["source"]) for c in nb["cells"])
    for needed in ("nvidia/llama-nemotron-embed-1b-v2", "nvidia/llama-nemotron-rerank-1b-v2", "python -m vrag.corpus snapshot",
                   "--backend local", "--no-enable-prefix-caching", "docs/prereg.md", 'LLM_MODEL = ""',
                   "assert LLM_MODEL", "--seed"):
        assert needed in src, needed
    for banned in ("integrate.api.nvidia.com", "NVIDIA_API_KEY", "--backend hosted", "nvcr.io"):
        assert banned not in src, f"{banned}: the measured run uses open weights only (D-3)"
