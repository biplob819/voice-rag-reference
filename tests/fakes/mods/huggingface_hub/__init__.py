"""Stand-in for huggingface_hub in tests: hf_hub_download records the repo, file, type and revision asked for.

With FAKE_HF_FILES set, a file at $FAKE_HF_FILES/<repo_id with / as -->/<filename> is returned as it is (the N2.1
datasets and the Piper voice, made by tests/n21_fakes.py); any other file is an empty JSON object written to a temporary
folder. FAKE_HF_FAIL=<repo_id> fails every download from that repo, as a network or gated-repo error would.
"""
import os
import tempfile

import fakecalls

__version__ = "2.6.0+fake"


def hf_hub_download(repo_id, filename, revision=None, repo_type=None, **kwargs):
    fakecalls.log(kind="hf_hub_download", repo_id=repo_id, filename=filename, revision=revision, repo_type=repo_type)
    if os.environ.get("FAKE_HF_FAIL") == repo_id:
        raise OSError(f"401 Client Error: Repository Not Found for url: https://huggingface.co/{repo_id}")
    served = os.environ.get("FAKE_HF_FILES")
    if served:
        path = os.path.join(served, repo_id.replace("/", "--"), filename)
        if os.path.isfile(path):
            return path
    path = os.path.join(tempfile.gettempdir(), "vrag-fake-hf", repo_id.replace("/", "--"), revision or "none", filename)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("{}")
    return path
