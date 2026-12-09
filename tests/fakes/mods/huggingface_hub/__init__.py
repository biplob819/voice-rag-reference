"""Stand-in for huggingface_hub in tests: hf_hub_download writes an empty file and records the revision asked for."""
import os
import tempfile

import fakecalls

__version__ = "2.6.0+fake"


def hf_hub_download(repo_id, filename, revision=None, **kwargs):
    fakecalls.log(kind="hf_hub_download", repo_id=repo_id, filename=filename, revision=revision)
    path = os.path.join(tempfile.gettempdir(), "vrag-fake-hf", repo_id.replace("/", "--"), revision or "none", filename)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("{}")
    return path
