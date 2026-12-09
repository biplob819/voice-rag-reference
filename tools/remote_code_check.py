"""Check that the pinned Nemotron embed and rerank remote code loads and runs under the installed libraries (D-15).

    uv venv -q --python 3.11 /tmp/rcvenv
    uv pip install -q --python /tmp/rcvenv/bin/python -c notebooks/kaggle/venv-cuda13.txt \
        torch transformers sentence-transformers huggingface-hub numpy safetensors
    HF_HUB_OFFLINE=0 /tmp/rcvenv/bin/python tools/remote_code_check.py --work /tmp/rc

It fetches only the small files of each model repo at the commit in vrag.backends.MODEL_REVISIONS (code, configs,
tokenizer; never an LFS file, so no weights), shrinks each config to two layers, writes random weights for that tiny
copy, and then runs the real NemotronEmbedder, NumpyStore-equivalent search and NemotronReranker on it in float16 on
CPU. A pass means the remote code imports and runs with these library versions; the numbers mean nothing.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vrag import backends
from vrag.retrieve import InMemoryStore

TINY = {"hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 2, "head_dim": 16}


def fetch(model: str, revision: str, dest: Path) -> list[str]:
    """The model repo's non-LFS files at `revision` into `dest`; returns their paths."""
    with urllib.request.urlopen(f"https://huggingface.co/api/models/{model}/tree/{revision}?recursive=1", timeout=60) as r:
        tree = json.load(r)
    got = []
    for f in tree:
        if f.get("type") == "directory" or f.get("lfs") or f["path"].endswith((".safetensors", ".bin", ".pt")):
            continue
        out = dest / f["path"]
        out.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f"https://huggingface.co/{model}/resolve/{revision}/{f['path']}", timeout=120) as r:
            out.write_bytes(r.read())
        got.append(f["path"])
    return got


def tiny_copy(src: Path, dest: Path, kind: str) -> str:
    from safetensors.torch import save_model
    from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification

    shutil.rmtree(dest, ignore_errors=True)
    shutil.copytree(src, dest)
    cfg = json.loads((dest / "config.json").read_text())
    cfg.update(TINY)
    (dest / "config.json").write_text(json.dumps(cfg, indent=1))
    conf = AutoConfig.from_pretrained(dest, trust_remote_code=True)
    cls = AutoModel if kind == "embed" else AutoModelForSequenceClassification
    model = cls.from_config(conf, trust_remote_code=True)
    save_model(model, str(dest / "model.safetensors"))  # random weights for the tiny copy only
    return type(model).__name__


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, required=True, help="scratch folder (outside the repo)")
    args = ap.parse_args(argv)
    import sentence_transformers
    import torch
    import transformers

    rec: dict = {"transformers": transformers.__version__, "sentence_transformers": sentence_transformers.__version__,
                 "torch": torch.__version__}
    for kind, model in (("embed", backends.EMBED_MODEL), ("rerank", backends.RERANK_MODEL)):
        rev = backends.MODEL_REVISIONS[model]
        src = args.work / f"{kind}-files"
        rec[f"{kind}_files"] = fetch(model, rev, src)
        rec[f"{kind}_class"] = tiny_copy(src, args.work / f"{kind}-tiny", kind)
    emb = backends.NemotronEmbedder(str(args.work / "embed-tiny"), device="cpu", dtype="float16")
    docs = emb.embed_documents(backends.PROBE_TEXTS)
    q = emb.embed_query(backends.PROBE_QUERY)
    store = InMemoryStore()
    store.add([f"p{i}" for i in range(len(docs))], docs)
    hits = store.search(q, len(docs))
    rr = backends.NemotronReranker(str(args.work / "rerank-tiny"), device="cpu", dtype="float16")
    scores = rr.rerank(backends.PROBE_QUERY, backends.PROBE_TEXTS)
    rec.update(embed_precision=emb.precision, rerank_precision=rr.precision, dim=len(q), hits=len(hits),
               rerank_scores=len(scores), finite=backends.finite([*docs, q, scores]))
    print(json.dumps(rec, indent=1))
    return 0 if rec["finite"] and len(hits) == len(docs) == len(scores) else 1


if __name__ == "__main__":
    sys.exit(main())
