"""Open-weight backends from DATA_CARD (D-3): run directly with transformers / sentence-transformers.

Nothing heavy is imported at module level: torch, transformers, sentence-transformers and numpy load
inside the constructors, so CI (no `gpu` extra) never needs them. Install with `uv sync --extra gpu`
or use the libraries Kaggle ships (see notebooks/kaggle/n11_text_rag_baseline.ipynb).

T4 note: the T4 (Turing) has no bfloat16, so the models load in float16 by default. NVIDIA lists Ampere and
newer as tested, so each model checks itself at load (D-9): it runs a few probe inputs in float16 and in
float32, and falls back to float32 if float16 gives NaN or Inf, or disagrees with float32 (embeddings: minimum
cosine under EMBED_MIN_COSINE; rerank scores: Pearson under RERANK_MIN_PEARSON or a different top passage).
The outcome is kept in `.precision` and written to config.json.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence

EMBED_MODEL = "nvidia/llama-nemotron-embed-1b-v2"
RERANK_MODEL = "nvidia/llama-nemotron-rerank-1b-v2"


EMBED_MIN_COSINE = 0.99
RERANK_MIN_PEARSON = 0.98
PROBE_TEXTS = [
    "Kubernetes Secrets are, by default, stored unencrypted in the API server's underlying data store (etcd).",
    "The kubelet restarts containers according to the Pod's restartPolicy; the default value is Always.",
    "kubectl drain safely evicts all of your pods from a node before you perform maintenance on the node.",
    "A NodePort Service allocates a port from the range 30000-32767 on every node.",
]
PROBE_QUERY = "Where are Secrets stored and are they encrypted?"


def finite(rows) -> bool:
    flat = [x for r in rows for x in (r if isinstance(r, (list, tuple)) else [r])]
    return all(math.isfinite(x) for x in flat)


def min_cosine(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> float:
    def cos(u, v):
        nu, nv = math.sqrt(sum(x * x for x in u)), math.sqrt(sum(x * x for x in v))
        return sum(x * y for x, y in zip(u, v, strict=True)) / (nu * nv) if nu and nv else 0.0
    return min(cos(u, v) for u, v in zip(a, b, strict=True))


def pearson(a: Sequence[float], b: Sequence[float]) -> float:
    n = len(a)
    ma, mb = sum(a) / n, sum(b) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(a, b, strict=True))
    va, vb = sum((x - ma) ** 2 for x in a), sum((y - mb) ** 2 for y in b)
    return cov / math.sqrt(va * vb) if va and vb else 0.0


def embed_agreement(low, ref) -> float:
    return min_cosine(low, ref)


def rerank_agreement(low, ref) -> float:
    same_top = max(range(len(low)), key=low.__getitem__) == max(range(len(ref)), key=ref.__getitem__)
    return pearson(low, ref) if same_top else 0.0


def pick_precision(load: Callable[[str], object], run: Callable[[object], list], requested: str,
                   agreement: Callable[[list, list], float], minimum: float,
                   release: Callable[[object], None] = lambda m: None) -> tuple[object, dict]:
    """Load in `requested`; for a half-precision request also load float32 and compare on the probes.
    Returns (model, report); the model is the float32 one if half precision gave NaN/Inf or disagreed."""
    model = load(requested)
    out = run(model)
    report = {"requested": requested, "used": requested, "finite": finite(out), "agreement": None,
              "minimum": minimum, "fallback": False}
    if requested == "float32":
        return model, report
    ref_model = load("float32")
    ref = run(ref_model)
    report["agreement"] = round(agreement(out, ref), 6) if report["finite"] else None
    if report["finite"] and report["agreement"] >= minimum:
        release(ref_model)
        return model, report
    release(model)
    report.update(used="float32", fallback=True)
    return ref_model, report


def _release(model) -> None:
    import torch

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _dtype(name: str):
    import torch

    return getattr(torch, name)


class NemotronEmbedder:
    """llama-nemotron-embed-1b-v2 via sentence-transformers (encode_query / encode_document add the
    'query:' / 'passage:' prefixes the model card uses). Embeddings are L2-normalised."""

    def __init__(self, model: str = EMBED_MODEL, device: str = "cuda", dtype: str = "float16",
                 batch_size: int = 16, max_length: int = 1024):
        from sentence_transformers import SentenceTransformer

        self.name = model
        self.batch_size = batch_size

        def load(name: str):
            m = SentenceTransformer(model, trust_remote_code=True, device=device,
                                    model_kwargs={"torch_dtype": _dtype(name)})
            m.max_seq_length = max_length
            return m

        def run(m) -> list:
            return m.encode_document(PROBE_TEXTS, normalize_embeddings=True, convert_to_numpy=True,
                                     show_progress_bar=False).astype("float64").tolist()

        self._model, self.precision = pick_precision(load, run, dtype, embed_agreement, EMBED_MIN_COSINE, _release)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        out = self._model.encode_document(list(texts), batch_size=self.batch_size, normalize_embeddings=True,
                                          convert_to_numpy=True, show_progress_bar=False)
        return out.tolist()

    def embed_query(self, text: str) -> list[float]:
        out = self._model.encode_query([text], normalize_embeddings=True, convert_to_numpy=True,
                                       show_progress_bar=False)
        return out[0].tolist()


class NemotronReranker:
    """llama-nemotron-rerank-1b-v2 via transformers, with the model card's prompt template; one logit per pair."""

    def __init__(self, model: str = RERANK_MODEL, device: str = "cuda", dtype: str = "float16",
                 batch_size: int = 8, max_length: int = 1024):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.name = model
        self._torch = torch
        self.device, self.batch_size, self.max_length = device, batch_size, max_length
        self._tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True, padding_side="left")
        if self._tok.pad_token is None:
            self._tok.pad_token = self._tok.eos_token

        def load(name: str):
            m = AutoModelForSequenceClassification.from_pretrained(
                model, trust_remote_code=True, torch_dtype=_dtype(name)).eval()
            if m.config.pad_token_id is None:
                m.config.pad_token_id = self._tok.eos_token_id
            return m.to(device)

        def run(m) -> list:
            return self._scores(m, PROBE_QUERY, PROBE_TEXTS)

        self._model, self.precision = pick_precision(load, run, dtype, rerank_agreement, RERANK_MIN_PEARSON,
                                                     _release)

    @staticmethod
    def prompt(query: str, passage: str) -> str:
        return f"question:{query} \n \n passage:{passage}"

    def _scores(self, model, query: str, texts: Sequence[str]) -> list[float]:
        scores: list[float] = []
        for i in range(0, len(texts), self.batch_size):
            batch = [self.prompt(query, t) for t in texts[i:i + self.batch_size]]
            enc = self._tok(batch, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt")
            enc = {k: v.to(self.device) for k, v in enc.items()}
            with self._torch.inference_mode():
                scores.extend(model(**enc).logits.view(-1).float().cpu().tolist())
        return scores

    def rerank(self, query: str, texts: Sequence[str]) -> list[float]:
        return self._scores(self._model, query, texts)


class NumpyStore:
    """Exact inner-product search over L2-normalised vectors with numpy."""

    def __init__(self):
        import numpy as np

        self._np = np
        self._ids: list[str] = []
        self._mat = None

    def __len__(self) -> int:
        return len(self._ids)

    def add(self, ids: Sequence[str], vectors: Sequence[Sequence[float]]) -> None:
        np = self._np
        v = np.asarray(vectors, dtype=np.float32)
        v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
        self._mat = v if self._mat is None else np.vstack([self._mat, v])
        self._ids.extend(ids)

    def search(self, vector: Sequence[float], k: int) -> list[tuple[str, float]]:
        np = self._np
        q = np.asarray(vector, dtype=np.float32)
        q /= max(float(np.linalg.norm(q)), 1e-12)
        scores = self._mat @ q
        order = np.lexsort((np.arange(len(scores)), -scores))[:k]  # score desc, then insertion order
        return [(self._ids[i], float(scores[i])) for i in order]
