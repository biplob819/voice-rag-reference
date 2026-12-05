"""Open-weight backends from DATA_CARD (D-3): run directly with transformers / sentence-transformers.

Nothing heavy is imported at module level: torch, transformers, sentence-transformers and numpy load
inside the constructors, so CI (no `gpu` extra) never needs them. Install with `uv sync --extra gpu`
or use the libraries Kaggle ships (see notebooks/kaggle/n11_text_rag_baseline.ipynb).

T4 note: the T4 (Turing) has no bfloat16, so the models load in float16 by default. NVIDIA lists Ampere and
newer as tested; fp16 on Turing is checked in the pre-run review (L-9) before the measured run.
"""
from __future__ import annotations

from collections.abc import Sequence

EMBED_MODEL = "nvidia/llama-nemotron-embed-1b-v2"
RERANK_MODEL = "nvidia/llama-nemotron-rerank-1b-v2"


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
        self._model = SentenceTransformer(model, trust_remote_code=True, device=device,
                                          model_kwargs={"torch_dtype": _dtype(dtype)})
        self._model.max_seq_length = max_length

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
        self._model = AutoModelForSequenceClassification.from_pretrained(
            model, trust_remote_code=True, torch_dtype=_dtype(dtype)).eval()
        if self._model.config.pad_token_id is None:
            self._model.config.pad_token_id = self._tok.eos_token_id
        self._model = self._model.to(device)

    @staticmethod
    def prompt(query: str, passage: str) -> str:
        return f"question:{query} \n \n passage:{passage}"

    def rerank(self, query: str, texts: Sequence[str]) -> list[float]:
        scores: list[float] = []
        for i in range(0, len(texts), self.batch_size):
            batch = [self.prompt(query, t) for t in texts[i:i + self.batch_size]]
            enc = self._tok(batch, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt")
            enc = {k: v.to(self.device) for k, v in enc.items()}
            with self._torch.inference_mode():
                scores.extend(self._model(**enc).logits.view(-1).float().cpu().tolist())
        return scores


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
