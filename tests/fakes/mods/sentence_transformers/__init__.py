"""Stand-in for sentence-transformers in tests: hashed bag-of-words vectors (vrag's own fake), no model.

FAKE_FP16=nan-embed puts a NaN into every float16 output, so the T4 precision guard must fall back to float32.
FAKE_CUDA_CLASH=1 fails the load as a torch built for the wrong CUDA would on the T4.
"""
import math
import os

import fakecalls

from vrag.retrieve import HashingEmbedder

__version__ = "6.3.0+fake"
_H = HashingEmbedder()


class _Row(list):
    def tolist(self):
        return list(self)


class _Rows(list):
    def astype(self, _dtype):
        return self

    def tolist(self):
        return [list(r) for r in self]


class SentenceTransformer:
    def __init__(self, model, trust_remote_code=False, device=None, model_kwargs=None, revision=None, **kwargs):
        self.model, self.dtype = model, (model_kwargs or {}).get("torch_dtype")
        self.max_seq_length = None
        fakecalls.log(kind="SentenceTransformer", model=model, revision=revision, dtype=self.dtype,
                      trust_remote_code=trust_remote_code, device=device, hf_token=bool(os.environ.get("HF_TOKEN")))
        if os.environ.get("FAKE_CUDA_CLASH") == "1":
            raise RuntimeError("CUDA error: no kernel image is available for execution on the device")

    def _encode(self, texts):
        rows = _Rows(_Row(v) for v in _H.embed_documents(list(texts)))
        if self.dtype == "float16" and os.environ.get("FAKE_FP16") == "nan-embed":
            rows[0][0] = math.nan
        return rows

    def encode_document(self, texts, **kwargs):
        return self._encode(texts)

    def encode_query(self, texts, **kwargs):
        return self._encode(texts)
