"""Stand-in for transformers in tests: a reranker that scores word overlap (vrag's own fake), no model.

FAKE_FP16=nan-rerank puts a NaN into every float16 score, so the T4 precision guard must fall back to float32.
"""
import math
import os
from types import SimpleNamespace

import fakecalls
from torch import Tensor

from vrag.retrieve import OverlapReranker

__version__ = "5.22.2+fake"
_SPLIT = " \n \n passage:"


class _Tokenizer:
    pad_token = None
    eos_token = "</s>"
    eos_token_id = 2

    def __call__(self, batch, **kwargs):
        return {"input_ids": Tensor(batch)}


class AutoTokenizer:
    @staticmethod
    def from_pretrained(model, revision=None, trust_remote_code=False, **kwargs):
        fakecalls.log(kind="AutoTokenizer", model=model, revision=revision, trust_remote_code=trust_remote_code)
        return _Tokenizer()


class _Model:
    def __init__(self, dtype):
        self.dtype = dtype
        self.config = SimpleNamespace(pad_token_id=None)

    def eval(self):
        return self

    def to(self, device):
        return self

    def __call__(self, input_ids=None, **kwargs):
        scores = []
        for prompt in input_ids.data:
            query, _, passage = prompt.partition(_SPLIT)
            scores.append(OverlapReranker().rerank(query.removeprefix("question:"), [passage])[0])
        if self.dtype == "float16" and os.environ.get("FAKE_FP16") == "nan-rerank":
            scores[0] = math.nan
        return SimpleNamespace(logits=Tensor(scores))


class AutoModelForSequenceClassification:
    @staticmethod
    def from_pretrained(model, revision=None, trust_remote_code=False, torch_dtype=None, **kwargs):
        fakecalls.log(kind="AutoModelForSequenceClassification", model=model, revision=revision, dtype=torch_dtype,
                      trust_remote_code=trust_remote_code)
        return _Model(torch_dtype)
