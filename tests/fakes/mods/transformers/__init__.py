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


# ---------- N2.1: Parakeet TDT (ASR) ----------
# The fake model "hears" vrag's simulated text audio (vrag.audio.encode_text_audio) and writes its text, so the real
# vrag.asr.ParakeetASR class runs end to end on CPU. FAKE_ASR_FAIL=load fails the load; FAKE_ASR_FAIL=run fails every
# transcription, as a CUDA error would; FAKE_ASR_FAIL=eval fails every transcription of a voice run only (not the smoke),
# and FAKE_ASR_FAIL=wer every transcription of a WER set (`voice_eval wer-set`, D-22).
# FAKE_ASR_SLOW=<seconds> makes every transcription of a WER set take that long, so a step budget can kill it mid-set.


class _Features(dict):
    def to(self, *args, **kwargs):
        return self


class _FeatureExtractor:
    sampling_rate = 16000


class _ParakeetProcessor:
    feature_extractor = _FeatureExtractor()

    def __call__(self, audio, sampling_rate=None, **kwargs):
        if sampling_rate != 16000:
            raise ValueError(f"the fake processor wants 16 kHz audio, got {sampling_rate}")
        return _Features(input_features=list(audio))

    def decode(self, sequences, skip_special_tokens=False, **kwargs):
        return list(sequences)


class AutoProcessor:
    @staticmethod
    def from_pretrained(model, revision=None, **kwargs):
        fakecalls.log(kind="AutoProcessor", model=model, revision=revision)
        return _ParakeetProcessor()


class _TDT:
    def __init__(self, dtype):
        self.dtype = dtype

    def to(self, device):
        return self

    def eval(self):
        return self

    def generate(self, input_features=None, **kwargs):
        import sys

        mode = os.environ.get("FAKE_ASR_FAIL")
        if mode == "run" or (mode == "eval" and sys.argv[1:2] == ["run"]) or (mode == "wer" and sys.argv[1:2] == ["wer-set"]):
            raise RuntimeError("CUDA error: an illegal memory access was encountered")
        if os.environ.get("FAKE_ASR_SLOW") and sys.argv[1:2] == ["wer-set"]:
            import time

            time.sleep(float(os.environ["FAKE_ASR_SLOW"]))
        from vrag.audio import Audio, decode_text_audio

        text = decode_text_audio(Audio.from_floats(input_features, 16000)) or ""
        return SimpleNamespace(sequences=[text])


class AutoModelForTDT:
    @staticmethod
    def from_pretrained(model, revision=None, dtype=None, **kwargs):
        fakecalls.log(kind="AutoModelForTDT", model=model, revision=revision, dtype=dtype)
        if os.environ.get("FAKE_ASR_FAIL") == "load":
            raise RuntimeError("Unrecognized configuration class ParakeetTDTConfig")
        return _TDT(dtype)
