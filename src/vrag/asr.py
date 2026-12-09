"""Speech in: the Transcriber interface, a deterministic fake, the open-weight Parakeet backend, and WER (N2.1).

Parakeet (D-17): nvidia/parakeet-tdt-0.6b-v3 (CC-BY-4.0) through transformers' ParakeetForTDT, which transformers
5.22.2 (the N1.1 venv's) ships, so no NeMo is needed. It is loaded at a pinned commit, in float32 (the T4 has no
bfloat16, and 0.6B parameters in float32 fit next to embed and rerank on GPU 0). Nothing heavy is imported at module
level: torch, transformers, librosa and numpy load inside the constructor and the call.

Batch mode: the whole question is transcribed once the speaker stops (Tech Spec risk; streaming ASR is N3.1).

WER (D-18): both sides go through `normalise`, then a word-level Levenshtein alignment counts substitutions, deletions
and insertions. The corpus WER is total errors over total reference words; the mean of per-question WERs is reported
next to it.
"""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Sequence
from typing import Protocol

from vrag.audio import Audio, decode_text_audio

ASR_MODEL = "nvidia/parakeet-tdt-0.6b-v3"
# "sha" of https://huggingface.co/api/models/nvidia/parakeet-tdt-0.6b-v3, read on 2026-12-09 (DATA_CARD, D-17).
ASR_REVISION = "541d1f99c6b0c3cd0b11a95167540bb8edefd82b"
ASR_LICENCE = "CC-BY-4.0"
ASR_SAMPLE_RATE = 16000


class ASRError(RuntimeError):
    """The ASR backend failed on an utterance (a load, CUDA or decode error): an infrastructure failure, not a result."""


class Transcriber(Protocol):
    name: str
    revision: str | None
    precision: str | None

    def transcribe(self, audio: Audio) -> str: ...


class FakeASR:
    """Hears vrag's simulated speech exactly; `substitutions` (word -> word, case-insensitive) make word errors."""

    name = "fake-asr"
    revision = None
    precision = None

    def __init__(self, substitutions: dict[str, str] | None = None):
        self.substitutions = {k.lower(): v for k, v in (substitutions or {}).items()}

    def transcribe(self, audio: Audio) -> str:
        text = decode_text_audio(audio)
        if text is None:
            raise ASRError("the fake ASR hears only simulated speech (vrag.audio.encode_text_audio)")
        if not self.substitutions:
            return text
        return " ".join(self.substitutions.get(w.lower(), w) for w in text.split(" "))


def _pinned(revision) -> str:
    from vrag.backends import pinned

    return pinned(revision)


class ParakeetASR:
    """nvidia/parakeet-tdt-0.6b-v3 via transformers (AutoModelForTDT, AutoProcessor), at a pinned commit."""

    def __init__(self, model: str = ASR_MODEL, revision: str = ASR_REVISION, device: str = "cuda",
                 dtype: str = "float32"):
        self.revision = _pinned(revision)
        import torch
        from transformers import AutoModelForTDT, AutoProcessor

        self.name, self.device, self.precision = model, device, dtype
        self._torch = torch
        self._processor = AutoProcessor.from_pretrained(model, revision=self.revision)
        self._dtype = getattr(torch, dtype)
        self._model = AutoModelForTDT.from_pretrained(model, revision=self.revision, dtype=self._dtype).to(device).eval()

    def _waveform(self, audio: Audio):
        samples = audio.floats()
        if audio.sample_rate != ASR_SAMPLE_RATE:
            import librosa

            samples = librosa.resample(_array(samples), orig_sr=audio.sample_rate, target_sr=ASR_SAMPLE_RATE)
        return _array(samples)

    def transcribe(self, audio: Audio) -> str:
        try:
            inputs = self._processor(self._waveform(audio), sampling_rate=ASR_SAMPLE_RATE, return_tensors="pt")
            inputs = inputs.to(self.device, dtype=self._dtype)
            with self._torch.inference_mode():
                out = self._model.generate(**inputs, return_dict_in_generate=True)
            text = self._processor.decode(out.sequences, skip_special_tokens=True)
        except Exception as exc:
            raise ASRError(f"{type(exc).__name__}: {exc}") from exc
        if isinstance(text, (list, tuple)):
            text = text[0] if text else ""
        return str(text).strip()


def _array(samples):
    """A float32 numpy array when numpy is there (the real stack); the plain list otherwise (the test stand-ins)."""
    try:
        import numpy as np
    except ImportError:
        return list(samples)
    return np.asarray(samples, dtype=np.float32)


# ---------- WER (D-18) ----------

_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
_TENS = ["_", "_", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_SCALES = ((10**12, "trillion"), (10**9, "billion"), (10**6, "million"), (1000, "thousand"))


def number_words(n: int) -> str:
    """A non-negative integer in English words, without "and" or hyphens: 27017 -> "twenty seven thousand seventeen"."""
    if n < 0:
        return "minus " + number_words(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else " " + _ONES[n % 10])
    if n < 1000:
        return _ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + number_words(n % 100))
    for size, word in _SCALES:
        if n >= size:
            head, rest = divmod(n, size)
            return number_words(head) + " " + word + ("" if rest == 0 else " " + number_words(rest))
    raise AssertionError(n)


_CAMEL = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z]{2,})")
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}\b)")
_DECIMAL = re.compile(r"(\d+)\.(\d+)")
_LETTER_DIGIT = re.compile(r"(?<=[a-z])(?=\d)|(?<=\d)(?=[a-z])")
_SPLIT_PUNCT = re.compile(r"[-/_.:;,!?()\[\]{}\"`*#|=+<>~@&%$^\\]")
_EDGE_APOS = re.compile(r"(?<![a-z0-9])'|'(?![a-z0-9])")


def normalise(text: str) -> list[str]:
    """The words WER compares: camelCase split, lower case, thousands commas and decimal points read out, letters and
    digits split, punctuation and hyphens to spaces, digits written as words. An apostrophe inside a word stays."""
    t = unicodedata.normalize("NFKC", text).replace("’", "'")
    t = _CAMEL.sub(" ", t).lower()
    t = _THOUSANDS.sub("", t)
    t = _DECIMAL.sub(lambda m: f"{m.group(1)} point " + " ".join(m.group(2)), t)
    t = _LETTER_DIGIT.sub(" ", t)
    t = _SPLIT_PUNCT.sub(" ", t)
    t = _EDGE_APOS.sub(" ", t)
    words = []
    for w in t.split():
        words.extend(number_words(int(w)).split() if w.isdigit() else [w])
    return words


def align(ref: Sequence[str], hyp: Sequence[str]) -> dict:
    """Minimum-edit alignment of two word lists: {"sub", "dele", "ins", "ref_words"}. Ties prefer a substitution,
    then a deletion, so the counts are deterministic."""
    n, m = len(ref), len(hyp)
    # cost[i][j] = (edits, sub, dele, ins) for ref[:i] against hyp[:j]
    prev = [(j, 0, 0, j) for j in range(m + 1)]
    for i in range(1, n + 1):
        cur = [(i, 0, i, 0)] + [None] * m
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                cur[j] = prev[j - 1]
                continue
            s, d, ins = prev[j - 1], prev[j], cur[j - 1]
            cur[j] = min(((s[0] + 1, s[1] + 1, s[2], s[3]), 0), ((d[0] + 1, d[1], d[2] + 1, d[3]), 1),
                         ((ins[0] + 1, ins[1], ins[2], ins[3] + 1), 2))[0]
        prev = cur
    _, sub, dele, ins = prev[m]
    return {"sub": sub, "dele": dele, "ins": ins, "ref_words": n}


def word_errors(reference: str, hypothesis: str) -> dict:
    counts = align(normalise(reference), normalise(hypothesis))
    counts["errors"] = counts["sub"] + counts["dele"] + counts["ins"]
    return counts


def wer(reference: str, hypothesis: str) -> float:
    c = word_errors(reference, hypothesis)
    if not c["ref_words"]:
        raise ValueError("the reference has no words, so WER is undefined")
    return c["errors"] / c["ref_words"]


def corpus_wer(pairs: Iterable[tuple[str, str]]) -> dict:
    """Total word errors over total reference words, with the counts, and the mean of per-utterance WERs."""
    per = [word_errors(r, h) for r, h in pairs]
    if not per or any(not c["ref_words"] for c in per):
        raise ValueError("every reference needs words")
    total = {k: sum(c[k] for c in per) for k in ("sub", "dele", "ins", "errors", "ref_words")}
    return {**total, "wer": total["errors"] / total["ref_words"],
            "wer_mean": sum(c["errors"] / c["ref_words"] for c in per) / len(per), "n": len(per)}
