"""Speech out: the Synthesizer interface (streams audio chunks), a deterministic fake, and the open-weight Kokoro
backend (N2.1).

Kokoro (D-17): hexgrad/Kokoro-82M (Apache-2.0) through the kokoro 0.9.4 package, with misaki for English G2P. Every
file is fetched with hf_hub_download at the pinned commit (config.json, kokoro-v1_0.pth, the voice pack), and the
model and pipeline are built from those local files, so nothing loads from a moving branch. The voice is af_heart
(American English). float32 on the T4. Nothing heavy is imported at module level.

`stream` yields one chunk per sentence as soon as it is synthesised, so the loop can time the first audio (ttfa_ms).
"""
from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Protocol

from vrag.audio import Audio, AudioError, encode_text_audio

TTS_MODEL = "hexgrad/Kokoro-82M"
# "sha" of https://huggingface.co/api/models/hexgrad/Kokoro-82M, read on 2026-12-09 (DATA_CARD, D-17).
TTS_REVISION = "f3ff3571791e39611d31c381e3a41a3af07b4987"
TTS_LICENCE = "Apache-2.0"
TTS_VOICE = "af_heart"
TTS_LANG = "a"  # kokoro's code for American English
TTS_SAMPLE_RATE = 24000
TTS_WEIGHTS = "kokoro-v1_0.pth"
SENTENCE_SPLIT = r"(?<=[.!?])\s+"
_LABELS = re.compile(r"\s*\[P\d+\]")
_SPACE_PUNCT = re.compile(r"\s+([.,;:!?])")


class TTSError(RuntimeError):
    """The TTS backend failed on a text: an infrastructure failure, not a result."""


class Synthesizer(Protocol):
    name: str
    revision: str | None
    voice: str | None
    sample_rate: int

    def stream(self, text: str) -> Iterator[Audio]: ...


def speakable(answer: str) -> str:
    """The answer as it is spoken: without its [P1] citation labels (they are shown on screen, not read out)."""
    text = _LABELS.sub("", answer)
    text = _SPACE_PUNCT.sub(r"\1", text)
    return " ".join(text.split())


def sentences(text: str) -> list[str]:
    return [s for s in re.split(SENTENCE_SPLIT, text.strip()) if s.strip()]


class FakeTTS:
    """Says each sentence as vrag's simulated speech, one chunk per sentence. Labelled simulated wherever it is used."""

    name = "fake-tts"
    revision = None
    voice = None
    precision = None

    def __init__(self, sample_rate: int = 16000):
        self.sample_rate = sample_rate

    def stream(self, text: str) -> Iterator[Audio]:
        for s in sentences(text):
            yield encode_text_audio(s, self.sample_rate)


class KokoroTTS:
    """hexgrad/Kokoro-82M via kokoro's KModel and KPipeline, built from files fetched at the pinned commit."""

    sample_rate = TTS_SAMPLE_RATE

    def __init__(self, model: str = TTS_MODEL, revision: str = TTS_REVISION, voice: str = TTS_VOICE,
                 device: str = "cuda", lang_code: str = TTS_LANG):
        from vrag.backends import pinned

        self.revision = pinned(revision)
        from huggingface_hub import hf_hub_download
        from kokoro import KModel, KPipeline

        self.name, self.voice, self.precision = model, voice, "float32"
        config = hf_hub_download(repo_id=model, filename="config.json", revision=self.revision)
        weights = hf_hub_download(repo_id=model, filename=TTS_WEIGHTS, revision=self.revision)
        self._voice_path = hf_hub_download(repo_id=model, filename=f"voices/{voice}.pt", revision=self.revision)
        self._model = KModel(repo_id=model, config=config, model=weights).to(device).eval()
        self._pipeline = KPipeline(lang_code=lang_code, repo_id=model, model=self._model)

    def stream(self, text: str) -> Iterator[Audio]:
        try:
            results = self._pipeline(text, voice=self._voice_path, split_pattern=SENTENCE_SPLIT)
            for result in results:
                if result.audio is None:
                    continue
                yield Audio.from_floats(result.audio.tolist(), self.sample_rate)
        except (TTSError, AudioError):
            raise  # AudioError is bad audio (NaN samples), counted on its own
        except Exception as exc:
            raise TTSError(f"{type(exc).__name__}: {exc}") from exc
