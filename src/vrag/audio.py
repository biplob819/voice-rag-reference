"""Audio as 16-bit signed mono PCM, in pure Python: WAV read and write, sha256, duration (N2.1).

Every stage hands audio on as `Audio` (PCM bytes and a sample rate). Only mono 16-bit PCM WAV is read; anything else
is refused with a reason, so a recorded question in the wrong format fails its check instead of being misheard.

`encode_text_audio` and `decode_text_audio` are the simulated speech the test fakes use: the text's UTF-8 bytes are
written as sample values, so a fake ASR can "hear" exactly what a fake TTS "said". It is never a result.
"""
from __future__ import annotations

import hashlib
import io
import math
import wave
from array import array
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

FULL_SCALE = 32767


class AudioError(ValueError):
    pass


@dataclass(frozen=True)
class Audio:
    pcm: bytes  # 16-bit signed little-endian samples, mono
    sample_rate: int

    @property
    def n_samples(self) -> int:
        return len(self.pcm) // 2

    @property
    def duration_s(self) -> float:
        return self.n_samples / self.sample_rate if self.sample_rate else 0.0

    def sha256(self) -> str:
        return hashlib.sha256(self.sample_rate.to_bytes(4, "little") + self.pcm).hexdigest()

    def samples(self) -> array:
        a = array("h")
        a.frombytes(self.pcm)
        return a

    def floats(self) -> list[float]:
        return [s / FULL_SCALE for s in self.samples()]

    @classmethod
    def from_floats(cls, values: Iterable[float], sample_rate: int) -> Audio:
        """Floats in [-1, 1] (clipped) to 16-bit PCM. NaN or infinity is refused: a TTS numerics failure."""
        out = array("h")
        for x in values:
            x = float(x)
            if not math.isfinite(x):
                raise AudioError("audio samples are not finite (NaN or infinity)")
            out.append(round(max(-1.0, min(1.0, x)) * FULL_SCALE))
        return cls(out.tobytes(), int(sample_rate))


def concat(chunks: Sequence[Audio]) -> Audio:
    if not chunks:
        raise AudioError("no audio chunks")
    rates = {c.sample_rate for c in chunks}
    if len(rates) != 1:
        raise AudioError(f"chunks have more than one sample rate: {sorted(rates)}")
    return Audio(b"".join(c.pcm for c in chunks), rates.pop())


def audio_problem(audio: Audio | None) -> str | None:
    """Why this audio cannot be an answer or a question ("empty", "silent"), or None."""
    if audio is None or audio.n_samples == 0:
        return "empty"
    if not any(audio.samples()):
        return "silent"
    return None


def read_wav(data: bytes) -> Audio:
    try:
        with wave.open(io.BytesIO(data), "rb") as w:
            channels, width, rate, frames = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.readframes(w.getnframes())
    except (wave.Error, EOFError) as exc:
        raise AudioError(f"not a WAV file this reader accepts (16-bit PCM, mono): {exc}") from None
    if channels != 1:
        raise AudioError(f"{channels} channels; mono only")
    if width != 2:
        raise AudioError(f"{width * 8}-bit samples; 16-bit PCM only")
    if not frames:
        raise AudioError("no samples")
    return Audio(frames, rate)


def write_wav(audio: Audio) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(audio.sample_rate)
        w.writeframes(audio.pcm)
    return buf.getvalue()


# ---------- simulated speech, for the fakes only ----------

_MAGIC = b"VRAGSIM:"
_STEP = 200  # one byte per sample, as (byte - 128) * 200: survives float round trips and clipping
SIM_SECONDS_PER_WORD = 0.05


def encode_text_audio(text: str, sample_rate: int) -> Audio:
    """Simulated speech: the text's bytes as samples, then silence to SIM_SECONDS_PER_WORD per word."""
    payload = _MAGIC + text.encode("utf-8") + b"\x00"
    out = array("h", ((b - 128) * _STEP for b in payload))
    pad = int(sample_rate * SIM_SECONDS_PER_WORD * max(1, len(text.split()))) - len(out)
    out.extend([0] * max(0, pad))
    return Audio(out.tobytes(), sample_rate)


def decode_text_audio(audio: Audio) -> str | None:
    """The text of simulated speech (pieces joined by a space), or None if the audio is not simulated speech."""
    data = bytes(max(0, min(255, round(s / _STEP) + 128)) for s in audio.samples())
    parts, start = [], 0
    while (i := data.find(_MAGIC, start)) >= 0:
        end = data.find(b"\x00", i + len(_MAGIC))
        if end < 0:
            break
        parts.append(data[i + len(_MAGIC):end].decode("utf-8", "replace"))
        start = end + 1
    return " ".join(parts) if parts else None
