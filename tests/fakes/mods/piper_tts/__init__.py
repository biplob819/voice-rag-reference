"""Stand-in for piper_tts (piper-tts 1.9.0) in tests: PiperVoice.load records the voice files it was given, and
synthesize() yields one chunk per sentence of vrag's simulated text audio at the voice's 22,050 Hz, so a fake ASR can
hear what Piper "said". FAKE_PIPER_FAIL=load fails the load; FAKE_PIPER_SILENT=1 yields silence."""
import os
import re
from dataclasses import dataclass

import fakecalls

__version__ = "1.9.0+fake"


@dataclass
class AudioChunk:
    sample_rate: int
    sample_width: int
    sample_channels: int
    audio_float_array: list


class _Config:
    sample_rate = 22050


class PiperVoice:
    def __init__(self):
        self.config = _Config()

    @staticmethod
    def load(model_path, config_path=None, use_cuda=False, **kwargs):
        fakecalls.log(kind="PiperVoice.load", model=os.path.basename(str(model_path)),
                      config=os.path.basename(str(config_path)), use_cuda=use_cuda)
        if os.environ.get("FAKE_PIPER_FAIL") == "load":
            raise RuntimeError("[ONNXRuntimeError] : 7 : INVALID_PROTOBUF : Load model failed")
        return PiperVoice()

    def synthesize(self, text, syn_config=None, **kwargs):
        from vrag.audio import encode_text_audio

        for s in re.split(r"(?<=[.!?])\s+", text.strip()):
            if not s.strip():
                continue
            samples = encode_text_audio(s, self.config.sample_rate).floats()
            if os.environ.get("FAKE_PIPER_SILENT") == "1":
                samples = [0.0] * len(samples)
            yield AudioChunk(self.config.sample_rate, 2, 1, samples)
