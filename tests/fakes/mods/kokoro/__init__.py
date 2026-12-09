"""Stand-in for the kokoro package in tests: speaks vrag's simulated text audio at 24 kHz, no model.

FAKE_TTS_NAN=1 writes NaN samples (a numerics failure); FAKE_TTS_FAIL=load fails the load.
"""
import math
import os
import re

import fakecalls

__version__ = "0.9.4+fake"


class _Samples(list):
    def tolist(self):
        return list(self)


class KModel:
    def __init__(self, repo_id=None, config=None, model=None, disable_complex=False):
        fakecalls.log(kind="KModel", repo_id=repo_id, config=os.path.basename(config or ""),
                      model=os.path.basename(model or ""))
        if os.environ.get("FAKE_TTS_FAIL") == "load":
            raise RuntimeError("Error(s) in loading state_dict for KModel")

    def to(self, device):
        return self

    def eval(self):
        return self


class KPipeline:
    class Result:
        def __init__(self, graphemes, audio):
            self.graphemes, self.audio = graphemes, audio

    def __init__(self, lang_code, repo_id=None, model=True, **kwargs):
        fakecalls.log(kind="KPipeline", lang_code=lang_code, repo_id=repo_id)
        self.model = model

    def __call__(self, text, voice=None, speed=1, split_pattern=r"\n+", **kwargs):
        from vrag.audio import encode_text_audio

        for seg in re.split(split_pattern, text.strip()) if split_pattern else [text]:
            if not seg.strip():
                continue
            samples = _Samples(encode_text_audio(seg, 24000).floats())
            if os.environ.get("FAKE_TTS_NAN") == "1":
                samples[3] = math.nan
            yield KPipeline.Result(seg, samples)
