"""The voice loop's question audio (D-22): Piper says the spoken form of each of the 100 Kubernetes questions.

    python -m vrag.voice_eval make-audio --tts piper --out /tmp/vragclone/question-audio --copy-manifest <RUN>-...

Piper is the engine of the piper-tts 1.9.0 package (GPL-3.0-or-later, github.com/OHF-Voice/piper1-gpl). It is installed
in the run's venv from PyPI and never vendored, copied or imported at module level here. The voice is
en_US-ljspeech-high from the Hugging Face repo rhasspy/piper-voices (MIT), trained on LJ Speech (public domain, per the
voice's MODEL_CARD). Its three files are fetched at a pinned commit and each is checked against its pinned sha256
before Piper loads them. Piper runs on the CPU (onnxruntime), before the engine starts; the answer TTS (Kokoro) is a
different model, so ASR never hears its own pipeline's voice on the way in.

Piper speaks at the voice's 22,050 Hz; each chunk (one per sentence) is resampled to 16 kHz with librosa, the rate the
question audio is checked at. The synthesis settings are the voice config's own (noise, length and noise-width scales):
none is changed here. The audio is written outside the repo and outside Kaggle's saved folder; only its manifest
(ids, sha256, durations, the synthesiser's pins) goes into the run's results.
"""
from __future__ import annotations

import hashlib
from collections.abc import Iterator
from pathlib import Path

from vrag.audio import Audio
from vrag.tts import TTSError

PIPER_PACKAGE = "piper-tts==1.9.0"  # PyPI, uploaded 2026-12-03; read from https://pypi.org/pypi/piper-tts/json
PIPER_LICENCE = "GPL-3.0-or-later"
PIPER_VOICES_REPO = "rhasspy/piper-voices"
# "sha" of https://huggingface.co/api/models/rhasspy/piper-voices, read on 2026-12-10 (DATA_CARD, D-22).
PIPER_VOICES_REVISION = "3aa81dc90fa03bbac332095ba85e1f705d495d13"
PIPER_VOICES_LICENCE = "MIT"
PIPER_VOICE = "en_US-ljspeech-high"
PIPER_VOICE_DATA_LICENCE = "LJ Speech Dataset: public domain (the voice's MODEL_CARD)"
PIPER_NAME = f"piper-tts/{PIPER_VOICE}"
PIPER_ATTRIBUTION = ("Question audio synthesised with Piper (piper-tts 1.9.0, GPL-3.0-or-later, OHF-Voice/piper1-gpl), "
                     "voice en_US-ljspeech-high from rhasspy/piper-voices (MIT), trained on the LJ Speech Dataset "
                     "(public domain); not redistributed")
QUESTION_RATE = 16000
# N3.2 (the owner's OD-2, D-36): the question audio is made with this fixed seed, recorded in the manifest. Piper takes no
# seed; its noise comes from the voice's unseeded random operators, which take onnxruntime's seed when it is set before
# the voice loads (checked on the laptop, 2026-12-12; the run checks it on its own machine: `voice_eval seed-check`).
AUDIO_SEED = 0
# How many questions the seed check says (two fresh loads, the first N spoken questions): the builder's call, named in
# D-36. Landing and the notebook's seed match require exactly this n; 0 would prove nothing.
SEED_CHECK_N = 3
_DIR = "en/en_US/ljspeech/high"
ONNX, CONFIG, CARD = f"{_DIR}/{PIPER_VOICE}.onnx", f"{_DIR}/{PIPER_VOICE}.onnx.json", f"{_DIR}/MODEL_CARD"
# The sha256 of each voice file at the pinned commit: the model's LFS oid from the Hub tree API, and the hash of the
# config and the card as served at that commit (their git blob ids match the tree), read on 2026-12-10.
PIPER_VOICE_FILES = {
    "en/en_US/ljspeech/high/en_US-ljspeech-high.onnx":
        "5d4f08ba6a2a48c44592eed3ce56bf85e9de3dd4e20df90541ae68a8310c029a",
    "en/en_US/ljspeech/high/en_US-ljspeech-high.onnx.json":
        "7e1f4634af596d83cca997fb7a931ba80b70f8a316a2655ee69c55365e0ace14",
    "en/en_US/ljspeech/high/MODEL_CARD": "289f7421072d689a3d91f6c632f486af46f9b8b04417536104a4ea667b8a394b",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


class PiperQuestionTTS:
    """Piper en_US-ljspeech-high at the pinned piper-voices commit, on the CPU, speaking 16 kHz chunks."""

    name = PIPER_NAME
    voice = PIPER_VOICE
    package = PIPER_PACKAGE
    attribution = PIPER_ATTRIBUTION
    sample_rate = QUESTION_RATE
    precision = "float32 (onnxruntime, CPU)"

    def __init__(self, revision: str = PIPER_VOICES_REVISION, seed: int | None = None):
        from vrag.backends import pinned

        self.revision = pinned(revision)
        self.seed = None if seed is None else int(seed)
        from huggingface_hub import hf_hub_download

        paths = {}
        for fn, want in PIPER_VOICE_FILES.items():
            path = Path(hf_hub_download(repo_id=PIPER_VOICES_REPO, filename=fn, revision=self.revision))
            got = _sha256(path)
            if got != want:
                raise TTSError(f"{PIPER_VOICES_REPO}/{fn} at {self.revision[:12]}: sha256 {got} is not the pinned "
                               f"{want}; the voice is not loaded")
            paths[fn] = path
        if self.seed is not None:  # before the voice loads: its random operators take the seed when the session is made
            import onnxruntime

            onnxruntime.set_seed(self.seed)
        from piper_tts import PiperVoice

        self._voice = PiperVoice.load(str(paths[ONNX]), config_path=str(paths[CONFIG]), use_cuda=False)

    def stream(self, text: str) -> Iterator[Audio]:
        for chunk in self._voice.synthesize(text):
            samples = chunk.audio_float_array
            if chunk.sample_rate != QUESTION_RATE:
                import librosa

                from vrag.asr import _array

                samples = librosa.resample(_array(samples), orig_sr=chunk.sample_rate, target_sr=QUESTION_RATE)
            yield Audio.from_floats(samples, QUESTION_RATE)
