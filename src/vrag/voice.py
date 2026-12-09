"""The voice loop (N2.1): question audio -> ASR -> N1.1's text pipeline (streamed) -> citation check -> TTS.

One span per stage, in the N1.1 spans format (trace_id, stage, start_ms, dur_ms, ok): asr, embed, search, rerank, llm
(with `ttft_ms`, the time to first token), cite, tts (with `ttfa_ms`, the time to first audio). Voice-to-voice is
measured on one clock (time.perf_counter) from the start of ASR to the first answer audio chunk, so it holds every
stage before the first sound, including the gaps between stages (D-18).

Speak mode `after-check` is the only one built: TTS starts when the citation check is done, and says the checked answer
without its [P1] labels. Streaming sentences to TTS before the check is an owner decision (speak_mode) and is not built.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from vrag.asr import ASRError
from vrag.audio import Audio, AudioError, audio_problem, concat
from vrag.trace import span
from vrag.tts import TTSError, speakable

STAGES = ("asr", "embed", "search", "rerank", "llm", "cite", "tts")
SPEAK_MODES = ("after-check",)


@dataclass
class VoiceAnswer:
    transcript: str
    rag: object | None = None              # the RagAnswer; None when ASR failed
    spoken_text: str | None = None
    answer_audio: Audio | None = None
    spans: list[dict] = field(default_factory=list)
    asr_error: str | None = None
    tts_error: str | None = None
    bad_audio: str | None = None           # "empty", "silent" or non-finite samples in the answer audio
    ttft_ms: float | None = None
    ttfa_ms: float | None = None
    voice_to_voice_ms: float | None = None  # None unless the turn had no error and its answer audio is sound
    question_audio_s: float = 0.0
    answer_audio_s: float | None = None


class VoiceRAG:
    def __init__(self, asr, rag, tts, speak_mode: str = "after-check"):
        if speak_mode not in SPEAK_MODES:
            raise ValueError(f"speak mode {speak_mode!r} is not built; built: {SPEAK_MODES}")
        self.asr, self.rag, self.tts, self.speak_mode = asr, rag, tts, speak_mode

    def turn(self, audio: Audio, trace_id: str = "t0") -> VoiceAnswer:
        spans: list[dict] = []
        va = VoiceAnswer(transcript="", question_audio_s=audio.duration_s)
        t0 = time.perf_counter()
        with span(spans, "asr") as rec:
            try:
                va.transcript = (self.asr.transcribe(audio) or "").strip()
            except ASRError as exc:
                va.asr_error = str(exc)
                rec["ok"] = False
        if va.asr_error:
            return self._done(va, spans, trace_id)  # an empty transcript is a result: the pipeline runs on it
        res = self.rag.answer(va.transcript, trace_id=trace_id, stream=True)
        va.rag, va.ttft_ms = res, res.ttft_ms
        spans.extend(res.spans)
        if res.error:
            return self._done(va, spans, trace_id)
        va.spoken_text = speakable(res.answer)
        chunks: list[Audio] = []
        first = None
        with span(spans, "tts") as rec:
            rec["ttfa_ms"] = None
            t_tts = time.perf_counter()
            try:
                for chunk in self.tts.stream(va.spoken_text):
                    if first is None:
                        first = time.perf_counter()
                        rec["ttfa_ms"] = va.ttfa_ms = round((first - t_tts) * 1000, 3)
                    chunks.append(chunk)
            except TTSError as exc:
                va.tts_error, rec["ok"] = str(exc), False
            except AudioError as exc:
                va.bad_audio, rec["ok"] = str(exc), False
        if chunks and not va.tts_error and not va.bad_audio:
            try:
                va.answer_audio = concat(chunks)
            except AudioError as exc:
                va.bad_audio = str(exc)
        if va.answer_audio is not None and not va.bad_audio:
            va.bad_audio = audio_problem(va.answer_audio)
        elif not (va.tts_error or va.bad_audio):
            va.bad_audio = "empty"
        if va.bad_audio:
            next(s for s in spans if s["stage"] == "tts")["ok"] = False
        if va.answer_audio is not None:
            va.answer_audio_s = va.answer_audio.duration_s
        if first is not None and not (va.tts_error or va.bad_audio):
            va.voice_to_voice_ms = round((first - t0) * 1000, 3)
        return self._done(va, spans, trace_id)

    @staticmethod
    def _done(va: VoiceAnswer, spans: list[dict], trace_id: str) -> VoiceAnswer:
        for s in spans:
            s["trace_id"] = trace_id
        va.spans = spans
        return va
