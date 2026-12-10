"""The voice loop (N2.1): question audio -> ASR -> N1.1's text pipeline (streamed) -> citation check -> TTS.

One span per stage, in the N1.1 spans format (trace_id, stage, start_ms, dur_ms, ok): asr, embed, search, rerank, llm
(with `ttft_ms`, the time to first token), cite, tts (with `ttfa_ms`, the time to first audio). Voice-to-voice is
measured on one clock (time.perf_counter) from the start of ASR to the first answer audio chunk, so it holds every
stage before the first sound, including the gaps between stages (D-18).

Speak mode `after-check-pass` (D-20, N2.1): TTS starts when the citation check is done. An answer that passes is said
without its [P1] labels. An answer that fails is never sent to TTS: the voice says FALLBACK_TEXT, the tts span carries
`fallback: true`, and the turn is scored as failed. Voice-to-voice on a fallback turn runs to the first fallback audio
(spec, "Fallback turns").

Speak mode `per-sentence-pass` (N3.1, the owner's choice D-27): each claim is said as soon as its own citation check
passes (vrag.speak.SentenceGate), while the LLM keeps generating; the first claim that fails stops the speech and the
voice says FALLBACK_TEXT. The turn's pass or fail is still the whole-answer check's, so a turn that failed partway is
scored as failed (D-20) and marked `partial_spoken`. Voice-to-voice runs to the first audio (D-27). The tts span adds
`speak_at_ms` (turn start to the first TTS call; voice-to-voice is it plus `ttfa_ms`), `n_spoken` and `partial`; the llm
span adds `inline_tts_ms`, the time spent speaking inside the stream. A gate that disagrees with the whole-answer check
is `speak_error`, a failure of the step.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from vrag.asr import ASRError
from vrag.audio import Audio, AudioError, audio_problem, concat
from vrag.speak import SentenceGate
from vrag.trace import span
from vrag.tts import TTSError, speakable

STAGES = ("asr", "embed", "search", "rerank", "llm", "cite", "tts")
SPEAK_MODES = ("after-check-pass", "per-sentence-pass")
# The one line said instead of an answer that failed the citation check (D-20). Changing it changes every fallback turn.
FALLBACK_TEXT = "I couldn't find a supported answer in the docs."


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
    fallback: bool = False                  # the answer failed the citation check, so FALLBACK_TEXT was said (D-20)
    n_spoken: int | None = None             # per-sentence mode (N3.1): claims said before the end or the fallback
    partial_spoken: bool = False            # per-sentence mode: some claims were said, then the fallback (D-27)
    speak_error: str | None = None          # per-sentence mode: the gate disagreed with the whole-answer check


class VoiceRAG:
    def __init__(self, asr, rag, tts, speak_mode: str = "after-check-pass"):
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
        if self.speak_mode == "per-sentence-pass":
            return self._per_sentence(va, spans, t0, trace_id)
        res = self.rag.answer(va.transcript, trace_id=trace_id, stream=True)
        va.rag, va.ttft_ms = res, res.ttft_ms
        spans.extend(res.spans)
        if res.error:
            return self._done(va, spans, trace_id)
        va.fallback = not res.report.ok
        va.spoken_text = FALLBACK_TEXT if va.fallback else speakable(res.answer)  # a failed answer never reaches TTS
        chunks: list[Audio] = []
        first = None
        with span(spans, "tts") as rec:
            rec["ttfa_ms"] = None
            rec["fallback"] = va.fallback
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

    def _per_sentence(self, va: VoiceAnswer, spans: list[dict], t0: float, trace_id: str) -> VoiceAnswer:
        speaker = _Speaker(self.tts, t0)
        res = self.rag.answer(va.transcript, trace_id=trace_id, stream=True, listener=speaker)
        va.rag, va.ttft_ms = res, res.ttft_ms
        spans.extend(res.spans)
        if res.error:  # an LLM error: the turn fails its step, whatever was said before it
            if speaker.speak_at is not None:
                speaker.close_span(spans)
            va.tts_error, va.bad_audio = speaker.tts_error, speaker.bad_audio
            return self._done(va, spans, trace_id)
        speaker.finish(res.answer)
        va.fallback = not res.report.ok
        if speaker.gate is None or speaker.gate.ok != res.report.ok or speaker.gate.abstained != res.report.abstained:
            va.speak_error = (f"the per-sentence gate ({'pass' if speaker.gate and speaker.gate.ok else 'fail'}) disagrees "
                              f"with the whole-answer check ({'pass' if res.report.ok else 'fail'})"
                              + (f": {speaker.gate.mismatch}" if speaker.gate and speaker.gate.mismatch else ""))
        va.spoken_text = " ".join(speaker.said)
        va.n_spoken, va.partial_spoken = speaker.n_spoken, speaker.fallback_said and speaker.n_spoken > 0
        va.tts_error, va.bad_audio = speaker.tts_error, speaker.bad_audio
        rec = speaker.close_span(spans)
        if speaker.chunks and not (va.tts_error or va.bad_audio):
            try:
                va.answer_audio = concat(speaker.chunks)
            except AudioError as exc:
                va.bad_audio = str(exc)
        if va.answer_audio is not None and not va.bad_audio:
            va.bad_audio = audio_problem(va.answer_audio)
        elif not (va.tts_error or va.bad_audio):
            va.bad_audio = "empty"
        if va.bad_audio:
            rec["ok"] = False
        if va.answer_audio is not None:
            va.answer_audio_s = va.answer_audio.duration_s
        va.ttfa_ms = rec["ttfa_ms"]
        if speaker.first is not None and not (va.tts_error or va.bad_audio or va.speak_error):
            va.voice_to_voice_ms = round((speaker.first - t0) * 1000, 3)
        return self._done(va, spans, trace_id)

    @staticmethod
    def _done(va: VoiceAnswer, spans: list[dict], trace_id: str) -> VoiceAnswer:
        for s in spans:
            s["trace_id"] = trace_id
        va.spans = spans
        return va


class _Speaker:
    """The listener TextRAG.answer feeds in per-sentence mode: each claim the gate approves is said at once; the first
    failure says FALLBACK_TEXT and stops; after a TTS error nothing more is said. It times the first TTS call
    (`speak_at_ms`, from the turn's start `t0`), the first audio chunk and the time spent inside the stream."""

    def __init__(self, tts, t0: float):
        self.tts, self.t0 = tts, t0
        self.gate: SentenceGate | None = None
        self.chunks: list[Audio] = []
        self.said: list[str] = []
        self.n_spoken = 0
        self.fallback_said = False
        self.tts_error: str | None = None
        self.bad_audio: str | None = None
        self.first: float | None = None
        self.start_wall: float | None = None
        self.speak_at: float | None = None
        self.tts_first_call: float | None = None
        self.tts_ms = 0.0
        self.inline_ms = 0.0

    def begin(self, passages, known_ids, question) -> None:
        self.gate = SentenceGate({p.label: (p.chunk.id, p.chunk.display_text) for p in passages}, known_ids, question)

    def _say(self, text: str) -> None:
        if self.tts_error or self.bad_audio:
            return
        t = time.perf_counter()
        if self.speak_at is None:
            self.speak_at, self.start_wall = t, time.time()
        try:
            for chunk in self.tts.stream(text):
                if self.first is None:
                    self.first = time.perf_counter()
                self.chunks.append(chunk)
        except TTSError as exc:
            self.tts_error = str(exc)
        except AudioError as exc:
            self.bad_audio = str(exc)
        self.tts_ms += (time.perf_counter() - t) * 1000
        self.said.append(text)

    def _after(self, ready: list[str]) -> None:
        for text in ready:
            self._say(text)
            self.n_spoken += 1
        if not self.gate.ok and not self.fallback_said:
            self.fallback_said = True
            self._say(FALLBACK_TEXT)

    def piece(self, text: str) -> None:
        t = time.perf_counter()
        if self.gate is not None and not self.fallback_said:
            self._after(self.gate.feed(text))
        self.inline_ms += (time.perf_counter() - t) * 1000

    def finish(self, answer: str) -> None:
        if self.gate is not None and not self.fallback_said:
            ready = self.gate.finish(answer)
            if self.gate.abstained:
                self._say(ready[0])
            else:
                self._after(ready)

    def close_span(self, spans: list[dict]) -> dict:
        ttfa = None if self.first is None or self.speak_at is None else round((self.first - self.speak_at) * 1000, 3)
        rec = {"stage": "tts", "start_ms": round((self.start_wall or time.time()) * 1000, 3),
               "dur_ms": round(self.tts_ms, 3), "ok": not (self.tts_error or self.bad_audio), "ttfa_ms": ttfa,
               "fallback": self.fallback_said, "speak_at_ms": None if self.speak_at is None else
               round((self.speak_at - self.t0) * 1000, 3), "n_spoken": self.n_spoken,
               "partial": self.fallback_said and self.n_spoken > 0}
        spans.append(rec)
        return rec
