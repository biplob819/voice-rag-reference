"""The owner's readings of docs/prereg.md for the voice verdict (N2.1), and the thresholds in the prereg's words.

The readings are the owner's answers in the question widget on 2026-12-09 (D-19) and 2026-12-10 (D-20), and the
owner's design A of 2026-12-10 (D-22, which replaced D-19's `question_audio: recorded` after D-21) and the owner's
answers to OD-1 and OD-2 of 2026-12-10 (D-24), recorded by the builder. The builder never sets or changes them otherwise. A measured voice run (`--backend local`) and the voice
verdict refuse while any is OWNER TO SET or outside its choices, and the Kaggle notebook then stops at its `owner-set`
step before it installs anything. A change is the owner's, with tests/test_n21_prereg.py changed in the same commit or
in the tests-first commit right before it.
"""
from __future__ import annotations

from collections.abc import Mapping

OWNER_TO_SET = "OWNER TO SET"

# docs/prereg.md: "voice-to-voice latency p50 under 2.5 seconds", "ASR word error rate under 8% on the recorded
# questions" (read on HeySQuAD_human's human-recorded questions, the 2026-12-10 amendment, D-22). Both are strict:
# 2500 ms is not under 2.5 s, and 8.00% is not under 8%.
V2V_P50_MAX_MS = 2500
WER_MAX_PCT = 8

CHOICES: dict[str, tuple[str, ...]] = {
    # The set the 8% WER line is judged on (D-22): HeySQuAD_human validation, all rows, the `question` text as the
    # reference (vrag.wer_sets.HEYSQUAD).
    "wer_set": ("heysquad-human-validation",),
    # A set whose WER is reported next to the model card's figure, not judged (D-22): LibriSpeech test-clean.
    "wer_check": ("librispeech-test-clean",),
    # The voice loop's question audio (D-22): the 100 spoken questions synthesised by Piper en_US-ljspeech-high; the
    # latency, rerun and quality lines are read on it, and its WER is reported, not judged.
    "loop_audio": ("piper-ljspeech-high",),
    # Corpus WER (total word errors over total reference words) or the mean of per-row WERs, on the judged set.
    "wer_aggregate": ("corpus", "mean"),
    # The latency p50 over all three repeats' turns pooled, or each repeat's p50 under the bar.
    "latency_pooling": ("pooled", "each-repeat"),
    # Speak the answer only after it passes the citation check, else one fixed fallback line (built; D-20), or stream
    # sentences to TTS before the check (not built).
    "speak_mode": ("after-check-pass", "sentence-stream"),
    # Report answer correctness and grounded-correct next to N1.1's text verdict, or judge them again on voice.
    "voice_quality": ("report", "judge"),
    # The speech models (D-17): Parakeet TDT 0.6B v3 for ASR, Kokoro-82M for TTS.
    "speech_models": ("confirmed",),
    # D-24: every HeySQuAD row stays judged; the WER on the frozen suspect rows (vrag.wer_sets.SUSPECT_REL) is reported,
    # never judged.
    "wer_suspect_rows": ("report",),
    # D-24: the reported LibriSpeech set has no bound; its result or completeness never decides the judged WER line.
    "wer_check_bound": ("none",),
}

READINGS = {  # the owner's answers: D-19 (2026-12-09), D-20, D-22 and D-24 (2026-12-10); the notebook tests rewrite this
    "wer_set": "heysquad-human-validation",  # D-22
    "wer_check": "librispeech-test-clean",  # D-22
    "loop_audio": "piper-ljspeech-high",  # D-22
    "wer_aggregate": "corpus",
    "latency_pooling": "pooled",
    "speak_mode": "after-check-pass",  # D-20 (2026-12-10): a failed answer is never spoken
    "voice_quality": "report",
    "speech_models": "confirmed",
    "wer_suspect_rows": "report",  # D-24: "Keep all, report the 52 (Recommended)"
    "wer_check_bound": "none",  # D-24: "Report only, no bound (Recommended)"
}

BUILT_SPEAK_MODES = ("after-check-pass",)


def readings_problems(readings: Mapping[str, str] | None = None) -> list[str]:
    """One line per reading that is unset, missing or not one of its choices; [] when every reading is set."""
    readings = READINGS if readings is None else readings
    problems = []
    for k, choices in CHOICES.items():
        v = readings.get(k, OWNER_TO_SET)
        if v == OWNER_TO_SET:
            problems.append(f"{k}: {OWNER_TO_SET}")
        elif v not in choices:
            problems.append(f"{k}: {v!r} is not one of {choices}")
    return problems
