"""The owner's readings of docs/prereg.md for the voice verdict (N2.1), and the thresholds in the prereg's words.

The readings are the owner's answers in the question widget on 2026-12-09 (D-19) and 2026-12-10 (D-20), recorded by
the builder. The
builder never sets or changes them otherwise. A measured voice run (`--backend local`) and the voice verdict refuse
while any is OWNER TO SET or outside its choices, and the Kaggle notebook then stops at its `owner-set` step before it
installs anything. A change is the owner's, in a commit that also changes tests/test_n21_prereg.py.
"""
from __future__ import annotations

from collections.abc import Mapping

OWNER_TO_SET = "OWNER TO SET"

# docs/prereg.md: "voice-to-voice latency p50 under 2.5 seconds", "ASR word error rate under 8% on the recorded
# questions". Both are strict: 2500 ms is not under 2.5 s, and 8.00% is not under 8%.
V2V_P50_MAX_MS = 2500
WER_MAX_PCT = 8

CHOICES: dict[str, tuple[str, ...]] = {
    # Which audio the WER line is judged on. The prereg says "on the recorded questions".
    "question_audio": ("recorded", "synthesised", "synthesised-then-recorded"),
    # Corpus WER (total word errors over total reference words) or the mean of per-question WERs.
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
}

READINGS = {  # the owner's answers of 2026-12-09 (D-19) and 2026-12-10 (D-20); the notebook tests rewrite this literal
    "question_audio": "recorded",
    "wer_aggregate": "corpus",
    "latency_pooling": "pooled",
    "speak_mode": "after-check-pass",  # D-20 (2026-12-10): a failed answer is never spoken
    "voice_quality": "report",
    "speech_models": "confirmed",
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
