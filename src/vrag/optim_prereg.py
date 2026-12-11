"""The readings of docs/prereg.md the N3.1 verdict needs (specs/N3.1-optimisations/spec.md, "Owner decisions").

Set by the owner: per-sentence speaking with the fallback, and "No drop beyond 2 points" for every latency change
against N2.1's counts (D-27, 2026-12-11); the combined voice-to-voice p50 strictly under 2.5 seconds (the prereg's line),
pooled over the three repeats (D-19). OD-1 to OD-5: the owner accepted every recommendation, "Accept all (Recommended)"
(D-29, 2026-12-11); they were OWNER TO SET until then, and the builder never sets them. While any is unset the N3.1 verdict, an optimised measured run (`voice_eval run --backend local --opt-config ...`) and the
notebook's `owner-set` step refuse. A change is the owner's, recorded in docs/decisions.md, with
tests/test_n31_verdict.py changed in the same commit.
"""
from __future__ import annotations

from collections.abc import Mapping

from vrag.voice_prereg import V2V_P50_MAX_MS

OWNER_TO_SET = "OWNER TO SET"

GUARD_MAX_DROP = 2  # D-27: "No drop beyond 2 points": each guarded count may fall at most 2 of 100
SPEAK_MODE = "per-sentence-pass"  # D-27: "Allow per-sentence (Recommended)"
LATENCY_POOLING = "pooled"  # D-19: one p50 over the three repeats' turns
__all__ = ["CHOICES", "GUARD_MAX_DROP", "LATENCY_POOLING", "OWNER_TO_SET", "READINGS", "SPEAK_MODE", "V2V_P50_MAX_MS",
           "readings_problems"]

CHOICES: dict[str, tuple[str, ...]] = {
    # OD-1: which counts the 2-point guard reads ("answer correctness and the citation pass rate", D-27).
    "guard_metrics": ("correct+grounded", "correct+citation-check", "correct+grounded+citation-check"),
    # OD-2: against N2.1's published counts, this session's baseline, or both.
    "guard_reference": ("n21-published", "in-session-baseline", "both"),
    # OD-3: the guard on v0 (as D-14 and D-19) or on every repeat.
    "guard_repeats": ("v0", "every-repeat"),
    # OD-4: whether the combined configuration's pass also needs its own guard.
    "overall_guard": ("required", "reported"),
    # OD-5: the prereg's seeded-rerun line (v1 within 2 of v0): judged on the combined config, on every config, or
    # reported only.
    "rerun_scope": ("combined", "every-config", "report"),
}

READINGS = {  # the owner's answer to OD-1 to OD-5, "Accept all (Recommended)" (D-29, 2026-12-11)
    "guard_metrics": "correct+grounded+citation-check",
    "guard_reference": "n21-published",
    "guard_repeats": "v0",
    "overall_guard": "required",
    "rerun_scope": "combined",
}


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
