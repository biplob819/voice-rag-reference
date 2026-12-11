"""The readings of docs/prereg.md the N4.1 verdict needs (specs/N4.1-agent-step/spec.md, "Open decisions").

The prereg's thresholds are unchanged (correctness at least 80%, grounded-correct at least 90%, the seeded rerun within 2
points). What "no quality regression" means for the agent step, and how the run is read, is the owner's: OD-1 to OD-8,
OWNER TO SET until the owner answered "Accept all (Recommended)" (D-31, 2026-12-11). The builder never sets them. While any is unset, `agent_eval readings`,
the N4.1 verdict and the notebook's `owner-set` step refuse. A change is the owner's, recorded in docs/decisions.md word
for word, with tests/test_n41_eval.py changed in the same commit.
"""
from __future__ import annotations

from collections.abc import Mapping

OWNER_TO_SET = "OWNER TO SET"

CHOICES: dict[str, tuple[str, ...]] = {
    # OD-1: the "no quality regression" bar: how many of 100 each guarded count may fall with the step.
    "max_drop": ("0", "1", "2", "3", "5"),
    # OD-2: which counts are guarded.
    "guard_metrics": ("correct+grounded", "correct+grounded+citation-check"),
    # OD-3: against this session's run without the step, N1.1's published r0, or both.
    "guard_reference": ("in-session", "n11-published", "both"),
    # OD-4: on N1.1's 100 only, or on the 100 and the trigger set.
    "guard_set": ("original-100", "all"),
    # OD-5: the trigger set reported, or required to be no worse with the step.
    "trigger_reading": ("report", "no-worse"),
    # OD-6: the prereg's seeded-rerun line (step-r1 within 2 of step-r0) judged, or reported.
    "rerun_scope": ("step", "report"),
    # OD-7: actions taken on the 100 reported, or at most 5.
    "unneeded_actions": ("report", "at-most-5"),
    # OD-8: the measured run in text mode (built), or text and voice (a build change and a new review first).
    "voice_measure": ("text-only", "text-and-voice"),
}

# The builder's recommendation for each, put first in spec.md's OD list. Never read by the verdict.
RECOMMENDED = {"max_drop": "2", "guard_metrics": "correct+grounded+citation-check", "guard_reference": "in-session",
               "guard_set": "original-100", "trigger_reading": "report", "rerun_scope": "step",
               "unneeded_actions": "report", "voice_measure": "text-only"}

READINGS = {  # the owner's answer to OD-1 to OD-8, "Accept all (Recommended)" (D-31, 2026-12-11)
    "max_drop": "2",
    "guard_metrics": "correct+grounded+citation-check",
    "guard_reference": "in-session",
    "guard_set": "original-100",
    "trigger_reading": "report",
    "rerun_scope": "step",
    "unneeded_actions": "report",
    "voice_measure": "text-only",
}

# N1.1's published baseline (run n11-20261209T131404Z, r0; results/raw), the `n11-published` reference.
N11_RUN = "n11-20261209T131404Z"
N11_PUBLISHED = {"correct": 88, "grounded_correct": 68, "citation_check_ok": 81}
GUARD_FIELDS = {"correct": "correct", "grounded": "grounded_correct", "citation-check": "citation_check_ok"}
RERUN_MAX_DIFF = 2  # the prereg's seeded-rerun line, on counts (D-12, D-14)
UNNEEDED_MAX = 5    # OD-7's `at-most-5`
BUILT_VOICE_MEASURE = ("text-only",)


def readings_problems(readings: Mapping[str, str] | None = None) -> list[str]:
    """One line per reading that is unset, missing or not one of its choices, or a combination that cannot be read;
    [] when every reading is set."""
    readings = READINGS if readings is None else readings
    problems = []
    for k, choices in CHOICES.items():
        v = readings.get(k, OWNER_TO_SET)
        if v == OWNER_TO_SET:
            problems.append(f"{k}: {OWNER_TO_SET}")
        elif v not in choices:
            problems.append(f"{k}: {v!r} is not one of {choices}")
    if problems:
        return problems
    if readings["guard_reference"] in ("n11-published", "both") and readings["guard_set"] != "original-100":
        problems.append(f"guard_reference {readings['guard_reference']} counts only N1.1's 100: guard_set must be "
                        "original-100")
    if readings["voice_measure"] not in BUILT_VOICE_MEASURE:
        problems.append(f"voice_measure {readings['voice_measure']}: not built; the voice measurement needs a build "
                        "change and a new pre-run review first")
    return problems
