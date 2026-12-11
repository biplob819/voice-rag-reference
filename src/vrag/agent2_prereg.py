"""The readings of docs/prereg.md the N4.2 verdict and its action smoke need (specs/N4.2-agent-step-v2/spec.md, OD-1 to
OD-10).

Every one is the owner's: OWNER TO SET until the owner answered "Accept all (Recommended)" (D-34, 2026-12-11);
the builder never sets them. Where a reading carries
over from N4.1, the recommendation is the owner's answer there (D-31). While any is unset, `agent2_eval readings`, the
action smoke, the N4.2 verdict and the notebook's `owner-set` step refuse. A change is the owner's, recorded in
docs/decisions.md word for word, with tests/test_n42_eval.py changed in the same commit.
"""
from __future__ import annotations

from collections.abc import Mapping

from vrag import agent_prereg

OWNER_TO_SET = agent_prereg.OWNER_TO_SET

CHOICES: dict[str, tuple[str, ...]] = {
    # OD-1: the redesign measured (D-33): only the router call is built.
    "design": ("router-call", "tool-calling", "other-model"),
    # OD-2 to OD-9: N4.1's readings (vrag.agent_prereg), the same choices.
    **agent_prereg.CHOICES,
    # OD-10: how many of the action smoke's 8 rows must produce an executable action before the measured runs (L-21).
    "smoke_min_actions": ("1", "2", "4", "8"),
}

# The builder's recommendation for each, put first in spec.md's OD list: N4.1's readings as the owner set them (D-31).
RECOMMENDED = {"design": "router-call", **agent_prereg.READINGS, "smoke_min_actions": "1"}

READINGS = {  # the owner's answer to OD-1 to OD-10, "Accept all (Recommended)" (D-34, 2026-12-11)
    "design": "router-call",
    "max_drop": "2",
    "guard_metrics": "correct+grounded+citation-check",
    "guard_reference": "in-session",
    "guard_set": "original-100",
    "trigger_reading": "report",
    "rerun_scope": "step",
    "unneeded_actions": "report",
    "voice_measure": "text-only",
    "smoke_min_actions": "1",
}

BUILT_DESIGNS = ("router-call",)


def n41_readings(readings: Mapping[str, str]) -> dict:
    """The readings N4.1's verdict reads (vrag.agent_eval.verdict), from N4.2's."""
    return {k: readings[k] for k in agent_prereg.CHOICES}


def readings_problems(readings: Mapping[str, str] | None = None) -> list[str]:
    """One line per reading that is unset, missing or not one of its choices, or a choice that is not built or cannot
    be read; [] when every reading is set."""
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
    if readings["design"] not in BUILT_DESIGNS:
        problems.append(f"design {readings['design']}: not built; only {', '.join(BUILT_DESIGNS)} is (D-33)")
    return problems + agent_prereg.readings_problems(n41_readings(readings))
