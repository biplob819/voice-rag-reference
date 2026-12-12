"""The readings N3.2 needs (specs/N3.2-optimisations-same-audio/spec.md, OD-1 to OD-10), and the refusal of a measured
N3.2 run while they or the prereg amendment are unfilled.

Every reading is the owner's: OWNER TO SET until the owner answered "Accept all 10 (Recommended)" (D-36, 2026-12-12);
the builder never sets them and drafts no prereg value (D-35). The recommendation is each choice listed first. A change is the owner's, recorded in docs/decisions.md word
for word, with tests/test_n32_prereg.py changed in the same commit.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path

OWNER_TO_SET = "OWNER TO SET"
PREREG = Path(__file__).resolve().parents[2] / "docs" / "prereg.md"
AMENDMENT = re.compile(r"^N3\.2 amendment, \d{4}-\d{2}-\d{2}", re.MULTILINE)

CHOICES: dict[str, tuple[str, ...]] = {
    # OD-1: the counts each configuration's quality is compared with.
    "guard_reference": ("in-session", "in-session+n21-reported"),
    # OD-2: whether the question audio is made with a fixed, recorded seed.
    "seeded_audio": ("seed", "no-seed"),
    # OD-3: how many of 100 each guarded count may fall.
    "max_drop": ("2", "0", "5"),
    # OD-4: which counts are guarded.
    "guard_metrics": ("correct+grounded+citation-check", "correct+grounded"),
    # OD-5: which configurations run.
    "configs": ("all-seven", "baseline+combined"),
    # OD-6: the latency bar on the combined configuration.
    "latency_bar": ("under-2500", "report"),
    # OD-7: the repeatability check.
    "rerun_scope": ("combined", "every-config", "report"),
    # OD-8: how the same audio is proven.
    "same_audio_proof": ("per-turn", "manifest"),
    # OD-9: which repeat the guard reads.
    "guard_repeats": ("v0", "every-repeat"),
    # OD-10: how the result is published next to N3.1's FAIL.
    "published": ("side-by-side", "n32-leads"),
}
RECOMMENDED = {k: v[0] for k, v in CHOICES.items()}

READINGS = {  # the owner's answer to OD-1 to OD-10, "Accept all 10 (Recommended)" (D-36, 2026-12-12)
    "guard_reference": "in-session",
    "seeded_audio": "seed",
    "max_drop": "2",
    "guard_metrics": "correct+grounded+citation-check",
    "configs": "all-seven",
    "latency_bar": "under-2500",
    "rerun_scope": "combined",
    "same_audio_proof": "per-turn",
    "guard_repeats": "v0",
    "published": "side-by-side",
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


def prereg_problems(text: str) -> list[str]:
    """The prereg text needs a dated N3.2 amendment with no unfilled slot."""
    m = AMENDMENT.search(text)
    if not m:
        return ["docs/prereg.md has no N3.2 amendment; no measured N3.2 run before the owner's values are committed"]
    nxt = re.search(r"^N\d\.\d amendment", text[m.end():], re.MULTILINE)
    section = text[m.start():m.end() + nxt.start()] if nxt else text[m.start():]
    if OWNER_TO_SET in section:
        return [f"docs/prereg.md's N3.2 amendment still has {OWNER_TO_SET} slots"]
    return []


def run_problems(prereg_text: str | None = None) -> list[str]:
    """Why a measured N3.2 run may not start; [] when the readings and the prereg amendment are filled."""
    text = PREREG.read_text(encoding="utf-8") if prereg_text is None else prereg_text
    problems = readings_problems()
    out = [f"readings: {'; '.join(problems)}"] if problems else []
    return out + prereg_problems(text)
