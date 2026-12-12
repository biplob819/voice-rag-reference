"""N3.2 before the owner's answers: every reading is OWNER TO SET, a measured run refuses while any reading or the prereg
amendment is unfilled, and the same-audio check (every repeat of every configuration heard the session manifest's 100
files, by sha256). Nothing here is a result."""
from pathlib import Path

import pytest

from vrag import n32_prereg, same_audio
from vrag.n32_prereg import OWNER_TO_SET

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "specs" / "N3.2-optimisations-same-audio" / "spec.md"
RECOMMENDED = {"guard_reference": "in-session", "seeded_audio": "seed", "max_drop": "2",
               "guard_metrics": "correct+grounded+citation-check", "configs": "all-seven", "latency_bar": "under-2500",
               "rerun_scope": "combined", "same_audio_proof": "per-turn", "guard_repeats": "v0",
               "published": "side-by-side"}


# ---------- the readings ----------


OWNER_ANSWER = "Accept all 10 (Recommended)"  # D-36: the owner's answer to N3.2's OD-1 to OD-10, 2026-12-12


def test_the_readings_are_the_owners_answer_d36():
    assert n32_prereg.READINGS == RECOMMENDED and n32_prereg.readings_problems() == []


def test_while_any_reading_is_unset_it_is_named(monkeypatch):
    monkeypatch.setattr(n32_prereg, "READINGS", dict.fromkeys(n32_prereg.CHOICES, OWNER_TO_SET))
    assert n32_prereg.readings_problems() == [f"{k}: {OWNER_TO_SET}" for k in n32_prereg.CHOICES]


def test_d36_holds_the_owners_words_and_marks_the_expansion_as_the_orchestrators_reading():
    text = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    d36 = text[text.index("## D-36:"):]
    assert "Decided by:** owner" in d36 and f'"{OWNER_ANSWER}"' in d36 and "the expansion is the orchestrator's" in d36
    for k, v in RECOMMENDED.items():
        assert f"`{k}` = `{v}`" in d36, k


def test_d36_flags_the_carried_conditions_and_the_builders_readings():
    """The pre-run review's findings 5 and 6 (records only): D-36 names what the owner did not choose in the ten
    answers: the combined pass needing its own guard (carried from N3.1's D-29, OD-4 `overall_guard` = `required`), the
    seed check's n = 3 (the builder's call), and OD-8's "refused" built as "not judged, never PASS"."""
    text = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    d36 = text[text.index("## D-36:"):]
    d36 = d36[:d36.index("\n## ", 1)] if "\n## " in d36[1:] else d36
    for needle in ("combined's own quality guard must hold", "carried from N3.1's D-29", "`overall_guard` = `required`",
                   "not from the ten answers", "n = 3", "`vrag.tts_questions.SEED_CHECK_N`", "the builder's call",
                   "The result is refused unless every repeat of every configuration heard the same 100 files",
                   '"refused" was built as "not judged, never PASS"', "the builder's reading", "Both fail closed",
                   "The prereg's meaning is unchanged"):
        assert needle in d36, needle
    assert n32_prereg.READINGS == RECOMMENDED, "records only: no reading changes"


def test_the_prereg_ends_with_the_dated_n32_amendment_holding_the_owners_words():
    import re

    text = (ROOT / "docs" / "prereg.md").read_text(encoding="utf-8")
    start = text.index("N3.2 amendment, 2026-12-12")
    amend = text[start:]
    heads = re.findall(r"^(N\d\.\d amendment(?: \d)?), (\d{4}-\d{2}-\d{2})", text, re.MULTILINE)
    assert heads[-1][0] == "N3.2 amendment" and [d for _, d in heads] == sorted(d for _, d in heads)
    assert OWNER_TO_SET not in amend and f'"{OWNER_ANSWER}"' in amend
    for needle in ("D-35", "D-36", "before any measured N3.2 run", "No threshold above is changed", "under 2.5 seconds",
                   "at most 2 of 100", "sha256", "seed", "N3.1", "FAIL"):
        assert needle in amend, needle
    for n, (k, v) in enumerate(RECOMMENDED.items(), start=1):
        assert f"OD-{n}, `{k}` `{v}`" in amend, k
    assert n32_prereg.prereg_problems(text) == [] and n32_prereg.run_problems() == []


def test_the_choices_are_the_spec_ods_with_the_recommendation_first():
    assert n32_prereg.RECOMMENDED == RECOMMENDED
    assert all(n32_prereg.CHOICES[k][0] == v for k, v in RECOMMENDED.items())
    spec = SPEC.read_text(encoding="utf-8")
    for n, (k, choices) in enumerate(n32_prereg.CHOICES.items(), start=1):
        line = next(ln for ln in spec.splitlines() if ln.startswith(f"- **OD-{n}, `{k}`:**"))
        assert f"`{choices[0]}` (recommended)" in line, k
        for c in choices:
            assert f"`{c}`" in line, (k, c)


def test_the_choices_are_these():
    assert n32_prereg.CHOICES == {
        "guard_reference": ("in-session", "in-session+n21-reported"),
        "seeded_audio": ("seed", "no-seed"),
        "max_drop": ("2", "0", "5"),
        "guard_metrics": ("correct+grounded+citation-check", "correct+grounded"),
        "configs": ("all-seven", "baseline+combined"),
        "latency_bar": ("under-2500", "report"),
        "rerun_scope": ("combined", "every-config", "report"),
        "same_audio_proof": ("per-turn", "manifest"),
        "guard_repeats": ("v0", "every-repeat"),
        "published": ("side-by-side", "n32-leads"),
    }


@pytest.mark.parametrize("key", list(RECOMMENDED))
def test_one_unset_or_unknown_reading_is_named(key):
    assert n32_prereg.readings_problems(dict(RECOMMENDED, **{key: OWNER_TO_SET})) == [f"{key}: {OWNER_TO_SET}"]
    bad = n32_prereg.readings_problems(dict(RECOMMENDED, **{key: "something else"}))
    assert bad == [f"{key}: 'something else' is not one of {n32_prereg.CHOICES[key]}"]


def test_a_full_set_of_readings_has_no_problem():
    assert n32_prereg.readings_problems(RECOMMENDED) == []


# ---------- the refusal while the prereg is unfilled ----------


def test_the_measured_run_refuses_while_anything_is_unfilled(monkeypatch):
    monkeypatch.setattr(n32_prereg, "READINGS", dict.fromkeys(n32_prereg.CHOICES, OWNER_TO_SET))
    problems = n32_prereg.run_problems("# Pre-registration\n")
    assert any(p.startswith("readings:") for p in problems) and any("no N3.2 amendment" in p for p in problems)


@pytest.mark.parametrize("text, needle", [
    ("# Pre-registration\n", "no N3.2 amendment"),
    ("N3.2 amendment, 2026-12-12, before any measured N3.2 run.\n- OD-1, `guard_reference` OWNER TO SET\n",
     "OWNER TO SET"),
])
def test_the_prereg_check_refuses_an_absent_or_unfilled_amendment(text, needle):
    assert any(needle in p for p in n32_prereg.prereg_problems(text))


def test_a_filled_amendment_passes_the_prereg_check():
    assert n32_prereg.prereg_problems("N3.2 amendment, 2026-12-20, before any measured N3.2 run. Filled.\n") == []


def test_the_measured_run_passes_once_the_readings_and_the_amendment_are_filled(monkeypatch):
    monkeypatch.setattr(n32_prereg, "READINGS", dict(RECOMMENDED))
    assert n32_prereg.run_problems("N3.2 amendment, 2026-12-20, before any measured N3.2 run. Filled.\n") == []


# ---------- the same-audio check ----------

IDS = [f"k8s-{n:03d}" for n in range(1, 6)]
MANIFEST = [{"id": q, "sha256": f"{n:064x}"} for n, q in enumerate(IDS, start=1)]


def _turns(ids=IDS):
    shas = {r["id"]: r["sha256"] for r in MANIFEST}
    return [{"question_id": q, "question_audio_sha256": shas[q]} for q in ids]


def test_every_repeat_that_heard_the_manifest_passes():
    repeats = {f"{c}-{r}": _turns() for c in ("baseline", "combined") for r in ("v0", "v1", "v2")}
    assert same_audio.problems(MANIFEST, repeats) == []


@pytest.mark.parametrize("edit, needle", [
    (lambda t: [dict(t[0], question_audio_sha256="f" * 64), *t[1:]], "k8s-001: question audio ffffffff"),
    (lambda t: t[1:], "k8s-001: not heard"),
    (lambda t: [*t, dict(t[0])], "k8s-001: heard 2 times"),
    (lambda t: [*t, {"question_id": "k8s-999", "question_audio_sha256": "0" * 64}], "k8s-999: not in the manifest"),
    (lambda t: [{k: v for k, v in t[0].items() if k != "question_audio_sha256"}, *t[1:]],
     "k8s-001: no question_audio_sha256"),
])
def test_a_repeat_that_did_not_hear_the_manifest_is_named(edit, needle):
    repeats = {"baseline-v0": _turns(), "combined-v1": edit(_turns())}
    problems = same_audio.problems(MANIFEST, repeats)
    assert problems and all(p.startswith("combined-v1: ") for p in problems), problems
    assert any(needle in p for p in problems), problems


def test_a_manifest_with_a_duplicate_or_bad_row_is_refused():
    assert any("duplicate" in p for p in same_audio.problems([*MANIFEST, MANIFEST[0]], {}))
    assert any("not a 64-hex sha256" in p for p in same_audio.problems([{"id": "k8s-001", "sha256": "abc"}], {}))
