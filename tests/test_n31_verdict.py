"""N3.1: the readings (D-27 set two; OD-1 to OD-5 are OWNER TO SET), the verdict per change and overall, and the
prereg amendment. Synthetic summaries; nothing here is a result."""
import json
import re
from pathlib import Path

import pytest

from vrag import evaluate, optim, optim_prereg, voice_prereg
from vrag.voice_eval import REPEATS

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "specs" / "N3.1-optimisations" / "spec.md"
RECOMMENDED = {"guard_metrics": "correct+grounded+citation-check", "guard_reference": "n21-published",
               "guard_repeats": "v0", "overall_guard": "required", "rerun_scope": "combined"}


def _summary(name, v2v, correct=73, grounded=66, check=85, answers=None, **over):
    n = 100
    s = {"opt_config": name, "simulated": False, "rubric_version": evaluate.RUBRIC_VERSION, "n_questions": n,
         "voice_to_voice_values_ms": list(v2v), "wer_per_question": [[0, 10]] * n,
         "counts": {"correct": correct, "grounded_correct": grounded, "citation_check_ok": check},
         "latency_ms": {"rerank": {"p50": 400.0}, "ttft": {"p50": 900.0}, "voice_to_voice": {"p50": None}},
         "n_fallback": 15, "n_partial_spoken": 0, "answers_sha256": answers or [f"a{i}" for i in range(n)],
         **dict.fromkeys(optim.OPT_FAILURE_COUNTS, 0)}
    s.update(over)
    return s


def _all(p50s=None, **per):
    """Every configuration's three repeats, each with 100 voice-to-voice values centred on its p50."""
    p50s = p50s or {"baseline": 4878.0, "o1-short": 4000.0, "o2-specdec": 4100.0, "o3-rerank": 4400.0,
                    "o4-ttft": 4300.0, "o5-sentence": 3500.0, "combined": 2300.0}
    out = {}
    for name, p50 in p50s.items():
        vals = [p50 - 50 + i for i in range(100)]  # nearest-rank p50 of 300 pooled = the 150th = p50 - 1
        out[name] = {rep: _summary(name, vals, **per.get(name, {})) for rep in REPEATS}
    return out


OWNER_ANSWER = "Accept all (Recommended)"  # D-29: the owner's answer to OD-1 to OD-5, 2026-12-11
TIMING_ANSWER = "Whenever it fits (Recommended)"  # D-29: the run timing


def test_the_readings_are_the_owners_answers_and_nothing_else():
    """D-29: the owner accepted every recommendation; READINGS holds exactly them. Before D-29 every reading was OWNER
    TO SET (the builder set none); an unset reading is still refused with its own message."""
    assert set(optim_prereg.CHOICES) == set(RECOMMENDED)
    assert optim_prereg.READINGS == RECOMMENDED and optim_prereg.readings_problems() == []
    unset = dict.fromkeys(optim_prereg.CHOICES, optim_prereg.OWNER_TO_SET)
    assert optim_prereg.readings_problems(unset) == [f"{k}: OWNER TO SET" for k in RECOMMENDED]
    for k, v in RECOMMENDED.items():
        assert v in optim_prereg.CHOICES[k], k


def test_d29_records_the_owners_words_and_the_mapping_as_the_orchestrators_reading():
    text = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    d29 = text[text.index("## D-29:"):]
    assert f'"{OWNER_ANSWER}"' in d29 and f'"{TIMING_ANSWER}"' in d29
    assert "orchestrator's reading" in d29
    for n, (k, v) in enumerate(RECOMMENDED.items(), start=1):
        assert f"OD-{n} `{k}` = `{v}`" in d29, k


def test_the_verdict_cli_computes_with_the_owners_readings(tmp_path):
    run = "n31-20261212T000000Z"
    for name, reps in _all().items():
        for rep, s in reps.items():
            (tmp_path / f"{run}-{name}-{rep}").mkdir()
            (tmp_path / f"{run}-{name}-{rep}" / "summary.json").write_text(json.dumps(s))
    assert optim.main(["verdict", "--raw", str(tmp_path), "--run", run]) == 0, "the readings are set (D-29)"
    v = json.loads((tmp_path / f"{run}-verdict.json").read_text())
    assert v["readings"] == RECOMMENDED and v["overall"]["pass"] is True


def test_a_reading_outside_its_choices_is_refused():
    bad = dict(RECOMMENDED, guard_metrics="correct")
    assert optim_prereg.readings_problems(bad) == ["guard_metrics: 'correct' is not one of " +
                                                    repr(optim_prereg.CHOICES["guard_metrics"])]
    with pytest.raises(optim.VerdictError, match="guard_metrics"):
        optim.opt_verdict(_all(), "n31-x", bad)


def test_repeats_of_different_sizes_are_not_judged():
    data = _all()
    data["o1-short"]["v2"]["n_questions"] = 99
    v = optim.opt_verdict(data, "n31-x", RECOMMENDED)
    assert v["configs"]["o1-short"]["judged"] is False and "differs" in v["configs"]["o1-short"]["why"]


def test_the_owner_set_values_are_d27s_and_the_prereg():
    assert optim_prereg.GUARD_MAX_DROP == 2 and optim_prereg.V2V_P50_MAX_MS == voice_prereg.V2V_P50_MAX_MS == 2500
    assert optim_prereg.SPEAK_MODE == "per-sentence-pass" and optim_prereg.LATENCY_POOLING == "pooled"


def test_the_spec_lists_every_open_decision_with_its_choices_and_a_recommendation():
    text = SPEC.read_text(encoding="utf-8")
    for n, (k, rec) in enumerate(RECOMMENDED.items(), start=1):
        m = re.search(rf"\*\*OD-{n}, `{k}`:.*?Recommended: `([^`]+)`", text, re.DOTALL)
        assert m and m.group(1) == rec, k
        for choice in optim_prereg.CHOICES[k]:
            assert f"`{choice}`" in text, choice


def test_the_n21_reference_is_the_committed_run():
    raw = ROOT / "results" / "raw"
    s = json.loads((raw / "n21-20261210T190959Z-v0" / "summary.json").read_text())
    v = json.loads((raw / "n21-20261210T190959Z-prereg.json").read_text())
    ref = optim.N21_REFERENCE
    assert ref["run"] == "n21-20261210T190959Z" and ref["v2v_p50_ms"] == v["latency"]["p50_ms"] == 4878.058
    assert ref["counts"] == {k: s["counts"][k] for k in ("correct", "grounded_correct", "citation_check_ok")}
    assert ref["counts"] == {"correct": 73, "grounded_correct": 66, "citation_check_ok": 85}


def test_the_verdict_refuses_unset_readings():
    with pytest.raises(optim.VerdictError, match="OWNER TO SET"):
        optim.opt_verdict(_all(), "n31-x", dict.fromkeys(RECOMMENDED, optim_prereg.OWNER_TO_SET))


def test_each_change_is_reported_before_and_after_against_the_in_session_baseline():
    v = optim.opt_verdict(_all(), "n31-x", RECOMMENDED)
    assert set(v["changes"]) == set(optim.CHANGES)
    o1 = v["changes"]["short-answer"]
    assert o1["config"] == "o1-short" and o1["before_ms"] == 4877.0 and o1["after_ms"] == 3999.0
    assert o1["delta_ms"] == pytest.approx(-878.0) and o1["n21_before_ms"] == 4878.058
    assert o1["guard_pass"] is True and o1["pass"] is True
    assert v["overall"]["p50_ms"] == 2299.0 and v["overall"]["latency_pass"] is True and v["overall"]["pass"] is True


@pytest.mark.parametrize("drop, ok", [(0, True), (2, True), (3, False)])
def test_the_guard_allows_a_drop_of_two_and_no_more(drop, ok):
    v = optim.opt_verdict(_all(**{"o3-rerank": {"correct": 73 - drop}}), "n31-x", RECOMMENDED)
    assert v["changes"]["rerank-fewer"]["guard_pass"] is ok


@pytest.mark.parametrize("metrics, ok", [("correct+grounded", True), ("correct+citation-check", False),
                                         ("correct+grounded+citation-check", False)])
def test_the_guard_reads_the_counts_od1_names(metrics, ok):
    v = optim.opt_verdict(_all(**{"o2-specdec": {"check": 82}}), "n31-x", dict(RECOMMENDED, guard_metrics=metrics))
    assert v["changes"]["spec-decode"]["guard_pass"] is ok


@pytest.mark.parametrize("reference, ok", [("n21-published", True), ("in-session-baseline", False), ("both", False)])
def test_the_guard_reference_is_od2s(reference, ok):
    per = {"baseline": {"correct": 80}, "o4-ttft": {"correct": 77}}  # 4 above N2.1, 3 below this session's baseline
    v = optim.opt_verdict(_all(**per), "n31-x", dict(RECOMMENDED, guard_reference=reference))
    assert v["changes"]["ttft"]["guard_pass"] is ok


def test_the_guard_repeats_are_od3s():
    data = _all()
    data["o5-sentence"]["v2"] = _summary("o5-sentence", data["o5-sentence"]["v2"]["voice_to_voice_values_ms"], correct=70)
    assert optim.opt_verdict(data, "n31-x", RECOMMENDED)["changes"]["per-sentence"]["guard_pass"] is True
    v = optim.opt_verdict(data, "n31-x", dict(RECOMMENDED, guard_repeats="every-repeat"))
    assert v["changes"]["per-sentence"]["guard_pass"] is False


@pytest.mark.parametrize("p50, ok", [(2499.0, True), (2501.0, False)])
def test_the_overall_bar_is_strictly_under_2500_ms(p50, ok):
    v = optim.opt_verdict(_all(dict(_all_p50(), combined=p50)), "n31-x", RECOMMENDED)
    assert v["overall"]["p50_ms"] == p50 - 1 and v["overall"]["latency_pass"] is (p50 - 1 < 2500)


def _all_p50():
    return {"baseline": 4878.0, "o1-short": 4000.0, "o2-specdec": 4100.0, "o3-rerank": 4400.0, "o4-ttft": 4300.0,
            "o5-sentence": 3500.0, "combined": 2300.0}


def test_exactly_2500_fails():
    v = optim.opt_verdict(_all(dict(_all_p50(), combined=2501.0)), "n31-x", RECOMMENDED)
    assert v["overall"]["p50_ms"] == 2500.0 and v["overall"]["latency_pass"] is False and v["overall"]["pass"] is False


@pytest.mark.parametrize("overall_guard, ok", [("required", False), ("reported", True)])
def test_whether_the_combined_pass_needs_its_guard_is_od4s(overall_guard, ok):
    v = optim.opt_verdict(_all(combined={"grounded": 60}), "n31-x", dict(RECOMMENDED, overall_guard=overall_guard))
    assert v["overall"]["latency_pass"] is True and v["overall"]["guard_pass"] is False and v["overall"]["pass"] is ok


@pytest.mark.parametrize("scope, change_ok, overall_ok", [("combined", True, False), ("every-config", False, False),
                                                          ("report", True, True)])
def test_the_rerun_line_is_od5s(scope, change_ok, overall_ok):
    data = _all()
    for name in ("o1-short", "combined"):
        data[name]["v1"] = _summary(name, data[name]["v1"]["voice_to_voice_values_ms"], correct=70)
    v = optim.opt_verdict(data, "n31-x", dict(RECOMMENDED, rerun_scope=scope))
    assert v["configs"]["o1-short"]["rerun"]["pass"] is False
    assert v["changes"]["short-answer"]["pass"] is change_ok and v["overall"]["pass"] is overall_ok


@pytest.mark.parametrize("bad", [*({k: 1} for k in optim.OPT_FAILURE_COUNTS), {"simulated": True},
                                 {"rubric_version": "vrag-evalkit-2"}, {"opt_config": "baseline"},
                                 {"voice_to_voice_values_ms": []}, {"n_questions": 0}])
def test_a_configuration_with_a_failed_or_simulated_repeat_is_not_judged(bad):
    data = _all()
    data["combined"]["v1"] = _summary("combined", data["combined"]["v1"]["voice_to_voice_values_ms"], **bad)
    v = optim.opt_verdict(data, "n31-x", RECOMMENDED)
    assert v["configs"]["combined"]["judged"] is False and v["configs"]["combined"]["why"]
    assert v["overall"]["pass"] is None and v["overall"]["latency_pass"] is None


def test_a_missing_configuration_is_not_judged_and_the_others_still_are():
    data = _all()
    del data["o2-specdec"]
    v = optim.opt_verdict(data, "n31-x", RECOMMENDED)
    assert v["configs"]["o2-specdec"]["judged"] is False and v["changes"]["spec-decode"]["pass"] is None
    assert v["changes"]["short-answer"]["pass"] is True


def test_a_missing_baseline_leaves_every_before_after_unjudged():
    data = _all()
    del data["baseline"]
    v = optim.opt_verdict(data, "n31-x", RECOMMENDED)
    assert all(c["before_ms"] is None and c["delta_ms"] is None for c in v["changes"].values())
    assert v["overall"]["latency_pass"] is True, "the overall bar needs only the combined configuration"


def test_answers_identical_to_the_baseline_are_counted():
    answers = [f"a{i}" for i in range(100)]
    data = _all(**{"o2-specdec": {"answers": answers[:97] + ["x", "y", "z"]}})
    v = optim.opt_verdict(data, "n31-x", RECOMMENDED)
    assert v["configs"]["o2-specdec"]["identical_answers_to_baseline"] == 97
    assert v["configs"]["baseline"]["identical_answers_to_baseline"] == 100


def test_the_verdict_cli_writes_the_file_and_refuses_while_unset(tmp_path, monkeypatch):
    run = "n31-20261212T000000Z"
    for name, reps in _all().items():
        for rep, s in reps.items():
            (tmp_path / f"{run}-{name}-{rep}").mkdir()
            (tmp_path / f"{run}-{name}-{rep}" / "summary.json").write_text(json.dumps(s))
    monkeypatch.setattr(optim_prereg, "READINGS", dict.fromkeys(RECOMMENDED, optim_prereg.OWNER_TO_SET))
    assert optim.main(["verdict", "--raw", str(tmp_path), "--run", run]) == 1
    assert not (tmp_path / f"{run}-verdict.json").exists()
    monkeypatch.setattr(optim_prereg, "READINGS", dict(RECOMMENDED))
    assert optim.main(["verdict", "--raw", str(tmp_path), "--run", run]) == 0
    v = json.loads((tmp_path / f"{run}-verdict.json").read_text())
    assert v["overall"]["pass"] is True and v["readings"] == RECOMMENDED


def test_the_prereg_has_the_dated_n31_amendment():
    text = (ROOT / "docs" / "prereg.md").read_text(encoding="utf-8")
    start = text.index("N3.1 amendment, 2026-12-11")
    # Its own section: from its heading to the next amendment heading (N4.1's follows it; D-31), or the end.
    nxt = re.search(r"^N\d\.\d amendment", text[start + 1:], re.MULTILINE)
    amend = text[start:start + 1 + nxt.start()] if nxt else text[start:]
    for needle in ("D-27", "D-28", "voice-to-voice p50", "under 2.5 seconds", "at most 2 of 100",
                   "OD-1", "OD-5", "before any measured N3.1 run"):
        assert needle in amend, needle
    assert "OWNER TO SET" not in amend, "every slot is filled (D-29)"
    assert "D-29" in amend and f'"{OWNER_ANSWER}"' in amend, "the amendment holds the owner's words"
    for k, v in RECOMMENDED.items():
        assert f"{k} `{v}`" in amend, k
    assert "73 correct, 66 grounded-correct and 85 citation-check passes" in amend
    for n, change in enumerate(("Shorter answers", "Speculative decoding", "Fewer rerank candidates",
                                "Faster time to first token", "Per-sentence speaking"), start=1):
        assert re.search(rf"^- Change {n}, {change}", amend, re.MULTILINE), change
    assert "under 2.5 seconds" in text[:start], "the threshold above is unchanged"
