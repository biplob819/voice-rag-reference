"""N3.2: vrag.n32.verdict on fabricated summaries, turns and manifests (the pre-run review's findings 1 to 3): the
combined pass needs its own guard and its rerun, a bad or empty manifest means nothing is judged, and a repeat with a
summary but no turns has no audio proof, so its configuration is not judged. Nothing here is a result."""
import pytest

from vrag import evaluate, n32, n32_prereg, optim
from vrag.voice_eval import REPEATS

N = 100
QIDS = [f"q{i:03d}" for i in range(N)]
SHAS = [f"{i:064x}" for i in range(N)]
P50 = {"baseline": 4878.0, "o1-short": 4000.0, "o2-specdec": 4100.0, "o3-rerank": 4400.0, "o4-ttft": 4300.0,
       "o5-sentence": 3500.0, "combined": 2300.0}


def _summary(name, p50, **counts):
    return {"opt_config": name, "simulated": False, "rubric_version": evaluate.RUBRIC_VERSION, "n_questions": N,
            "voice_to_voice_values_ms": [p50 - 50 + i for i in range(N)],
            "counts": {"correct": 73, "grounded_correct": 66, "citation_check_ok": 85, **counts},
            "latency_ms": {"voice_to_voice": {"p50": None}}, "n_fallback": 0, "n_partial_spoken": 0,
            "answers_sha256": [f"a{i}" for i in range(N)], **dict.fromkeys(optim.OPT_FAILURE_COUNTS, 0)}


def _summaries(**counts):
    """{configuration: {repeat: summary}}; `counts` = {"<config>-<repeat>": {count: value}} overrides."""
    return {name: {rep: _summary(name, p50, **counts.get(f"{name}-{rep}", {})) for rep in REPEATS}
            for name, p50 in P50.items()}


def _manifest():
    return [{"id": q, "sha256": s} for q, s in zip(QIDS, SHAS, strict=True)]


def _turns():
    return {f"{name}-{rep}": [{"question_id": q, "question_audio_sha256": s} for q, s in zip(QIDS, SHAS, strict=True)]
            for name in P50 for rep in REPEATS}


def _verdict(summaries=None, manifest=None, turns=None):
    return n32.verdict(_summaries() if summaries is None else summaries, "n32-x", n32_prereg.READINGS,
                       _manifest() if manifest is None else manifest, _turns() if turns is None else turns)


def test_the_fabricated_run_passes():
    v = _verdict()
    o = v["overall"]
    assert v["same_audio"] == {"problems": [], "not_judged": [], "turns_checked": 21 * N}
    assert o["latency_pass"] is True and o["guard_pass"] is True and o["rerun_pass"] is True and o["pass"] is True


# ---------- finding 1: the combined pass needs its own guard and its rerun ----------


@pytest.mark.parametrize("metric, base, fall", [("correct", 73, 3), ("grounded_correct", 66, 3),
                                                ("citation_check_ok", 85, 3), ("correct", 73, 2)])
def test_the_combined_pass_needs_its_own_guard_against_the_in_session_baseline(metric, base, fall):
    """Combined's v0 falls `fall` below the in-session baseline's v0 on one count (on every repeat, so the rerun holds);
    a fall of 3 fails the guard and so the N3.2 pass, a fall of 2 does not. Caught: overall_guard "reported"."""
    v = _verdict(_summaries(**{f"combined-{rep}": {metric: base - fall} for rep in REPEATS}))
    o = v["overall"]
    assert o["latency_pass"] is True and o["rerun_pass"] is True
    if fall >= 3:
        assert o["guard_pass"] is False and o["pass"] is False
    else:
        assert o["guard_pass"] is True and o["pass"] is True


@pytest.mark.parametrize("metric, base", [("correct", 73), ("grounded_correct", 66)])
def test_the_combined_pass_needs_its_rerun(metric, base):
    """Combined's v1 is 3 below its v0 on one rerun count (v0 is the baseline's, so the guard holds): the rerun fails
    and so the N3.2 pass. Caught: rerun_scope forced to "report"."""
    v = _verdict(_summaries(**{"combined-v1": {metric: base - 3}}))
    o = v["overall"]
    assert o["latency_pass"] is True and o["guard_pass"] is True
    assert o["rerun_pass"] is False and o["pass"] is False


def test_a_rerun_within_2_passes():
    v = _verdict(_summaries(**{"combined-v1": {"correct": 71, "grounded_correct": 64}}))
    assert v["overall"]["rerun_pass"] is True and v["overall"]["pass"] is True


# ---------- finding 2: a bad manifest row means nothing is judged ----------


@pytest.mark.parametrize("edit, needle", [
    (lambda rows: rows + [dict(rows[5])], "duplicate row"),
    (lambda rows: rows[:5] + [{"id": rows[5]["id"], "sha256": "x" * 64}] + rows[6:], "not a 64-hex sha256"),
    (lambda rows: rows[:5] + [{"id": rows[5]["id"]}] + rows[6:], "not a 64-hex sha256"),
    (lambda rows: [], "no rows"),
])
def test_a_duplicate_malformed_or_empty_manifest_means_nothing_is_judged(edit, needle):
    v = _verdict(manifest=edit(_manifest()))
    assert any(p.startswith("manifest:") and needle in p for p in v["same_audio"]["problems"]), v["same_audio"]
    assert v["same_audio"]["not_judged"] == list(optim.CONFIGS)
    assert not any(c["judged"] for c in v["configs"].values())
    assert v["overall"]["pass"] is None and all(d["pass"] is None for d in v["changes"].values())


# ---------- finding 3: every summarised repeat needs its audio proof ----------


@pytest.mark.parametrize("missing", ["o3-rerank-v2", "baseline-v1", "combined-v0"])
def test_a_repeat_with_a_summary_but_no_turns_has_no_audio_proof_and_is_not_judged(missing):
    turns = _turns()
    del turns[missing]
    v = _verdict(turns=turns)
    name = missing.rsplit("-", 1)[0]
    assert f"{missing}: no turns, so no audio proof" in v["same_audio"]["problems"], v["same_audio"]
    assert v["same_audio"]["not_judged"] == [name] and not v["configs"][name]["judged"]
    if name in ("baseline", "combined"):
        assert v["overall"]["pass"] is None, "the N3.2 pass is on the same audio as its baseline"
    else:
        assert v["overall"]["pass"] is True and v["configs"]["combined"]["judged"]


# ---------- finding 7: N2.1's numbers in verdict.json are reported only ----------


def test_n21s_reference_and_before_ms_are_reported_only():
    """Every configuration far below N2.1's published counts (73, 66, 85) but level with the in-session baseline:
    N3.2 still passes, so verdict.json's `reference` and `n21_before_ms` judge nothing (OD-1, in-session)."""
    low = {"correct": 50, "grounded_correct": 40, "citation_check_ok": 60}
    v = _verdict(_summaries(**{f"{n}-{r}": low for n in P50 for r in REPEATS}))
    assert v["overall"]["pass"] is True and all(d["pass"] is True for d in v["changes"].values())
    assert v["reference"] == optim.N21_REFERENCE
    assert {d["n21_before_ms"] for d in v["changes"].values()} == {optim.N21_REFERENCE["v2v_p50_ms"]}
