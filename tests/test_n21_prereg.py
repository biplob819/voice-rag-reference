"""N2.1: the owner's readings of the prereg for the voice verdict, and the verdict itself.

The readings in vrag.voice_prereg are the owner's answers of 2026-12-09 (D-19), 2026-12-10 (D-20), the owner's design
A of 2026-12-10 (D-22) and the answers to OD-1 and OD-2 (D-24); the builder set none of them on its own. The verdict tests below pass readings in explicitly;
they never change the module's values.
"""
import copy
from pathlib import Path

import pytest

from vrag import voice_eval, voice_prereg, wer_sets
from vrag.tts_questions import PIPER_NAME
from vrag.voice_eval import VerdictError, main, voice_verdict

ROOT = Path(__file__).resolve().parents[1]

OWNER_ANSWERS = {  # D-19 (2026-12-09), D-20 (2026-12-10: speak only a passing answer), D-22 (2026-12-10: design A)
    "wer_set": "heysquad-human-validation",
    "wer_check": "librispeech-test-clean",
    "loop_audio": "piper-ljspeech-high",
    "wer_aggregate": "corpus",
    "latency_pooling": "pooled",
    "speak_mode": "after-check-pass",
    "voice_quality": "report",
    "speech_models": "confirmed",
    "wer_suspect_rows": "report",  # D-24: "Keep all, report the 52 (Recommended)"
    "wer_check_bound": "none",  # D-24: "Report only, no bound (Recommended)"
}


def test_the_readings_are_the_owners_answers():
    """Unconditional (L-2): changes only with a recorded owner decision, in a commit that changes this test."""
    assert set(voice_prereg.READINGS) == set(voice_prereg.CHOICES)
    assert voice_prereg.READINGS == OWNER_ANSWERS
    assert voice_prereg.readings_problems() == []
    assert "question_audio" not in voice_prereg.CHOICES, "D-21: no recordings; D-22 split it into the WER set and loop audio"
    decisions = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    assert "## D-19" in decisions and "Parakeet v3 + Kokoro (Recommended)" in decisions
    assert "## D-20" in decisions and "Speak a fixed fallback (Recommended)" in decisions
    assert "## D-22" in decisions and "A, go with the recommended design" in decisions
    assert "## D-24" in decisions and "Keep all, report the 52 (Recommended)" in decisions
    assert "Report only, no bound (Recommended)" in decisions


def test_the_prereg_amendment_records_d22_slot_by_slot():
    """docs/prereg.md has the dated D-22 amendment: the judged set at its commit, all rows, corpus WER, the question
    text as the reference; LibriSpeech and the Piper loop audio reported; the thresholds unchanged."""
    prereg = (ROOT / "docs" / "prereg.md").read_text(encoding="utf-8")
    amendment = prereg.split("N2.1 amendment, 2026-12-10", 1)[1]
    hs, ls = wer_sets.HEYSQUAD, wer_sets.LIBRISPEECH
    from vrag import tts_questions as tq

    for needle in ("D-22", hs.repo_id, hs.revision, "validation split", f"all {hs.n_rows:,} rows", "corpus WER",
                   "original `question` text", "`transcription`", "normaliser", "not judged", ls.repo_id, ls.revision,
                   f"all {ls.n_rows:,} utterances", "1.93%", tq.PIPER_PACKAGE.replace("==", " "), tq.PIPER_VOICE, tq.PIPER_VOICES_REPO,
                   tq.PIPER_VOICES_REVISION, "No threshold above is changed", "ids, counts, aggregates and attribution"):
        assert needle in amendment, needle
    for line in ("End-to-end voice-to-voice latency p50 under 2.5 seconds.",
                 "ASR word error rate under 8% on the recorded questions."):
        assert prereg.count(line) == 1, "the owner's threshold lines stay word for word"


def test_the_readings_command_exits_0_once_every_reading_is_set(capsys):
    assert main(["readings"]) == 0
    out = capsys.readouterr().out
    assert all(f"{k}: {v}" in out for k, v in OWNER_ANSWERS.items())


def test_the_readings_command_exits_1_while_any_reading_is_unset(capsys, monkeypatch):
    monkeypatch.setattr(voice_eval, "READINGS", dict.fromkeys(OWNER_ANSWERS, voice_prereg.OWNER_TO_SET))
    assert main(["readings"]) == 1
    out = capsys.readouterr().out
    assert all(k in out for k in OWNER_ANSWERS) and "OWNER TO SET" in out


def test_a_reading_outside_its_choices_is_a_problem():
    good = {k: v[0] for k, v in voice_prereg.CHOICES.items()}
    assert voice_prereg.readings_problems(good) == []
    for k in good:
        bad = dict(good, **{k: "something else"})
        assert voice_prereg.readings_problems(bad) == [f"{k}: 'something else' is not one of {voice_prereg.CHOICES[k]}"]
        missing = {kk: vv for kk, vv in good.items() if kk != k}
        assert voice_prereg.readings_problems(missing) == [f"{k}: OWNER TO SET"]


def test_the_thresholds_are_the_prereg_words():
    prereg = (ROOT / "docs" / "prereg.md").read_text()
    assert "voice-to-voice latency p50 under 2.5 seconds" in prereg and voice_prereg.V2V_P50_MAX_MS == 2500
    assert "word error rate under 8%" in prereg and voice_prereg.WER_MAX_PCT == 8


# ---------- the verdict, on hand-made summaries ----------


def _summary(errors=60, ref_words=1500, v2v=(1000, 2000, 3000), correct=88, grounded=68, per_q=None,
             source="synthesised", synthesiser=PIPER_NAME):
    return {"simulated": False, "n_questions": 100, "rubric_version": "vrag-evalkit-3",
            "counts": {"correct": correct, "grounded_correct": grounded},
            "n_llm_errors": 0, "n_degenerate": 0, "n_bad_logprob": 0, "n_asr_errors": 0, "n_tts_errors": 0,
            "n_bad_audio": 0, "wer_counts": {"errors": errors, "ref_words": ref_words},
            "wer_per_question": per_q or [[errors // 100, ref_words // 100]] * 100,
            "voice_to_voice_values_ms": list(v2v), "audio_sources": {source: 100}, "audio_synthesiser": synthesiser,
            "speak_mode": "after-check-pass"}


def _runs(**kw):
    return {rep: _summary(**kw) for rep in ("v0", "v1", "v2")}


def _set_rows(ws, errors, ref_per_row=10, per_row=None):
    """ws.n_rows rows of `ref_per_row` reference words; `errors` substitutions spread one per row from the top."""
    if per_row is not None:
        return [[f"r{i}", e, 0, 0, r] for i, (e, r) in enumerate(per_row)]
    return [[f"r{i}", 1 if i < errors else 0, 0, 0, ref_per_row] for i in range(ws.n_rows)]


def _record(ws, errors=0, per_row=None, **edit):
    rec = wer_sets.make_record(ws, _set_rows(ws, errors, per_row=per_row), asr_model=voice_eval.ASR_MODEL,
                               asr_revision=voice_eval.ASR_REVISION, asr_precision="float32", simulated=False)
    rec.update(edit)
    return rec


def _wer(heysquad_errors=0, librispeech_errors=0, **kw):
    return {wer_sets.HEYSQUAD.name: _record(wer_sets.HEYSQUAD, heysquad_errors, **kw),
            wer_sets.LIBRISPEECH.name: _record(wer_sets.LIBRISPEECH, librispeech_errors)}


def _suspect(ids):
    return dict(wer_sets.load_suspect(), ids=sorted(ids), n=len(ids))


READ = dict(OWNER_ANSWERS)
N_REF = wer_sets.HEYSQUAD.n_rows * 10  # 41,580 reference words in the hand-made judged set


def test_the_verdict_refuses_unset_readings():
    with pytest.raises(VerdictError, match="OWNER TO SET"):
        voice_verdict(_runs(), "n21-x", dict.fromkeys(voice_prereg.CHOICES, voice_prereg.OWNER_TO_SET), _wer())


def test_wer_is_judged_on_the_heysquad_record_strictly_under_the_bar_on_integer_counts():
    under = N_REF * 8 // 100 - 1                                                      # 3,325 of 41,580: 7.997%
    v = voice_verdict(_runs(errors=900), "n21-x", READ, _wer(heysquad_errors=under))
    assert v["wer"]["pass"] is True and v["wer"]["set"] == "heysquad-human-validation" and v["wer"]["errors"] == under
    assert v["wer"]["ref_words"] == N_REF and v["wer"]["n_rows"] == wer_sets.HEYSQUAD.n_rows
    assert v["wer"]["revision"] == wer_sets.HEYSQUAD.revision
    exact = voice_verdict(_runs(), "n21-x", READ, _wer(heysquad_errors=N_REF * 8 // 100 + 1))       # just over 8%
    assert exact["wer"]["pass"] is False and exact["prereg_pass"] is False
    eight = _record(wer_sets.HEYSQUAD, per_row=[(2, 25)] * wer_sets.HEYSQUAD.n_rows)  # exactly 8.00% is not under 8%
    v8 = voice_verdict(_runs(), "n21-x", READ, {**_wer(), wer_sets.HEYSQUAD.name: eight})
    assert v8["wer"]["corpus_pct"] == 8.0 and v8["wer"]["pass"] is False


def test_the_loop_and_librispeech_wer_are_reported_never_judged():
    v = voice_verdict(_runs(errors=900, ref_words=1500), "n21-x", READ, _wer(librispeech_errors=2620))
    assert v["wer"]["pass"] is True, "60% WER on the loop's Piper audio does not touch the judged line"
    ls = v["wer_reported"]["librispeech-test-clean"]
    assert ls["judged"] is False and ls["corpus_pct"] == 10.0 and ls["published_pct"] == 1.93
    loop = v["wer_reported"]["k8s-loop-piper"]
    assert loop["judged"] is False and loop["corpus_pct"] == 60.0 and loop["synthesiser"] == PIPER_NAME
    assert v["prereg_pass"] is True


def test_the_suspect_rows_wer_is_reported_on_the_frozen_ids_never_judged():
    """D-24: every row stays judged; the WER on the frozen suspect ids is a separate, reported number."""
    ids = [f"r{i}" for i in range(0, 40, 4)]                     # 10 rows, 3 of them with a substitution
    v = voice_verdict(_runs(), "n21-x", READ, _wer(heysquad_errors=9), suspect=_suspect(ids))
    sus = v["wer_reported"]["heysquad-suspect-rows"]
    assert sus["judged"] is False and sus["computed"] is True and sus["n_rows"] == 10
    assert sus["errors"] == 3 and sus["ref_words"] == 100 and sus["corpus_pct"] == 3.0
    assert sus["list"] == wer_sets.SUSPECT_REL and sus["list_sha256"] == wer_sets.SUSPECT_SHA256
    assert v["wer"]["n_rows"] == wer_sets.HEYSQUAD.n_rows and v["wer"]["errors"] == 9, "nothing is excluded"
    bad = voice_verdict(_runs(), "n21-x", READ, _wer(heysquad_errors=9), suspect=_suspect(["r1", "not-a-row"]))
    miss = bad["wer_reported"]["heysquad-suspect-rows"]
    assert miss["computed"] is False and "not-a-row" in miss["why"] and bad["prereg_pass"] is True


def test_the_committed_suspect_list_is_the_default():
    v = voice_verdict(_runs(), "n21-x", READ, _wer())
    sus = v["wer_reported"]["heysquad-suspect-rows"]
    assert sus["n_rows"] == wer_sets.load_suspect()["n"] and sus["list_sha256"] == wer_sets.SUSPECT_SHA256


def test_mean_wer_reading():
    n = wer_sets.HEYSQUAD.n_rows
    under = _record(wer_sets.HEYSQUAD, per_row=[(1, 10)] * (n * 79 // 100) + [(0, 10)] * (n - n * 79 // 100))
    v = voice_verdict(_runs(), "n21-x", dict(READ, wer_aggregate="mean"), {**_wer(), wer_sets.HEYSQUAD.name: under})
    assert v["wer"]["aggregate"] == "mean" and v["wer"]["mean_pct"] < 8 and v["wer"]["pass"] is True
    over = _record(wer_sets.HEYSQUAD, per_row=[(1, 10)] * (n * 81 // 100) + [(0, 10)] * (n - n * 81 // 100))
    v = voice_verdict(_runs(), "n21-x", dict(READ, wer_aggregate="mean"), {**_wer(), wer_sets.HEYSQUAD.name: over})
    assert v["wer"]["pass"] is False


def test_latency_pooling_readings():
    runs = _runs()
    runs["v2"]["voice_to_voice_values_ms"] = [2000, 2600, 2700]
    pooled = voice_verdict(runs, "n21-x", READ, _wer())["latency"]
    assert pooled["p50_ms"] == 2000 and pooled["pass"] is True                      # nearest-rank: 5th of 9 values
    each = voice_verdict(runs, "n21-x", dict(READ, latency_pooling="each-repeat"), _wer())["latency"]
    assert each["pass"] is False and each["p50_ms_per_repeat"] == {"v0": 2000, "v1": 2000, "v2": 2600}
    runs = _runs(v2v=(2500, 2500, 2500))
    assert voice_verdict(runs, "n21-x", READ, _wer())["latency"]["pass"] is False, "2.5 s is not under 2.5 s"


def test_the_seeded_rerun_and_the_quality_readings():
    runs = _runs()
    runs["v1"]["counts"] = {"correct": 85, "grounded_correct": 68}
    v = voice_verdict(runs, "n21-x", READ, _wer())
    assert v["rerun"]["answer_correctness"] == {"diff": 3, "pass": False} and v["rerun_pass"] is False
    assert v["quality"]["judged"] is False and v["quality"]["pass"] is None
    judged = voice_verdict(_runs(), "n21-x", dict(READ, voice_quality="judge"), _wer())["quality"]
    assert judged["judged"] is True and judged["answer_correctness_pass"] is True and judged["pass"] is False


def test_the_loop_audio_must_be_the_readings_synthesiser():
    for runs, why in ((_runs(source="recorded"), "synthesised"), (_runs(synthesiser="fake-tts"), "piper")):
        with pytest.raises(VerdictError, match=why):
            voice_verdict(runs, "n21-x", READ, _wer())


def test_prereg_pass_needs_every_judged_line():
    assert voice_verdict(_runs(), "n21-x", READ, _wer())["prereg_pass"] is True
    assert voice_verdict(_runs(), "n21-x", READ, _wer(heysquad_errors=N_REF // 10))["prereg_pass"] is False
    runs = _runs(v2v=(2600, 2700, 2800))
    assert voice_verdict(runs, "n21-x", READ, _wer())["prereg_pass"] is False


@pytest.mark.parametrize("breakage, why", [
    (lambda w: w.pop("heysquad-human-validation"), "heysquad-human-validation: no record"),
    (lambda w: w["heysquad-human-validation"].update(n_asr_errors=1), "n_asr_errors"),
    (lambda w: w["heysquad-human-validation"].update(simulated=True), "simulated"),
    (lambda w: w["heysquad-human-validation"].update(revision="0" * 40), "revision"),
    (lambda w: w["heysquad-human-validation"]["rows"].pop(), "rows"),
    (lambda w: w["heysquad-human-validation"].update(wer=0.5), "recomputed"),
    (lambda w: w["heysquad-human-validation"].update(stopped="incomplete: 1200 of 4158 rows"), "stopped"),
    (lambda w: w["heysquad-human-validation"].update(asr_revision="0" * 40), "asr_revision"),
])
def test_a_judged_record_that_cannot_be_judged_leaves_wer_not_judged_and_the_other_lines_stand(breakage, why):
    """Pre-run review 3, major 1: a failed or killed WER step never takes the latency and rerun lines with it. The
    WER line is not judged (D-13), so the prereg as a whole is not judged; the other lines are computed."""
    wer = copy.deepcopy(_wer())
    breakage(wer)
    v = voice_verdict(_runs(), "n21-x", READ, wer)
    assert v["wer"]["judged"] is False and v["wer"]["pass"] is None and why in v["wer"]["why"]
    assert v["latency"]["pass"] is True and v["rerun_pass"] is True
    assert v["prereg_pass"] is None
    assert v["wer_reported"]["heysquad-suspect-rows"]["computed"] is False


@pytest.mark.parametrize("breakage, why", [
    (lambda w: w.pop("librispeech-test-clean"), "no record"),
    (lambda w: w["librispeech-test-clean"].update(stopped="3 consecutive ASR errors"), "stopped"),
    (lambda w: w["librispeech-test-clean"].update(n_asr_errors=2), "n_asr_errors"),
    (lambda w: w["librispeech-test-clean"]["rows"].pop(), "rows"),
    (lambda w: w["librispeech-test-clean"].update(revision="0" * 40), "revision"),
])
def test_the_reported_librispeech_set_never_vetoes_the_judged_line(breakage, why):
    """D-24 ("Report only, no bound") and pre-run review 3, minor 4: only the judged set's completeness gates the WER
    line. A missing, partial or failed LibriSpeech record is reported as such."""
    wer = copy.deepcopy(_wer())
    breakage(wer)
    v = voice_verdict(_runs(), "n21-x", READ, wer)
    assert v["wer"]["judged"] is True and v["wer"]["pass"] is True and v["prereg_pass"] is True
    ls = v["wer_reported"]["librispeech-test-clean"]
    assert ls["judged"] is False and ls["complete"] is False and why in ls["why"]


def test_a_complete_librispeech_record_is_reported_complete_whatever_its_wer():
    v = voice_verdict(_runs(), "n21-x", READ, _wer(librispeech_errors=wer_sets.LIBRISPEECH.n_rows))
    ls = v["wer_reported"]["librispeech-test-clean"]
    assert ls["complete"] is True and ls["why"] is None and ls["corpus_pct"] == 10.0 and v["prereg_pass"] is True


@pytest.mark.parametrize("breakage, why", [
    (lambda r: r.pop("v2"), "v2: no summary"),
    (lambda r: r["v0"].update(simulated=True), "simulated"),
    (lambda r: r["v1"].update(n_asr_errors=1), "n_asr_errors"),
    (lambda r: r["v0"].update(n_bad_audio=2), "n_bad_audio"),
    (lambda r: r["v2"].update(n_llm_errors=1), "n_llm_errors"),
    (lambda r: r["v0"].update(n_questions=99), "n_questions"),
    (lambda r: r["v1"].update(speak_mode="sentence-stream"), "speak_mode"),
])
def test_the_verdict_refuses_runs_it_cannot_judge(breakage, why):
    runs = copy.deepcopy(_runs())
    breakage(runs)
    with pytest.raises(VerdictError, match=why):
        voice_verdict(runs, "n21-x", READ, _wer())


def test_the_verdict_refuses_a_speak_mode_that_is_not_built():
    with pytest.raises(VerdictError, match="not built"):
        voice_verdict(_runs(), "n21-x", dict(READ, speak_mode="sentence-stream"), _wer())


def test_an_unjudged_wer_line_never_hides_a_failed_judged_line():
    """Pre-run review 3 minor (after D-24): with the WER line not judged, the prereg as a whole is still a FAIL when a
    line that was judged failed; it is null only when every judged line passed."""
    wer = copy.deepcopy(_wer())
    wer.pop("heysquad-human-validation")
    slow = voice_verdict(_runs(v2v=(3000, 3000, 3000)), "n21-x", READ, wer)
    assert slow["wer"]["pass"] is None and slow["latency"]["pass"] is False and slow["prereg_pass"] is False
    apart = {"v0": _summary(), "v1": _summary(correct=80), "v2": _summary()}
    v = voice_verdict(apart, "n21-x", READ, wer)
    assert v["rerun_pass"] is False and v["prereg_pass"] is False
    v = voice_verdict(_runs(), "n21-x", dict(READ, voice_quality="judge"), wer)
    assert v["quality"]["pass"] is False and v["prereg_pass"] is False, "grounded-correct 68 is under the 90% bar"
    assert voice_verdict(_runs(), "n21-x", READ, wer)["prereg_pass"] is None
