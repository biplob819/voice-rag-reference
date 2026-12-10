"""N2.1: the owner's readings of the prereg for the voice verdict, and the verdict itself.

The readings in vrag.voice_prereg are the owner's answers of 2026-12-09 (D-19); the builder set none of them on its
own. The verdict tests below pass readings in explicitly; they never change the module's values.
"""
import copy
from pathlib import Path

import pytest

from vrag import voice_eval, voice_prereg
from vrag.voice_eval import VerdictError, main, voice_verdict

ROOT = Path(__file__).resolve().parents[1]

OWNER_ANSWERS = {  # D-19 (the owner's widget answers of 2026-12-09) and D-20 (2026-12-10: speak only a passing answer)
    "question_audio": "recorded",
    "wer_aggregate": "corpus",
    "latency_pooling": "pooled",
    "speak_mode": "after-check-pass",
    "voice_quality": "report",
    "speech_models": "confirmed",
}


def test_the_readings_are_the_owners_answers():
    """Unconditional (L-2): changes only with a recorded owner decision, in a commit that changes this test."""
    assert set(voice_prereg.READINGS) == set(voice_prereg.CHOICES)
    assert voice_prereg.READINGS == OWNER_ANSWERS
    assert voice_prereg.readings_problems() == []
    decisions = (ROOT / "docs" / "decisions.md").read_text(encoding="utf-8")
    assert "## D-19" in decisions and "I record, private (Recommended)" in decisions
    assert "## D-20" in decisions and "Speak a fixed fallback (Recommended)" in decisions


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


def _summary(errors=60, ref_words=1500, v2v=(1000, 2000, 3000), correct=88, grounded=68, per_q=None, source="recorded"):
    return {"simulated": False, "n_questions": 100, "rubric_version": "vrag-evalkit-3",
            "counts": {"correct": correct, "grounded_correct": grounded},
            "n_llm_errors": 0, "n_degenerate": 0, "n_bad_logprob": 0, "n_asr_errors": 0, "n_tts_errors": 0,
            "n_bad_audio": 0, "wer_counts": {"errors": errors, "ref_words": ref_words},
            "wer_per_question": per_q or [[errors // 100, ref_words // 100]] * 100,
            "voice_to_voice_values_ms": list(v2v), "audio_sources": {source: 100}, "speak_mode": "after-check-pass"}


def _runs(**kw):
    return {rep: _summary(**kw) for rep in ("v0", "v1", "v2")}


READ = {"question_audio": "recorded", "wer_aggregate": "corpus", "latency_pooling": "pooled",
        "speak_mode": "after-check-pass", "voice_quality": "report", "speech_models": "confirmed"}


def test_the_verdict_refuses_unset_readings():
    with pytest.raises(VerdictError, match="OWNER TO SET"):
        voice_verdict(_runs(), "n21-x", dict.fromkeys(voice_prereg.CHOICES, voice_prereg.OWNER_TO_SET))


def test_wer_is_strictly_under_the_bar_on_integer_counts():
    assert voice_verdict(_runs(errors=119), "n21-x", READ)["wer"]["pass"] is True     # 7.93%
    assert voice_verdict(_runs(errors=120), "n21-x", READ)["wer"]["pass"] is False    # 8.00% is not under 8%


def test_mean_wer_reading():
    per_q = [[1, 10]] * 79 + [[0, 10]] * 21                                          # mean 7.9%
    assert voice_verdict(_runs(per_q=per_q), "n21-x", dict(READ, wer_aggregate="mean"))["wer"]["pass"] is True
    per_q = [[1, 10]] * 80 + [[0, 10]] * 20                                          # mean 8.0%
    assert voice_verdict(_runs(per_q=per_q), "n21-x", dict(READ, wer_aggregate="mean"))["wer"]["pass"] is False


def test_latency_pooling_readings():
    runs = _runs()
    runs["v2"]["voice_to_voice_values_ms"] = [2000, 2600, 2700]
    pooled = voice_verdict(runs, "n21-x", READ)["latency"]
    assert pooled["p50_ms"] == 2000 and pooled["pass"] is True                      # nearest-rank: 5th of 9 values
    each = voice_verdict(runs, "n21-x", dict(READ, latency_pooling="each-repeat"))["latency"]
    assert each["pass"] is False and each["p50_ms_per_repeat"] == {"v0": 2000, "v1": 2000, "v2": 2600}
    runs = _runs(v2v=(2500, 2500, 2500))
    assert voice_verdict(runs, "n21-x", READ)["latency"]["pass"] is False, "2.5 s is not under 2.5 s"


def test_the_seeded_rerun_and_the_quality_readings():
    runs = _runs()
    runs["v1"]["counts"] = {"correct": 85, "grounded_correct": 68}
    v = voice_verdict(runs, "n21-x", READ)
    assert v["rerun"]["answer_correctness"] == {"diff": 3, "pass": False} and v["rerun_pass"] is False
    assert v["quality"]["judged"] is False and v["quality"]["pass"] is None
    judged = voice_verdict(_runs(), "n21-x", dict(READ, voice_quality="judge"))["quality"]
    assert judged["judged"] is True and judged["answer_correctness_pass"] is True and judged["pass"] is False


def test_wer_on_synthesised_audio_is_not_judged_when_the_owner_waits_for_recordings():
    v = voice_verdict(_runs(source="synthesised"), "n21-x", dict(READ, question_audio="synthesised-then-recorded"))
    assert v["wer"]["judged"] is False and v["wer"]["pass"] is None and v["prereg_pass"] is None
    with pytest.raises(VerdictError, match="recorded"):
        voice_verdict(_runs(source="synthesised"), "n21-x", READ)


def test_prereg_pass_needs_every_judged_line():
    assert voice_verdict(_runs(), "n21-x", READ)["prereg_pass"] is True
    assert voice_verdict(_runs(errors=200), "n21-x", READ)["prereg_pass"] is False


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
        voice_verdict(runs, "n21-x", READ)


def test_the_verdict_refuses_a_speak_mode_that_is_not_built():
    with pytest.raises(VerdictError, match="not built"):
        voice_verdict(_runs(), "n21-x", dict(READ, speak_mode="sentence-stream"))
