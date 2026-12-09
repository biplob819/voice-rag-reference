"""N2.1 claims against the outputs and records (L-10, L-13): the spec states what every voice metric does on an error;
the data card records the speech models' licences and pinned commits with the date they were read."""
from pathlib import Path

from vrag import asr, tts, voice_eval
from vrag.voice import STAGES

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "specs" / "N2.1-voice-loop" / "spec.md"


def _section(text: str, heading: str) -> str:
    return text.split(f"## {heading}", 1)[1].split("\n## ", 1)[0]


def test_the_spec_states_what_every_voice_metric_does_on_an_error():
    sec = _section(SPEC.read_text(), "Metrics on errors, timeouts and retries")
    for name in ("wer", "n_asr_errors", "n_tts_errors", "n_bad_audio", "n_llm_errors", "n_degenerate", "n_bad_logprob",
                 "latency_ms", "voice_to_voice", "n_questions", "answer_correctness", "grounded_correct",
                 "retrieval_hit_at_k", "Empty transcript"):
        assert name in sec, name
    for count in voice_eval.FAILURE_COUNTS:
        assert f"`{count}`" in sec, count


def test_the_spec_names_every_stage_and_the_span_fields():
    spec = SPEC.read_text()
    for stage in STAGES:
        assert f"`{stage}`" in spec, stage
    assert "`ttft_ms`" in spec and "`ttfa_ms`" in spec


def test_the_data_card_records_the_speech_models_pins_and_licences():
    card = (ROOT / "DATA_CARD.md").read_text()
    models = _section(card, "Models")
    pins = _section(card, "Pinned model revisions")
    for model, rev, lic in ((asr.ASR_MODEL, asr.ASR_REVISION, asr.ASR_LICENCE), (tts.TTS_MODEL, tts.TTS_REVISION,
                                                                                 tts.TTS_LICENCE)):
        row = next(ln for ln in models.splitlines() if ln.startswith(f"| {model}"))
        assert f"| {lic} |" in row or f"| {lic} (" in row, row
        pin = next(ln for ln in pins.splitlines() if ln.startswith(f"| {model} "))
        assert f"`{rev}`" in pin and "2026-12-09" in pin, pin
