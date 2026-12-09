"""N2.1: the spoken question set (D-18) and the question audio manifests (recorded or synthesised, labelled)."""
import hashlib
import json
from pathlib import Path

import pytest

from vrag import voice_eval
from vrag.audio import Audio, write_wav
from vrag.evaluate import load_questions
from vrag.tts import FakeTTS

ROOT = Path(__file__).resolve().parents[1]
TEXT = ROOT / "data" / "questions" / "k8s_text_v1.jsonl"
SPOKEN = ROOT / voice_eval.SPOKEN_REL


def test_the_committed_spoken_set_is_what_the_rule_makes_for_all_100_questions():
    questions = load_questions(TEXT)
    rows = [json.loads(ln) for ln in SPOKEN.read_text().splitlines() if ln.strip()]
    assert rows == voice_eval.spoken_rows(questions), "rerun: python -m vrag.voice_eval spoken --write"
    assert [r["id"] for r in rows] == [q["id"] for q in questions] and len(rows) == 100
    for r, q in zip(rows, questions, strict=True):
        assert r["question_sha256"] == hashlib.sha256(q["question"].encode()).hexdigest()
        assert r["rule"] == voice_eval.SPOKEN_RULE
    assert voice_eval.load_spoken(SPOKEN, questions) == rows


@pytest.mark.parametrize("question, spoken", [
    ("Out of which numeric range are NodePort numbers handed out?", "Out of which numeric range are Node Port numbers handed out?"),
    ("What flag do you pass to kubectl apply?", "What flag do you pass to kube control apply?"),
    ("With no KUBECONFIG variable, which file?", "With no kube config variable, which file?"),
    ("In the StatefulSet tutorial, what must happen before web-1 gets launched?",
     "In the Stateful Set tutorial, what must happen before web 1 gets launched?"),
    ("What utility translates a docker-compose.yml into Kubernetes resources?",
     "What utility translates a docker compose dot yml into Kubernetes resources?"),
    ("Which `logs` flag?", "Which logs flag?"),
])
def test_the_spoken_rule(question, spoken):
    assert voice_eval.spoken_form(question) == spoken


def test_the_spoken_set_refuses_a_changed_question(tmp_path):
    questions = load_questions(TEXT)
    rows = voice_eval.spoken_rows(questions)
    rows[4]["question_sha256"] = "0" * 64
    bad = tmp_path / "s.jsonl"
    bad.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(voice_eval.VoiceSetError, match="k8s-005"):
        voice_eval.load_spoken(bad, questions)
    bad.write_text("".join(json.dumps(r) + "\n" for r in voice_eval.spoken_rows(questions)[:99]))
    with pytest.raises(voice_eval.VoiceSetError, match="k8s-100"):
        voice_eval.load_spoken(bad, questions)


def _spoken():
    return voice_eval.spoken_rows(load_questions(TEXT))[:5]


def test_a_synthesised_set_is_labelled_names_its_synthesiser_and_checks_clean(tmp_path):
    rows = _spoken()
    man = voice_eval.make_audio(rows, FakeTTS(), tmp_path / "a", answer_tts="hexgrad/Kokoro-82M")
    assert man["simulated"] is True
    assert [r["id"] for r in man["rows"]] == [r["id"] for r in rows]
    for r in man["rows"]:
        assert r["source"] == "synthesised" and r["synthesiser"]["model"] == "fake-tts"
        assert r["sample_rate"] == 16000 and r["duration_s"] > 0
        assert hashlib.sha256((tmp_path / "a" / r["file"]).read_bytes()).hexdigest() == r["sha256"]
    assert voice_eval.check_audio(tmp_path / "a", rows) == []
    items = voice_eval.load_audio_set(tmp_path / "a", rows)
    assert set(items) == {r["id"] for r in rows}


def test_the_answer_tts_may_not_make_the_question_audio(tmp_path):
    with pytest.raises(voice_eval.VoiceSetError, match="answer TTS"):
        voice_eval.make_audio(_spoken(), FakeTTS(), tmp_path / "a", answer_tts="fake-tts")


def _recorded(tmp_path, rows):
    d = tmp_path / "rec"
    d.mkdir()
    man_rows = []
    for r in rows:
        data = write_wav(Audio.from_floats([0.1, -0.1] * 800, 16000))
        (d / f"{r['id']}.wav").write_bytes(data)
        man_rows.append({"id": r["id"], "file": f"{r['id']}.wav", "sha256": hashlib.sha256(data).hexdigest(),
                         "sample_rate": 16000, "duration_s": 0.1, "source": "recorded", "synthesiser": None})
    (d / voice_eval.MANIFEST).write_text(json.dumps({"rows": man_rows, "simulated": False}))
    return d


def test_a_recorded_set_is_checked_against_its_hashes(tmp_path):
    rows = _spoken()
    d = _recorded(tmp_path, rows)
    assert voice_eval.check_audio(d, rows) == []
    (d / "k8s-002.wav").write_bytes(write_wav(Audio.from_floats([0.3] * 1600, 16000)))
    assert any("k8s-002" in p and "sha256" in p for p in voice_eval.check_audio(d, rows))


@pytest.mark.parametrize("change, why", [
    (lambda m: m["rows"].pop(), "no audio for k8s-005"),
    (lambda m: m["rows"][0].update(source="spoken"), "source"),
    (lambda m: m["rows"][0].update(file="../k8s-001.wav"), "file name"),
    (lambda m: m["rows"][1].update(sample_rate=24000), "sample rate"),
    (lambda m: m["rows"][2].update(source="synthesised"), "synthesiser"),
    (lambda m: m["rows"].append(dict(m["rows"][0])), "twice"),
])
def test_a_bad_manifest_is_refused(tmp_path, change, why):
    rows = _spoken()
    d = _recorded(tmp_path, rows)
    man = json.loads((d / voice_eval.MANIFEST).read_text())
    change(man)
    (d / voice_eval.MANIFEST).write_text(json.dumps(man))
    problems = voice_eval.check_audio(d, rows)
    assert any(why in p for p in problems), problems


def test_audio_that_is_not_16_khz_mono_wav_is_refused(tmp_path):
    rows = _spoken()
    d = _recorded(tmp_path, rows)
    (d / "k8s-003.wav").write_bytes(b"RIFF....junk")
    man = json.loads((d / voice_eval.MANIFEST).read_text())
    man["rows"][2]["sha256"] = hashlib.sha256(b"RIFF....junk").hexdigest()
    (d / voice_eval.MANIFEST).write_text(json.dumps(man))
    assert any("k8s-003" in p and "WAV" in p for p in voice_eval.check_audio(d, rows))
