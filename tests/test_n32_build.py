"""N3.2's build (the owner's answers, D-36): the question audio made with a fixed, recorded seed (OD-2), the in-run check
that the seed reproduces the audio on the machine, every turn's question-audio checksum (OD-8), and the readings set.
Piper and onnxruntime are the stand-ins in tests/fakes/mods; with FAKE_PIPER_NOISE=1 the stand-in's audio carries
random trailing silence, drawn from onnxruntime's seed when one was set before the voice loaded (as the real Piper's
noise is), and with FAKE_PIPER_NOISE=unseedable it ignores the seed. Nothing here is a result."""
import hashlib
import json
from pathlib import Path

import pytest
from n11_fakes import LLMServer, fake_gpu_stack
from n21_fakes import make_fake_hub

from vrag import n32_prereg, tts_questions, voice_eval
from vrag.audio import read_wav, write_wav

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = Path(__file__).parent / "fixtures"
QUESTIONS, SPOKEN = ROOT / voice_eval.TEXT_REL, ROOT / voice_eval.SPOKEN_REL
D36 = {"guard_reference": "in-session", "seeded_audio": "seed", "max_drop": "2",
       "guard_metrics": "correct+grounded+citation-check", "configs": "all-seven", "latency_bar": "under-2500",
       "rerun_scope": "combined", "same_audio_proof": "per-turn", "guard_repeats": "v0", "published": "side-by-side"}


@pytest.fixture(scope="module")
def hub(tmp_path_factory):
    return make_fake_hub(tmp_path_factory.mktemp("hub"))


@pytest.fixture
def served(hub, monkeypatch):
    monkeypatch.setenv("FAKE_HF_FILES", str(hub[0]))
    monkeypatch.setattr(tts_questions, "PIPER_VOICE_FILES", hub[1]["PIPER_VOICE_FILES"])
    with fake_gpu_stack() as calls:
        yield calls


def _make(out, *extra):
    return voice_eval.main(["make-audio", "--tts", "piper", "--questions", str(QUESTIONS), "--spoken", str(SPOKEN),
                            "--out", str(out), *extra])


def _shas(out):
    return [r["sha256"] for r in json.loads((out / "manifest.json").read_text())["rows"]]


# ---------- the readings (D-36) ----------


def test_the_readings_are_the_owners_answer():
    assert n32_prereg.READINGS == n32_prereg.RECOMMENDED == D36 and n32_prereg.readings_problems() == []


def test_the_seed_is_fixed_and_recorded():
    assert isinstance(tts_questions.AUDIO_SEED, int) and tts_questions.AUDIO_SEED == 0
    spec = (ROOT / "specs" / "N3.2-optimisations-same-audio" / "spec.md").read_text(encoding="utf-8")
    assert f"seed {tts_questions.AUDIO_SEED}" in spec


# ---------- the seeded audio (OD-2) ----------


def test_the_seed_is_set_before_the_voice_loads_and_recorded_in_the_manifest(served, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_PIPER_NOISE", "1")
    assert _make(tmp_path / "a", "--seed", "0") == 0
    kinds = [c["kind"] for c in served if c["kind"] in ("onnxruntime.set_seed", "PiperVoice.load")]
    assert kinds == ["onnxruntime.set_seed", "PiperVoice.load"]
    assert json.loads((tmp_path / "a" / "manifest.json").read_text())["seed"] == 0


def test_the_same_seed_gives_the_same_audio_and_no_seed_does_not(served, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_PIPER_NOISE", "1")
    for d, extra in (("n1", ()), ("n2", ()), ("s1", ("--seed", "0")), ("s2", ("--seed", "0"))):  # unseeded first: a
        # seed, once set, stays set in the process, as onnxruntime's does
        assert _make(tmp_path / d, *extra) == 0
    assert _shas(tmp_path / "s1") == _shas(tmp_path / "s2")
    assert _shas(tmp_path / "n1") != _shas(tmp_path / "n2")
    assert "seed" not in json.loads((tmp_path / "n1" / "manifest.json").read_text()), "N2.1's and N3.1's shape, unseeded"


def test_the_seed_check_passes_when_two_fresh_loads_agree(served, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_PIPER_NOISE", "1")
    out = tmp_path / "seed-check.json"
    assert voice_eval.main(["seed-check", "--seed", "0", "--n", "3", "--questions", str(QUESTIONS), "--spoken",
                            str(SPOKEN), "--out", str(out)]) == 0
    rec = json.loads(out.read_text())
    assert rec["ok"] is True and rec["seed"] == 0 and rec["n"] == 3 and rec["problems"] == []
    assert rec["loads"][0] == rec["loads"][1] and len(rec["loads"][0]) == 3
    assert rec["ids"] == [json.loads(x)["id"] for x in SPOKEN.read_text().splitlines()[:3]]
    assert sum(1 for c in served if c["kind"] == "PiperVoice.load") == 2, "two fresh loads"
    assert _make(tmp_path / "audio", "--seed", "0") == 0
    assert rec["loads"][0] == _shas(tmp_path / "audio")[:3], "the run's audio is what the seed check heard"


def test_the_seed_check_fails_when_the_seed_does_not_reproduce(served, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_PIPER_NOISE", "unseedable")
    out = tmp_path / "seed-check.json"
    assert voice_eval.main(["seed-check", "--seed", "0", "--n", "2", "--questions", str(QUESTIONS), "--spoken",
                            str(SPOKEN), "--out", str(out)]) == 1
    rec = json.loads(out.read_text())
    assert rec["ok"] is False and any("do not reproduce" in p for p in rec["problems"])


def test_the_seed_check_refuses_n_0(served, tmp_path, monkeypatch):
    """Finding 4: a seed check over no questions would prove nothing, so it fails."""
    monkeypatch.setenv("FAKE_PIPER_NOISE", "1")
    out = tmp_path / "seed-check.json"
    assert voice_eval.main(["seed-check", "--seed", "0", "--n", "0", "--questions", str(QUESTIONS), "--spoken",
                            str(SPOKEN), "--out", str(out)]) == 1
    rec = json.loads(out.read_text())
    assert rec["ok"] is False and rec["n"] == 0 and any("at least 1" in p for p in rec["problems"])


def test_the_seed_check_n_is_fixed_and_the_cli_default(served, tmp_path, monkeypatch):
    """The builder's call, named in D-36: the seed check says the first 3 questions."""
    monkeypatch.setenv("FAKE_PIPER_NOISE", "1")
    assert tts_questions.SEED_CHECK_N == 3
    out = tmp_path / "seed-check.json"
    assert voice_eval.main(["seed-check", "--seed", "0", "--questions", str(QUESTIONS), "--spoken", str(SPOKEN),
                            "--out", str(out)]) == 0
    assert json.loads(out.read_text())["n"] == tts_questions.SEED_CHECK_N


# ---------- every turn's question-audio checksum (OD-8) ----------


def _fixture_audio(tmp_path):
    spoken, audio = tmp_path / "spoken.jsonl", tmp_path / "audio"
    for cmd in (["spoken", "--questions", str(FIXTURE / "questions.jsonl"), "--out", str(spoken), "--write"],
                ["make-audio", "--spoken", str(spoken), "--questions", str(FIXTURE / "questions.jsonl"), "--tts", "fake",
                 "--out", str(audio)]):
        assert voice_eval.main(cmd) == 0
    return spoken, audio


@pytest.mark.parametrize("flag", [True, False])
def test_every_turn_records_the_checksum_of_the_question_audio_it_heard(tmp_path, flag):
    spoken, audio = _fixture_audio(tmp_path)
    out = tmp_path / "run"
    with LLMServer() as srv:
        assert voice_eval.main(["run", "--backend", "local", "--retrieval", "fake", "--asr", "fake", "--tts", "fake",
                                "--llm-model", "m", "--llm-base-url", srv.url, "--docs", str(FIXTURE / "k8s_docs"),
                                "--questions", str(FIXTURE / "questions.jsonl"), "--spoken", str(spoken),
                                "--audio-dir", str(audio), "--out", str(out), "--root", str(tmp_path), "--warmup", "1",
                                *(["--record-audio-sha"] if flag else [])]) == 0
    turns = [json.loads(x) for x in (out / "turns.jsonl").read_text().splitlines()]
    man = {r["id"]: r["sha256"] for r in json.loads((audio / "manifest.json").read_text())["rows"]}
    config = json.loads((out / "config.json").read_text())
    if flag:
        assert config["record_audio_sha"] is True
        assert [t["question_audio_sha256"] for t in turns] == [man[t["question_id"]] for t in turns]
        for t in turns:
            data = (audio / f"{t['question_id']}.wav").read_bytes()
            assert t["question_audio_sha256"] == hashlib.sha256(data).hexdigest() == \
                hashlib.sha256(write_wav(read_wav(data))).hexdigest()
    else:
        assert "record_audio_sha" not in config and all("question_audio_sha256" not in t for t in turns), \
            "N2.1's and N3.1's records are unchanged without the flag"
