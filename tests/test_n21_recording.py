"""N2.1 recording kit (D-19): the owner reads the questions aloud; the audio stays in a private Kaggle dataset and the
repo holds only the checksum manifest. These tests use synthetic tones as stand-in recordings. Nothing here is a
result."""
import json
import math
import os
import shutil
import subprocess
import wave
from pathlib import Path

import pytest

from vrag import voice_eval
from vrag.audio import Audio, write_wav

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = ROOT / voice_eval.TEXT_REL
SPOKEN = ROOT / voice_eval.SPOKEN_REL


def _git(*args):
    env = dict(os.environ)
    if Path("/Library/Developer/CommandLineTools").is_dir():
        env.setdefault("DEVELOPER_DIR", "/Library/Developer/CommandLineTools")
    return subprocess.run(["git", *args], cwd=ROOT, env=env, capture_output=True, text=True, check=False)


def _rows():
    return voice_eval.load_spoken(SPOKEN, voice_eval.evaluate.load_questions(QUESTIONS))


def _tone(seconds: float, rate: int = 16000, amp: float = 0.3) -> Audio:
    n = int(seconds * rate)
    return Audio.from_floats((amp * math.sin(2 * math.pi * 220 * i / rate) for i in range(n)), rate)


@pytest.fixture(scope="module")
def recordings(tmp_path_factory):
    """One plausible take per question: 0.4 s a word plus half a second."""
    d = tmp_path_factory.mktemp("recordings") / "vrag-voice-questions"
    d.mkdir()
    for r in _rows():
        (d / f"{r['id']}.wav").write_bytes(write_wav(_tone(0.4 * len(r["spoken"].split()) + 0.5)))
    return d


def _copy(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst)
    (dst / voice_eval.MANIFEST).unlink(missing_ok=True)
    return dst


def _record(audio_dir: Path, out: Path) -> int:
    return voice_eval.main(["record-manifest", "--audio-dir", str(audio_dir), "--questions", str(QUESTIONS),
                            "--spoken", str(SPOKEN), "--out", str(out)])


# ---------- the repo refuses the audio ----------


@pytest.mark.parametrize("path", ["k8s-001.wav", "recordings/k8s-001.wav", "data/questions/k8s-001.wav",
                                  "data/questions/audio/k8s-042.flac", "k8s-001.m4a", "notes/k8s-100.mp3",
                                  "x/k8s-007.aiff", "y/k8s-008.ogg"])
def test_question_audio_is_ignored_by_git(path):
    res = _git("check-ignore", "-q", "--no-index", path)
    assert res.returncode == 0, f"{path} is not ignored: {res.stderr}"


def test_the_committed_manifest_and_reading_list_are_not_ignored():
    for path in (voice_eval.AUDIO_MANIFEST_REL, voice_eval.READING_LIST_REL, "docs/recording/README.md",
                 "docs/recording/dataset-metadata.json"):
        assert _git("check-ignore", "-q", "--no-index", path).returncode == 1, path


def test_no_audio_file_is_tracked():
    res = _git("ls-files")
    assert res.returncode == 0, res.stderr
    tracked = [p for p in res.stdout.splitlines() if Path(p).suffix.lower() in voice_eval.AUDIO_SUFFIXES]
    assert tracked == []


# ---------- the reading list ----------


def test_the_committed_reading_list_is_the_spoken_set(capsys):
    assert voice_eval.main(["reading-list"]) == 0, capsys.readouterr().out
    lines = (ROOT / voice_eval.READING_LIST_REL).read_text(encoding="utf-8").splitlines()
    rows = _rows()
    assert len(lines) == len(rows) == 100
    assert [ln.split("\t") for ln in lines] == [[r["id"], r["spoken"]] for r in rows]


# ---------- record-manifest ----------


def test_good_recordings_get_a_manifest_that_checks(tmp_path, recordings, capsys):
    d = _copy(recordings, tmp_path / "vrag-voice-questions")
    out = tmp_path / "repo" / "k8s_voice_v1_audio_manifest.json"
    assert _record(d, out) == 0, capsys.readouterr().out
    assert out.read_bytes() == (d / voice_eval.MANIFEST).read_bytes()
    man = json.loads(out.read_text())
    assert man["simulated"] is False and man["rule"] == voice_eval.SPOKEN_RULE
    assert len(man["rows"]) == 100 and {r["source"] for r in man["rows"]} == {"recorded"}
    assert set(man["rows"][0]) == {"id", "file", "sha256", "sample_rate", "duration_s", "source", "synthesiser"}
    assert voice_eval.check_audio(d, _rows()) == []
    assert voice_eval.main(["check-audio", "--audio-dir", str(d), "--expect-manifest", str(out)]) == 0
    assert out.stat().st_size < 64_000, "checksums only, never audio"


def _drop(d):
    (d / "k8s-050.wav").unlink()


def _resample(d):
    (d / "k8s-010.wav").write_bytes(write_wav(_tone(3.0, rate=44100)))


def _short(d):
    (d / "k8s-020.wav").write_bytes(write_wav(_tone(0.1)))


def _long(d):
    (d / "k8s-021.wav").write_bytes(write_wav(_tone(120.0)))


def _extra(d):
    (d / "k8s-001-take2.wav").write_bytes((d / "k8s-001.wav").read_bytes())


def _other_format(d):
    (d / "k8s-030.m4a").write_bytes(b"not really m4a")


def _silent(d):
    (d / "k8s-040.wav").write_bytes(write_wav(_tone(3.0, amp=0.0)))


def _quiet(d):
    (d / "k8s-041.wav").write_bytes(write_wav(_tone(3.0, amp=0.005)))


def _stereo(d):
    path = d / "k8s-060.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x10\x00\x10\x00" * 48000)


@pytest.mark.parametrize("spoil, needle", [
    (_drop, "k8s-050: k8s-050.wav is missing"),
    (_resample, "k8s-010: 44100 Hz, expected 16 kHz"),
    (_short, "k8s-020: 0.10 s is outside"),
    (_long, "k8s-021: 120.00 s is outside"),
    (_extra, "k8s-001-take2.wav: not a question id's .wav"),
    (_other_format, "k8s-030.m4a: not a question id's .wav"),
    (_silent, "k8s-040: the recording is silent"),
    (_quiet, "k8s-041: very quiet"),
    (_stereo, "k8s-060: not a mono 16-bit PCM WAV"),
])
def test_a_bad_recording_folder_is_refused_and_nothing_is_written(tmp_path, recordings, capsys, spoil, needle):
    d = _copy(recordings, tmp_path / "vrag-voice-questions")
    spoil(d)
    out = tmp_path / "repo" / "manifest.json"
    assert _record(d, out) == 1
    printed = capsys.readouterr().out
    assert needle in printed and "nothing written" in printed
    assert not out.exists() and not (d / voice_eval.MANIFEST).exists()


def test_recordings_changed_after_the_manifest_was_committed_fail_the_check(tmp_path, recordings, capsys):
    d = _copy(recordings, tmp_path / "vrag-voice-questions")
    committed = tmp_path / "committed.json"
    assert _record(d, committed) == 0
    (d / "k8s-070.wav").write_bytes(write_wav(_tone(3.3)))  # a re-take after the commit
    assert _record(d, tmp_path / "new.json") == 0
    capsys.readouterr()
    assert voice_eval.main(["check-audio", "--audio-dir", str(d), "--expect-manifest", str(committed)]) == 1
    assert "not the committed" in capsys.readouterr().out


def test_without_a_committed_manifest_the_check_fails(tmp_path, recordings, capsys):
    d = _copy(recordings, tmp_path / "vrag-voice-questions")
    assert _record(d, tmp_path / "m.json") == 0
    capsys.readouterr()
    assert voice_eval.main(["check-audio", "--audio-dir", str(d), "--expect-manifest", str(tmp_path / "none.json")]) == 1
    assert "no committed audio manifest" in capsys.readouterr().out


# ---------- the kit's Kaggle files ----------


def test_the_dataset_metadata_template_fits_kaggles_format():
    meta = json.loads((ROOT / "docs" / "recording" / "dataset-metadata.json").read_text())
    assert meta["id"] == "biplob819/vrag-voice-questions"
    assert 6 <= len(meta["title"]) <= 50 and len(meta["licenses"]) == 1
    assert not any(k.lower() in ("ispublic", "public") for k in meta)
    assert meta["licenses"] == [{"name": "copyright-authors"}], "the owner's choice (D-20): no reuse granted"


def test_the_guide_creates_the_dataset_private():
    guide = (ROOT / "docs" / "recording" / "README.md").read_text(encoding="utf-8")
    cmds = [ln.strip() for ln in guide.splitlines() if ln.strip().startswith("kaggle datasets create")]
    assert cmds, "the guide gives the create command"
    assert all(" -u" not in c and "--public" not in c for c in cmds), cmds
    assert "default is private" in guide and "record-manifest" in guide
