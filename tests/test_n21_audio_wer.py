"""N2.1: WAV audio in pure Python, and the WER helpers (D-18). Offline; nothing here is a result."""
import io
import math
import struct
import wave

import pytest

from vrag.asr import align, corpus_wer, normalise, number_words, wer
from vrag.audio import (
    Audio,
    AudioError,
    audio_problem,
    concat,
    decode_text_audio,
    encode_text_audio,
    read_wav,
    write_wav,
)


def _wav(channels=1, width=2, rate=16000, frames=b"\x01\x00" * 10) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(width)
        w.setframerate(rate)
        w.writeframes(frames)
    return buf.getvalue()


# ---------- audio ----------


def test_a_mono_16_bit_wav_round_trips_byte_for_byte():
    a = Audio.from_floats([0.0, 0.5, -0.5, 1.0, -1.0], 16000)
    data = write_wav(a)
    b = read_wav(data)
    assert b == a and write_wav(b) == data
    assert b.n_samples == 5 and b.sample_rate == 16000
    assert math.isclose(Audio(b"\x00\x00" * 16000, 16000).duration_s, 1.0)
    assert len(a.sha256()) == 64 and a.sha256() != Audio.from_floats([0.0] * 5, 16000).sha256()


@pytest.mark.parametrize("bad, why", [
    (b"not a wav at all", "not a WAV"),
    (_wav(channels=2, frames=b"\x01\x00\x02\x00" * 10), "mono"),
    (_wav(width=1, frames=b"\x01" * 10), "16-bit"),
    (_wav(frames=b""), "no samples"),
])
def test_anything_but_mono_16_bit_pcm_is_refused_with_a_reason(bad, why):
    with pytest.raises(AudioError, match=why):
        read_wav(bad)


def test_floats_are_clipped_and_non_finite_floats_are_refused():
    a = Audio.from_floats([2.0, -3.0], 8000)
    assert struct.unpack("<2h", a.pcm) == (32767, -32767)
    for bad in (math.nan, math.inf):
        with pytest.raises(AudioError, match="not finite"):
            Audio.from_floats([0.1, bad], 8000)


def test_audio_problems_name_empty_and_silent_audio():
    assert audio_problem(None) == "empty"
    assert audio_problem(Audio(b"", 16000)) == "empty"
    assert audio_problem(Audio(b"\x00\x00" * 100, 16000)) == "silent"
    assert audio_problem(Audio.from_floats([0.0, 0.2], 16000)) is None


def test_concat_needs_one_sample_rate():
    a, b = Audio.from_floats([0.1], 16000), Audio.from_floats([0.2], 16000)
    assert concat([a, b]).n_samples == 2
    with pytest.raises(AudioError, match="sample rate"):
        concat([a, Audio.from_floats([0.1], 24000)])


def test_the_simulated_text_audio_decodes_to_its_text_even_in_pieces():
    one = encode_text_audio("How many retries does a Job get?", 16000)
    two = encode_text_audio("It gets six.", 16000)
    assert decode_text_audio(one) == "How many retries does a Job get?"
    assert decode_text_audio(concat([one, two])) == "How many retries does a Job get? It gets six."
    assert audio_problem(one) is None
    assert decode_text_audio(Audio.from_floats([0.3] * 50, 16000)) is None, "not simulated audio"


# ---------- WER (D-18) ----------


@pytest.mark.parametrize("n, words", [(0, "zero"), (7, "seven"), (13, "thirteen"), (21, "twenty one"),
                                      (100, "one hundred"), (500, "five hundred"), (2379, "two thousand three hundred seventy nine"),
                                      (27017, "twenty seven thousand seventeen"), (30000, "thirty thousand"),
                                      (1_000_000, "one million")])
def test_numbers_are_written_as_words(n, words):
    assert number_words(n) == words


def test_the_normaliser_folds_both_sides_the_same_way():
    assert normalise("Out of which numeric range are NodePort numbers handed out?") == \
        normalise("out of which numeric range are node port numbers handed out")
    assert normalise("range 30,000-32,767") == ["range", "thirty", "thousand", "thirty", "two", "thousand", "seven",
                                                 "hundred", "sixty", "seven"]
    assert normalise("IPv4 and web-1") == ["ipv", "four", "and", "web", "one"]
    assert normalise("CPU request is 500m.") == ["cpu", "request", "is", "five", "hundred", "m"]
    assert normalise("CronJob's name") == ["cron", "job's", "name"]
    assert normalise("CoreDNS, `kubectl` and docker-compose.yml") == ["core", "dns", "kubectl", "and", "docker", "compose",
                                                                       "yml"]
    assert normalise("  ...  ") == []


def test_alignment_counts_substitutions_deletions_and_insertions_exactly():
    assert align(["a", "b", "c", "d"], ["a", "b", "c", "d"]) == {"sub": 0, "dele": 0, "ins": 0, "ref_words": 4}
    assert align(["a", "b", "c", "d"], ["a", "x", "c", "d"]) == {"sub": 1, "dele": 0, "ins": 0, "ref_words": 4}
    assert align(["a", "b", "c", "d"], ["a", "c", "d"]) == {"sub": 0, "dele": 1, "ins": 0, "ref_words": 4}
    assert align(["a", "b", "c", "d"], ["a", "b", "y", "c", "d"]) == {"sub": 0, "dele": 0, "ins": 1, "ref_words": 4}
    assert align(["a", "b"], []) == {"sub": 0, "dele": 2, "ins": 0, "ref_words": 2}
    assert align([], ["a"]) == {"sub": 0, "dele": 0, "ins": 1, "ref_words": 0}
    # the kitten/sitting classic, on words: 2 substitutions and 1 insertion
    assert align(["k", "i", "t", "t", "e", "n"], ["s", "i", "t", "t", "i", "n", "g"]) == {"sub": 2, "dele": 0, "ins": 1, "ref_words": 6}


def test_wer_on_known_pairs():
    assert wer("the default is Always", "the default is always") == 0.0
    assert wer("the default is Always", "the default was always") == 0.25
    assert wer("the default is Always", "") == 1.0, "an empty transcript deletes every reference word"
    assert wer("a b", "a b c d") == 1.0, "insertions count, so WER can reach and pass 1"
    with pytest.raises(ValueError, match="no words"):
        wer("", "a")


def test_corpus_wer_is_total_errors_over_total_words_and_the_mean_is_reported_next_to_it():
    pairs = [("a b c d e f g h i j", "a b c d e f g h i j"), ("a b", "a x")]
    c = corpus_wer(pairs)
    assert c["errors"] == 1 and c["ref_words"] == 12 and c["sub"] == 1
    assert math.isclose(c["wer"], 1 / 12)
    assert math.isclose(c["wer_mean"], (0 + 0.5) / 2)
    assert c["n"] == 2
