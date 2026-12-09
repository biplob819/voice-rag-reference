"""N2.1: the local voice-to-voice demo. The page is served, a posted WAV comes back as a transcript, a cited answer,
the answer audio and the spans; with fakes everything is labelled simulated. Offline."""
import base64
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from vrag import demo
from vrag.audio import decode_text_audio, encode_text_audio, read_wav, write_wav
from vrag.voice import STAGES

FIXTURE = Path(__file__).parent / "fixtures"


@pytest.fixture
def server():
    srv = demo.make_server("127.0.0.1", 0, demo.fake_voice_rag(FIXTURE / "k8s_docs"), label="fake (simulated)",
                           simulated=True)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def _post(url, data, ctype):
    req = urllib.request.Request(url, data=data, headers={"Content-Type": ctype}, method="POST")
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def test_the_page_is_served_with_push_to_talk(server):
    with urllib.request.urlopen(server + "/", timeout=10) as r:
        page = r.read().decode()
    assert r.headers["Content-Type"].startswith("text/html")
    assert "push to talk" in page.lower() and "/api/turn" in page and "getUserMedia" in page


def test_a_posted_wav_gets_a_cited_answer_audio_and_spans(server):
    question = "When the restart field is omitted from the spec, which policy does a fixture Pod end up using by default?"
    out = _post(server + "/api/turn", write_wav(encode_text_audio(question, 16000)), "audio/wav")
    assert out["transcript"] == question and out["citation_check_ok"] is True
    assert out["citations"] and all(c["url"].startswith("https://kubernetes.io/docs/") for c in out["citations"])
    assert "[P" not in out["spoken_text"]
    audio = read_wav(base64.b64decode(out["audio_wav_b64"]))
    assert decode_text_audio(audio) == out["spoken_text"]
    assert [s["stage"] for s in out["spans"]] == list(STAGES) and out["voice_to_voice_ms"] > 0
    assert out["simulated"] is True and out["label"] == "fake (simulated)"


def test_typed_text_stands_in_for_speech_in_the_fake_demo(server):
    out = _post(server + "/api/turn-text", json.dumps({"text": "How long before a fixture probe hits its timeout?"}).encode(),
                "application/json")
    assert out["transcript"] == "How long before a fixture probe hits its timeout?" and out["simulated"] is True


def test_bad_input_is_a_400_not_a_crash(server):
    for path, data, ctype in (("/api/turn", b"not audio", "audio/wav"), ("/api/turn-text", b"{", "application/json")):
        with pytest.raises(urllib.error.HTTPError) as exc:
            _post(server + path, data, ctype)
        assert exc.value.code == 400
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(server + "/../../etc/passwd", timeout=10)
    assert exc.value.code == 404


def test_the_demo_listens_on_loopback_only_by_default():
    assert demo.DEFAULT_HOST == "127.0.0.1"
