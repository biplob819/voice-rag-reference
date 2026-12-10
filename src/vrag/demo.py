"""The local voice-to-voice demo (N2.1): push to talk in the browser, the voice loop on this machine.

    python -m vrag.demo --fake                          offline, simulated (fake ASR, LLM and TTS), on 127.0.0.1:8765
    python -m vrag.demo --docs <snapshot docs> --llm-base-url http://127.0.0.1:8000/v1 --llm-model <model>
                        [--asr parakeet --tts kokoro]   the open-weight stack, on a GPU machine (D-2, D-3)

The page (web/index.html) records the microphone with getUserMedia, encodes 16 kHz mono 16-bit WAV in the browser and
posts it to /api/turn; the answer comes back with its citations, the spoken answer as WAV and the spans of every stage.
The server is the standard library's, listens on loopback by default, keeps nothing on disk and serves one page only.
A fake demo says "simulated" on the page and in every response.
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from vrag.audio import AudioError, encode_text_audio, read_wav, write_wav

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
PAGE = Path(__file__).resolve().parents[2] / "web" / "index.html"
MAX_BODY = 8 * 1024 * 1024  # about four minutes of 16 kHz 16-bit mono audio


def fake_voice_rag(docs: Path):
    """The whole loop on fakes over a docs folder: FakeASR, hashing retrieval, the extractive fake LLM, FakeTTS."""
    from vrag.asr import FakeASR
    from vrag.ingest import chunk_corpus
    from vrag.llm import ExtractiveFakeLLM
    from vrag.rag import TextRAG
    from vrag.retrieve import HashingEmbedder, InMemoryStore, OverlapReranker, Retriever
    from vrag.tts import FakeTTS
    from vrag.voice import VoiceRAG

    retriever = Retriever(chunk_corpus(Path(docs)), HashingEmbedder(), InMemoryStore(), OverlapReranker(),
                          k_search=20, k_final=5)
    retriever.index()
    return VoiceRAG(FakeASR(), TextRAG(retriever, ExtractiveFakeLLM()), FakeTTS())


def turn_response(va, label: str, simulated: bool) -> dict:
    rag = va.rag
    by_id = {p.chunk.id: p for p in rag.passages} if rag else {}
    citations = [{"id": cid, "label": by_id[cid].label, "url": by_id[cid].chunk.url, "title": by_id[cid].chunk.title}
                 for cid in (rag.report.cited_ids if rag else []) if cid in by_id]
    return {
        "transcript": va.transcript,
        "answer": rag.answer if rag else "",
        "citation_check_ok": bool(rag and rag.report.ok and not rag.error),
        "citations": citations,
        "spoken_text": va.spoken_text,
        "fallback": va.fallback,
        "audio_wav_b64": base64.b64encode(write_wav(va.answer_audio)).decode() if va.answer_audio else None,
        "spans": va.spans,
        "voice_to_voice_ms": va.voice_to_voice_ms,
        "ttft_ms": va.ttft_ms,
        "ttfa_ms": va.ttfa_ms,
        "errors": {k: v for k, v in (("asr", va.asr_error), ("llm", rag.error if rag else None), ("tts", va.tts_error),
                                     ("audio", va.bad_audio)) if v},
        "simulated": simulated,
        "label": label,
    }


def make_server(host: str, port: int, voice_rag, label: str, simulated: bool) -> ThreadingHTTPServer:
    page = PAGE.read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # quiet: the demo prints its own lines
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj) -> None:
            self._send(code, json.dumps(obj).encode(), "application/json")

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, page, "text/html; charset=utf-8")
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):
            if self.path not in ("/api/turn", "/api/turn-text"):
                return self._json(404, {"error": "not found"})
            try:
                n = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                n = -1
            if n <= 0 or n > MAX_BODY:
                return self._json(400, {"error": f"the body must be 1 to {MAX_BODY} bytes"})
            body = self.rfile.read(n)
            try:
                if self.path == "/api/turn":
                    audio = read_wav(body)
                else:
                    if not simulated:
                        return self._json(400, {"error": "typed text stands in for speech in the simulated demo only"})
                    text = json.loads(body)["text"]
                    if not isinstance(text, str) or not text.strip():
                        raise ValueError("text must be a non-empty string")
                    audio = encode_text_audio(text.strip(), 16000)
            except (AudioError, ValueError, KeyError, TypeError) as exc:
                return self._json(400, {"error": f"bad input: {exc}"})
            va = voice_rag.turn(audio, trace_id="demo")
            self._json(200, turn_response(va, label, simulated))

    return ThreadingHTTPServer((host, port), Handler)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fake", action="store_true", help="offline and simulated, on the test fixture docs")
    ap.add_argument("--docs", type=Path, help="the snapshot's content/en/docs folder (default with --fake: fixtures)")
    ap.add_argument("--host", default=DEFAULT_HOST)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--llm-base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--llm-model")
    ap.add_argument("--asr", choices=("fake", "parakeet"), default="parakeet")
    ap.add_argument("--tts", choices=("fake", "kokoro"), default="kokoro")
    ap.add_argument("--retrieval", choices=("fake", "open-weights"), default="open-weights")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args(argv)
    if args.fake:
        docs = args.docs or Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "k8s_docs"
        vr, label, simulated = fake_voice_rag(docs), "fake (simulated)", True
    else:
        from vrag.ingest import chunk_corpus
        from vrag.llm import OPEN_WEIGHTS_LABEL, OpenAICompatClient, is_hosted_url
        from vrag.rag import TextRAG
        from vrag.retrieve import HashingEmbedder, InMemoryStore, OverlapReranker, Retriever
        from vrag.voice import VoiceRAG
        from vrag.voice_eval import _asr, _tts

        if not (args.docs and args.llm_model):
            ap.error("--docs and --llm-model are needed without --fake")
        if is_hosted_url(args.llm_base_url):
            ap.error("the demo is self-run on open weights only (D-2, D-3)")
        if args.retrieval == "open-weights":
            from vrag.backends import MODEL_REVISIONS, NemotronEmbedder, NemotronReranker, NumpyStore

            embed, rerank = "nvidia/llama-nemotron-embed-1b-v2", "nvidia/llama-nemotron-rerank-1b-v2"
            parts = (NemotronEmbedder(embed, device=args.device, dtype="float16", revision=MODEL_REVISIONS[embed]),
                     NumpyStore(),
                     NemotronReranker(rerank, device=args.device, dtype="float16", revision=MODEL_REVISIONS[rerank]))
        else:
            parts = (HashingEmbedder(), InMemoryStore(), OverlapReranker())
        retriever = Retriever(chunk_corpus(args.docs), *parts, k_search=20, k_final=5)
        retriever.index()
        rag = TextRAG(retriever, OpenAICompatClient(args.llm_base_url, args.llm_model))
        from vrag.asr import ASR_REVISION
        from vrag.tts import TTS_REVISION, TTS_VOICE

        vr = VoiceRAG(_asr(args.asr, ASR_REVISION, args.device), rag, _tts(args.tts, TTS_REVISION, args.device, TTS_VOICE))
        simulated = args.asr == "fake" or args.tts == "fake" or args.retrieval == "fake"
        label = OPEN_WEIGHTS_LABEL + (" (simulated parts)" if simulated else "")
    srv = make_server(args.host, args.port, vr, label=label, simulated=simulated)
    print(f"voice demo ({label}) on http://{args.host}:{srv.server_address[1]}/  (Ctrl-C stops it)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
