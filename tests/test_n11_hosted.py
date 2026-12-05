"""N1.1 safety (D-2): hosted outputs never land in committed paths; the API key is never logged."""
import json
import logging
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import ClassVar

import pytest

from vrag import evaluate, llm
from vrag.hosted import HOSTED_LABEL, HostedCache, HostedOutputError

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).parent / "fixtures"
ANSWER = "The default restart policy is Always [P1]."
FAKE_KEY = "nvapi-FAKE-TEST-KEY-0123456789abcdef"  # not a real key; the scanner has no nvapi pattern


def _turns(label):
    return [{"trace_id": f"t{i}", "question_id": f"q{i}", "question": "q?", "transcript": "q?", "wer": None,
             "retrieved_ids": ["a#b"], "cited_ids": ["a#b"], "answer": f"{ANSWER} ({i})", "correct": True,
             "citation_ok": True, "citation_check_ok": True, "citation_problems": [], "evidence_retrieved": True,
             "evidence_cited": True, "evidence_in_search": True, "evidence_match": True, "grounded_correct": True,
             "abstained": False, "config_id": "c", "label": label}
            for i in range(3)]


def _files_with_answer_text(folder: Path) -> list[Path]:
    return [p for p in folder.rglob("*") if p.is_file() and ANSWER in p.read_text()]


class _Echo(BaseHTTPRequestHandler):
    """Fake OpenAI-compatible server. /fail echoes the auth header back, as a careless proxy might."""

    seen: ClassVar[dict] = {}

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Echo.seen = {"auth": self.headers.get("Authorization"), "body": body}
        if self.path.startswith("/fail/"):
            payload, code = {"error": f"bad key {self.headers.get('Authorization')}"}, 401
        elif self.path.startswith("/think/"):
            payload, code = {"choices": [{"message": {"content": f"<think>Never? No.</think>\n{ANSWER}"}}]}, 200
        else:
            payload, code = {"choices": [{"message": {"content": ANSWER}}], "usage": {"total_tokens": 9}}, 200
        data = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    httpd = HTTPServer(("127.0.0.1", 0), _Echo)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def test_hosted_outputs_never_land_in_committed_paths(tmp_path, server):
    # 1. The hosted cache folder is gitignored wherever it sits, and results/ is not (results are committed).
    for rel in ("cache/hosted/run/turns.jsonl", "results/raw/run/cache/hosted/turns.jsonl"):
        assert subprocess.run(["git", "check-ignore", "-q", rel], cwd=ROOT, check=False).returncode == 0, rel
    assert subprocess.run(["git", "check-ignore", "-q", "results/raw/run/summary.json"], cwd=ROOT, check=False).returncode == 1

    # 2. A hosted run writes answer text only under <root>/cache/hosted/; results/ gets aggregates and spans.
    config = {"config_id": "c", "label": HOSTED_LABEL, "simulated": False, "backend": "hosted", "run_id": "run1"}
    turns = _turns(HOSTED_LABEL)
    out = tmp_path / "results" / "raw" / "run1"
    paths = evaluate.write_run(out, turns, [], evaluate.summarize(turns, config), config, root=tmp_path)
    hosted_root = (tmp_path / "cache" / "hosted").resolve()
    assert _files_with_answer_text(out) == []
    assert not (out / "turns.jsonl").exists()
    assert paths["turns"].resolve().is_relative_to(hosted_root)
    assert _files_with_answer_text(tmp_path) == [paths["turns"]]
    assert json.loads((out / "summary.json").read_text())["label"] == "hosted, network included"
    # A hosted label on either the run config or any turn is enough to keep the answers out of results/.
    for i, (cfg_label, turn_label) in enumerate(((HOSTED_LABEL, llm.OPEN_WEIGHTS_LABEL),
                                                 (llm.OPEN_WEIGHTS_LABEL, HOSTED_LABEL))):
        mixed_cfg, mixed = dict(config, label=cfg_label, run_id=f"mixed{i}"), _turns(turn_label)
        mixed_out = tmp_path / "results" / "raw" / f"mixed{i}"
        mixed_paths = evaluate.write_run(mixed_out, mixed, [], evaluate.summarize(mixed, mixed_cfg), mixed_cfg,
                                         root=tmp_path)
        assert mixed_paths["turns"].resolve().is_relative_to(hosted_root) and _files_with_answer_text(mixed_out) == []

    # 3. Writing hosted turns anywhere else is refused, whatever path the caller asks for.
    for target in (out / "turns.jsonl", tmp_path / "cache" / "hosted" / ".." / "x.jsonl", tmp_path / "turns.jsonl"):
        with pytest.raises(HostedOutputError):
            evaluate.write_turns(target, turns, root=tmp_path)
    with pytest.raises(HostedOutputError):
        HostedCache(tmp_path, directory=tmp_path / "results" / "cache")

    # 4. Open-weight turns may be committed (D-2: public examples come from open weights).
    open_cfg = dict(config, label=llm.OPEN_WEIGHTS_LABEL, backend="local")
    open_turns = _turns(llm.OPEN_WEIGHTS_LABEL)
    out2 = tmp_path / "results" / "raw" / "run2"
    paths2 = evaluate.write_run(out2, open_turns, [], evaluate.summarize(open_turns, open_cfg), open_cfg,
                                root=tmp_path)
    assert paths2["turns"] == out2 / "turns.jsonl" and _files_with_answer_text(out2) == [out2 / "turns.jsonl"]

    # 5. The label comes from the URL: any non-local host is hosted, whatever client or preset built it.
    for url in ("https://integrate.api.nvidia.com/v1", "https://ai.api.nvidia.com/v1", "https://nvidia.com/v1",
                "https://api.example.com/v1", "http://8.8.8.8:8000/v1", "http://vllm:8000/v1"):
        assert llm.is_hosted_url(url), url
        assert llm.OpenAICompatClient(url, "m", root=tmp_path).label == HOSTED_LABEL, url
    for url in ("http://127.0.0.1:8000/v1", "http://localhost:8000/v1", "http://10.0.0.5/v1", "http://[::1]:8000/v1",
                "http://192.168.1.20:8000/v1"):
        assert not llm.is_hosted_url(url), url
        assert llm.OpenAICompatClient(url, "m").label == llm.OPEN_WEIGHTS_LABEL, url

    # 6. A root inside the repo other than the repo itself is refused (its cache/hosted/ would sit in results/).
    for inside in (ROOT / "results", ROOT / "results" / "raw" / ".." / "x"):
        with pytest.raises(HostedOutputError):
            HostedCache(inside)
        with pytest.raises(HostedOutputError):
            evaluate.write_run(tmp_path / "o", turns, [], evaluate.summarize(turns, config), config, root=inside)

    # 7. The hosted client is labelled and caches its responses under cache/hosted/ only.
    client = llm.hosted_client("some/model", root=tmp_path)
    assert client.label == HOSTED_LABEL and client.base_url == llm.HOSTED_BASE_URL
    assert client.api_key_env == "NVIDIA_API_KEY"
    assert Path(client.cache.directory).resolve().is_relative_to(hosted_root)
    client.cache.put({"messages": "m"}, ANSWER)
    assert client.cache.get({"messages": "m"}) == ANSWER
    assert all(p.resolve().is_relative_to(hosted_root) for p in _files_with_answer_text(tmp_path)
               if p != paths2["turns"])

    # 8. End to end through the CLI against a fake hosted server: answers land only under <root>/cache/hosted/.
    root = tmp_path / "cli"
    out = root / "results" / "raw" / "h1"
    proc = subprocess.run(
        [sys.executable, "-m", "vrag.evaluate", "run", "--backend", "hosted", "--retrieval", "fake",
         "--hosted-base-url", f"{server}/v1", "--llm-model", "m", "--docs", str(FIXTURES / "k8s_docs"),
         "--questions", str(FIXTURES / "questions.jsonl"), "--out", str(out), "--root", str(root)],
        env={**os.environ, "NVIDIA_API_KEY": FAKE_KEY}, capture_output=True, text=True, timeout=120, check=False)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert json.loads((out / "config.json").read_text())["label"] == HOSTED_LABEL
    assert json.loads((out / "summary.json").read_text())["label"] == HOSTED_LABEL
    assert not (out / "turns.jsonl").exists() and _files_with_answer_text(out) == []
    cli_hosted = (root / "cache" / "hosted").resolve()
    leaked = [p for p in _files_with_answer_text(root) if not p.resolve().is_relative_to(cli_hosted)]
    assert leaked == [] and (root / "cache" / "hosted" / "h1" / "turns.jsonl").is_file()
    assert any((root / "cache" / "hosted" / "responses").iterdir()), "hosted responses are cached there too"
    assert FAKE_KEY not in proc.stdout + proc.stderr


def test_api_key_is_read_from_the_environment_and_never_logged(server, monkeypatch, caplog):
    monkeypatch.setenv("VRAG_TEST_KEY", FAKE_KEY)
    caplog.set_level(logging.DEBUG)
    client = llm.OpenAICompatClient(f"{server}/v1", "m", api_key_env="VRAG_TEST_KEY", seed=7)
    messages = [{"role": "user", "content": "q"}]
    assert client.complete(messages) == ANSWER
    assert _Echo.seen["auth"] == f"Bearer {FAKE_KEY}", "the key is sent"
    assert _Echo.seen["body"]["temperature"] == 0.0 and _Echo.seen["body"]["seed"] == 7
    bad = llm.OpenAICompatClient(f"{server}/fail/v1", "m", api_key_env="VRAG_TEST_KEY")
    with pytest.raises(llm.LLMError) as exc:
        bad.complete(messages)
    assert "401" in str(exc.value)
    for text in (caplog.text, repr(client), str(vars(client)), str(exc.value), repr(exc.value)):
        assert FAKE_KEY not in text
    assert any("chat/completions" in r.getMessage() for r in caplog.records), "requests are logged, keys are not"


def test_missing_key_names_the_variable_only(monkeypatch):
    monkeypatch.delenv("VRAG_TEST_KEY", raising=False)
    client = llm.OpenAICompatClient("http://127.0.0.1:9/v1", "m", api_key_env="VRAG_TEST_KEY")
    with pytest.raises(llm.LLMError, match="VRAG_TEST_KEY is not set"):
        client.complete([{"role": "user", "content": "q"}])


def test_reasoning_text_is_stripped_from_the_answer(server):
    client = llm.OpenAICompatClient(f"{server}/think/v1", "m")
    assert client.complete([{"role": "user", "content": "q"}]) == ANSWER
