"""N1.1 safety (D-2): hosted outputs never land in committed paths; the API key is never logged."""
import json
import logging
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import ClassVar

import pytest

from vrag import evaluate, llm
from vrag.hosted import HOSTED_LABEL, HostedCache, HostedOutputError

ROOT = Path(__file__).resolve().parents[1]
ANSWER = "The default restart policy is Always [P1]."
FAKE_KEY = "nvapi-FAKE-TEST-KEY-0123456789abcdef"  # not a real key; the scanner has no nvapi pattern


def _turns(label):
    return [{"trace_id": f"t{i}", "question_id": f"q{i}", "question": "q?", "transcript": "q?", "wer": None,
             "retrieved_ids": ["a#b"], "cited_ids": ["a#b"], "answer": f"{ANSWER} ({i})", "correct": True,
             "citation_ok": True, "citation_check_ok": True, "citation_problems": [], "gold_retrieved": True,
             "gold_cited": True, "gold_in_search": True, "abstained": False, "config_id": "c", "label": label}
            for i in range(3)]


def _files_with_answer_text(folder: Path) -> list[Path]:
    return [p for p in folder.rglob("*") if p.is_file() and ANSWER in p.read_text()]


def test_hosted_outputs_never_land_in_committed_paths(tmp_path):
    # 1. The hosted cache folder is gitignored in this repo, and results/ is not (results are committed).
    assert subprocess.run(["git", "check-ignore", "-q", "cache/hosted/run/turns.jsonl"], cwd=ROOT, check=False).returncode == 0
    assert subprocess.run(["git", "check-ignore", "-q", "results/raw/run/summary.json"], cwd=ROOT, check=False).returncode == 1

    # 2. A hosted run writes answer text only under <root>/cache/hosted/; results/ gets aggregates and spans.
    config = {"config_id": "c", "label": HOSTED_LABEL, "simulated": False, "backend": "hosted", "run_id": "run1"}
    turns = _turns(HOSTED_LABEL)
    out = tmp_path / "results" / "raw" / "run1"
    paths = evaluate.write_run(out, turns, [], evaluate.summarize(turns, config), config, root=tmp_path)
    assert _files_with_answer_text(out) == []
    assert not (out / "turns.jsonl").exists()
    hosted_root = (tmp_path / "cache" / "hosted").resolve()
    assert paths["turns"].resolve().is_relative_to(hosted_root)
    assert _files_with_answer_text(tmp_path) == [paths["turns"]]
    assert json.loads((out / "summary.json").read_text())["label"] == "hosted, network included"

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

    # 5. The hosted client is labelled and caches its responses under cache/hosted/ only.
    client = llm.hosted_client("some/model", root=tmp_path)
    assert client.label == HOSTED_LABEL and client.base_url == llm.HOSTED_BASE_URL
    assert client.api_key_env == "NVIDIA_API_KEY"
    assert Path(client.cache.directory).resolve().is_relative_to(hosted_root)
    client.cache.put({"messages": "m"}, ANSWER)
    assert client.cache.get({"messages": "m"}) == ANSWER
    assert all(p.resolve().is_relative_to(hosted_root) for p in _files_with_answer_text(tmp_path)
               if p != paths2["turns"])


class _Echo(BaseHTTPRequestHandler):
    """Fake OpenAI-compatible server. /fail echoes the auth header back, as a careless proxy might."""

    seen: ClassVar[dict] = {}

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Echo.seen = {"auth": self.headers.get("Authorization"), "body": body}
        if self.path.startswith("/fail/"):
            payload, code = {"error": f"bad key {self.headers.get('Authorization')}"}, 401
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
