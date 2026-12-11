"""Stand-ins for the GPU stack, so the real code paths run on CPU in tests. Nothing here is a result.

- `fake_gpu_stack()`: puts the fake torch, sentence-transformers and transformers (tests/fakes/mods) in front of
  sys.path for the real vrag.backends classes, and swaps numpy's store for vrag's pure-Python one.
- `LLMServer`: an OpenAI-compatible server that answers like vrag's extractive fake LLM (modes below).
- `install_tools(...)` and `main()`: the command-line tools the Kaggle notebook calls (git, nvidia-smi, pip, uv, the
  venv's python and vllm), as small scripts, so tests can run the notebook itself end to end.

Server modes (FAKE_LLM): ok | degenerate | nan | length | flaky:N (request N gets HTTP 500) | die:N (from request N
the engine is gone: the vllm stand-in exits, the in-process server drops the connection) | nan-after:N and
degenerate-after:N (from request N+1) | slow:S (each answer takes S seconds) | never-up (never listens) | exit.
A request with "stream": true (N2.1) is answered as server-sent events; slow-first:S delays the first piece by S
seconds and stream-cut drops the connection after it.
A request with `structured_outputs` (N4.2's router call) is answered as vrag.agent2.RouterFakeLLM routes it, or always
`answer` with FAKE_ROUTER=never (a router that never acts, for the action smoke's failure path); notjson,
unknown-page and bad-clarify give a reply that is not JSON, a page the corpus lacks, or a clarifying question that is
not a question.

GPU names (FAKE_GPU_NAMES, comma-separated; default two Tesla T4s) and the driver's CUDA version (FAKE_CUDA; default
13.0, Kaggle's driver 580.178.04 in inference-bench's sessions) set what the nvidia-smi stand-in reports. The uv
stand-in fails an install whose `-c` lock file is not in the clone (or FAKE_DROP_LOCK=1).
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parent
MODS = TESTS / "fakes" / "mods"
FIXTURE_DOCS = TESTS / "fixtures" / "k8s_docs"
_HEAVY = ("torch", "sentence_transformers", "transformers", "vllm", "fakecalls", "kokoro", "misaki", "spacy",
          "en_core_web_sm", "huggingface_hub", "librosa", "pyarrow", "soundfile", "piper_tts", "onnxruntime")


@contextlib.contextmanager
def fake_gpu_stack():
    """The fake heavy modules for the duration of the block; sys.modules and vrag.backends are restored after."""
    from vrag import backends
    from vrag.retrieve import InMemoryStore

    saved = {m: sys.modules.pop(m) for m in list(sys.modules) if m.split(".")[0] in _HEAVY}
    sys.path.insert(0, str(MODS))
    store = backends.NumpyStore
    backends.NumpyStore = InMemoryStore
    try:
        import fakecalls

        fakecalls.CALLS.clear()
        yield fakecalls.CALLS
    finally:
        backends.NumpyStore = store
        sys.path.remove(str(MODS))
        for m in [m for m in sys.modules if m.split(".")[0] in _HEAVY]:
            del sys.modules[m]
        sys.modules.update(saved)


# ---------- the fake LLM server ----------


class _Handler(BaseHTTPRequestHandler):
    server_version = "fake-vllm"

    def log_message(self, *args):
        pass

    def _send(self, code: int, payload) -> None:
        data = json.dumps(payload).encode()  # NaN is written as NaN, as Python's json (and vLLM) would
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except OSError:
            pass

    def do_GET(self):
        if self.path.rstrip("/").endswith("/v1/models"):
            self._send(200, {"data": [{"id": self.server.model}]})
        elif self.path.rstrip("/") == "/metrics":  # N3.1: the engine counters, in Prometheus text, growing per request
            n = self.server.n
            text = "".join(f'{name}{{engine="0",model_name="{self.server.model}"}} {float(per * n)}\n'
                           for name, per in (("vllm:prefix_cache_queries_total", 400), ("vllm:prefix_cache_hits_total", 150),
                                             ("vllm:spec_decode_num_drafts_total", 10),
                                             ("vllm:spec_decode_num_draft_tokens_total", 40),
                                             ("vllm:spec_decode_num_accepted_tokens_total", 25)))
            data = ("# HELP vllm:prefix_cache_queries prefix cache queries\n" + text).encode()
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except OSError:
                pass
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        srv = self.server
        if self.path.split("?")[0].rstrip("/") == "/reset_prefix_cache":  # N3.1: only with VLLM_SERVER_DEV_MODE=1
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if not srv.dev_mode:
                self._send(404, {"detail": "Not Found"})
                return
            with srv.lock:
                srv.resets += 1
            if srv.calls_file:
                with open(srv.calls_file, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"kind": "reset", "n": srv.resets}) + "\n")
            self._send(200, {"success": srv.mode != "reset-fail"})
            return
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with srv.lock:
            srv.n += 1
            n = srv.n
        srv.bodies.append(body)
        if srv.calls_file:
            with open(srv.calls_file, "a", encoding="utf-8") as f:
                f.write(json.dumps({"kind": "chat", "n": n, "body": {k: v for k, v in body.items() if k != "messages"}})
                        + "\n")
        mode, after = srv.mode, 0
        if mode.startswith(("die:", "flaky:", "nan-after:", "degenerate-after:", "slow:", "slow-first:")):
            mode, arg = mode.split(":")
            after = float(arg)
        if mode == "die" and n >= after:
            if srv.exit_on_die:  # the engine process is gone
                os._exit(1)
            self.close_connection = True  # in-process: drop every request from here on, never kill the test run
            return
        if mode == "flaky" and n == after:
            self._send(500, {"error": "overloaded"})
            return
        if mode == "slow":
            time.sleep(after)
        try:  # N4.1: the agent-aware fake; on any prompt but the agent step's it is the extractive fake exactly
            from vrag.agent import AgentFakeLLM as ExtractiveFakeLLM
        except ImportError:  # a clone from before N4.1
            from vrag.llm import ExtractiveFakeLLM

        degenerate = mode == "degenerate" or (mode == "degenerate-after" and n > after)
        content = "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!" if degenerate else ExtractiveFakeLLM().complete(body["messages"])
        if body.get("structured_outputs") is not None and not degenerate:  # N4.2: the router call, held to its schema
            from vrag.agent2 import RouterFakeLLM

            content = {"never": json.dumps({"action": "answer", "question": "", "page": ""}),
                       "notjson": "not json",
                       "unknown-page": json.dumps({"action": "lookup", "question": "", "page": "tasks/no-such-page"}),
                       "bad-clarify": json.dumps({"action": "clarify", "question": "Tell me more.", "page": ""}),
                       }.get(os.environ.get("FAKE_ROUTER", ""), None) or RouterFakeLLM().complete(body["messages"])
        if body.get("stream"):  # N2.1: server-sent events, as vLLM streams them
            self._stream(content, body, mode, after, n)
            return
        choice = {"index": 0, "message": {"role": "assistant", "content": content},
                  "finish_reason": "length" if mode == "length" else "stop"}
        if body.get("logprobs"):
            lp = math.nan if mode == "nan" or (mode == "nan-after" and n > after) else -0.05
            choice["logprobs"] = {"content": [{"token": w, "logprob": lp} for w in content.split()[:8]]}
        self._send(200, {"choices": [choice], "usage": {"prompt_tokens": 100, "completion_tokens": 20}})


    def _stream(self, content: str, body: dict, mode: str, after: float, n: int) -> None:
        """The answer in three pieces, then the finish reason and [DONE]. slow-first:S waits S seconds before the first
        piece; stream-cut drops the connection after the first piece; nan and nan-after:N write NaN log-probabilities."""
        words = content.split(" ")
        cut = max(1, len(words) // 3)
        pieces = [" ".join(words[:cut]), " " + " ".join(words[cut:2 * cut]), " " + " ".join(words[2 * cut:])]
        pieces = [p for p in pieces if p.strip()] or [content]
        lp = math.nan if mode == "nan" or (mode == "nan-after" and n > after) else -0.05
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            if mode == "slow-first":
                time.sleep(after)
            for i, piece in enumerate(pieces):
                choice = {"index": 0, "delta": {"content": piece}, "finish_reason": None}
                if body.get("logprobs"):
                    choice["logprobs"] = {"content": [{"token": w, "logprob": lp} for w in piece.split()[:8]]}
                self.wfile.write(f"data: {json.dumps({'choices': [choice]})}\n\n".encode())
                self.wfile.flush()
                if mode == "stream-cut" and i == 0:
                    self.close_connection = True
                    return
            last = {"index": 0, "delta": {}, "finish_reason": "length" if mode == "length" else "stop"}
            self.wfile.write(f"data: {json.dumps({'choices': [last]})}\n\ndata: [DONE]\n\n".encode())
            self.wfile.flush()
        except OSError:
            pass


class LLMServer:
    """In-process fake server on a free port; use as a context manager. `.url` is the /v1 base URL."""

    def __init__(self, mode: str = "ok", model: str = "m", calls_file: str | None = None, port: int = 0):
        self.httpd = ThreadingHTTPServer(("127.0.0.1", port), _Handler)
        self.httpd.daemon_threads = True
        self.httpd.mode, self.httpd.model, self.httpd.calls_file = mode, model, calls_file
        self.httpd.n, self.httpd.lock, self.httpd.bodies = 0, threading.Lock(), []
        self.httpd.exit_on_die = False
        self.httpd.resets, self.httpd.dev_mode = 0, True  # N3.1: POST /reset_prefix_cache (vLLM's dev mode)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"

    @property
    def bodies(self) -> list[dict]:
        return self.httpd.bodies

    def __enter__(self):
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()


def free_port() -> int:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# ---------- the notebook's command-line tools ----------


def install_tools(bin_dir: Path, venv: Path) -> None:
    """Shell wrappers (paths here may hold spaces, which a #! line cannot) that call main() below."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    (venv / "bin").mkdir(parents=True, exist_ok=True)
    for folder, tools in ((bin_dir, ("git", "nvidia-smi", "pip", "uv")), (venv / "bin", ("python", "vllm"))):
        for tool in tools:
            p = folder / tool
            p.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{TESTS / "n11_fakes.py"}" {tool} "$@"\n')
            p.chmod(0o755)


def _log(record: dict) -> None:
    path = os.environ.get("FAKE_CALLS")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")


def _fail(step: str) -> bool:
    return step in os.environ.get("FAKE_FAIL", "").split(",")


def _git(args: list[str]) -> int:
    real = os.environ["FAKE_REAL_GIT"]
    if args and args[0] == "clone":
        if _fail("clone"):
            print("fatal: Remote branch not found in upstream origin", file=sys.stderr)
            return 128
        args = [f"file://{os.environ['FAKE_REMOTE']}" if a.startswith("https://github.com/") else a for a in args]
        _log({"kind": "git", "args": args})
    return subprocess.run([real, *args], check=False).returncode


def _nvidia_smi(args: list[str]) -> int:
    if _fail("nvidia-smi"):
        print("NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.")
        return 9
    names = os.environ.get("FAKE_GPU_NAMES", "Tesla T4,Tesla T4").split(",")
    if "--query-gpu=name" in args:
        print("\n".join(names))
    elif any(a.startswith("--query-gpu") for a in args):
        print("\n".join(f"{n}, 580.178.04, 15360 MiB" for n in names))
    else:
        cuda = os.environ.get("FAKE_CUDA", "13.0")
        print(f"| NVIDIA-SMI 580.178.04    Driver Version: 580.178.04    CUDA Version: {cuda}     |")
    return 0


def _uv(args: list[str]) -> int:
    _log({"kind": "uv", "args": args})
    if args[:2] == ["pip", "install"]:
        if "-c" in args:
            lock = Path(args[args.index("-c") + 1])
            if os.environ.get("FAKE_DROP_LOCK") == "1" or not lock.is_file():
                print(f"error: File not found: `{lock}`", file=sys.stderr)
                return 2
        return 1 if _fail("install") else 0
    if args[:2] == ["pip", "freeze"]:
        print("vllm==0.34.0+fake\ntorch==2.14.0+fake\nsentence-transformers==6.3.0+fake")
    return 0


def _python(args: list[str]) -> int:
    """The venv's python: the clone's vrag with the fake heavy modules; the corpus clone and the evidence check of
    the real 100 questions (which need the real snapshot) are stood in for."""
    sys.path[:0] = [str(MODS), os.environ["FAKE_REPO_SRC"]]
    if args[0] == "-c":
        sys.argv = ["-c", *args[2:]]
        exec(compile(args[1], "<string>", "exec"), {"__name__": "__main__"})  # noqa: S102 - the notebook's own code
        return 0
    if args[0] != "-m":  # a script file: the notebook's venv check
        import runpy

        sys.argv = list(args)
        try:
            runpy.run_path(args[0], run_name="__main__")
        except SystemExit as exc:
            return exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
        return 0
    mod, rest = args[1], args[2:]
    # N2.1 (L-20): every module command and the GPUs it saw, so a test can check the notebook's memory plan.
    _log({"kind": "python", "args": list(args), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")})
    if mod == "vrag.corpus":
        if _fail("snapshot"):
            return 1
        dest = Path(rest[rest.index("--dest") + 1])
        shutil.copytree(FIXTURE_DOCS, dest / "content" / "en" / "docs", dirs_exist_ok=True)
        from vrag.corpus import PINNED_COMMIT

        (dest / "manifest.json").write_text(json.dumps({"commit": PINNED_COMMIT, "licence": "CC-BY-4.0"}))
        return 0
    if mod == "vrag.agent_eval" and rest[:1] == ["verify-trigger"]:  # N4.1: the trigger set's quotes need the real snapshot
        print("verify-trigger: 0 grounded FAIL" if _fail("verify-questions") else "verify-trigger: all grounded OK")
        return 1 if _fail("verify-questions") else 0
    if mod == "vrag.evaluate" and rest[:1] == ["verify-questions"]:
        print("verify-questions: 0/100 grounded FAIL" if _fail("verify-questions") else "verify-questions: 100/100 grounded OK")
        return 1 if _fail("verify-questions") else 0
    import runpy

    from vrag import backends
    from vrag.retrieve import InMemoryStore

    backends.NumpyStore = InMemoryStore
    sys.argv = [mod, *rest]
    try:
        runpy.run_module(mod, run_name="__main__", alter_sys=True)
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
    return 0


def _vllm(args: list[str]) -> int:
    sys.path[:0] = [os.environ["FAKE_REPO_SRC"]]
    _log({"kind": "vllm", "args": args, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
          "dev_mode": os.environ.get("VLLM_SERVER_DEV_MODE")})
    mode = os.environ.get("FAKE_LLM", "ok")
    fail_arg = os.environ.get("FAKE_VLLM_FAIL_ARG")  # N3.1: an engine with this flag fails to start
    if mode == "exit" or (fail_arg and fail_arg in args):
        print("RuntimeError: engine core failed to start", flush=True)
        return 1
    if mode == "never-up":
        time.sleep(3600)
        return 1
    port = int(args[args.index("--port") + 1])
    srv = LLMServer(mode=mode, model=args[1], calls_file=os.environ.get("FAKE_CALLS"), port=port)
    srv.httpd.exit_on_die = True
    srv.httpd.dev_mode = os.environ.get("VLLM_SERVER_DEV_MODE") == "1"
    print(f"INFO fake vLLM on {srv.url}", flush=True)
    srv.httpd.serve_forever()
    return 0


def main(argv: list[str]) -> int:
    tool, args = argv[0], argv[1:]
    return {"git": _git, "nvidia-smi": _nvidia_smi, "pip": lambda a: 1 if _fail("pip") else 0, "uv": _uv,
            "python": _python, "vllm": _vllm}[tool](args)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
