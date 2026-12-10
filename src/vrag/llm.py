"""LLM side: the citation prompt, an OpenAI-compatible chat client, the hosted preset and test fakes.

The API key is read from the environment at call time and never stored, logged or put in an error.
"""
from __future__ import annotations

import ipaddress
import json
import logging
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from pathlib import Path

from vrag.cite import ABSTAIN, split_sentences
from vrag.hosted import HOSTED_LABEL, REPO_ROOT, HostedCache, guard_hosted_path
from vrag.retrieve import Passage
from vrag.text import content_tokens

log = logging.getLogger(__name__)

OPEN_WEIGHTS_LABEL = "open weights, self-run"
FAKE_LABEL = "fake (simulated)"
HOSTED_BASE_URL = "https://integrate.api.nvidia.com/v1"
THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
# Sent with every request to the self-run engine, so nothing is left to the model's generation_config.json or to the
# engine's defaults (L-9, D-13): greedy, no nucleus or top-k cut, no repetition penalty. The seed is sent next to it.
NEUTRAL_SAMPLING = {"temperature": 0.0, "top_p": 1.0, "top_k": -1, "repetition_penalty": 1.0}
OPENAI_SAMPLING = ("temperature", "top_p")  # what a hosted OpenAI-style API is sent (top_k and the penalty are vLLM's)

SYSTEM_PROMPT = (
    "You answer questions about the Kubernetes documentation using only the passages provided.\n"
    "Rules:\n"
    "- Every sentence of your answer must end with the label of each passage that supports it, in square "
    "brackets, for example [P2] or [P1][P3]. Cite at most 3 passages per sentence, and only passages that "
    "support that sentence on their own.\n"
    "- Use only labels that appear in the passages. Do not cite anything else.\n"
    "- Copy numbers, field names and commands exactly as the passages write them.\n"
    "- Keep the answer short: one to three sentences.\n"
    f"- If the passages do not contain the answer, reply exactly: {ABSTAIN}"
)


class LLMError(RuntimeError):
    pass


def build_messages(question: str, passages: Sequence[Passage], system: str = SYSTEM_PROMPT) -> list[dict]:
    """`system`: N3.1's shorter-answer prompt (vrag.optim.PROMPTS) replaces the default; N1.1 and N2.1 never pass it."""
    blocks = [f"[{p.label}] (source: {p.chunk.id})\n{p.chunk.display_text}" for p in passages]
    user = "Passages:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}\nAnswer:"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _redact(text: str, secret: str | None) -> str:
    return text.replace(secret, "***") if secret else text


def is_hosted_url(url: str) -> bool:
    """Hosted unless the host is localhost or a loopback or private address; *.nvidia.com is always hosted (D-9)."""
    host = (urllib.parse.urlsplit(url).hostname or "").lower().rstrip(".")
    if host == "nvidia.com" or host.endswith(".nvidia.com"):
        return True
    if host == "localhost":
        return False
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return True  # any other name could resolve anywhere: treat it as hosted
    return not (ip.is_loopback or ip.is_private)


class OpenAICompatClient:
    """POST {base_url}/chat/completions. Greedy (temperature 0), neutral sampling and seeded, for the rerun check.

    After each call `last_finish_reason` holds the engine's finish reason ("stop", or "length" at the token cap)
    and, when asked for, `last_logprobs` the log-probability of each generated token.

    The label comes from the URL, not from the caller: any non-local host is "hosted, network included",
    and a hosted client always caches under <root>/cache/hosted/ (D-2, D-9).
    """

    def __init__(self, base_url: str, model: str, api_key_env: str | None = None, hosted: bool = False,
                 temperature: float = 0.0, seed: int = 0, max_tokens: int = 512, timeout: float = 120.0,
                 extra_body: dict | None = None, cache: HostedCache | None = None, root: Path = REPO_ROOT,
                 logprobs: bool = False):
        self.base_url = base_url.rstrip("/")
        self.model, self.api_key_env = model, api_key_env
        self.hosted = hosted or is_hosted_url(self.base_url)
        self.label = HOSTED_LABEL if self.hosted else OPEN_WEIGHTS_LABEL
        self.temperature, self.seed, self.max_tokens, self.timeout = temperature, seed, max_tokens, timeout
        self.extra_body = dict(extra_body or {})
        self.logprobs = logprobs  # ask for the chosen token's log-probability on every call (the fp16 guard)
        neutral = dict(NEUTRAL_SAMPLING, temperature=temperature)
        self.sampling = {**({k: neutral[k] for k in OPENAI_SAMPLING} if self.hosted else neutral), "seed": seed}
        if self.hosted:
            cache = cache if cache is not None else HostedCache(root)
            guard_hosted_path(cache.directory, root)
        self.cache = cache
        self.last_usage: dict | None = None
        self.last_finish_reason: str | None = None
        self.last_logprobs: list[float] | None = None

    def __repr__(self) -> str:
        return (f"OpenAICompatClient(base_url={self.base_url!r}, model={self.model!r}, label={self.label!r}, "
                f"api_key_env={self.api_key_env!r})")

    def _api_key(self) -> str | None:
        if self.api_key_env is None:
            return None
        key = os.environ.get(self.api_key_env)
        if not key:
            raise LLMError(f"{self.api_key_env} is not set")
        return key

    def complete(self, messages: list[dict], logprobs: bool | None = None) -> str:
        logprobs = self.logprobs if logprobs is None else logprobs
        self.last_finish_reason = self.last_logprobs = None
        body = {"model": self.model, "messages": messages, **self.sampling, "max_tokens": self.max_tokens,
                **self.extra_body}
        if logprobs:
            body["logprobs"] = True
        if self.cache is not None and (hit := self.cache.get(body)) is not None:
            log.debug("cache hit for %s", self.model)
            return hit
        key = self._api_key()
        url = f"{self.base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        log.debug("POST %s model=%s", url, self.model)
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            detail = exc.read()[:300].decode("utf-8", "replace")
            raise LLMError(_redact(f"HTTP {exc.code} from {url}: {detail}", key)) from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise LLMError(_redact(f"request to {url} failed: {exc}", key)) from None
        try:
            choice = data["choices"][0]
            content = choice["message"]["content"] or ""
        except (KeyError, IndexError, TypeError):
            raise LLMError(_redact(f"unexpected response from {url}: {str(data)[:300]}", key)) from None
        self.last_usage = data.get("usage")
        self.last_finish_reason = choice.get("finish_reason") if isinstance(choice, dict) else None
        if logprobs:
            try:
                self.last_logprobs = [float(t["logprob"]) for t in (choice.get("logprobs") or {}).get("content") or []]
            except (KeyError, TypeError, ValueError):
                self.last_logprobs = None
        content = THINK.sub("", content).strip()  # reasoning models: keep only the final answer
        if self.cache is not None:
            self.cache.put(body, content)
        return content


    def complete_stream(self, messages: list[dict], logprobs: bool | None = None, on_piece=None) -> str:
        """The same request with "stream": true (server-sent events), for the voice loop's time to first token (N2.1).

        `on_piece` (N3.1, per-sentence speaking) is called with each piece of answer text as it arrives, in order; the
        stream is read on after it returns, so the time it takes is not the engine's (the engine keeps generating).
        After the call `last_ttft_ms` holds the milliseconds from sending the request to the first piece of answer
        text, and `last_finish_reason` and `last_logprobs` are set as by `complete`. A stream that ends before its
        finish reason is an LLMError. Hosted clients are not streamed: the voice loop is self-run only (D-2, D-3)."""
        if self.hosted:
            raise LLMError("the streaming call is for the self-run engine only (D-2, D-3)")
        logprobs = self.logprobs if logprobs is None else logprobs
        self.last_finish_reason = self.last_logprobs = self.last_ttft_ms = None
        body = {"model": self.model, "messages": messages, **self.sampling, "max_tokens": self.max_tokens,
                **self.extra_body, "stream": True}
        if logprobs:
            body["logprobs"] = True
        key = self._api_key()
        url = f"{self.base_url}/chat/completions"
        headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
        parts: list[str] = []
        lps: list[float] = []
        lp_ok = True
        finish = None
        start = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                for raw in resp:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        choice = json.loads(data)["choices"][0]
                        piece = (choice.get("delta") or {}).get("content") or ""
                    except (KeyError, IndexError, TypeError, ValueError):
                        raise LLMError(_redact(f"unexpected stream event from {url}: {data[:300]}", key)) from None
                    if piece and self.last_ttft_ms is None:
                        self.last_ttft_ms = round((time.perf_counter() - start) * 1000, 3)
                    parts.append(piece)
                    if piece and on_piece is not None:
                        on_piece(piece)
                    if logprobs:
                        try:
                            lps.extend(float(t["logprob"]) for t in (choice.get("logprobs") or {}).get("content") or [])
                        except (KeyError, TypeError, ValueError):
                            lp_ok = False
                    finish = choice.get("finish_reason") or finish
        except urllib.error.HTTPError as exc:
            detail = exc.read()[:300].decode("utf-8", "replace")
            raise LLMError(_redact(f"HTTP {exc.code} from {url}: {detail}", key)) from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise LLMError(_redact(f"request to {url} failed: {exc}", key)) from None
        if finish is None:
            raise LLMError(f"the stream ended before the answer finished (no finish reason) at {url}")
        self.last_finish_reason = finish
        if logprobs:
            self.last_logprobs = lps if lp_ok else None
        return THINK.sub("", "".join(parts)).strip()


def hosted_client(model: str, root: Path = REPO_ROOT, base_url: str = HOSTED_BASE_URL,
                  **kwargs) -> OpenAICompatClient:
    """build.nvidia.com endpoint: comparison only, labelled, responses cached under cache/hosted/ (D-2, D-3)."""
    return OpenAICompatClient(base_url, model, api_key_env="NVIDIA_API_KEY", hosted=True, root=root, **kwargs)


_PASSAGE = re.compile(r"^\[(P\d+)\] \(source: [^)\n]*\)\n(.*?)(?=^\[P\d+\] \(source:|^Question:)", re.DOTALL | re.MULTILINE)


class ExtractiveFakeLLM:
    """Deterministic test LLM: answers with the passage sentence that best overlaps the question, cited."""

    label = FAKE_LABEL
    last_finish_reason = "stop"

    def complete(self, messages: list[dict]) -> str:
        user = messages[-1]["content"]
        question = user.split("Question:", 1)[1].split("\n", 1)[0]
        q = content_tokens(question)
        best = (0.0, "", "")
        for label, block in _PASSAGE.findall(user):
            body = block.split("\n", 1)[1] if "\n" in block else ""
            body = "\n".join(" ".join(para.split()) for para in re.split(r"\n\s*\n", body))  # unwrap lines
            for sentence in split_sentences(body):
                score = len(q & content_tokens(sentence)) / len(q) if q else 0.0
                if score > best[0]:
                    best = (score, label, sentence)
        if not best[1]:
            return ABSTAIN
        return f"{best[2].rstrip('.')} [{best[1]}]."

    def complete_stream(self, messages: list[dict], on_piece=None) -> str:
        """The whole answer at once; the time to first token is the time to make it (N2.1). `on_piece` (N3.1) gets it
        word by word."""
        start = time.perf_counter()
        text = self.complete(messages)
        self.last_ttft_ms = round((time.perf_counter() - start) * 1000, 3)
        _pieces(text, on_piece)
        return text


class ScriptedFakeLLM:
    """Returns a fixed answer (for testing what the check does with a bad one)."""

    label = FAKE_LABEL
    last_finish_reason = "stop"

    def __init__(self, answer: str):
        self.answer = answer

    def complete(self, messages: list[dict]) -> str:
        return self.answer

    def complete_stream(self, messages: list[dict], on_piece=None) -> str:
        self.last_ttft_ms = 0.0
        text = self.complete(messages)
        _pieces(text, on_piece)
        return text


def _pieces(text: str, on_piece) -> None:
    """A fake's answer to `on_piece` word by word, with the spaces kept, as a stream would give it."""
    if on_piece is not None:
        for piece in re.findall(r"\S+\s*|\s+", text):
            on_piece(piece)
