"""LLM smoke before the baseline (pre-run review 1, D-13): three questions through the real engine and prompt.

    python -m vrag.evaluate llm-smoke --questions <jsonl> --llm-base-url <url> --llm-model <name> --out <json>

Each of the first three questions is shown with its own evidence spans and another question's, labelled [P1]..[Pk]
as in the real prompt. An answer passes when it came back without an LLM error, is not empty, cites a passage
(`[P`), is not degenerate, and every generated token has a finite log-probability of at least MIN_GREEDY_LOGPROB.

The last check is the LLM's float16 sanity guard. Qwen3-4B-Instruct-2507 is natively bfloat16 and runs cast to
float16 on the T4, which has no bfloat16. A float16-vs-float32 parity check like the embed and rerank ones is not
possible here: the float32 copy (about 16 GB) does not fit a 15 GB T4. Float16 overflow shows instead as NaN or
-inf log-probabilities, or as degenerate text (one token repeated, often "!"). Under greedy decoding the chosen
token is the most likely one, so its probability is at least 1/vocabulary (151,936 tokens: log-probability at
least -11.9); -20 leaves a margin.
"""
from __future__ import annotations

import itertools
import math
import re
from collections.abc import Sequence

from vrag.ingest import Chunk
from vrag.llm import LLMError, build_messages
from vrag.retrieve import Passage

SMOKE_N = 3
MIN_GREEDY_LOGPROB = -20.0
_RUN = re.compile(r"(\S)\1{19,}")  # 20 of one visible character; runs of spaces are layout


def degenerate(text: str) -> str | None:
    """Why the text looks like broken generation, or None."""
    words = text.split()
    if not any(ch.isalpha() for ch in text):
        return "no letters"
    if "\ufffd" in text:
        return "replacement characters"
    if _RUN.search(text):
        return "a character repeated 20 times or more"
    run = 1
    for a, b in itertools.pairwise(words):
        run = run + 1 if a == b else 1
        if run >= 6:
            return f"{a!r} repeated 6 times or more"
    if len(words) >= 20 and len(set(words)) / len(words) < 0.3:
        return f"{len(set(words))} distinct words in {len(words)}"
    return None


def smoke_prompts(questions: Sequence[dict], n: int = SMOKE_N) -> list[tuple[str, str, list[Passage]]]:
    """(question id, question, passages): another question's evidence first, then the question's own."""
    out = []
    for i, q in enumerate(questions[:n]):
        other = questions[(i + 1) % len(questions)]
        spans = [(other, e) for e in other["evidence"]] + [(q, e) for e in q["evidence"]]
        passages = [Passage(f"P{k}", Chunk(f"smoke/{src['id']}#e{k}", src["gold_path"], src["gold_path"], (), "", 0, text), 1.0)
                    for k, (src, text) in enumerate(spans, start=1)]
        out.append((q["id"], q["question"], passages))
    return out


def check_answer(answer: str, finish_reason: str | None, logprobs: Sequence[float] | None, error: str | None) -> list[str]:
    if error:
        return [f"LLM_ERROR: {error}"]
    if not answer.strip():
        return ["EMPTY"]
    problems = []
    if finish_reason == "length":
        problems.append("TRUNCATED: the answer hit the token cap (finish_reason length)")
    if "[P" not in answer:
        problems.append("NO_CITATION: no [P..] label")
    why = degenerate(answer)
    if why:
        problems.append(f"DEGENERATE: {why}")
    if not logprobs:
        problems.append("LOGPROBS_MISSING: the engine returned no token log-probabilities")
    elif not all(math.isfinite(x) for x in logprobs):
        problems.append("LOGPROB_NOT_FINITE: NaN or infinite token log-probability (float16 overflow?)")
    elif min(logprobs) < MIN_GREEDY_LOGPROB:
        problems.append(f"LOGPROB_TOO_LOW: {min(logprobs):.2f} < {MIN_GREEDY_LOGPROB} for a greedy token")
    return problems


def run_smoke(client, questions: Sequence[dict], revision: str, n: int = SMOKE_N) -> dict:
    results = []
    for qid, question, passages in smoke_prompts(questions, n):
        answer, error = "", None
        try:
            answer = client.complete(build_messages(question, passages), logprobs=True)
        except LLMError as exc:
            error = str(exc)
        lps = None if error else client.last_logprobs
        finite = [x for x in lps or [] if math.isfinite(x)]
        results.append({"question_id": qid, "answer": answer, "error": error,
                        "finish_reason": None if error else client.last_finish_reason,
                        "n_logprobs": len(lps or []), "min_logprob": min(finite) if finite else None,
                        "problems": check_answer(answer, client.last_finish_reason, lps, error)})
    problems = [f"{r['question_id']}: {p}" for r in results for p in r["problems"]]
    return {"ok": not problems, "n": len(results), "llm_model": client.model, "llm_revision": revision,
            "llm_base_url": client.base_url, "label": client.label, "sampling": client.sampling,
            "max_tokens": client.max_tokens, "results": results, "problems": problems}
