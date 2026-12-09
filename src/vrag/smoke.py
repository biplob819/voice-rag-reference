"""Smokes before the baseline: the LLM (pre-run review 1, D-13) and the embed and rerank backends (pre-run review 2, D-15).

    python -m vrag.evaluate llm-smoke --questions <jsonl> --llm-base-url <url> --llm-model <name> --out <json>
    python -m vrag.evaluate backend-smoke --embed-device cuda:0 --rerank-device cuda:0 --dtype float16 --out <json>

The backend smoke (run_backend_smoke, at the end) runs the real embed, store and rerank code on four probe passages
on the GPU before the engine starts, so a CUDA-side clash fails within minutes as its own step.

LLM smoke:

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

import math
import re
from collections.abc import Sequence

from vrag.ingest import Chunk
from vrag.llm import LLMError, build_messages
from vrag.retrieve import Passage

SMOKE_N = 3
MIN_GREEDY_LOGPROB = -20.0
# 20 of one visible character. Table and rule characters (separators like |-----|, ===== banners, box drawing, dotted
# leaders) and spaces are layout, never decay, so they are left out (diff check of 0380905).
LAYOUT_CHARS = "-=_\u2500\u2502|*#~.:"
_RUN = re.compile(r"([^\s" + re.escape(LAYOUT_CHARS) + r"])\1{19,}")
_ANY_RUN = re.compile(r"(\S)\1{19,}")


def _word_runs(words: Sequence[str]) -> list[tuple[str, int]]:
    """Maximal runs of one word repeated 6 times or more, as (word, length)."""
    out, run = [], 1
    for i in range(1, len(words) + 1):
        if i < len(words) and words[i] == words[i - 1]:
            run += 1
            continue
        if run >= 6:
            out.append((words[i - 1], run))
        run = 1
    return out


def degenerate(text: str, passages: str = "") -> str | None:
    """Why the text looks like broken generation, or None.

    `passages` is the text the answer was given. A character run or a repeated-word run that the passages hold
    verbatim (the same character or word, repeated the same number of times) is a copy, not decay: the prompt says to
    copy numbers, field names and commands exactly, and the corpus has table separators, banners and long literals."""
    words = text.split()
    if not any(ch.isalpha() for ch in text):
        return "no letters"
    if "\ufffd" in text and "\ufffd" not in passages:
        return "replacement characters"
    given = {(m.group(1), len(m.group(0))) for m in _ANY_RUN.finditer(passages)}
    for m in _RUN.finditer(text):
        if (m.group(1), len(m.group(0))) not in given:
            return f"a character repeated {len(m.group(0))} times (20 or more) that the passages do not hold"
    given_words = set(_word_runs(passages.split()))
    for word, n in _word_runs(words):
        if (word, n) not in given_words:
            return f"{word!r} repeated {n} times (6 or more) where the passages do not"
    content = [w for w in words if any(ch.isalnum() for ch in w)]
    if len(content) >= 20 and len(set(content)) / len(content) < 0.3:
        return f"{len(set(content))} distinct words in {len(content)}"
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


def check_answer(answer: str, finish_reason: str | None, logprobs: Sequence[float] | None, error: str | None,
                 passages: str = "") -> list[str]:
    if error:
        return [f"LLM_ERROR: {error}"]
    if not answer.strip():
        return ["EMPTY"]
    problems = []
    if finish_reason == "length":
        problems.append("TRUNCATED: the answer hit the token cap (finish_reason length)")
    if "[P" not in answer:
        problems.append("NO_CITATION: no [P..] label")
    why = degenerate(answer, passages)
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
                        "problems": check_answer(answer, client.last_finish_reason, lps, error,
                                                 "\n".join(p.chunk.display_text for p in passages))})
    problems = [f"{r['question_id']}: {p}" for r in results for p in r["problems"]]
    return {"ok": not problems, "n": len(results), "llm_model": client.model, "llm_revision": revision,
            "llm_base_url": client.base_url, "label": client.label, "sampling": client.sampling,
            "max_tokens": client.max_tokens, "results": results, "problems": problems}


# ---------- the backend smoke (pre-run review 2, finding 3) ----------


def _finite_or_none(x):
    return round(float(x), 6) if isinstance(x, (int, float)) and math.isfinite(x) else None


def run_backend_smoke(embed_model: str, rerank_model: str, embed_revision: str, rerank_revision: str,
                      embed_device: str, rerank_device: str, dtype: str) -> dict:
    """The real embed, store and rerank code on tiny inputs, before the engine starts (D-15).

    Loads NemotronEmbedder and NemotronReranker at their pinned revisions, each with its fp16-vs-fp32 check
    (backends.pick_precision), embeds the four probe passages, searches them in the eval's store (backends.NumpyStore)
    and reranks them. It passes when every number is finite, the vectors have one size, and the passage about Secrets is
    both the top search hit and the top reranked passage for the probe question. A load or CUDA error is recorded,
    with its traceback printed, so a clash between the venv's torch and the models' remote code fails within minutes."""
    import traceback

    from vrag import backends

    texts, query = list(backends.PROBE_TEXTS), backends.PROBE_QUERY
    ids = [f"p{i}" for i in range(len(texts))]
    rec = {"ok": False, "embed_model": embed_model, "rerank_model": rerank_model, "embed_revision": embed_revision,
           "rerank_revision": rerank_revision, "embed_device": embed_device, "rerank_device": rerank_device,
           "dtype": dtype, "embed_precision": None, "embed_precision_check": None, "rerank_precision": None,
           "rerank_precision_check": None, "store": backends.NumpyStore.__name__, "n_docs": len(texts), "dim": None,
           "search_ids": None, "search_scores": None, "rerank_scores": None, "error": None, "problems": []}
    problems = rec["problems"]
    try:
        embedder = backends.NemotronEmbedder(embed_model, device=embed_device, dtype=dtype, revision=embed_revision)
        rec.update(embed_precision=embedder.precision, embed_precision_check=embedder.precision_check)
        docs = embedder.embed_documents(texts)
        q = embedder.embed_query(query)
        store = backends.NumpyStore()
        store.add(ids, docs)
        hits = store.search(q, len(texts))
        reranker = backends.NemotronReranker(rerank_model, device=rerank_device, dtype=dtype, revision=rerank_revision)
        rec.update(rerank_precision=reranker.precision, rerank_precision_check=reranker.precision_check)
        scores = reranker.rerank(query, texts)
    except Exception as exc:  # noqa: BLE001 - recorded; the step fails on it
        traceback.print_exc()
        rec["error"] = f"{type(exc).__name__}: {exc}"
        problems.append(f"ERROR: {rec['error']}")
        return rec
    dims = {len(v) for v in [*docs, q]}
    rec.update(dim=len(q), search_ids=[i for i, _ in hits], search_scores=[_finite_or_none(s) for _, s in hits],
               rerank_scores=[_finite_or_none(s) for s in scores])
    if len(dims) != 1 or not len(q):
        problems.append(f"EMBED_SHAPE: vector sizes {sorted(dims)}")
    if not backends.finite([*docs, q]):
        problems.append("EMBED_NOT_FINITE: NaN or infinite embedding values")
    if len(hits) != len(texts) or None in rec["search_scores"]:
        problems.append(f"SEARCH: {len(hits)} hits for {len(texts)} passages, or a non-finite score")
    elif hits[0][0] != "p0":
        problems.append(f"SEARCH_TOP: the top hit is {hits[0][0]}, not p0 (the passage about Secrets)")
    if len(scores) != len(texts) or None in rec["rerank_scores"]:
        problems.append(f"RERANK: {len(scores)} scores for {len(texts)} passages, or a non-finite score")
    elif max(range(len(scores)), key=scores.__getitem__) != 0:
        problems.append("RERANK_TOP: the top reranked passage is not p0 (the passage about Secrets)")
    rec["ok"] = not problems
    return rec
