"""The evidence behind N3.1's chosen values (D-28; specs/N3.1-optimisations/spec.md, "Evidence for the values"), from
the committed N1.1 and N2.1 records. Read only.

    python3 tools/n31_evidence.py                          sentences, cited places, the rerank overlap
    python3 tools/n31_evidence.py --corpus data/corpus/k8s/content/en/docs   also the evidence places (pinned snapshot)
    python3 tools/n31_evidence.py --fetch-tokenizer        fetch the pinned tokenizer.json (sha256 checked)
    uv run --with tokenizers==0.23.3 python tools/n31_evidence.py --tokens   also the answer lengths in tokens

Runs: N2.1's v0 (n21-20261210T190959Z-v0: the voice loop's answers, as the baseline speaks them) and N1.1's no-rerank
run (n11-20261209T131404Z-norerank: its final 5 passages are the embedding search's top 5, in search order). The
tokenizer is Qwen3-4B-Instruct-2507's tokenizer.json at the commit the engine serves (D-13), not weights; it is kept in
a cache folder outside the repo and never committed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
N21_V0 = "n21-20261210T190959Z-v0"
N11_EMBED = "n11-20261209T131404Z-norerank"
TOKENIZER_URL = ("https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/resolve/cdbee75f17c01a7cc42f958dc650907174af0554/"
                 "tokenizer.json")
TOKENIZER_SHA256 = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"  # the Hub's LFS oid at that commit
TOKENIZER_CACHE = Path.home() / ".cache" / "vrag" / "qwen3-4b-instruct-2507-cdbee75f-tokenizer.json"


def _turns(run: str) -> list[dict]:
    return [json.loads(x) for x in (RAW / run / "turns.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]


def _sorted_counts(c: Counter) -> dict:
    return dict(sorted(c.items()))


def sentence_counts(run: str = N21_V0) -> dict[int, int]:
    """How many answers have 1, 2, 3, ... sentences (vrag.tts.sentences, the TTS's own split)."""
    from vrag.tts import sentences

    return _sorted_counts(Counter(len(sentences(t["answer"])) for t in _turns(run)))


def cited_places(run: str = N21_V0) -> dict[int, int]:
    """For every cited passage, its place among the passages given to the LLM (P1 = 1)."""
    c: Counter = Counter()
    for t in _turns(run):
        c.update(t["retrieved_ids"].index(cid) + 1 for cid in t["cited_ids"] if cid in t["retrieved_ids"])
    return _sorted_counts(c)


def rerank_overlap(run: str = N21_V0) -> dict:
    """Per question, how many of the reranked final 5 (and final top 3) are outside the embedding top 5."""
    embed = {t["question_id"]: t["retrieved_ids"] for t in _turns(N11_EMBED)}
    five, three = Counter(), Counter()
    for t in _turns(run):
        e = embed[t["question_id"]]
        five[sum(c not in e for c in t["retrieved_ids"])] += 1
        three[sum(c not in e for c in t["retrieved_ids"][:3])] += 1
    return {"final5_outside_embed5": _sorted_counts(five), "top3_outside_embed5": _sorted_counts(three),
            "questions_with_a_top3_passage_outside": sum(n for k, n in three.items() if k > 0)}


def evidence_places(corpus: Path, run: str = N21_V0) -> dict:
    """On the pinned snapshot: the place of the first passage holding a gold evidence span verbatim (0: none of the 5),
    the best-placed cited evidence passage of each grounded-correct answer, and how many first evidence passages came
    from outside the embedding top 5 (and of them, how many answers were grounded-correct)."""
    from vrag.evaluate import exact_evidence, load_questions
    from vrag.ingest import chunk_corpus

    chunks = {c.id: c for c in chunk_corpus(Path(corpus), max_chars=1500)}
    qs = {q["id"]: q for q in load_questions(ROOT / "data" / "questions" / "k8s_text_v1.jsonl")}
    embed = {t["question_id"]: t["retrieved_ids"] for t in _turns(N11_EMBED)}
    first, best = Counter(), Counter()
    outside = outside_g = 0
    for t in _turns(run):
        q = qs[t["question_id"]]
        places = [i + 1 for i, cid in enumerate(t["retrieved_ids"]) if exact_evidence(chunks[cid].display_text, q)]
        first[places[0] if places else 0] += 1
        if places and t["retrieved_ids"][places[0] - 1] not in embed[t["question_id"]]:
            outside += 1
            outside_g += bool(t["grounded_correct"])
        if t["grounded_correct"]:
            cited = [p for p in places if t["retrieved_ids"][p - 1] in t["cited_ids"]]
            best[min(cited) if cited else 0] += 1
    return {"first_exact_evidence": _sorted_counts(first), "grounded_best_cited": _sorted_counts(best),
            "first_evidence_outside_embed5": outside, "of_them_grounded_correct": outside_g}


def fetch_tokenizer(dest: Path = TOKENIZER_CACHE) -> Path:
    data = urllib.request.urlopen(TOKENIZER_URL, timeout=120).read()
    if hashlib.sha256(data).hexdigest() != TOKENIZER_SHA256:
        raise SystemExit("the fetched tokenizer.json does not match its pinned sha256")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    return dest


def _nearest(vals: list[int], p: int) -> int:
    import math

    vals = sorted(vals)
    return vals[max(1, math.ceil(p * len(vals) / 100)) - 1]


def answer_tokens(path: Path = TOKENIZER_CACHE, run: str = N21_V0) -> dict:
    """The answers' lengths in the engine's tokens, and of their first two sentences (nearest-rank percentiles)."""
    from tokenizers import Tokenizer

    from vrag.tts import sentences

    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != TOKENIZER_SHA256:
        raise SystemExit(f"{path} is not the pinned tokenizer.json")
    tok = Tokenizer.from_file(str(path))
    turns = _turns(run)
    n = [len(tok.encode(t["answer"]).ids) for t in turns]
    two = [len(tok.encode(" ".join(sentences(t["answer"])[:2])).ids) for t in turns]
    return {"min": min(n), "p50": _nearest(n, 50), "p95": _nearest(n, 95), "p99": _nearest(n, 99), "max": max(n),
            "first_two_p95": _nearest(two, 95), "first_two_max": max(two),
            "finish": dict(Counter(t["finish_reason"] for t in turns))}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", type=Path, help="the pinned snapshot's content/en/docs folder")
    ap.add_argument("--tokens", action="store_true", help="also the answer lengths in tokens (needs tokenizers)")
    ap.add_argument("--fetch-tokenizer", action="store_true")
    args = ap.parse_args(argv)
    if args.fetch_tokenizer:
        print(f"tokenizer: {fetch_tokenizer()}")
    out = {"sentences_per_answer": sentence_counts(), "cited_places": cited_places(), "rerank": rerank_overlap()}
    if args.corpus:
        out["evidence"] = evidence_places(args.corpus)
    if args.tokens:
        out["answer_tokens"] = answer_tokens()
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
