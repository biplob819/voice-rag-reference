"""EvalKit-style scoring for the text pipeline (D-5) and the run writer (D-2).

    python -m vrag.evaluate run --backend fake|local|hosted --docs <content/en/docs> --questions <jsonl> --out <dir>
    python -m vrag.evaluate verify-questions --questions <jsonl> --docs <content/en/docs>

Answer correctness: every key-fact group of the question has at least one alternative in the answer
(case-insensitive, on word boundaries); an abstention is not correct.
Citation accuracy: the citation check passes (D-4), the answer did not abstain, and at least one cited chunk
comes from the question's gold page.
Retrieval hit at k: a chunk of the gold page is among the k passages given to the LLM.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from vrag.corpus import SECTIONS
from vrag.hosted import HOSTED_LABEL, REPO_ROOT, guard_hosted_path, hosted_dir
from vrag.ingest import clean_markdown
from vrag.text import normalize

RUBRIC_VERSION = "vrag-evalkit-1"
PROVENANCE = "authored for this repo"
QUESTION_FIELDS = ("id", "question", "gold_path", "gold_answer", "key_facts", "gold_quote", "provenance")
TURN_FIELDS = ("trace_id", "question_id", "transcript", "wer", "retrieved_ids", "cited_ids", "answer", "correct",
               "citation_ok", "config_id")
# The owner's prereg thresholds (docs/prereg.md), compared only for real (not simulated) runs.
PREREG = {"answer_correctness": 0.80, "citation_accuracy": 0.90}


class QuestionSetError(ValueError):
    pass


def answer_correct(answer: str, key_facts: Sequence[Sequence[str]]) -> bool:
    if not key_facts:
        return False
    text = normalize(answer)
    for group in key_facts:
        if not any(re.search(rf"(?<![a-z0-9]){re.escape(normalize(alt))}(?![a-z0-9])", text)
                   for alt in group if normalize(alt)):
            return False
    return True


def question_problems(rows: Sequence[dict]) -> list[str]:
    problems: list[str] = []
    seen: set[str] = set()
    for n, r in enumerate(rows, start=1):
        qid = r.get("id", f"row {n}")
        missing = [f for f in QUESTION_FIELDS if f not in r]
        if missing:
            problems.append(f"{qid}: missing {', '.join(missing)}")
            continue
        if qid in seen:
            problems.append(f"{qid}: duplicate id")
        seen.add(qid)
        if any(not isinstance(r[f], str) or not r[f].strip() for f in QUESTION_FIELDS if f != "key_facts"):
            problems.append(f"{qid}: text fields must be non-empty strings")
            continue
        if r["provenance"] != PROVENANCE:
            problems.append(f"{qid}: provenance must be {PROVENANCE!r}")
        gp = r["gold_path"]
        if gp.split("/")[0] not in SECTIONS or not gp.endswith(".md") or ".." in gp.split("/"):
            problems.append(f"{qid}: gold_path {gp!r} must be a .md page under {', '.join(SECTIONS)}")
        facts = r["key_facts"]
        if (not isinstance(facts, list) or not facts
                or not all(isinstance(g, list) and g and all(isinstance(a, str) and a.strip() for a in g)
                           for g in facts)):
            problems.append(f"{qid}: key_facts must be a non-empty list of non-empty lists of strings")
            continue
        for group in facts:
            if not answer_correct(r["gold_quote"], [group]):
                problems.append(f"{qid}: key fact {group} is not in its gold_quote")
        if not answer_correct(r["gold_answer"], facts):
            problems.append(f"{qid}: gold_answer does not state every key fact")
    return problems


def load_questions(path: Path) -> list[dict]:
    rows = [json.loads(ln) for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    problems = question_problems(rows)
    if problems:
        raise QuestionSetError("; ".join(problems))
    return rows


def _quote_norm(text: str) -> str:
    return normalize(clean_markdown(text).replace("**", "").replace("_", " "))


def verify_questions(rows: Sequence[dict], docs_root: Path) -> list[str]:
    """Every gold page exists in the snapshot and holds its gold quote (whitespace, case, markup ignored)."""
    problems = []
    for r in rows:
        page = Path(docs_root) / r["gold_path"]
        if not page.is_file():
            problems.append(f"{r['id']}: {r['gold_path']} is not in the snapshot")
        elif _quote_norm(r["gold_quote"]) not in _quote_norm(page.read_text(encoding="utf-8")):
            problems.append(f"{r['id']}: gold_quote not found on {r['gold_path']}")
    return problems


def _page(chunk_id: str) -> str:
    return chunk_id.split("#", 1)[0]


def score_turn(q: dict, res, config: dict) -> dict:
    report = res.report
    gold = q["gold_path"]
    gold_cited = any(_page(c) == gold for c in report.cited_ids)
    return {
        "trace_id": res.spans[0]["trace_id"] if res.spans else f"{config['config_id']}-{q['id']}",
        "question_id": q["id"],
        "question": q["question"],
        "transcript": q["question"],  # text mode: the transcript is the typed question (N2.1 adds ASR)
        "wer": None,
        "retrieved_ids": [p.chunk.id for p in res.passages],
        "cited_ids": list(report.cited_ids),
        "answer": res.answer,
        "correct": (not report.abstained) and answer_correct(res.answer, q["key_facts"]),
        "citation_ok": report.ok and not report.abstained and gold_cited,
        "citation_check_ok": report.ok,
        "citation_problems": [f"{p.code}: {p.detail}" for p in report.problems],
        "gold_retrieved": any(p.chunk.source_path == gold for p in res.passages),
        "gold_in_search": any(_page(c) == gold for c in res.search_ids),
        "gold_cited": gold_cited,
        "abstained": report.abstained,
        "error": res.error,
        "config_id": config["config_id"],
        "label": config["label"],
    }


def run_eval(questions: Sequence[dict], rag, config: dict) -> tuple[list[dict], list[dict]]:
    turns, spans = [], []
    for q in questions:
        res = rag.answer(q["question"], trace_id=f"{config['config_id']}-{q['id']}")
        for s in res.spans:
            s["config_id"] = config["config_id"]
        turns.append(score_turn(q, res, config))
        spans.extend(res.spans)
    return turns, spans


def _rate(turns: Sequence[dict], key: str) -> float:
    return sum(bool(t[key]) for t in turns) / len(turns)


def summarize(turns: Sequence[dict], config: dict) -> dict:
    if not turns:
        raise ValueError("no turns to summarize")
    s = {
        "config_id": config["config_id"],
        "label": config["label"],
        "simulated": bool(config["simulated"]),
        "rubric_version": RUBRIC_VERSION,
        "n_questions": len(turns),
        "answer_correctness": _rate(turns, "correct"),
        "citation_accuracy": _rate(turns, "citation_ok"),
        "citation_check_pass_rate": _rate(turns, "citation_check_ok"),
        "retrieval_hit_at_k": _rate(turns, "gold_retrieved"),
        "retrieval_hit_at_search_k": _rate(turns, "gold_in_search"),
        "abstained": sum(bool(t["abstained"]) for t in turns),
    }
    if not s["simulated"]:
        s["prereg"] = {f"{k}_min": v for k, v in PREREG.items()}
        s["prereg"].update({f"{k}_pass": s[k] >= v for k, v in PREREG.items()})
    return s


def _write_jsonl(path: Path, rows: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")


def write_turns(path: Path, turns: Sequence[dict], root: Path = REPO_ROOT) -> None:
    """Turns hold answer text; hosted ones may only go under cache/hosted/ (D-2)."""
    if any(t.get("label") == HOSTED_LABEL for t in turns):
        guard_hosted_path(path, root)
    _write_jsonl(Path(path), turns)


def write_run(out_dir: Path, turns: Sequence[dict], spans: Sequence[dict], summary: dict, config: dict,
              root: Path = REPO_ROOT) -> dict[str, Path]:
    out_dir = Path(out_dir)
    hosted = config.get("label") == HOSTED_LABEL or any(t.get("label") == HOSTED_LABEL for t in turns)
    run_id = config.get("run_id") or out_dir.name
    turns_path = hosted_dir(root) / run_id / "turns.jsonl" if hosted else out_dir / "turns.jsonl"
    write_turns(turns_path, turns, root)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {"turns": turns_path, "spans": out_dir / "spans.jsonl", "summary": out_dir / "summary.json",
             "config": out_dir / "config.json"}
    _write_jsonl(paths["spans"], spans)
    paths["summary"].write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    paths["config"].write_text(json.dumps(config, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return paths


# ---------- CLI ----------


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _git_sha() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    except OSError:
        return "unknown"
    return out.stdout.strip() or "unknown"


def _corpus_commit(docs: Path) -> str:
    for parent in [docs, *docs.parents][:4]:
        m = parent / "manifest.json"
        if m.is_file():
            return json.loads(m.read_text(encoding="utf-8")).get("commit", "unknown")
    return "unknown (no manifest.json above --docs)"


def _build(args) -> tuple[object, dict]:
    from vrag.ingest import chunk_corpus
    from vrag.llm import ExtractiveFakeLLM, OpenAICompatClient, hosted_client
    from vrag.rag import TextRAG
    from vrag.retrieve import HashingEmbedder, InMemoryStore, OverlapReranker, Retriever

    chunks = chunk_corpus(args.docs, max_chars=args.max_chars)
    extra = json.loads(args.llm_extra_body) if args.llm_extra_body else None
    if args.backend == "fake":
        embedder, store, reranker, llm = HashingEmbedder(), InMemoryStore(), OverlapReranker(), ExtractiveFakeLLM()
    else:
        from vrag.backends import NemotronEmbedder, NemotronReranker, NumpyStore

        embedder = NemotronEmbedder(args.embed_model, device=args.embed_device, dtype=args.dtype)
        reranker = None if args.no_rerank else NemotronReranker(args.rerank_model, device=args.rerank_device,
                                                                dtype=args.dtype)
        store = NumpyStore()
        if not args.llm_model:
            raise SystemExit("--llm-model is required for the local and hosted backends")
        if args.backend == "hosted":
            llm = hosted_client(args.llm_model, root=args.root, seed=args.seed, max_tokens=args.max_tokens,
                                extra_body=extra)
        else:
            llm = OpenAICompatClient(args.llm_base_url, args.llm_model, api_key_env=args.llm_api_key_env,
                                     seed=args.seed, max_tokens=args.max_tokens, extra_body=extra)
    retriever = Retriever(chunks, embedder, store, reranker, k_search=args.k_search, k_final=args.k_final)
    retriever.index()
    run_id = args.run_id or args.out.name
    config = {
        "run_id": run_id,
        "config_id": args.config_id,
        "backend": args.backend,
        "label": llm.label,
        "simulated": args.backend == "fake",
        "embed_model": getattr(embedder, "name", type(embedder).__name__),
        "rerank_model": getattr(reranker, "name", None) if reranker else None,
        "llm_model": args.llm_model if args.backend != "fake" else "fake-extractive",
        "llm_base_url": getattr(llm, "base_url", None),
        "llm_extra_body": extra,
        "seed": args.seed,
        "temperature": 0.0,
        "k_search": args.k_search,
        "k_final": args.k_final,
        "max_chars": args.max_chars,
        "n_chunks": len(chunks),
        "corpus_commit": _corpus_commit(Path(args.docs)),
        "questions_sha256": _sha256(args.questions),
        "rubric_version": RUBRIC_VERSION,
        "git_sha": _git_sha(),
        "created_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
    }
    return TextRAG(retriever, llm), config


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="answer and score every question")
    r.add_argument("--backend", choices=("fake", "local", "hosted"), required=True,
                   help="fake: offline test doubles; local: open weights (D-3); hosted: comparison only (D-2)")
    r.add_argument("--docs", type=Path, required=True, help="the snapshot's content/en/docs folder")
    r.add_argument("--questions", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--root", type=Path, default=REPO_ROOT, help="repo root (hosted answers go to <root>/cache/hosted)")
    r.add_argument("--run-id")
    r.add_argument("--config-id", default="baseline")
    r.add_argument("--k-search", type=int, default=20)
    r.add_argument("--k-final", type=int, default=5)
    r.add_argument("--max-chars", type=int, default=1500)
    r.add_argument("--embed-model", default="nvidia/llama-nemotron-embed-1b-v2")
    r.add_argument("--rerank-model", default="nvidia/llama-nemotron-rerank-1b-v2")
    r.add_argument("--no-rerank", action="store_true")
    r.add_argument("--embed-device", default="cuda:0")
    r.add_argument("--rerank-device", default="cuda:0")
    r.add_argument("--dtype", default="float16", help="float16 on T4 (no bfloat16 on Turing)")
    r.add_argument("--llm-base-url", default="http://127.0.0.1:8000/v1")
    r.add_argument("--llm-model")
    r.add_argument("--llm-api-key-env", help="env var holding a key for the local server, if it needs one")
    r.add_argument("--llm-extra-body", help='JSON merged into each request, e.g. chat_template_kwargs')
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--max-tokens", type=int, default=512)
    v = sub.add_parser("verify-questions", help="check every gold quote against a snapshot")
    v.add_argument("--questions", type=Path, required=True)
    v.add_argument("--docs", type=Path, required=True)
    args = ap.parse_args(argv)
    questions = load_questions(args.questions)
    if args.cmd == "verify-questions":
        problems = verify_questions(questions, args.docs)
        for p in problems:
            print(f"  - {p}")
        print(f"verify-questions: {len(questions) - len(problems)}/{len(questions)} grounded"
              + (" FAIL" if problems else " OK"))
        return 1 if problems else 0
    rag, config = _build(args)
    turns, spans = run_eval(questions, rag, config)
    summary = summarize(turns, config)
    paths = write_run(args.out, turns, spans, summary, config, root=args.root)
    keys = ("answer_correctness", "citation_accuracy", "retrieval_hit_at_k")
    print(json.dumps({k: summary[k] for k in keys} | {"label": summary["label"], "n": summary["n_questions"]}))
    print(f"wrote {', '.join(str(p) for p in paths.values())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
