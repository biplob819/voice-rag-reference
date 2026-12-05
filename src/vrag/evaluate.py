"""EvalKit-style scoring for the text pipeline (D-5, amended by D-9) and the run writer (D-2).

    python -m vrag.evaluate run --backend fake|local|hosted --docs <content/en/docs> --questions <jsonl> --out <dir>
    python -m vrag.evaluate verify-questions --questions <jsonl> --docs <content/en/docs>

Each question carries structured gold (D-9): `key_facts` (1-3 phrases or `re:` regexes, all required),
`distractors` (phrases or regexes whose presence makes an answer wrong) and `evidence` (exact spans of the docs).

Answer correctness: every key fact and no distractor is stated in the answer; a match right after "not", "never",
"rather than" or "instead of" does not count as stated (D-10). An abstention is not correct.
Citation accuracy: the citation check passes (D-4/D-9), the answer did not abstain, every cited passage on its
own contains an evidence span or all the key facts (any page counts, not only the gold page), and no cited claim
states a distractor.
Exact evidence match: a cited passage holds one of the gold evidence spans verbatim.
Grounded-correct: correct, an exact evidence match, the citation check passes, and no cited claim states a
distractor or negates a key fact. The prereg's 90% bar applies to this one (D-10).
Retrieval hit at k: one of the k passages given to the LLM contains an evidence span.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from vrag.cite import check_citations
from vrag.corpus import SECTIONS
from vrag.hosted import HOSTED_LABEL, REPO_ROOT, guard_hosted_path, hosted_dir

HOSTED_BASE_URL = "https://integrate.api.nvidia.com/v1"  # same as vrag.llm.HOSTED_BASE_URL (kept import-light)
from vrag.ingest import DOCS_URL, chunk_markdown, clean_markdown
from vrag.text import normalize, tokens

RUBRIC_VERSION = "vrag-evalkit-3"
PROVENANCE = "authored for this repo"
EVIDENCE_LICENCE = "CC-BY-4.0"
QUESTION_FIELDS = ("id", "question", "gold_path", "gold_answer", "key_facts", "distractors", "evidence",
                   "evidence_source", "evidence_licence", "provenance")
TURN_FIELDS = ("trace_id", "question_id", "transcript", "wer", "retrieved_ids", "cited_ids", "answer", "correct",
               "citation_ok", "config_id")
# The owner's prereg thresholds (docs/prereg.md), compared only for real (not simulated) runs.
# Grounded-correct (correct and citing a passage that holds the gold evidence) carries the 90% bar (D-10).
PREREG = {"answer_correctness": 0.80, "grounded_correct": 0.90}
MAX_KEY_FACTS = 3
COPY_SHINGLE = 3       # a question may not share a run of 3 content words with its evidence
COPY_OVERLAP = 0.6     # ... nor have more than 60% of its content words in the evidence
NEAR_DUPLICATE = 0.7   # two questions with a content-word Jaccard of 0.7 or more are duplicates


class QuestionSetError(ValueError):
    pass


def _pattern(spec: str) -> re.Pattern:
    if spec.startswith("re:"):
        return re.compile(spec[3:], re.IGNORECASE)
    return re.compile(rf"(?<![a-z0-9]){re.escape(normalize(spec))}(?![a-z0-9])")


# A match right after "not", "never", "rather than", "instead of" is negated: "does not allow" does not state
# "allow", "JSON rather than text" does not state "text". Either one word may sit in between ("not stored X"), or
# the negation covers a bare coordinated pair ("not wait or skip"). It never runs past a comma or a new clause:
# "not wait, or it skips" and "not really, or it defaults to Always" still state their second claim.
NEGATED = re.compile(r"(?:\bnot|n't|\bnever|\bno longer|\bnor|\brather than|\binstead of)\s+"
                     r"(?:[\w'-]+\s+(?:or|nor)\s+|[\w'-]+\s+)?$")
REGEX_SYNTAX = set("\\()[]{}|?*+^$")


def _states(text: str, spec: str) -> tuple[bool, bool]:
    """(stated, negated): the spec appears un-negated somewhere / appears only in negated form."""
    norm = normalize(text)
    found = [not NEGATED.search(norm[max(0, m.start() - 40):m.start()]) for m in _pattern(spec).finditer(norm)]
    return any(found), bool(found) and not any(found)


def matches(text: str, spec: str) -> bool:
    """A phrase matches on word boundaries after normalising; `re:` specs are regexes over the normalised text.
    Plain matching, used for evidence and question checks; answers go through `states`."""
    return bool(_pattern(spec).search(normalize(text)))


def states(text: str, spec: str) -> bool:
    """The text states the spec: it matches somewhere outside a negation (D-10)."""
    return _states(text, spec)[0]


def negates(text: str, spec: str) -> bool:
    return _states(text, spec)[1]


def answer_correct(answer: str, key_facts: Sequence[str], distractors: Sequence[str] = ()) -> bool:
    if not key_facts or not normalize(answer):
        return False
    return all(states(answer, f) for f in key_facts) and not any(states(answer, d) for d in distractors)


def _quote_norm(text: str) -> str:
    return normalize(clean_markdown(text).replace("**", "").replace("_", " "))


def exact_evidence(passage: str, q: dict) -> bool:
    """The passage holds one of the question's gold evidence spans, verbatim (markup and case ignored)."""
    t = _quote_norm(passage)
    return any(_quote_norm(e) in t for e in q["evidence"])


def has_evidence(passage: str, q: dict) -> bool:
    """A passage supports the question's answer if it holds an evidence span, or every key fact."""
    t = _quote_norm(passage)
    return any(_quote_norm(e) in t for e in q["evidence"]) or all(matches(passage, f) for f in q["key_facts"])


def _shingles(words: list[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def copies_evidence(question: str, evidence: Sequence[str]) -> str | None:
    q = tokens(question)
    ev = [tokens(e) for e in evidence]
    shared = _shingles(q, COPY_SHINGLE) & set().union(*(_shingles(e, COPY_SHINGLE) for e in ev))
    if shared:
        return f"shares {' '.join(min(shared))!r} with its evidence"
    qs, es = set(q), set().union(*map(set, ev))
    if qs and len(qs & es) / len(qs) > COPY_OVERLAP:
        return f"{len(qs & es)}/{len(qs)} of its content words are in its evidence"
    return None


def _row_problems(r: dict) -> list[str]:
    qid = r["id"]
    problems = []
    if any(not isinstance(r[f], str) or not r[f].strip()
           for f in QUESTION_FIELDS if f not in ("key_facts", "distractors", "evidence")):
        return [f"{qid}: text fields must be non-empty strings"]
    for f in ("key_facts", "distractors", "evidence"):
        if not isinstance(r[f], list) or not r[f] or not all(isinstance(x, str) and x.strip() for x in r[f]):
            return [f"{qid}: {f} must be a non-empty list of non-empty strings"]
    if r["provenance"] != PROVENANCE:
        problems.append(f"{qid}: provenance must be {PROVENANCE!r}")
    if r["evidence_licence"] != EVIDENCE_LICENCE:
        problems.append(f"{qid}: evidence_licence must be {EVIDENCE_LICENCE}")
    gp = r["gold_path"]
    if gp.split("/")[0] not in SECTIONS or not gp.endswith(".md") or ".." in gp.split("/"):
        problems.append(f"{qid}: gold_path {gp!r} must be a .md page under {', '.join(SECTIONS)}")
    page = gp.removesuffix(".md").removesuffix("_index").rstrip("/")
    if r["evidence_source"] != f"{DOCS_URL}{page}/":
        problems.append(f"{qid}: evidence_source must be {DOCS_URL}{page}/")
    if len(r["key_facts"]) > MAX_KEY_FACTS:
        problems.append(f"{qid}: at most {MAX_KEY_FACTS} key facts")
    for spec in r["key_facts"] + r["distractors"]:
        if not spec.startswith("re:") and REGEX_SYNTAX & set(spec):
            problems.append(f"{qid}: {spec!r} has regex syntax but no re: prefix, so it would match as plain text")
            return problems
        if spec.startswith("re:"):
            try:
                re.compile(spec[3:])
            except re.error as exc:
                problems.append(f"{qid}: bad regex {spec!r}: {exc}")
                return problems
    for f in r["key_facts"]:
        if not f.startswith("re:") and len(normalize(f).split()) < 2:
            problems.append(f"{qid}: key fact {f!r} must be a multi-word phrase or a re: regex")
    if any(len(e.split()) < 4 for e in r["evidence"]):
        problems.append(f"{qid}: each evidence span needs at least 4 words")
    joined = " ".join(r["evidence"])
    for f in r["key_facts"]:
        if not matches(joined, f):
            problems.append(f"{qid}: key fact {f!r} is not in its evidence")
        if matches(r["question"], f):
            problems.append(f"{qid}: key fact {f!r} is in the question itself, so an echo would pass")
    if not answer_correct(r["gold_answer"], r["key_facts"], r["distractors"]):
        problems.append(f"{qid}: gold_answer must state every key fact and no distractor")
    copied = copies_evidence(r["question"], r["evidence"])
    if copied:
        problems.append(f"{qid}: question copies its evidence ({copied})")
    return problems


def question_problems(rows: Sequence[dict]) -> list[str]:
    problems: list[str] = []
    seen: dict[str, str] = {}
    good: list[dict] = []
    for n, r in enumerate(rows, start=1):
        qid = r.get("id", f"row {n}")
        missing = [f for f in QUESTION_FIELDS if f not in r]
        if missing:
            problems.append(f"{qid}: missing {', '.join(missing)}")
            continue
        if qid in seen:
            problems.append(f"{qid}: duplicate id")
        seen[qid] = r["question"]
        row = _row_problems(r)
        problems += row
        if not row:
            good.append(r)
    for i, a in enumerate(good):
        ta = set(tokens(a["question"]))
        for b in good[i + 1:]:
            tb = set(tokens(b["question"]))
            if ta and tb and len(ta & tb) / len(ta | tb) >= NEAR_DUPLICATE:
                problems.append(f"{a['id']} and {b['id']}: duplicate questions")
            for x, y in ((a, b), (b, a)):
                if all(matches(y["question"], f) for f in x["key_facts"]):
                    problems.append(f"{y['id']} leaks the answer to {x['id']}")
    return problems


def load_questions(path: Path) -> list[dict]:
    rows = [json.loads(ln) for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    problems = question_problems(rows)
    if problems:
        raise QuestionSetError("; ".join(problems))
    return rows


def verify_questions(rows: Sequence[dict], docs_root: Path) -> list[str]:
    """Every evidence span is on its gold page in the snapshot, and whole inside one chunk of that page
    (so a cited chunk can contain it). Whitespace, case and markup are ignored."""
    problems = []
    for r in rows:
        page = Path(docs_root) / r["gold_path"]
        if not page.is_file():
            problems.append(f"{r['id']}: {r['gold_path']} is not in the snapshot")
            continue
        text = page.read_text(encoding="utf-8")
        page_norm = _quote_norm(text)
        chunks = [_quote_norm(c.display_text) for c in chunk_markdown(r["gold_path"], text)]
        for e in r["evidence"]:
            en = _quote_norm(e)
            if en not in page_norm:
                problems.append(f"{r['id']}: evidence not found on {r['gold_path']}: {e[:60]!r}")
            elif not any(en in c for c in chunks):
                problems.append(f"{r['id']}: evidence spans a chunk boundary on {r['gold_path']}: {e[:60]!r}")
    return problems


def judge(q: dict, answer: str, retrieved: Mapping[str, tuple[str, str]], known_ids: set[str]) -> dict:
    """Score one answer against one question's gold, given the passages the LLM saw (label -> (id, text))."""
    report = check_citations(answer, retrieved, known_ids, question=q["question"])
    return _scores(q, answer, report)


def _scores(q: dict, answer: str, report) -> dict:
    cited = [(c, passage) for c in report.claims for _, passage in c.cited]
    evidence_cited = bool(cited) and all(has_evidence(passage, q) for _, passage in cited)
    distractor_claim = any(states(c.text, d) for c, _ in cited for d in q["distractors"]) or \
        any(negates(c.text, f) for c, _ in cited for f in q["key_facts"])
    evidence_match = any(exact_evidence(passage, q) for _, passage in cited)
    correct = (not report.abstained) and answer_correct(answer, q["key_facts"], q["distractors"])
    return {
        "correct": correct,
        "citation_ok": report.ok and not report.abstained and evidence_cited and not distractor_claim,
        "evidence_match": evidence_match,
        "grounded_correct": correct and evidence_match and report.ok and not distractor_claim,
        "citation_check_ok": report.ok,
        "citation_problems": [f"{p.code}: {p.detail}" for p in report.problems],
        "evidence_cited": evidence_cited,
        "abstained": report.abstained,
        "cited_ids": list(report.cited_ids),
    }


def score_turn(q: dict, res, config: dict) -> dict:
    scores = _scores(q, res.answer, res.report)
    return {
        "trace_id": res.spans[0]["trace_id"] if res.spans else f"{config['config_id']}-{q['id']}",
        "question_id": q["id"],
        "question": q["question"],
        "transcript": q["question"],  # text mode: the transcript is the typed question (N2.1 adds ASR)
        "wer": None,
        "retrieved_ids": [p.chunk.id for p in res.passages],
        "answer": res.answer,
        **scores,
        "evidence_retrieved": any(has_evidence(p.chunk.display_text, q) for p in res.passages),
        "evidence_in_search": any(has_evidence(c.display_text, q) for c in res.search_chunks),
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
        "exact_evidence_match": _rate(turns, "evidence_match"),
        "grounded_correct": _rate(turns, "grounded_correct"),
        "citation_check_pass_rate": _rate(turns, "citation_check_ok"),
        "retrieval_hit_at_k": _rate(turns, "evidence_retrieved"),
        "retrieval_hit_at_search_k": _rate(turns, "evidence_in_search"),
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
    retrieval = args.retrieval or ("fake" if args.backend == "fake" else "open-weights")
    if retrieval == "fake":
        embedder, store = HashingEmbedder(), InMemoryStore()
        reranker = None if args.no_rerank else OverlapReranker()
    else:
        from vrag.backends import NemotronEmbedder, NemotronReranker, NumpyStore

        embedder = NemotronEmbedder(args.embed_model, device=args.embed_device, dtype=args.dtype)
        reranker = None if args.no_rerank else NemotronReranker(args.rerank_model, device=args.rerank_device,
                                                                dtype=args.dtype)
        store = NumpyStore()
    if args.backend == "fake":
        llm = ExtractiveFakeLLM()
    else:
        if not args.llm_model:
            raise SystemExit("--llm-model is required for the local and hosted backends")
        if args.backend == "hosted":
            llm = hosted_client(args.llm_model, root=args.root, base_url=args.hosted_base_url, seed=args.seed,
                                max_tokens=args.max_tokens, extra_body=extra)
        else:  # a non-local --llm-base-url is labelled hosted by the client itself (D-9)
            llm = OpenAICompatClient(args.llm_base_url, args.llm_model, api_key_env=args.llm_api_key_env,
                                     seed=args.seed, max_tokens=args.max_tokens, extra_body=extra, root=args.root)
    retriever = Retriever(chunks, embedder, store, reranker, k_search=args.k_search, k_final=args.k_final)
    retriever.index()
    run_id = args.run_id or args.out.name
    config = {
        "run_id": run_id,
        "config_id": args.config_id,
        "backend": args.backend,
        "label": llm.label,
        "simulated": args.backend == "fake" or retrieval == "fake",
        "retrieval": retrieval,
        "embed_model": getattr(embedder, "name", type(embedder).__name__),
        "embed_precision": getattr(embedder, "precision", None),
        "rerank_model": getattr(reranker, "name", None) if reranker else None,
        "rerank_precision": getattr(reranker, "precision", None) if reranker else None,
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
    r.add_argument("--retrieval", choices=("fake", "open-weights"),
                   help="default: fake for --backend fake, else the open-weight embed and rerank models")
    r.add_argument("--hosted-base-url", default=HOSTED_BASE_URL, help="hosted backend endpoint (labelled hosted)")
    r.add_argument("--embed-model", default="nvidia/llama-nemotron-embed-1b-v2")
    r.add_argument("--rerank-model", default="nvidia/llama-nemotron-rerank-1b-v2")
    r.add_argument("--no-rerank", action="store_true")
    r.add_argument("--embed-device", default="cuda:0")
    r.add_argument("--rerank-device", default="cuda:0")
    r.add_argument("--dtype", default="float16",
                   help="float16 on T4 (no bfloat16 on Turing); falls back to float32 on NaN or a parity miss")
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
    keys = ("answer_correctness", "grounded_correct", "citation_accuracy", "exact_evidence_match", "retrieval_hit_at_k")
    print(json.dumps({k: summary[k] for k in keys} | {"label": summary["label"], "n": summary["n_questions"]}))
    print(f"wrote {', '.join(str(p) for p in paths.values())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
