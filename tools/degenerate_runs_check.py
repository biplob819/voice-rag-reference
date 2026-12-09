"""Reproduce the counts behind the diff check of 0380905 (RUN-STATE, D-13 "Degenerate rule and copied text"; L-12).

    uv run python tools/degenerate_runs_check.py --docs <clone>/content/en/docs [--out runs-check.json]

`--docs` is content/en/docs of kubernetes/website at the pinned commit (vrag.corpus.PINNED_COMMIT). A sparse clone of
all of content/en/docs is needed for the first count; `python -m vrag.corpus snapshot` fetches only the three corpus
sections, which is enough for the rest. For example:

    git init -q k8s && git -C k8s remote add origin https://github.com/kubernetes/website
    git -C k8s sparse-checkout set --no-cone content/en/docs
    git -C k8s fetch -q --depth 1 --filter=blob:none origin <PINNED_COMMIT> && git -C k8s checkout -q FETCH_HEAD

It prints, and writes as JSON with --out:
- docs_files_with_run: markdown files under content/en/docs with a run of 20 or more of one visible character, the
  run characters behind them, and how many of those files are in the corpus's sections;
- gold_pages_with_run: the question ids whose gold page holds such a run;
- gold_lines: the lines with a run on those gold pages, each copied as an answer next to its own chunk, and how many
  the degenerate rule flags (with the chunk as the passages, and without any passages);
- corpus_lines: every line with such a run in the corpus chunks, and how many are flagged next to their chunk;
- corpus_word_run_lines: lines with one word repeated 6 or more times in a row, and how many are flagged.

Nothing here is a result; it checks that the rule leaves copied documentation alone.
"""
from __future__ import annotations

import argparse
import collections
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vrag.corpus import PINNED_COMMIT, SECTIONS
from vrag.evaluate import load_questions
from vrag.ingest import chunk_corpus
from vrag.smoke import _ANY_RUN, _word_runs, degenerate

QUESTIONS = ROOT / "data" / "questions" / "k8s_text_v1.jsonl"


def run_lines(text: str) -> list[str]:
    return [ln for ln in text.splitlines() if _ANY_RUN.search(ln)]


def word_run_lines(text: str) -> list[str]:
    return [ln for ln in text.splitlines() if _word_runs(ln.split())]


def check(docs: Path) -> dict:
    docs = Path(docs)
    files = sorted(p for p in docs.rglob("*.md") if p.is_file())
    with_run, chars = [], collections.Counter()
    for p in files:
        text = p.read_text(encoding="utf-8", errors="replace")
        runs = [m.group(1) for m in _ANY_RUN.finditer(text)]
        if runs:
            with_run.append(p.relative_to(docs).as_posix())
            chars.update(runs)
    in_sections = [f for f in with_run if f.split("/")[0] in SECTIONS]

    questions = load_questions(QUESTIONS)
    chunks = chunk_corpus(docs)
    by_page = collections.defaultdict(list)
    for c in chunks:
        by_page[c.source_path].append(c)
    gold_ids, gold_lines, flagged_with, flagged_without = [], 0, [], []
    for q in questions:
        page_chunks = by_page.get(q["gold_path"], [])
        lines = [(ln, c) for c in page_chunks for ln in run_lines(c.display_text)]
        if not lines:
            continue
        gold_ids.append(q["id"])
        for ln, c in lines:
            gold_lines += 1
            answer = f"{ln} [P1]"
            if degenerate(answer, c.display_text):
                flagged_with.append(ln)
            if degenerate(answer):
                flagged_without.append(ln)
    corpus_lines, corpus_flagged = 0, []
    word_lines, word_flagged = 0, []
    for c in chunks:
        for ln in run_lines(c.display_text):
            corpus_lines += 1
            if degenerate(f"{ln} [P1]", c.display_text):
                corpus_flagged.append(ln)
        for ln in word_run_lines(c.display_text):
            word_lines += 1
            if degenerate(f"{ln} [P1]", c.display_text):
                word_flagged.append(ln)
    head = subprocess.run(["git", "-C", str(docs), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    return {
        "docs_commit": head.stdout.strip() or None, "pinned_commit": PINNED_COMMIT, "n_docs_md_files": len(files),
        "docs_files_with_run": len(with_run), "docs_files_with_run_in_sections": len(in_sections),
        "run_chars": dict(chars.most_common()), "n_chunks": len(chunks),
        "gold_pages_with_run": gold_ids, "n_gold_pages_with_run": len(gold_ids),
        "gold_lines": gold_lines, "gold_lines_flagged": len(flagged_with),
        "gold_lines_flagged_without_passages": len(flagged_without),
        "corpus_lines": corpus_lines, "corpus_lines_flagged": len(corpus_flagged),
        "corpus_word_run_lines": word_lines, "corpus_word_run_lines_flagged": len(word_flagged),
        "flagged": flagged_with + flagged_without + corpus_flagged + word_flagged,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--docs", type=Path, required=True, help="content/en/docs at the pinned commit")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    rec = check(args.docs)
    if rec["docs_commit"] not in (None, PINNED_COMMIT):
        print(f"warning: the docs are at {rec['docs_commit']}, not the pinned {PINNED_COMMIT}", file=sys.stderr)
    text = json.dumps(rec, indent=1, ensure_ascii=False)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 1 if rec["flagged"] else 0


if __name__ == "__main__":
    sys.exit(main())
