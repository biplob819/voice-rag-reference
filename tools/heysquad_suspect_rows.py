"""Make or check the frozen list of suspect HeySQuAD_human validation rows (D-24).

    python3 tools/heysquad_suspect_rows.py            # check the committed list against the dataset's text (exit 0/1)
    python3 tools/heysquad_suspect_rows.py --write    # write data/wer/heysquad_suspect_rows_v1.json

The owner kept every row in the judged WER and asked for the WER on the rows whose audio may not be their question
to be reported apart (D-24). A row is suspect by one fixed rule, `vrag.wer_sets.suspect_row` (SUSPECT_RULE): the
dataset's own `transcription` (another model's ASR output) shares under a quarter of the question's distinct words,
after the repo's normaliser. The rule reads text only; no audio is fetched or heard, so the list says nothing about
how Parakeet will do on those rows.

The rows come from the Hugging Face datasets-server rows API, which serves the dataset's head. The tool first checks,
through the Hub API, that the head is the pinned commit (`vrag.wer_sets.HEYSQUAD.revision`), records that in the
cache's meta.json, and refuses a cache made at any other commit. Only the id, question and transcription of each row
are kept in the cache (outside the repo). The list holds ids, counts, the rule and a sha256 of the text it was made
from: no dataset text.

A variant rule that counts every question token, repeats included, picks 48 rows instead of 52 on the same rows; the
tool prints that count too, for comparison only. The committed rule is the distinct-word one, which made the 52 the
owner was shown.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.parse
import urllib.request
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vrag import wer_sets  # noqa: E402 - after the path insert
from vrag.asr import normalise  # noqa: E402

TOOL = "tools/heysquad_suspect_rows.py"
SOURCE = ("Hugging Face datasets-server rows API (https://datasets-server.huggingface.co/rows), config default, with "
          "the dataset's head checked to be the pinned revision")
PAGE = 100
AGENT = {"User-Agent": "vrag-suspect-rows"}
DEFAULT_CACHE = Path.home() / ".cache" / "vrag" / "heysquad-validation-text"


def _get(url: str, tries: int = 8) -> bytes:
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=60) as r:
                return r.read()
        except OSError as exc:
            if k == tries - 1:
                raise SystemExit(f"{url}: {exc}") from None
            time.sleep(min(60, 2 ** k))
    raise AssertionError("unreachable")


def fetch(cache: Path, ws: wer_sets.WerSet) -> None:
    """The text of every row into `cache`, after checking that the dataset's head is the pinned commit."""
    cache.mkdir(parents=True, exist_ok=True)
    meta_path = cache / "meta.json"
    if not meta_path.exists():
        head = json.loads(_get(f"https://huggingface.co/api/datasets/{ws.repo_id}"))["sha"]
        if head != ws.revision:
            raise SystemExit(f"{ws.repo_id}: the head is {head}, not the pinned {ws.revision}; the datasets-server "
                             "serves the head, so its rows are not the pinned split's")
        meta_path.write_text(json.dumps({"repo_id": ws.repo_id, "revision": head, "split": ws.split,
                                         "head_checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}))
    load_meta(cache, ws)
    for offset in range(0, ws.n_rows, PAGE):
        page = cache / f"rows-{offset}.json"
        if page.exists():
            continue
        q = urllib.parse.urlencode({"dataset": ws.repo_id, "config": "default", "split": ws.split, "offset": offset,
                                    "length": PAGE})
        body = json.loads(_get(f"https://datasets-server.huggingface.co/rows?{q}"))
        rows = [{"row_idx": r["row_idx"], "row": {k: r["row"].get(k) for k in ("id", "question", "transcription")}}
                for r in body["rows"]]
        page.write_text(json.dumps({"rows": rows}))
        time.sleep(1)


def load_meta(cache: Path, ws: wer_sets.WerSet) -> dict:
    try:
        meta = json.loads((cache / "meta.json").read_text())
    except (OSError, ValueError) as exc:
        raise SystemExit(f"{cache}/meta.json: {exc}") from None
    for key, want in (("repo_id", ws.repo_id), ("revision", ws.revision), ("split", ws.split)):
        if meta.get(key) != want:
            raise SystemExit(f"{cache}: made at {key} {meta.get(key)!r}, not the pinned {want!r} (revision)")
    return meta


def load_cache(cache: Path, ws: wer_sets.WerSet) -> list[dict]:
    """The cached rows as dicts with row_idx, id, question and transcription; refused unless made at the pin."""
    load_meta(cache, ws)
    rows = []
    for page in sorted(cache.glob("rows-*.json"), key=lambda p: int(p.stem.split("-")[1])):
        for r in json.loads(page.read_text())["rows"]:
            row = r["row"]
            rows.append({"row_idx": r["row_idx"], "id": row.get("id"), "question": row.get("question"),
                         "transcription": row.get("transcription")})
    return rows


def _token_share_count(rows: list[dict]) -> int:
    """The variant rule (every question token counted), for comparison only."""
    n = 0
    for r in rows:
        q = normalise(r["question"] or "")
        if q:
            t = set(normalise(r["transcription"] or ""))
            n += Fraction(sum(w in t for w in q), len(q)) < wer_sets.SUSPECT_THRESHOLD
    return n


def build(rows: list[dict], ws: wer_sets.WerSet = wer_sets.HEYSQUAD) -> dict:
    """The list from every row of the pinned split, by `vrag.wer_sets.suspect_row`."""
    rows = sorted(rows, key=lambda r: r["row_idx"])
    if len(rows) != ws.n_rows or [r["row_idx"] for r in rows] != list(range(ws.n_rows)):
        raise SystemExit(f"{len(rows)} rows, expected rows 0..{ws.n_rows - 1} of {ws.name}")
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids) or not all(isinstance(i, str) and i for i in ids):
        raise SystemExit(f"{ws.name}: the row ids are not distinct strings")
    text = "\n".join(json.dumps([r["id"], r["question"], r["transcription"]], ensure_ascii=False) for r in rows)
    picked = sorted(r["id"] for r in rows if wer_sets.suspect_row(r["question"], r["transcription"]))
    return {"set": ws.name, "repo_id": ws.repo_id, "revision": ws.revision, "split": ws.split,
            "n_rows_checked": len(rows), "rule": wer_sets.SUSPECT_RULE,
            "input_sha256": hashlib.sha256(text.encode()).hexdigest(), "source": SOURCE, "tool": TOOL,
            "n": len(picked), "ids": picked}


def compare(built: dict, committed: dict) -> list[str]:
    return [f"{k}: built {built.get(k)!r}, committed {committed.get(k)!r}" for k in wer_sets.SUSPECT_FIELDS
            if built.get(k) != committed.get(k)]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE, help="the rows' text, outside the repo")
    ap.add_argument("--write", action="store_true", help=f"write {wer_sets.SUSPECT_REL} (default: check it)")
    args = ap.parse_args(argv)
    ws = wer_sets.HEYSQUAD
    fetch(args.cache, ws)
    rows = load_cache(args.cache, ws)
    built = build(rows, ws)
    print(f"{ws.name} at {ws.revision[:12]}: {built['n_rows_checked']} rows, {built['n']} suspect by the committed rule "
          f"(the every-token variant picks {_token_share_count(rows)}); input sha256 {built['input_sha256']}")
    out = ROOT / wer_sets.SUSPECT_REL
    if args.write:
        out.parent.mkdir(parents=True, exist_ok=True)
        data = (json.dumps(built, indent=1, sort_keys=True) + "\n").encode()
        out.write_bytes(data)
        print(f"wrote {out} (sha256 {hashlib.sha256(data).hexdigest()}); pin it as vrag.wer_sets.SUSPECT_SHA256")
        return 0
    diffs = compare(built, wer_sets.load_suspect())
    for d in diffs:
        print("DIFFERS:", d)
    print("suspect list: OK" if not diffs else f"suspect list: {len(diffs)} difference(s)")
    return 1 if diffs else 0


if __name__ == "__main__":
    sys.exit(main())
