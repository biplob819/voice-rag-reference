"""N2.1 suspect HeySQuAD rows (D-24): a fixed rule, a list frozen in the repo before the tag, reported, never judged.

The owner kept every HeySQuAD_human validation row in the judged WER and asked for the WER on the rows whose audio may
not be their question to be reported as a separate number. The rows are picked by one fixed rule
(`vrag.wer_sets.suspect_row`) over the dataset's own text, by `tools/heysquad_suspect_rows.py`, and frozen as
`data/wer/heysquad_suspect_rows_v1.json` (ids only; its sha256 is pinned in the code and the prereg). The dataset rows
here are hand-made; nothing here is a result.
"""
import dataclasses
import hashlib
import importlib.util
import json
import re
from pathlib import Path

import pytest

from vrag import wer_sets

ROOT = Path(__file__).resolve().parents[1]
HS = wer_sets.HEYSQUAD


def _tool():
    spec = importlib.util.spec_from_file_location("heysquad_suspect_rows", ROOT / "tools" / "heysquad_suspect_rows.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------- the rule ----------


@pytest.mark.parametrize("question, transcription, suspect", [
    ("What is the capital of France?", "what is the capital of france", False),
    ("What is the least well known algorithm associated with integer factorization?",
     "an eighteen thirty sonnet was written about chopin by what men", True),
    ("Who wrote the treaty?", "", True),
    ("Who wrote the treaty?", None, True),
    ("w x y z", "w", False),                      # exactly a quarter is not under a quarter
    ("w x y z v", "w", True),                     # one fifth
    ("a a a a b c d e f", "a", True),             # distinct words: 1 of 6 shared; the token share (4 of 9) is not used
    ("What does CPU stand for?", "what does c p u stand for", False),  # the repo's normaliser on both sides
    ("?!", "anything", False),                    # no question words: nothing to compare, never suspect
])
def test_the_rule_is_the_distinct_word_share_under_a_quarter(question, transcription, suspect):
    assert wer_sets.suspect_row(question, transcription) is suspect


def test_the_rule_is_stated_once_in_the_code():
    assert wer_sets.SUSPECT_THRESHOLD == wer_sets.Fraction(1, 4)
    assert "distinct" in wer_sets.SUSPECT_RULE and "vrag.asr.normalise" in wer_sets.SUSPECT_RULE
    assert "1/4" in wer_sets.SUSPECT_RULE and "transcription" in wer_sets.SUSPECT_RULE


# ---------- the frozen list ----------


def test_the_committed_list_is_pinned_and_holds_ids_only():
    path = ROOT / wer_sets.SUSPECT_REL
    data = path.read_bytes()
    assert hashlib.sha256(data).hexdigest() == wer_sets.SUSPECT_SHA256
    s = wer_sets.load_suspect()
    assert set(s) == set(wer_sets.SUSPECT_FIELDS)
    assert s["set"] == HS.name and s["repo_id"] == HS.repo_id and s["revision"] == HS.revision
    assert s["split"] == HS.split and s["n_rows_checked"] == HS.n_rows and s["rule"] == wer_sets.SUSPECT_RULE
    assert s["n"] == len(s["ids"]) == 52, "the count the owner was shown (D-24), by the committed rule"
    assert s["ids"] == sorted(set(s["ids"])), "unique and sorted"
    assert all(re.fullmatch(r"[0-9a-f]{24}", i) for i in s["ids"]), "SQuAD ids, never text"
    assert re.fullmatch(r"[0-9a-f]{64}", s["input_sha256"])
    assert s["tool"] == "tools/heysquad_suspect_rows.py" and (ROOT / s["tool"]).is_file()


def test_a_list_unlike_its_pin_is_refused(tmp_path):
    good = (ROOT / wer_sets.SUSPECT_REL).read_bytes()
    with pytest.raises(wer_sets.WerSetError, match="sha256"):
        wer_sets.load_suspect(good.replace(b'"n": 52', b'"n": 51'))
    with pytest.raises(wer_sets.WerSetError, match="sha256"):
        wer_sets.load_suspect(None, path=tmp_path / "missing.json")


def test_the_prereg_and_the_docs_quote_the_committed_list():
    """L-12: the count quoted anywhere is the committed list's; the reviewer's 48 is a different rule, named as such."""
    s = wer_sets.load_suspect()
    prereg = (ROOT / "docs" / "prereg.md").read_text(encoding="utf-8")
    amendment = prereg.split("N2.1 amendment 2, 2026-12-10", 1)[1]
    for needle in ("D-24", wer_sets.SUSPECT_REL, wer_sets.SUSPECT_SHA256, f"{s['n']} rows", "reported, not judged",
                   "every row", "no bound", "No threshold above is changed"):
        assert needle in amendment, needle
    spec = (ROOT / "specs" / "N2.1-voice-loop" / "spec.md").read_text(encoding="utf-8")
    data_card = (ROOT / "DATA_CARD.md").read_text(encoding="utf-8")
    for doc in (spec, data_card):
        assert f"{s['n']} of 4,158" in doc and wer_sets.SUSPECT_REL in doc
    assert "48" in spec and "token" in spec, "the reviewer's count and its rule are named, not quoted as the list's"


# ---------- the tool ----------


def _rows(n):
    """Hand-made dataset rows: every 5th row's transcription is another question."""
    out = []
    for i in range(n):
        q = f"Which river runs through city number {i}?"
        t = "an eighteen thirty sonnet about chopin" if i % 5 == 0 else q.lower()
        out.append({"row_idx": i, "id": f"{i:024x}", "question": q, "transcription": t})
    return out


def test_the_tool_builds_the_list_from_the_rows_with_the_rule():
    tool = _tool()
    ws = dataclasses.replace(HS, n_rows=20)
    built = tool.build(_rows(20), ws)
    assert built["ids"] == [f"{i:024x}" for i in range(0, 20, 5)] and built["n"] == 4
    assert built["n_rows_checked"] == 20 and built["rule"] == wer_sets.SUSPECT_RULE and set(built) == set(
        wer_sets.SUSPECT_FIELDS)
    assert built["input_sha256"] == tool.build(list(reversed(_rows(20))), ws)["input_sha256"], "row order is fixed"
    assert "chopin" not in json.dumps(built) and "river" not in json.dumps(built), "no dataset text in the list"


def test_the_tool_refuses_rows_that_are_not_the_whole_pinned_split():
    tool = _tool()
    ws = dataclasses.replace(HS, n_rows=20)
    with pytest.raises(SystemExit, match="19 rows"):
        tool.build(_rows(19), ws)
    twice = _rows(20)
    twice[3]["id"] = twice[2]["id"]
    with pytest.raises(SystemExit, match="ids"):
        tool.build(twice, ws)


def test_the_tool_reads_only_a_cache_made_at_the_pinned_revision(tmp_path):
    tool = _tool()
    (tmp_path / "meta.json").write_text(json.dumps({"repo_id": HS.repo_id, "revision": "0" * 40, "split": HS.split}))
    with pytest.raises(SystemExit, match="revision"):
        tool.load_cache(tmp_path, HS)


def test_the_tool_check_mode_compares_with_the_committed_list(tmp_path, capsys):
    tool = _tool()
    committed = wer_sets.load_suspect()
    assert tool.compare(committed, committed) == []
    other = dict(committed, ids=committed["ids"][:-1], n=committed["n"] - 1)
    assert tool.compare(other, committed)
