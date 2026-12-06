"""N1.1: one case per key of every refusal set (L-14, carried over from gpu-cluster-scheduler).

A mutation that drops several keys at once is caught by any one of them, so each key needs a case of its own.
Found by single-key mutation on 2026-12-07: dropping `n't` or `no longer` from the negation pattern changed no test.
"""
import copy
import json
from pathlib import Path

import pytest

from vrag.evaluate import NEGATED, QUESTION_FIELDS, REGEX_SYNTAX, negates, question_problems, states
from vrag.ingest import DOCS_URL


@pytest.mark.parametrize("sentence", [
    "The value is not encrypted.",
    "The value isn't encrypted.",
    "The value is never encrypted.",
    "The value is no longer encrypted.",
    "The value is neither stored nor encrypted.",
    "The value is hashed rather than encrypted.",
    "The value is hashed instead of encrypted.",
])
def test_each_negation_word_stops_a_fact_from_counting_as_stated(sentence):
    assert states(sentence, "encrypted") is False and negates(sentence, "encrypted") is True


def test_the_same_sentences_without_the_negation_state_the_fact():
    for sentence in ("The value is encrypted.", "The value is hashed and encrypted.", "The value is stored, encrypted."):
        assert states(sentence, "encrypted") is True and negates(sentence, "encrypted") is False


def test_the_negation_pattern_lists_exactly_the_words_these_cases_cover():
    # a word added to NEGATED needs a case above; a word dropped fails one of them
    words = NEGATED.pattern.split("(?:", 1)[1].split(")", 1)[0].split("|")
    assert words == [r"\bnot", "n't", r"\bnever", r"\bno longer", r"\bnor", r"\brather than", r"\binstead of"]


# ---------- the question-set loader's refusal sets ----------


ROOT = Path(__file__).resolve().parents[1]
ROW = json.loads((ROOT / "data" / "questions" / "k8s_text_v1.jsonl").read_text().splitlines()[0])


def test_the_untouched_row_is_clean():
    assert question_problems([ROW]) == []


@pytest.mark.parametrize("field", QUESTION_FIELDS)
def test_each_required_question_field_is_required(field):
    row = {k: v for k, v in ROW.items() if k != field}
    who = "row 1" if field == "id" else ROW["id"]
    assert f"{who}: missing {field}" in question_problems([row])


def test_the_required_fields_are_exactly_these_ten():
    assert QUESTION_FIELDS == ("id", "question", "gold_path", "gold_answer", "key_facts", "distractors", "evidence",
                               "evidence_source", "evidence_licence", "provenance")


@pytest.mark.parametrize("char", sorted(REGEX_SYNTAX))
def test_each_regex_character_needs_the_re_prefix(char):
    for field in ("distractors", "key_facts"):
        row = copy.deepcopy(ROW)
        row[field] = row[field] + [f"alpha {char} beta"]
        assert any("has regex syntax but no re: prefix" in p for p in question_problems([row])), (field, char)
        row[field] = row[field][:-1] + [f"re:alpha {char} beta" if char not in "([{" else "re:alpha"]
        assert not any("has regex syntax" in p for p in question_problems([row])), (field, char)


def test_the_regex_characters_are_exactly_these_thirteen():
    assert set(REGEX_SYNTAX) == set("\\()[]{}|?*+^$") and len(REGEX_SYNTAX) == 13


@pytest.mark.parametrize("path, why", [
    ("reference/glossary/pod.md", "outside the sections"), ("overview/components.md", "outside the sections"),
    ("concepts/overview/components.txt", "not a .md page"), ("concepts/overview/components", "not a .md page"),
    ("concepts/../tasks/x.md", "has .."),
])
def test_the_gold_path_must_be_a_markdown_page_under_the_snapshot_sections(path, why):
    row = copy.deepcopy(ROW)
    row["gold_path"] = path
    row["evidence_source"] = f"{DOCS_URL}{path.removesuffix('.md').removesuffix('_index').rstrip('/')}/"  # only the path rule fires
    assert any("gold_path" in p and "must be a .md page under" in p for p in question_problems([row])), why
