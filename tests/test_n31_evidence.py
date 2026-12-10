"""N3.1 (D-28): tools/n31_evidence.py reproduces, from the committed N1.1 and N2.1 records, the numbers spec.md gives
for the values chosen. The token counts need the `tokenizers` package and the pinned tokenizer file, and the evidence
positions the pinned docs snapshot; those parts skip, visibly, when either is missing (L-2)."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data" / "corpus" / "k8s" / "content" / "en" / "docs"


def _tool():
    spec = importlib.util.spec_from_file_location("n31_evidence", ROOT / "tools" / "n31_evidence.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_sentences_cited_places_and_the_rerank_overlap():
    t = _tool()
    assert t.sentence_counts() == {1: 42, 2: 13, 3: 45}
    assert t.cited_places() == {1: 91, 2: 50, 3: 44, 4: 37, 5: 15}
    ov = t.rerank_overlap()
    assert ov["final5_outside_embed5"] == {0: 5, 1: 40, 2: 31, 3: 17, 4: 7}
    assert ov["top3_outside_embed5"] == {0: 52, 1: 32, 2: 15, 3: 1}
    assert ov["questions_with_a_top3_passage_outside"] == 48


def test_the_evidence_places_on_the_pinned_snapshot():
    if not CORPUS.is_dir():
        pytest.skip("the pinned docs snapshot is not here (python -m vrag.corpus snapshot --dest data/corpus/k8s)")
    e = _tool().evidence_places(CORPUS)
    assert e["first_exact_evidence"] == {0: 11, 1: 67, 2: 14, 3: 4, 4: 3, 5: 1}
    assert e["grounded_best_cited"] == {1: 52, 2: 9, 3: 3, 4: 1, 5: 1}
    assert (e["first_evidence_outside_embed5"], e["of_them_grounded_correct"]) == (5, 3)


def test_the_answer_token_counts_on_the_pinned_tokenizer():
    pytest.importorskip("tokenizers")
    path = _tool().TOKENIZER_CACHE
    if not path.is_file():
        pytest.skip(f"the pinned tokenizer file is not at {path} (python3 tools/n31_evidence.py --fetch-tokenizer)")
    n = _tool().answer_tokens(path)
    assert (n["min"], n["p50"], n["p95"], n["p99"], n["max"]) == (9, 47, 104, 126, 147)
    assert (n["first_two_p95"], n["first_two_max"]) == (72, 120) and n["finish"] == {"stop": 100}
