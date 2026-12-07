"""N1.1: results committed under results/raw still meet the landing contract (and hold no hosted output, D-2).

Skips, visibly, until the measured baseline has been landed with `make land`.
"""
import json
from pathlib import Path

import pytest

from vrag import evaluate, land

ROOT = Path(__file__).resolve().parents[1]


def test_committed_results_still_meet_the_landing_contract():
    reports = land.check_landed(ROOT)
    if not reports:
        pytest.skip("no n11 results landed yet: the measured baseline waits for its GPU turn (make land ZIP=...)")
    assert {run: r.problems for run, r in reports.items() if r.problems} == {}


def test_each_complete_landed_run_carries_the_verdict_its_summaries_give():
    """D-12/D-13/D-14: <RUN>-prereg.json holds r0 (judged), r1, the count differences, the pass flags and the
    reranker gain (or why it is unavailable)."""
    raw = ROOT / "results" / "raw"
    records = [json.loads(p.read_text()) for p in sorted(raw.glob("n11-*-landing.json"))]
    complete = [r for r in records if r.get("status") == "complete"]
    if not complete:
        pytest.skip("no complete n11 run landed yet: the measured baseline waits for its GPU turn")
    for rec in complete:
        run = rec["run"]
        verdict = json.loads((raw / f"{run}-prereg.json").read_text())
        summaries = {rep: json.loads((raw / f"{run}-{rep}" / "summary.json").read_text()) for rep in ("r0", "r1", "norerank")
                     if (raw / f"{run}-{rep}" / "summary.json").is_file()}
        assert verdict == evaluate.prereg_verdict(summaries, run)
        assert verdict["thresholds"]["n_questions"] == 100 and set(verdict["runs"]) == {"r0", "r1"}
