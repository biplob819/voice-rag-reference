"""N1.1: results committed under results/raw still meet the landing contract (and hold no hosted output, D-2).

Skips, visibly, until the measured baseline has been landed with `make land`.
"""
from pathlib import Path

import pytest

from vrag import land

ROOT = Path(__file__).resolve().parents[1]


def test_committed_results_still_meet_the_landing_contract():
    reports = land.check_landed(ROOT)
    if not reports:
        pytest.skip("no n11 results landed yet: the measured baseline waits for its GPU turn (make land ZIP=...)")
    assert {run: r.problems for run, r in reports.items() if r.problems} == {}
