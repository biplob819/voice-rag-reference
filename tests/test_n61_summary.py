"""N6.1: the derived numbers in results/n61-site/summary.json, recomputed here from the raw files without vrag.

The latency budget's parts, the error browser's rows and labels, the GPU totals and every verdict are worked out again
with this file's own code; every display string is resolved with this file's own reader. A fault in vrag.summary
cannot agree with itself here.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from vrag import summary

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
N32 = "n32-20261212T112024Z"
SUMMARY = ROOT / "results" / "n61-site" / "summary.json"


def jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def committed() -> dict:
    return json.loads(SUMMARY.read_text())


def walk(doc, ptr: str):
    for part in ptr[1:].split("/"):
        part = part.replace("~1", "/").replace("~0", "~")
        doc = doc[int(part)] if isinstance(doc, list) else doc[part]
    return doc


def read(src: str):
    p = ROOT / src
    return jsonl(p) if src.endswith(".jsonl") else json.loads(p.read_text())


def test_the_committed_summary_is_a_fresh_build():
    assert committed() == json.loads(json.dumps(summary.build(ROOT))), "stale: run make site"


def test_the_latency_budget_splits_each_turn_exactly_and_the_means_add_up():
    """Each turn: voice-to-voice = TTS start - ASR start + time to first audio; the stages before TTS count inside that
    window, the rest is gaps. The parts' means add up to the mean voice-to-voice time."""
    b = committed()["budget"]
    assert b["run"] == N32 and [c["config"] for c in b["configs"]] == [
        "baseline", "o1-short", "o2-specdec", "o3-rerank", "o4-ttft", "o5-sentence", "combined"]
    for c in b["configs"]:
        sums: dict[str, float] = {}
        total = n = 0
        for rep in ("v0", "v1", "v2"):
            d = RAW / f"{N32}-{c['config']}-{rep}"
            spans: dict[str, dict] = {}
            for s in jsonl(d / "spans.jsonl"):
                spans.setdefault(s["trace_id"], {})[s["stage"]] = s
            for t in jsonl(d / "turns.jsonl"):
                v2v = t["voice_to_voice_ms"]
                if v2v is None:
                    continue
                sp = spans[t["trace_id"]]
                a, w = sp["asr"]["start_ms"], sp["tts"]["start_ms"]
                assert w - a + sp["tts"]["ttfa_ms"] == pytest.approx(v2v, abs=0.1), t["trace_id"]  # epoch-ms floats: at most 0.07 ms apart
                got = {}
                for st in ("asr", "embed", "search", "rerank", "llm", "cite"):
                    s = sp.get(st)
                    got[st] = 0.0 if s is None else max(0.0, min(s["start_ms"] + s["dur_ms"], w) - max(s["start_ms"], a))
                got["tts"] = sp["tts"]["ttfa_ms"]
                got["gaps"] = v2v - sum(got.values())
                assert got["gaps"] > -0.1, (t["trace_id"], got)
                for k, v in got.items():
                    sums[k] = sums.get(k, 0.0) + v
                total += v2v
                n += 1
        assert c["n"] == n == 300, c["config"]
        assert c["mean_ms"] == pytest.approx(total / n, abs=1e-3)
        for k, v in sums.items():
            assert c["parts_ms"][k] == pytest.approx(v / n, abs=1e-3), (c["config"], k)
        assert sum(c["parts_ms"].values()) == pytest.approx(c["mean_ms"], abs=0.01)


def test_the_error_browser_lists_every_question_the_headline_configuration_failed_with_its_stages():
    e = committed()["errors"]
    assert (e["run"], e["config"], e["repeat"]) == (N32, "combined", "v0")
    turns = jsonl(ROOT / e["src"])
    failed = [(i, t) for i, t in enumerate(turns) if not t["grounded_correct"]]
    assert e["n"] == len(turns) == 100 and e["failed"] == len(failed) == len(e["rows"])
    verdict = json.loads((RAW / f"{N32}-verdict.json").read_text())
    assert e["n"] - e["failed"] == verdict["configs"]["combined"]["counts"]["v0"]["grounded_correct"]
    for (i, t), r in zip(failed, e["rows"], strict=True):
        want = []
        if t["wer_counts"]["errors"] > 0:
            want.append("misheard")
        if not t["evidence_retrieved"]:
            want.append("wrong passage")
        if not t["correct"]:
            want.append("wrong answer")
        else:
            want.append("bad citation")          # correct, not grounded-correct
        assert (r["row"], r["question_id"], r["labels"]) == (i, t["question_id"], want)
        assert (r["word_errors"], r["ref_words"]) == (t["wer_counts"]["errors"], t["wer_counts"]["ref_words"])
        assert r["fallback"] == t["fallback"] and r["labels"]
    for lab, k in e["counts"].items():
        assert k == sum(lab in r["labels"] for r in e["rows"]), lab


def test_the_gpu_totals_are_the_compute_logs_sums():
    rows = [r for r in (ROOT / "docs" / "compute-log.md").read_text().splitlines() if r.startswith("| 20")]
    hours = sum(float(r.split("|")[4]) for r in rows)
    usd = sum(float(r.split("|")[5]) for r in rows)
    c = committed()["compute"]
    assert c == {"sessions": len(rows), "hours": round(hours, 3), "usd": usd} and usd == 0


def test_every_verdict_is_read_from_its_own_file():
    vs = committed()["verdicts"]
    files = {v["src"] for v in vs}
    for run in ("n11-20261209T131404Z", "n21-20261210T190959Z"):
        assert f"results/raw/{run}-prereg.json" in files
    for run in ("n31-20261212T000812Z", N32, "n41-20261211T090649Z", "n42-20261211T154853Z"):
        assert f"results/raw/{run}-verdict.json" in files
    assert "results/raw/n21-20261210T160806Z-landing.json" in files
    for v in vs:
        got = walk(read(v["src"]), v["ptr"])
        assert v["verdict"] == ({True: "PASS", False: "FAIL"}[got] if isinstance(got, bool) else got), v
    assert [v["verdict"] for v in vs] == ["FAIL", "partial", "FAIL", "FAIL", "PASS", "FAIL", "PASS"]


def test_every_display_string_resolves_to_its_source():
    s = committed()
    assert len(s["display"]) >= 80
    for key, d in s["display"].items():
        assert d["src"].startswith("results/"), key
        v = walk(read(d["src"]), d["ptr"])
        if d["fmt"] == "s":
            assert str(v) == d["text"], key
        else:
            assert not isinstance(v, bool) and v is not None, key
            assert format(float(v) * d.get("scale", 1), d["fmt"]) == d["text"], key


def test_a_run_labelled_hosted_or_without_a_self_run_record_is_refused(tmp_path, monkeypatch):
    """D-2: the page quotes no hosted endpoint's output. The kit's run check, on a hosted label and on a run with no
    record that it was self-run; and the builder refuses when any quoted run fails it."""
    raw = tmp_path / "results" / "raw"
    (raw / "nx-run").mkdir(parents=True)
    (raw / "nx-run" / "summary.json").write_text(json.dumps({"label": "hosted, network included"}))
    from vrag.kit import run_hosted_problem
    assert run_hosted_problem(raw, "nx") and "hosted" in run_hosted_problem(raw, "nx")
    assert run_hosted_problem(raw, "ny")                                  # no record at all
    assert summary.hosted_problems(ROOT) == []
    monkeypatch.setattr(summary, "run_hosted_problem",
                        lambda r, run: "labelled hosted" if run == summary.N32 else None)
    with pytest.raises(summary.SummaryError, match="hosted"):
        summary.build(ROOT)


def test_no_value_in_the_summary_is_not_a_number():
    def check(o):
        if isinstance(o, float):
            assert math.isfinite(o)
        elif isinstance(o, dict):
            for v in o.values():
                check(v)
        elif isinstance(o, list):
            for v in o:
                check(v)
    check(committed())


def test_each_later_runs_seeded_repeat_bar_is_read_from_its_own_amendment():
    """The verdict files of the speed and agent runs hold no seeded-repeat bar; each comes from that run's own
    amendment paragraph in docs/prereg.md, on the line that sets its rerun_scope."""
    lines = (ROOT / "docs" / "prereg.md").read_text().splitlines()
    want = {"n31-20261212T000812Z": "N3.1 amendment", N32: "N3.2 amendment", "n41-20261211T090649Z": "N4.1 amendment",
            "n42-20261211T154853Z": "N4.2 amendment"}
    bars = committed()["rerun_bars"]
    assert set(bars) == set(want)
    for run, head in want.items():
        start = next(i for i, ln in enumerate(lines) if ln.startswith(head + ","))
        end = next((i for i in range(start + 1, len(lines)) if not lines[i].strip()), len(lines))
        hit = [i for i in range(start, end) if "rerun_scope" in lines[i] and "within 2 of" in lines[i]]
        assert hit, run
        assert bars[run] == {"max_diff": 2, "line": hit[0] + 1}, run
