"""N5.1 (VR-05): the reference architecture and workshop kit.

Before the kit's content is written (it waits for the owner's answers to the OD list), these tests pin the checks the
content must pass: every number traces to a committed results file (or is declared non-measured, with the reason);
every link resolves; the compose file is valid YAML with every image on a pinned version; the kit says nothing about
the pending same-audio re-run's outcome and uses no internal ids. Each check is also run against a deliberate break
(L-2), one case per refused key (L-11).
"""
import json
import re
from pathlib import Path

import pytest

from vrag import kit

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
SPEC = ROOT / "specs" / "N5.1-reference-kit"

N21 = "n21-20261210T190959Z"
N21_PARTIAL = "n21-20261210T160806Z"
N31 = "n31-20261212T000812Z"


def _fact(**kw):
    base = {"id": "n21-wer", "run": N21, "file": f"{N21}-wer-heysquad.json", "path": ["wer"],
            "value": 0.05541056948457452, "scale": 100, "shown": "5.54%", "context": "word error rate"}
    base.update(kw)
    return base


def _pooled_fact(**kw):
    base = {"id": "n21-v2v-p50", "run": N21, "derive": "pooled_p50",
            "files": [f"{N21}-v{i}/summary.json" for i in range(3)], "path": ["voice_to_voice_values_ms"],
            "value": 4878.058, "shown": "4,878 ms", "context": "voice-to-voice"}
    base.update(kw)
    return base


def _raw(tmp_path, run, status="complete", files=None):
    raw = tmp_path / "results" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    if status is not None:
        (raw / f"{run}-landing.json").write_text(json.dumps({"run": run, "status": status}))
    for name, obj in (files or {}).items():
        p = raw / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(obj))
    return raw


# ---------- reading numbers ----------

@pytest.mark.parametrize("line,expected", [
    ("voice-to-voice p50 was 4,878 ms", ["4,878"]),
    ("WER 5.54% against under 8%", ["5.54%", "8%"]),
    ("a change of -995 ms", ["-995"]),
    ("correct 88, grounded-correct 68.", ["88", "68"]),
    ("68/100", ["68", "100"]),
    ("run n21-20261210T190959Z on 2026-12-10 at 20:15:20Z", []),
    ("vllm 0.34.0 at commit 541d1f99c6b0c3cd0b11a95167540bb8edefd82b", []),
    ("image vllm/vllm-openai:v0.34.0", []),
    ("Qwen3-4B on 2 x T4 with parakeet-tdt-0.6b-v3", ["2"]),
    ("top-10 of 20", ["20"]),
    ("see [the results](../results/raw/n21-x-v0/summary.json) and https://example.org/a/123", []),
    ("see [part two](parts/2/a.md)", []),
    ("1. Open the page", []),
    ("   12. a nested step with 3 parts", ["3"]),
    ("1.5 s", ["1.5"]),
    ("image @sha256:" + "a1" * 32, []),
])
def test_numbers_in_reads_quoted_numbers_and_skips_ids_dates_versions_and_commits(line, expected):
    assert kit.numbers_in(line) == expected


def test_the_pooled_p50_reproduces_the_voice_loops_published_median():
    """The voice loop's published 4,878 ms is the nearest-rank median over its three repeats; the optimisation run's
    verdict carries the same number as its reference, so the derivation is the runs' own."""
    assert kit.fact_problems(_pooled_fact(), RAW) == []
    verdict = json.loads((RAW / f"{N31}-verdict.json").read_text())
    assert verdict["changes"]["ttft"]["n21_before_ms"] == 4878.058


# ---------- the registry ----------

@pytest.mark.parametrize("fact", [
    _fact(),
    _pooled_fact(),
    _fact(id="n11-gc", run="n11-20261209T131404Z", file="n11-20261209T131404Z-r0/summary.json",
          path=["counts", "grounded_correct"], value=68, scale=1, shown="68", context="grounded-correct"),
    _fact(id="n31-combined", run=N31, file=f"{N31}-verdict.json", path=["overall", "p50_ms"], value=2236.842,
          scale=1, shown="2,237 ms", context="combined"),
    _fact(id="n31-ttft", run=N31, file=f"{N31}-verdict.json", path=["changes", "ttft", "delta_ms"],
          value=-1067.8580000000002, scale=-1, shown="1,068 ms", context="faster"),
])
def test_a_fact_that_matches_the_committed_results_passes(fact):
    assert kit.fact_problems(fact, RAW) == []


def test_a_fact_whose_value_differs_from_the_results_is_refused():
    assert any("the results hold" in p for p in kit.fact_problems(_fact(value=0.0554), RAW))


@pytest.mark.parametrize("shown", ["5.6%", "5.55%", "5.54", "5.54% and 8%", "about five"])
def test_a_shown_number_that_is_not_the_value_rounded_is_refused(shown):
    shown_problem = kit.fact_problems(_fact(shown=shown, scale=100 if "%" in shown else 1), RAW)
    assert shown_problem, shown


def test_a_fact_from_a_run_marked_pending_is_refused_even_when_landed(tmp_path, monkeypatch):
    monkeypatch.setattr(kit, "PENDING_RUN_PREFIXES", ("n32-",))
    run = "n32-20261213T000000Z"
    raw = _raw(tmp_path, run, files={f"{run}-verdict.json": {"overall": {"p50_ms": 2000.0}}})
    f = _fact(id="n32", run=run, file=f"{run}-verdict.json", path=["overall", "p50_ms"], value=2000.0, scale=1,
              shown="2,000 ms", context="combined")
    assert any("pending its run" in p for p in kit.fact_problems(f, raw))


def test_a_fact_from_a_run_with_no_landing_record_is_refused(tmp_path):
    run = "n21-20991231T000000Z"
    raw = _raw(tmp_path, run, status=None, files={f"{run}-wer-heysquad.json": {"wer": 0.05}})
    f = _fact(run=run, file=f"{run}-wer-heysquad.json", value=0.05, shown="5.00%")
    assert any("no landing record" in p for p in kit.fact_problems(f, raw))


@pytest.mark.parametrize("status", ["refused", "", None])
def test_a_fact_from_a_run_that_did_not_land_is_refused(tmp_path, status):
    run = "n21-20991231T000000Z"
    raw = _raw(tmp_path, run, files={f"{run}-wer-heysquad.json": {"wer": 0.05}})
    (raw / f"{run}-landing.json").write_text(json.dumps({"run": run, "status": status}))
    f = _fact(run=run, file=f"{run}-wer-heysquad.json", value=0.05, shown="5.00%")
    assert any("landed as" in p for p in kit.fact_problems(f, raw))


def test_a_fact_from_a_partial_run_must_say_so():
    wer = json.loads((RAW / f"{N21_PARTIAL}-wer-heysquad.json").read_text())["wer"]
    f = _fact(run=N21_PARTIAL, file=f"{N21_PARTIAL}-wer-heysquad.json", value=wer)
    assert any("landed partial" in p for p in kit.fact_problems(f, RAW))
    assert kit.fact_problems(dict(f, landing="partial"), RAW) == []


def test_a_fact_from_another_runs_file_is_refused():
    f = _fact(run="n11-20261209T131404Z", file=f"{N21}-wer-heysquad.json")
    assert any("is not a file of run" in p for p in kit.fact_problems(f, RAW))


def test_a_fact_whose_file_is_outside_results_raw_is_refused():
    f = _fact(file=f"{N21}-../../../pyproject.toml")
    assert any("outside" in p for p in kit.fact_problems(f, RAW))


def test_a_hosted_endpoints_output_is_refused(tmp_path):
    run = "n11-20991231T000000Z"
    raw = _raw(tmp_path, run, files={f"{run}-r0/summary.json": {"label": "hosted, network included",
                                                                  "counts": {"correct": 90}}})
    f = _fact(run=run, file=f"{run}-r0/summary.json", path=["counts", "correct"], value=90, scale=1, shown="90",
              context="correct")
    assert any("hosted" in p for p in kit.fact_problems(f, raw))


@pytest.mark.parametrize("key", ["id", "run", "value", "shown", "context"])
def test_a_fact_missing_a_required_key_is_refused(key):
    f = _fact()
    del f[key]
    assert any(f"missing {key}" in p for p in kit.fact_problems(f, RAW))


@pytest.mark.parametrize("change,needle", [
    ({"run": "n21-latest"}, "is not a run id"),
    ({"path": []}, "path must be"),
    ({"path": ["no_such_key"]}, "no 'no_such_key'"),
    ({"derive": "mean", "files": [f"{N21}-v0/summary.json"]}, "unknown derive"),
    ({"file": None}, "no results file"),
    ({"value": True}, "value must be a number"),
    ({"value": "0.0554"}, "value must be a number"),
])
def test_a_malformed_fact_is_refused(change, needle):
    assert any(needle in p for p in kit.fact_problems(_fact(**change), RAW))


def test_a_fact_id_used_twice_is_refused():
    reg = {"facts": [_fact(), _fact()], "not_measured": []}
    assert any("used twice" in p for p in kit.registry_problems(reg, RAW))


@pytest.mark.parametrize("entry", [
    {"file": "docs/x.md", "token": "60", "context": "minutes", "why": "short"},
    {"file": "docs/x.md", "token": "60", "context": "", "why": "the workshop length the PRD sets"},
])
def test_a_non_measured_number_needs_a_reason_and_a_context(entry):
    assert kit.registry_problems({"facts": [], "not_measured": [entry]}, RAW)


def test_the_registry_holds_exactly_facts_and_not_measured(tmp_path):
    p = tmp_path / "facts.json"
    p.write_text(json.dumps({"facts": []}))
    with pytest.raises(ValueError):
        kit.load_registry(p)


# ---------- numbers in the kit ----------

REG = {"facts": [_fact(), _pooled_fact()],
       "not_measured": [{"file": "docs/workshop/README.md", "token": "60", "context": "minutes",
                         "why": "the workshop length the PRD sets"}]}


def test_every_number_traced_on_its_line_passes():
    files = {"docs/reference-architecture.md": "The word error rate was 5.54%.\nVoice-to-voice p50: 4,878 ms.\n",
             "docs/workshop/README.md": "A 60 minutes workshop.\n"}
    assert kit.number_problems(files, REG) == []


@pytest.mark.parametrize("text", [
    "The word error rate was 5.54%.\nVoice-to-voice p50: 4,878 ms.\nAnd 4,900 ms for the rest.\n",  # untraced
    "The word error rate was 5.54%.\nVoice-to-voice p50: 4,878 ms.\nLatency 5.54%.\n",  # no context on its line
    "The word error rate was 5.54%.\nVoice-to-voice p50: 4,878 ms.\nVoice-to-voice 4,878.\n",  # not as shown
    "The word error rate was 5.54%.\nVoice-to-voice p50: 4,878 ms.\nA 60 minutes slot.\n",  # declared elsewhere
])
def test_a_number_that_does_not_trace_fails(text):
    files = {"docs/reference-architecture.md": text, "docs/workshop/README.md": "A 60 minutes workshop.\n"}
    assert kit.number_problems(files, REG)


def test_a_fact_never_quoted_and_a_stale_declaration_fail():
    probs = kit.number_problems({"docs/reference-architecture.md": "The word error rate was 5.54%.\n"}, REG)
    assert any("never quoted" in p for p in probs)
    assert any("matches nothing" in p for p in probs)


# ---------- numbers in tables: by column, and by neighbour when a cell holds several ----------

CELL_REG = {"facts": [
    {"id": "a-first", "run": N21, "file": f"{N21}-v0/summary.json", "path": ["latency_ms", "asr", "p50"],
     "value": 141.103, "shown": "141", "context": "asr", "columns": ["First (ms)"]},
    {"id": "a-second", "run": N21, "file": f"{N21}-v0/summary.json", "path": ["latency_ms", "asr", "p95"],
     "value": 178.407, "shown": "178", "context": "asr", "columns": ["Second (ms)"]},
    {"id": "c-correct", "run": N21, "file": f"{N21}-v0/summary.json", "path": ["counts", "correct"],
     "value": 73, "shown": "73", "context": "voice", "columns": ["Measured"], "after": " correct"},
    {"id": "c-grounded", "run": N21, "file": f"{N21}-v0/summary.json", "path": ["counts", "grounded_correct"],
     "value": 66, "shown": "66", "context": "voice", "columns": ["Measured"], "after": " grounded-correct"},
], "not_measured": []}
TABLE = "| Stage | First (ms) | Second (ms) |\n| --- | --- | --- |\n| ASR | {a} | {b} |\n"
COUNTS = "| What | Measured |\n| --- | --- |\n| voice | {c} |\n"


def test_table_numbers_trace_in_their_own_column_and_by_neighbour():
    files = {"docs/x.md": TABLE.format(a="141", b="178") + "\n" + COUNTS.format(c="73 correct, 66 grounded-correct")}
    assert kit.number_problems(files, CELL_REG) == []


@pytest.mark.parametrize("text", [
    TABLE.format(a="178", b="141") + "\n" + COUNTS.format(c="73 correct, 66 grounded-correct"),  # columns swapped
    TABLE.format(a="141", b="178") + "\n" + COUNTS.format(c="66 correct, 73 grounded-correct"),  # counts swapped in a cell
])
def test_a_number_moved_to_another_column_or_neighbour_fails(text):
    assert kit.number_problems({"docs/x.md": text}, CELL_REG)


def test_a_fact_without_a_column_does_not_trace_a_table_number():
    reg = {"facts": [dict(f) for f in CELL_REG["facts"][:2]], "not_measured": []}
    for f in reg["facts"]:
        f.pop("columns")
    assert kit.number_problems({"docs/x.md": TABLE.format(a="141", b="178")}, reg)
    assert kit.number_problems({"docs/x.md": TABLE.format(a="141", b="178")}, {"facts": CELL_REG["facts"][:2],
                                                                                "not_measured": []}) == []


def test_a_cell_with_several_numbers_needs_each_fact_to_name_its_neighbour():
    reg = {"facts": [dict(f) for f in CELL_REG["facts"][2:]], "not_measured": []}
    for f in reg["facts"]:
        f.pop("after", None)
    assert kit.number_problems({"docs/x.md": COUNTS.format(c="73 correct, 66 grounded-correct")}, reg)
    assert kit.number_problems({"docs/x.md": COUNTS.format(c="73 correct, 66 grounded-correct")},
                               {"facts": CELL_REG["facts"][2:], "not_measured": []}) == []


def test_prose_numbers_need_no_column():
    reg = {"facts": [CELL_REG["facts"][0]], "not_measured": []}
    assert kit.number_problems({"docs/x.md": "The ASR median was 141 ms.\n"}, reg) == []


@pytest.mark.parametrize("change,needle", [
    ({"columns": "Median"}, "columns must be a list"),
    ({"shown": "ms 141"}, "must start with its number"),
    ({"after": 3}, "after must be text"),
])
def test_a_malformed_table_fact_is_refused(change, needle):
    assert any(needle in p for p in kit.fact_problems(dict(CELL_REG["facts"][0], **change), RAW))


# ---------- the hosted guard reads the run, not only the fact's file (D-2) ----------

def test_a_fact_from_a_run_whose_summaries_are_hosted_is_refused_whatever_file_it_reads(tmp_path):
    run = "n11-20991231T000000Z"
    raw = _raw(tmp_path, run, files={f"{run}-prereg.json": {"thresholds": {"n": 90}},
                                     f"{run}-r0/summary.json": {"label": "hosted, network included"}})
    f = _fact(run=run, file=f"{run}-prereg.json", path=["thresholds", "n"], value=90, scale=1, shown="90",
              context="x")
    assert any("hosted" in p for p in kit.fact_problems(f, raw))


def test_a_fact_from_a_run_that_cannot_show_it_was_self_run_is_refused(tmp_path):
    run = "n11-20991231T000000Z"
    raw = _raw(tmp_path, run, files={f"{run}-prereg.json": {"thresholds": {"n": 90}},
                                     f"{run}-session.json": {"provider": "kaggle"}})
    f = _fact(run=run, file=f"{run}-prereg.json", path=["thresholds", "n"], value=90, scale=1, shown="90",
              context="x")
    assert any("self-run" in p for p in kit.fact_problems(f, raw))


def test_a_fact_from_a_run_whose_session_is_hosted_is_refused(tmp_path):
    run = "n11-20991231T000000Z"
    raw = _raw(tmp_path, run, files={f"{run}-prereg.json": {"thresholds": {"n": 90}},
                                     f"{run}-session.json": {"label": "hosted, network included",
                                                             "llm_serve_args": "--seed 0"}})
    f = _fact(run=run, file=f"{run}-prereg.json", path=["thresholds", "n"], value=90, scale=1, shown="90",
              context="x")
    assert any("hosted" in p for p in kit.fact_problems(f, raw))


def test_a_hosted_file_is_refused_even_in_a_run_whose_summaries_are_self_run(tmp_path):
    run = "n11-20991231T000000Z"
    raw = _raw(tmp_path, run, files={f"{run}-hosted-compare.json": {"label": "hosted, network included", "n": 90},
                                     f"{run}-r0/summary.json": {"label": "open weights, self-run"}})
    f = _fact(run=run, file=f"{run}-hosted-compare.json", path=["n"], value=90, scale=1, shown="90", context="x")
    assert any("hosted" in p for p in kit.fact_problems(f, raw))


def test_every_landed_run_the_kit_quotes_shows_it_was_self_run():
    reg = kit.load_registry(ROOT / kit.FACTS)
    for run in sorted({f["run"] for f in reg["facts"]}):
        assert kit.run_hosted_problem(RAW, run) is None, run


# ---------- links ----------

def _md_repo(tmp_path, body, extra=None):
    root = tmp_path / "repo"
    (root / "docs").mkdir(parents=True)
    (root / "DATA_CARD.md").write_text("# Data card\n\n## Models\n\n## Models\n")
    for name, text in (extra or {}).items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    md = root / "docs" / "guide.md"
    md.write_text("# Guide\n\n## Run it\n\n" + body + "\n")
    return root, md


@pytest.mark.parametrize("body", [
    "[card](../DATA_CARD.md)",
    "[models](../DATA_CARD.md#models)",
    "[the second models heading](../DATA_CARD.md#models-1)",
    "[run](#run-it)",
    "[site](https://kubernetes.io/docs/)",
    "<https://github.com/kubernetes/website>",
    "[ref]: ../DATA_CARD.md",
    "```\n[not a link](nowhere.md)\n```",
    "`[not a link](nowhere.md)`",
])
def test_a_good_link_passes(tmp_path, body):
    root, md = _md_repo(tmp_path, body)
    assert kit.link_problems(md, root) == []


@pytest.mark.parametrize("body,needle", [
    ("[x](../MISSING.md)", "no such file"),
    ("[x](../DATA_CARD.md#no-such-heading)", "no heading"),
    ("[x](#no-such-heading)", "no heading"),
    ("[x](http://example.org)", "only https"),
    ("[x](mailto:someone@example.org)", "only https"),
    ("[x](ftp://example.org/a)", "only https"),
    ("[x](../../outside.md)", "outside the repo"),
    ("[ref]: ../MISSING.md", "no such file"),
])
def test_a_broken_or_disallowed_link_fails(tmp_path, body, needle):
    root, md = _md_repo(tmp_path, body)
    assert any(needle in p for p in kit.link_problems(md, root)), body


@pytest.mark.parametrize("folder", ["cache/hosted", "results/cache", "data/corpus", ".env"])  # listed here, not read
# from kit.NEVER_LINKED, so dropping a key from the code fails its case (L-11)
def test_a_link_into_a_folder_that_is_never_committed_fails(tmp_path, folder):
    root, md = _md_repo(tmp_path, f"[x](../{folder}/a.md)", extra={f"{folder}/a.md": "# a\n"})
    assert any("never committed" in p for p in kit.link_problems(md, root))


def test_a_link_to_a_file_the_repo_does_not_track_fails(tmp_path):
    root, md = _md_repo(tmp_path, "[x](../notes.md)", extra={"notes.md": "# notes\n"})
    assert kit.link_problems(md, root, tracked={"notes.md", "DATA_CARD.md"}) == []
    assert any("not committed" in p for p in kit.link_problems(md, root, tracked={"DATA_CARD.md"}))


# ---------- the compose file ----------

def _compose(tmp_path, text, dockerfile=None):
    p = tmp_path / "docker-compose.yml"
    p.write_text(text)
    if dockerfile is not None:
        (tmp_path / "Dockerfile").write_text(dockerfile)
    return p


GOOD = "services:\n  llm:\n    image: vllm/vllm-openai:v0.34.0\n"


@pytest.mark.parametrize("text,dockerfile", [
    (GOOD, None),
    ("services:\n  llm:\n    image: vllm/vllm-openai@sha256:" + "a" * 64 + "\n", None),
    ("services:\n  llm:\n    image: localhost:5000/app:1.2\n", None),
    ("services:\n  app:\n    image: vrag-app:0.1.0\n    build: .\n",
     "FROM python:3.11.11-slim AS base\nFROM base\nRUN true\n"),
    ("services:\n  app:\n    image: vrag-app:0.1.0\n    build:\n      context: .\n      dockerfile: Dockerfile\n",
     "FROM --platform=linux/amd64 python:3.11.11-slim\n"),
    (("services:\n  llm:\n    image: vllm/vllm-openai:v0.34.0\n    environment:\n      NVIDIA_API_KEY: ${NVIDIA_API_KEY}\n"
      "      HF_TOKEN:\n      OTHER: plain\n"), None),
    (("services:\n  llm:\n    image: vllm/vllm-openai:v0.34.0\n    environment:\n      - HF_TOKEN=${HF_TOKEN:-}\n"
      "      - HF_HOME\n"), None),
])
def test_a_pinned_compose_file_passes(tmp_path, text, dockerfile):
    assert kit.compose_problems(_compose(tmp_path, text, dockerfile)) == []


@pytest.mark.parametrize("text,dockerfile,needle", [
    ("services: [unclosed\n", None, "not valid YAML"),
    ("version: '3'\n", None, "no services"),
    ("services: {}\n", None, "no services"),
    ("services:\n  llm: just-a-string\n", None, "not a mapping"),
    ("services:\n  llm:\n    command: serve\n", None, "no image named"),
    ("services:\n  llm:\n    image: vllm/vllm-openai\n", None, "no tag"),
    ("services:\n  llm:\n    image: localhost:5000/app\n", None, "no tag"),
    ("services:\n  llm:\n    image: vllm/vllm-openai:${TAG}\n", None, "variable image"),
    ("services:\n  llm:\n    image: vllm/vllm-openai@sha256:abc\n", None, "digest must be"),
    ("services:\n  llm:\n    image: vllm/vllm-openai:cuda\n", None, "moves"),
    ("services:\n  llm:\n    image: vllm/vllm-openai:latest@sha256:" + "a" * 64 + "\n", None, "moves"),
    ("services:\n  app:\n    image: vrag-app:0.1.0\n    build: .\n", None, "does not exist"),
    ("services:\n  app:\n    image: vrag-app:0.1.0\n    build: .\n", "RUN true\n", "has no FROM"),
    ("services:\n  app:\n    image: vrag-app:0.1.0\n    build: .\n", "FROM python\n", "FROM python: no tag"),
    ("services:\n  app:\n    image: vrag-app:0.1.0\n    build: .\n", "FROM python:3.11 AS a\nFROM ubuntu:latest\n",
     "moves"),
    ("services:\n  llm:\n    image: vllm/vllm-openai:v0.34.0\n    environment:\n      NVIDIA_API_KEY: nvapi-abc\n",
     None, "must come from the environment"),
    ("services:\n  llm:\n    image: vllm/vllm-openai:v0.34.0\n    environment:\n      - HF_TOKEN=hf_abc\n",
     None, "must come from the environment"),
])
def test_an_unpinned_or_invalid_compose_file_fails(tmp_path, text, dockerfile, needle):
    probs = kit.compose_problems(_compose(tmp_path, text, dockerfile))
    assert any(needle in p for p in probs), probs


@pytest.mark.parametrize("tag", ["latest", "main", "master", "nightly", "stable", "edge", "dev", "rolling", "beta",
                                 "rc", "LATEST"])
def test_every_moving_tag_is_refused(tag):
    """A tag without a digit is a name that moves (latest, main, nightly...), never a version."""
    assert kit.image_problem(f"vllm/vllm-openai:{tag}")


@pytest.mark.parametrize("key", ["NVIDIA_API_KEY", "HF_TOKEN", "DB_PASSWORD", "APP_SECRET", "X_PASSWD"])
def test_every_secret_shaped_variable_must_come_from_the_environment(tmp_path, key):
    text = f"services:\n  a:\n    image: a:1.0\n    environment:\n      {key}: literal-value\n"
    assert kit.compose_problems(_compose(tmp_path, text))


# ---------- plain words ----------

@pytest.mark.parametrize("line", ["as D-3 says", "lesson L-21", "OD-4 chose", "row VR-05", "node N3.1", "W0.1",
                                  "HAR-01", "an interview question", "my employer",
                                  "a recruiter", "the hiring manager", "this job application",
                                  "my job hunt"])
def test_internal_ids_the_pending_rerun_and_job_context_are_refused(line):
    assert kit.wording_problems("docs/x.md", line)


def test_a_run_marked_pending_is_refused_in_kit_text(monkeypatch):
    monkeypatch.setattr(kit, "PENDING_RUN_PREFIXES", ("n32-",))
    assert kit.wording_problems("docs/x.md", "run n32-20261213T000000Z")
    monkeypatch.setattr(kit, "PENDING_RUN_PREFIXES", ())
    assert kit.wording_problems("docs/x.md", "run n32-20261213T000000Z") == []


def test_plain_words_pass():
    assert kit.wording_problems("docs/x.md", "The optimisation run n31-20261212T000812Z met the 2.5 s target.") == []


# ---------- the repo's kit ----------

def test_the_kit_files_and_the_registry_exist():
    for f in kit.kit_files(ROOT):
        assert f.is_file(), f
    assert (ROOT / kit.FACTS).is_file()
    assert any(f.parent == ROOT / "docs" / "workshop" for f in kit.kit_files(ROOT))


def test_the_repo_kit_passes_every_check():
    """Unconditional (L-2): the real kit, the real registry and the real compose file, with links checked against
    the files git tracks."""
    assert kit.check(ROOT, kit.tracked_files(ROOT)) == []


def test_the_compose_file_is_valid_yaml_naming_pinned_image_tags():
    import yaml

    doc = yaml.safe_load((ROOT / kit.COMPOSE).read_text())
    assert doc["services"], "the compose file names no service"
    for svc in doc["services"].values():
        assert kit.image_problem(svc["image"]) is None
    assert kit.compose_problems(ROOT / kit.COMPOSE) == []


def test_the_kit_quotes_nothing_from_a_run_marked_pending():
    reg = kit.load_registry(ROOT / kit.FACTS)
    assert not [f for f in reg["facts"] if str(f.get("run", "")).startswith(kit.PENDING_RUN_PREFIXES or ("\0",))]
    for f in kit.kit_files(ROOT):
        for p in kit.PENDING_RUN_PREFIXES:
            assert not re.search(rf"\b{p}\d{{8}}T", f.read_text()), f


def test_no_run_stays_marked_pending_once_it_has_landed():
    """The same-audio re-run was pending until run n32-20261212T112024Z landed; a landed run is never pending."""
    for p in kit.PENDING_RUN_PREFIXES:
        assert not list(RAW.glob(f"{p}*-landing.json")), p


# ---------- the OD list as it is put to the owner ----------

def _od_section() -> str:
    text = (SPEC / "RUN-STATE.md").read_text()
    m = re.search(r"^## The OD list, as it is put to the owner\n(.*?)(?=^## |\Z)", text, re.MULTILINE | re.DOTALL)
    assert m, "RUN-STATE.md has no OD list"
    return m.group(1)


def _ods() -> list[tuple[str, list[str]]]:
    blocks = re.split(r"^\*\*(OD-\d+)\. ", _od_section(), flags=re.MULTILINE)[1:]
    out = []
    for name, body in zip(blocks[::2], blocks[1::2], strict=True):
        out.append((name, [b for b in re.findall(r"^- (.*)$", body, re.MULTILINE)]))
    return out


def test_the_od_list_numbers_its_choices_in_order():
    names = [n for n, _ in _ods()]
    assert names and names == [f"OD-{i}" for i in range(1, len(names) + 1)]


def test_each_od_has_two_to_four_options_the_first_recommended_each_with_a_trade_off():
    for name, options in _ods():
        assert 2 <= len(options) <= 4, (name, len(options))
        assert options[0].startswith("**A (recommended):"), name
        assert all("(recommended)" not in o.lower() for o in options[1:]), name
        for o in options:
            assert re.match(r"^\*\*[A-D](?: \(recommended\))?: ", o), (name, o[:40])
            assert "Trade-off:" in o, (name, o[:40])


def test_the_od_list_uses_plain_words():
    text = _od_section()
    assert not re.search(r"\b[DL]-\d+\b", text), "decision or lesson ids"
    assert "`" not in text, "code or paths in backticks"
    assert not re.search(r"\bvrag\.|\.py\b|\.md\b|\.json\b|\.ya?ml\b|\b\w+/\w+\.\w+", text), "a file path or module"
    assert not re.search(r"\b(?:VR-\d{2}|[NW]\d\.\d)\b", text), "node or capability ids"
