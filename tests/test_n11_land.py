"""N1.1: the results-landing tool (vrag.land) checks an untrusted Kaggle zip against the contract, then lands it.

Every guard has a test that makes it fire with one bad thing in an otherwise valid zip (L-2, L-14). The fixture
zips are made up (tests/n11_land_fixtures.py); nothing here is a measured result.
"""
import hashlib
import json
import shutil
import stat
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from n11_land_fixtures import (
    REVISION,
    ROOT,
    RUN,
    TAG,
    Bundle,
    make_repo,
    questions,
    write_zip,
)

from vrag import land as land_mod
from vrag.hosted import HOSTED_LABEL
from vrag.land import EXPECTED_EMBED, EXPECTED_LLM, EXPECTED_RERANK


@pytest.fixture(scope="module")
def base_repo(tmp_path_factory):
    return make_repo(tmp_path_factory.mktemp("base"))


_EXPECTED_CACHE: dict = {}


@pytest.fixture(autouse=True)
def _resolve_the_shared_repo_once(base_repo, monkeypatch):
    """Each distinct (sha, tag) is resolved by the real function once for the shared repo (git forks are slow when the
    machine is busy); private copies of the repo always go through the real function."""
    real = land_mod.resolve_expected

    def cached(repo, expect_sha, tag, rep):
        if Path(repo) != base_repo[0]:
            return real(repo, expect_sha, tag, rep)
        key = (str(repo), expect_sha, tag)  # each module that uses these fixtures has its own shared repo
        if key not in _EXPECTED_CACHE:
            fresh = land_mod.Report()
            _EXPECTED_CACHE[key] = (real(repo, expect_sha, tag, fresh), list(fresh.problems))
        exp, problems = _EXPECTED_CACHE[key]
        rep.problems.extend(problems)
        return exp

    monkeypatch.setattr(land_mod, "resolve_expected", cached)


@pytest.fixture
def env(base_repo, tmp_path):
    """The shared, read-only repo; results land in tmp_path/raw. env = (repo, sha, tmp, raw)."""
    return base_repo[0], base_repo[1], tmp_path, tmp_path / "raw"


@pytest.fixture
def private(base_repo, tmp_path):
    """Own copy of the repo, for tests that edit it or land into its results/raw. Same tuple as env."""
    repo = tmp_path / "repo"
    shutil.copytree(base_repo[0], repo)
    return repo, base_repo[1], tmp_path, repo / "results" / "raw"


def attempt(env, bundle=None, entries=None, symlinks=None, **kw):
    repo, sha, tmp, raw = env
    z = tmp / "n11_results.zip"
    if entries is not None or symlinks is not None:
        write_zip(z, entries if entries is not None else (bundle or Bundle(sha)).entries(), symlinks)
    else:
        (bundle or Bundle(sha)).write_zip(z)
    kw.setdefault("tag", TAG)
    kw.setdefault("raw", None if raw == repo / "results" / "raw" else raw)
    return land_mod.land(z, repo, **kw)


def has(res, *needles):
    return any(all(n in p for n in needles) for p in res.report.problems)


def refused(res, env):
    return bool(res.report.problems) and not env[3].exists()


def tmp_dirs_left(tmp):
    return [p for p in tmp.iterdir() if p.name.startswith("vrag-land-")]


# ---------- the happy paths ----------


def test_a_valid_zip_passes_and_lands_where_the_tests_look(private):
    repo, sha, _, raw = private
    res = attempt(private)
    assert res.report.problems == []
    assert res.status == "complete" and res.run == RUN
    assert raw == repo / "results" / "raw"  # the default destination, which the contract tests read
    for rep in ("r0", "r1", "norerank"):
        for name in ("config.json", "summary.json", "turns.jsonl", "spans.jsonl"):
            assert (raw / f"{RUN}-{rep}" / name).is_file()
    assert (raw / f"{RUN}-session.json").is_file() and (raw / f"{RUN}-vllm.log").is_file()
    record = json.loads((raw / f"{RUN}-landing.json").read_text())
    assert record["status"] == "complete" and record["expected_git_sha"] == sha and record["failed_step"] is None
    assert record["zip_sha256"] == hashlib.sha256((private[2] / "n11_results.zip").read_bytes()).hexdigest()
    b = Bundle(sha)  # what landed is byte for byte what the zip held
    assert (raw / f"{RUN}-r0" / "turns.jsonl").read_bytes() == b.files[f"{RUN}-r0/turns.jsonl"]


def test_a_failed_run_lands_labelled_partial(env):
    _repo, sha, _, raw = env
    b = Bundle(sha, failed_step="eval-r1", reps=("r0",))  # died after the baseline
    res = attempt(env, b)
    assert res.report.problems == [] and res.status == "partial"
    record = json.loads((raw / f"{RUN}-landing.json").read_text())
    assert record["status"] == "partial" and record["failed_step"] == "eval-r1" and record["error"]
    assert "PARTIAL" in land_mod.compute_log_row(res) and "eval-r1" in land_mod.compute_log_row(res)
    assert not (raw / f"{RUN}-r1").exists()


def test_a_failed_run_with_no_run_folders_at_all_still_lands(env):
    res = attempt(env, Bundle(env[1], failed_step="install", reps=()))
    assert res.report.problems == [] and res.status == "partial"


def test_partial_still_checks_the_folders_that_exist(env):
    b = Bundle(env[1], failed_step="eval-r1", reps=("r0",))
    b.edit_turns("r0", lambda rows: rows.pop())
    assert has(attempt(env, b), "question(s) missing")


def test_partial_with_a_half_written_run_folder_is_refused(env):
    b = Bundle(env[1], failed_step="eval-norerank")
    del b.files[f"{RUN}-r1/spans.jsonl"]
    assert has(attempt(env, b), f"{RUN}-r1 lacks spans.jsonl")


def test_a_zip_with_no_run_files_is_refused(env):
    z = env[2] / "n11_results.zip"
    write_zip(z, {})
    res = land_mod.land(z, env[0], tag=TAG, raw=env[3])
    assert res.report.problems == ["zip: no run files"] and refused(res, env)


def test_a_missing_run_is_refused_when_nothing_failed(env):
    b = Bundle(env[1], reps=("r0", "r1"))
    assert has(attempt(env, b), "norerank is missing")


def test_failed_step_must_be_present_and_explained(env):
    b = Bundle(env[1])
    b.edit(f"{RUN}-session.json", lambda s: s.pop("failed_step"))
    assert has(attempt(env, b), "failed_step is missing")
    b = Bundle(env[1], failed_step="eval-r0")
    b.edit(f"{RUN}-session.json", lambda s: s.pop("error"))
    assert has(attempt(env, b), "error must say what failed")
    for blank in ("", "   "):
        b = Bundle(env[1])
        b.edit(f"{RUN}-session.json", lambda s, blank=blank: s.update(failed_step=blank))
        res = attempt(env, b)
        assert has(res, "failed_step must be null or a step name") and res.status == "complete", repr(blank)


# ---------- per-question records ----------


def test_missing_questions_are_named(env):
    b = Bundle(env[1])
    b.edit_turns("r1", lambda rows: [rows.pop(5) for _ in range(3)])
    res = attempt(env, b)
    assert has(res, f"{RUN}-r1/turns.jsonl", "3 question(s) missing", "k8s-006") and has(res, "97 turns")
    assert refused(res, env)


def test_extra_and_duplicate_ids_are_refused(env):
    b = Bundle(env[1])
    b.edit_turns("r0", lambda rows: rows[-1].update(question_id="k8s-999"))
    res = attempt(env, b)
    assert has(res, "id(s) not in the question set", "k8s-999") and has(res, "question(s) missing", "k8s-100")
    b = Bundle(env[1])
    b.edit_turns("r0", lambda rows: rows.append(dict(rows[0])))
    res = attempt(env, b)
    assert has(res, "duplicate question id", "k8s-001") and has(res, "101 turns")


def test_a_turn_line_that_is_not_an_object_is_a_problem_not_a_crash(env):
    b = Bundle(env[1])
    b.files[f"{RUN}-r0/turns.jsonl"] += b"[1, 2]\n"
    res = attempt(env, b)
    assert has(res, "turns.jsonl: line 101 is not an object")


def test_turns_without_ids_do_not_crash_the_check(env):
    b = Bundle(env[1])

    def mangle(rows):
        del rows[0]["question_id"], rows[1]["question_id"]
        rows[2].update(question_id=rows[3]["question_id"])  # a duplicate string id next to two missing ones

    b.edit_turns("r0", mangle)
    res = attempt(env, b)
    assert has(res, "duplicate question id") and has(res, "question_id must be a string")


def test_every_turn_field_is_required_and_typed(env):
    for key in ("trace_id", "question_id", "question", "transcript", "answer", "config_id", "label", "retrieved_ids",
                "cited_ids", "citation_problems", "correct", "citation_ok", "evidence_match", "grounded_correct",
                "citation_check_ok", "evidence_cited", "abstained", "evidence_retrieved", "evidence_in_search", "wer",
                "error", "finish_reason", "degenerate", "min_logprob", "logprob_ok"):
        b = Bundle(env[1])
        b.edit_turns("r0", lambda rows, key=key: rows[3].pop(key))
        assert attempt(env, b).report.problems, f"dropping {key} was not noticed"
    b = Bundle(env[1])
    b.edit_turns("r0", lambda rows: rows[0].update(grounded_correct="yes"))
    assert has(attempt(env, b), "k8s-001: grounded_correct must be true or false")


def test_question_text_must_be_the_one_in_the_set(env):
    b = Bundle(env[1])
    b.edit_turns("r0", lambda rows: rows[2].update(question="Something else?", transcript="Something else?"))
    assert has(attempt(env, b), "question text is not the one in the question set")


def test_turns_must_carry_the_runs_label_and_config(env):
    b = Bundle(env[1])
    b.edit_turns("r0", lambda rows: rows[2].update(config_id="other"))
    assert has(attempt(env, b), "config_id or label differs")


def test_retrieved_ids_are_bounded_by_k_final(env):
    b = Bundle(env[1])
    b.edit_turns("r0", lambda rows: rows[4].update(retrieved_ids=[]))
    assert has(attempt(env, b), "0 retrieved ids")
    b = Bundle(env[1])
    b.edit_turns("r0", lambda rows: rows[4].update(retrieved_ids=list("abcdef")))
    assert has(attempt(env, b), "6 retrieved ids")


@pytest.mark.parametrize("edit, needle", [
    # each case breaks exactly one rule: the other flags are set so that no second rule can also fire
    ({"grounded_correct": True, "correct": False, "evidence_match": True, "citation_check_ok": True}, "grounded_correct without"),
    ({"grounded_correct": True, "correct": True, "evidence_match": False, "citation_check_ok": True}, "grounded_correct without"),
    ({"grounded_correct": True, "correct": True, "evidence_match": True, "citation_check_ok": False}, "grounded_correct without"),
    ({"correct": True, "abstained": True}, "correct although abstained"),
    ({"citation_ok": True, "citation_check_ok": False, "abstained": False}, "citation_ok without"),
    ({"citation_ok": True, "citation_check_ok": True, "abstained": True}, "citation_ok without"),
    ({"error": "HTTP 500", "correct": True}, "LLM error turn is scored as a success"),
    ({"error": "HTTP 500", "grounded_correct": True}, "LLM error turn is scored as a success"),
    ({"error": "HTTP 500", "citation_ok": True}, "LLM error turn is scored as a success"),
    ({"error": "HTTP 500", "citation_check_ok": True}, "LLM error turn is scored as a success"),
])
def test_scores_must_agree_with_each_other(env, edit, needle):
    b = Bundle(env[1])
    base = {"correct": False, "citation_ok": False, "evidence_match": False, "grounded_correct": False,
            "citation_check_ok": False, "abstained": False, "error": None}
    b.edit_turns("r0", lambda rows: rows[0].update({**base, **edit}))
    assert has(attempt(env, b), needle)


def test_an_error_turn_with_no_scores_set_is_fine_and_a_clean_turn_is_not_flagged(env):
    b = Bundle(env[1])
    b.edit_turns("r0", lambda rows: rows[0].update(error="HTTP 500", correct=False, citation_ok=False, evidence_match=False,
                                                   grounded_correct=False, citation_check_ok=False))
    res = attempt(env, b, check_only=True)
    assert not has(res, "LLM error turn is scored as a success") and not has(res, "without")


@pytest.mark.parametrize("key", ["retrieved_ids", "cited_ids", "citation_problems"])
def test_turn_lists_must_hold_strings(env, key):
    b = Bundle(env[1])
    b.edit_turns("r0", lambda rows: rows[0].update({key: ["a", 7]}))
    assert has(attempt(env, b), "k8s-001", f"{key} must be a list of strings")


def test_the_transcript_must_equal_the_question_in_text_mode(env):
    b = Bundle(env[1])
    b.edit_turns("r0", lambda rows: rows[2].update(transcript="not the question"))
    assert has(attempt(env, b), "transcript must equal the question")


def test_wer_is_null_in_text_mode(env):
    b = Bundle(env[1])
    b.edit_turns("r0", lambda rows: rows[0].update(wer=0.1))
    assert has(attempt(env, b), "wer must be null")


def test_nan_is_not_valid_json(env):
    b = Bundle(env[1])
    b.files[f"{RUN}-r0/summary.json"] = b.files[f"{RUN}-r0/summary.json"].replace(b'"abstained"', b'"x": NaN, "abstained"')
    assert has(attempt(env, b), "summary.json: not valid JSON")
    b = Bundle(env[1])
    b.files[f"{RUN}-r0/turns.jsonl"] = b.files[f"{RUN}-r0/turns.jsonl"].replace(b'"wer": null', b'"wer": Infinity', 1)
    assert has(attempt(env, b), "turns.jsonl: line 1 is not valid JSON")
    b = Bundle(env[1])
    b.files[f"{RUN}-r0/turns.jsonl"] += b"not json\n"
    assert has(attempt(env, b), "is not valid JSON")


# ---------- spans ----------


@pytest.mark.parametrize("stage", ["embed", "search", "llm", "cite"])
def test_every_pipeline_stage_must_have_a_span_for_each_turn(env, stage):
    b = Bundle(env[1])
    spans = [json.loads(x) for x in b.files[f"{RUN}-r0/spans.jsonl"].decode().splitlines()]
    dropped = [s for s in spans if not (s["trace_id"].endswith("k8s-001") and s["stage"] == stage)]
    b.files[f"{RUN}-r0/spans.jsonl"] = "".join(json.dumps(s) + "\n" for s in dropped).encode()
    assert has(attempt(env, b), f"lacks stage(s) ['{stage}']")


def test_spans_must_cover_the_turns_trace_ids(env):
    b = Bundle(env[1])
    b.files[f"{RUN}-r0/spans.jsonl"] = b"".join(b.files[f"{RUN}-r0/spans.jsonl"].splitlines(keepends=True)[:-9])
    assert has(attempt(env, b), "spans cover")


@pytest.mark.parametrize("key, value", [("trace_id", 5), ("stage", 5), ("start_ms", "x"), ("dur_ms", "x"), ("ok", "yes"),
                                        ("config_id", "other"), ("dur_ms", True), ("start_ms", None)])
def test_each_span_field_is_typed(env, key, value):
    b = Bundle(env[1])
    rows = [json.loads(x) for x in b.files[f"{RUN}-r0/spans.jsonl"].decode().splitlines()]
    rows[0][key] = value
    b.files[f"{RUN}-r0/spans.jsonl"] = "".join(json.dumps(r) + "\n" for r in rows).encode()
    assert has(attempt(env, b), "a span lacks"), key


# ---------- summary ----------


@pytest.mark.parametrize("key", ["answer_correctness", "citation_accuracy", "exact_evidence_match", "grounded_correct",
                                 "citation_check_pass_rate", "retrieval_hit_at_k", "retrieval_hit_at_search_k"])
def test_each_summary_rate_must_match_the_turns(env, key):
    b = Bundle(env[1])
    b.edit(f"{RUN}-r0/summary.json", lambda s: s.update({key: (s[key] + 0.25) % 1.0}))
    assert has(attempt(env, b), "summary.json", key, "but the turns give")


@pytest.mark.parametrize("key, value", [("n_questions", 99), ("abstained", 1000), ("rubric_version", "vrag-evalkit-2"),
                                        ("simulated", True), ("label", "other"), ("config_id", "other")])
def test_summary_header_fields(env, key, value):
    b = Bundle(env[1])
    b.edit(f"{RUN}-r1/summary.json", lambda s: s.update({key: value}))
    assert attempt(env, b).report.problems


def test_prereg_block_must_hold_the_thresholds_and_honest_flags(env):
    b = Bundle(env[1])
    b.edit(f"{RUN}-r0/summary.json", lambda s: s.pop("prereg"))
    assert has(attempt(env, b), "prereg block missing")
    for key in ("answer_correctness", "grounded_correct"):
        b = Bundle(env[1])
        b.edit(f"{RUN}-r0/summary.json", lambda s, key=key: s["prereg"].update({f"{key}_min": 0.5}))
        assert has(attempt(env, b), f"prereg.{key}_min")
        b = Bundle(env[1])
        b.edit(f"{RUN}-r0/summary.json", lambda s, key=key: s["prereg"].update({f"{key}_pass": not s["prereg"][f"{key}_pass"]}))
        assert has(attempt(env, b), f"prereg.{key}_pass")


def _set_rates(b, rep, n_correct, n_grounded):
    """Make `rep` hold n_correct correct and n_grounded grounded-correct turns, with a summary that matches."""
    def edit(rows):
        for i, r in enumerate(rows):
            grounded = i < n_grounded
            r.update(correct=i < n_correct, grounded_correct=grounded, evidence_match=grounded, citation_ok=grounded,
                     citation_check_ok=grounded, abstained=False, error=None)

    b.edit_turns(rep, edit)
    b.resummarize(rep)


@pytest.mark.parametrize("n_correct, n_grounded", [(80, 0), (90, 90), (79, 0), (89, 89), (100, 100)])
def test_the_prereg_flags_are_inclusive_at_the_threshold(env, n_correct, n_grounded):
    b = Bundle(env[1])
    for rep in ("r0", "r1", "norerank"):
        _set_rates(b, rep, n_correct, n_grounded)
    res = attempt(env, b, check_only=True)
    assert res.report.problems == []
    pre = res.summaries["r0"]["prereg"]
    assert pre["answer_correctness_pass"] is (n_correct >= 80) and pre["grounded_correct_pass"] is (n_grounded >= 90)


def test_the_seeded_rerun_gap_is_printed_against_the_two_point_bound(env, capsys):
    for n1, verdict in ((92, "2.0 pp apart (prereg bound 2 pp: ok)"), (93, "3.0 pp apart (prereg bound 2 pp: FAIL)")):
        b = Bundle(env[1])
        _set_rates(b, "r0", 90, 90)
        _set_rates(b, "r1", n1, 90)
        res = attempt(env, b, check_only=True)
        assert res.report.problems == []
        assert f"seeded rerun answer_correctness: {verdict}" in "\n".join(land_mod.results_table(res))


def test_a_run_that_misses_the_prereg_still_lands(env):
    res = attempt(env)  # the fixture's fake LLM scores near zero: published pass or fail
    assert res.report.problems == [] and res.summaries["r0"]["prereg"]["grounded_correct_pass"] is False


# ---------- config and provenance ----------


PINNED = {"run_id": "other", "config_id": "other", "backend": "fake", "label": "fake (simulated)", "simulated": True,
          "retrieval": "fake", "embed_model": "other/embed", "corpus_commit": "0" * 40, "questions_sha256": "0" * 64,
          "rubric_version": "vrag-evalkit-2", "git_sha": "0" * 40, "temperature": 0.7, "llm_model": "other/llm"}


@pytest.mark.parametrize("key", sorted(PINNED))
def test_config_fields_are_pinned_whatever_the_other_runs_say(env, key):
    b = Bundle(env[1])
    for rep in ("r0", "r1", "norerank"):  # all three alike, so no comparison between runs can be what fires
        b.edit(f"{RUN}-{rep}/config.json", lambda c: c.update({key: PINNED[key]}))
    res = attempt(env, b)
    for rep in ("r0", "r1", "norerank"):
        assert has(res, f"{RUN}-{rep}/config.json: {key} is {PINNED[key]!r}, expected"), (key, rep)


@pytest.mark.parametrize("rep, key, value, needle", [
    ("r0", "rerank_model", "other/rerank", "rerank_model is 'other/rerank'"),
    ("r0", "rerank_model", None, "rerank_model is None"),
    ("norerank", "rerank_model", EXPECTED_RERANK, f"rerank_model is {EXPECTED_RERANK!r}"),
    ("r0", "rerank_precision", None, "does not fit this run"),
    ("norerank", "rerank_precision", "float16", "does not fit this run"),
    ("r0", "embed_precision", "bfloat16", "embed_precision 'bfloat16' is not float16 or float32"),
    ("r0", "rerank_precision", "int8", "rerank_precision 'int8' is not float16 or float32"),
    ("r0", "embed_precision", None, "embed_precision missing"),
    ("r0", "llm_base_url", None, "llm_base_url missing"),
    ("r0", "llm_extra_body", "", "llm_extra_body must be null or an object"),
    ("r0", "llm_extra_body", ["x"], "llm_extra_body must be null or an object"),
])
def test_other_config_rules(env, rep, key, value, needle):
    b = Bundle(env[1])
    b.edit(f"{RUN}-{rep}/config.json", lambda c: c.update({key: value}))
    assert has(attempt(env, b), f"{RUN}-{rep}/config.json", needle)


@pytest.mark.parametrize("key", ["seed", "k_search", "k_final", "max_chars", "n_chunks"])
@pytest.mark.parametrize("value", ["5", True, -1, 1.5, None])
def test_the_integer_settings_are_non_negative_integers(env, key, value):
    b = Bundle(env[1])
    b.edit(f"{RUN}-r0/config.json", lambda c: c.update({key: value}))
    assert has(attempt(env, b), f"{RUN}-r0/config.json: {key} must be a non-negative integer")


def test_the_integer_settings_accept_zero_and_real_values(env):
    b = Bundle(env[1])
    b.edit(f"{RUN}-r0/config.json", lambda c: c.update(seed=0, k_search=20))
    assert attempt(env, b).report.problems == []


@pytest.mark.parametrize("key", ["git_sha", "questions_sha256", "corpus_commit", "embed_model", "llm_model", "llm_extra_body",
                                 "seed", "label", "config_id", "simulated", "backend", "retrieval", "temperature"])
def test_config_keys_must_exist(env, key):
    b = Bundle(env[1])
    b.edit(f"{RUN}-r1/config.json", lambda c: c.pop(key))
    assert attempt(env, b).report.problems, key


def test_git_sha_must_be_the_expected_commit(env):
    b = Bundle("f" * 40)
    res = attempt(env, b)
    assert has(res, "git_sha", "expected") and refused(res, env)
    b = Bundle(env[1])
    b.edit(f"{RUN}-norerank/config.json", lambda c: c.update(git_sha="e" * 40))
    assert has(attempt(env, b), "norerank/config.json: git_sha")


def test_the_session_commit_must_be_the_expected_one(env):
    b = Bundle(env[1])
    b.edit(f"{RUN}-session.json", lambda s: s.update(commit="d" * 40))
    assert has(attempt(env, b), "commit", "is not the expected")
    b = Bundle(env[1])
    b.edit(f"{RUN}-session.json", lambda s: s.pop("commit"))
    assert has(attempt(env, b), "session.json: commit")
    assert attempt(env, Bundle(env[1])).report.problems == []


RERUN_KEYS = {"embed_precision": "float32", "rerank_precision": "float32", "seed": 1, "k_search": 7, "k_final": 4,
              "max_chars": 1000, "n_chunks": 7, "llm_base_url": "http://127.0.0.1:9000/v1"}


@pytest.mark.parametrize("key", sorted(RERUN_KEYS))
def test_a_rerun_that_differs_from_the_baseline_is_refused(env, key):
    b = Bundle(env[1])
    b.edit(f"{RUN}-r1/config.json", lambda c: c.update({key: RERUN_KEYS[key]}))
    res = attempt(env, b)
    assert has(res, "the seeded rerun differs from the baseline", f"config.{key}"), key


NOR_KEYS = {k: v for k, v in RERUN_KEYS.items() if k != "rerank_precision"}


@pytest.mark.parametrize("key", sorted(NOR_KEYS))
def test_the_no_rerank_run_must_share_the_baseline_setup(env, key):
    b = Bundle(env[1])
    b.edit(f"{RUN}-norerank/config.json", lambda c: c.update({key: NOR_KEYS[key]}))
    assert has(attempt(env, b), "the no-rerank run differs from the baseline", f"config.{key}"), key


def test_runs_that_agree_with_each_other_give_no_comparison_problem(env):
    res = attempt(env, check_only=True)
    assert not has(res, "differs from the baseline")


def test_a_missing_rerun_is_not_compared_when_the_run_failed(env):
    b = Bundle(env[1], failed_step="eval-r1", reps=("r0", "norerank"))
    b.edit(f"{RUN}-norerank/config.json", lambda c: c.update(seed=9))
    assert has(attempt(env, b), "the no-rerank run differs from the baseline", "config.seed")


def test_norerank_must_have_no_reranker_and_the_others_must(env):
    b = Bundle(env[1])
    b.edit(f"{RUN}-norerank/config.json", lambda c: c.update(rerank_model=EXPECTED_RERANK, rerank_precision="float16"))
    assert has(attempt(env, b), "rerank_model")
    b = Bundle(env[1])
    b.edit(f"{RUN}-r0/config.json", lambda c: c.update(rerank_model=None, rerank_precision=None))
    assert has(attempt(env, b), "rerank_model")


@pytest.mark.parametrize("key", ["provider", "repo_tag", "run", "llm_model", "llm_serve_args", "vllm_spec", "vllm", "torch",
                                 "torch_cuda", "transformers", "sentence_transformers", "kernel_python", "finished_at",
                                 "driver_cuda", "session_hours", "gpus", "prereg_sha256", "model_revisions", "commit",
                                 "model_licences", "steps_min", "error", "error_tail", "install_branch",
                                 "cuda_device_order", "hf_token_set"])
def test_every_session_field_is_required(env, key):
    b = Bundle(env[1])
    b.edit(f"{RUN}-session.json", lambda s: s.pop(key))
    assert has(attempt(env, b), "session.json"), key


@pytest.mark.parametrize("key, value, needle", [
    ("provider", "colab", "provider must be 'kaggle'"), ("run", "n11-20250101T000000Z", "run is"),
    ("repo_tag", "main", "repo_tag is"), ("llm_serve_args", "--dtype half --seed 0", "prefix caching"),
    ("llm_serve_args", "", "llm_serve_args must be"), ("driver_cuda", "12.4", "driver_cuda must be a number"),
    ("driver_cuda", float("nan"), "not valid JSON"), ("session_hours", -1, "session_hours"),
    ("session_hours", 30, "session_hours"), ("session_hours", "1", "session_hours"),
    ("finished_at", "yesterday", "finished_at must look like"),
    ("gpus", [], "gpus must be a non-empty list"), ("gpus", "Tesla T4", "gpus must be a non-empty list"),
    ("gpus", ["Tesla T4"], "gpu entry"), ("gpus", ["Tesla T4, , 15360 MiB"], "gpu entry"),
    ("gpus", ["Tesla T4, driver, 15360 MiB"], "gpu entry"), ("gpus", ["Tesla T4, 550.54.15, big"], "gpu entry"),
    ("gpus", [", 550.54.15, 15360 MiB"], "gpu entry"), ("gpus", [7], "gpu entry"),
    ("prereg_sha256", "abc", "prereg_sha256 must be"), ("prereg_sha256", "0" * 64, "is not the prereg at the expected commit"),
    ("model_revisions", ["x"], "model_revisions must map"),
    ("model_revisions", {EXPECTED_LLM: "1" * 40, EXPECTED_EMBED: "2" * 40}, f"model_revisions[{EXPECTED_RERANK!r}]"),
    ("model_revisions", {**REVISION, EXPECTED_LLM: "main"}, f"model_revisions[{EXPECTED_LLM!r}]"),
    ("model_revisions", {**REVISION, EXPECTED_EMBED: "2" * 39}, f"model_revisions[{EXPECTED_EMBED!r}]"),
    ("model_revisions", {**REVISION, EXPECTED_RERANK: "G" * 40}, f"model_revisions[{EXPECTED_RERANK!r}]"),
    ("model_revisions", {**REVISION, EXPECTED_LLM: "1" * 40}, f"model_revisions[{EXPECTED_LLM!r}]"),
    ("model_revisions", {**REVISION, EXPECTED_EMBED: "2" * 40}, f"model_revisions[{EXPECTED_EMBED!r}]"),
    ("model_revisions", {**REVISION, EXPECTED_RERANK: "3" * 40}, f"model_revisions[{EXPECTED_RERANK!r}]"),
])
def test_session_provenance_is_checked(env, key, value, needle):
    b = Bundle(env[1])
    b.edit(f"{RUN}-session.json", lambda s: s.update({key: value}))
    assert has(attempt(env, b), needle)


def test_the_llm_must_be_the_one_the_owner_chose_in_d8(env):
    b = Bundle(env[1])
    b.edit(f"{RUN}-session.json", lambda s: s.update(llm_model="other/llm", model_revisions={**REVISION, "other/llm": "9" * 40}))
    assert has(attempt(env, b), "session.json: llm_model is 'other/llm', D-8 says")
    b = Bundle(env[1])
    b.edit(f"{RUN}-r1/config.json", lambda c: c.update(llm_model="other/llm"))
    assert has(attempt(env, b), f"{RUN}-r1/config.json: llm_model is 'other/llm'")
    b = Bundle(env[1])  # session and configs agree on another model: only D-8 can object
    b.edit(f"{RUN}-session.json", lambda s: s.update(llm_model="other/llm", model_revisions={**REVISION, "other/llm": "9" * 40}))
    for rep in ("r0", "r1", "norerank"):
        b.edit(f"{RUN}-{rep}/config.json", lambda c: c.update(llm_model="other/llm"))
    res = attempt(env, b)
    assert all(has(res, f"{RUN}-{rep}/config.json: llm_model is 'other/llm'") for rep in ("r0", "r1", "norerank"))


def test_the_session_file_is_required(env):
    b = Bundle(env[1])
    del b.files[f"{RUN}-session.json"]
    assert has(attempt(env, b), "session.json is missing")


def test_prereg_is_compared_at_the_expected_commit_not_the_working_tree(private):
    repo = private[0]
    (repo / "docs" / "prereg.md").write_text("edited after the tag\n")  # the tag still holds the original
    assert attempt(private).report.problems == []


# ---------- what the zip is expected to match ----------


def test_expected_sha_can_come_from_the_tag_the_notebook_clones(env):
    assert land_mod.notebook_tag(env[0]) == TAG
    res = attempt(env, tag=None)  # no argument: the notebook's REPO_TAG
    assert res.report.problems == [] and res.expected.tag == TAG and res.expected.sha == env[1]
    assert res.expected.source == f"git {env[1][:12]}"


def test_the_question_set_at_the_commit_must_be_the_100(private):
    repo = private[0]
    rows = (repo / "data" / "questions" / "k8s_text_v1.jsonl").read_text().splitlines()
    no_question = [json.dumps({"id": f"k8s-{i:03d}"}) for i in range(1, 101)]
    for bad in (rows[:-1], rows + [rows[0]], rows[:-1] + [rows[0]], ["not json"], ['{"id": "x"}'], no_question):
        (repo / "data" / "questions" / "k8s_text_v1.jsonl").write_text("\n".join(bad) + "\n")
        res = attempt(private, expect_sha="d" * 40, tag=None, bundle=Bundle("d" * 40))  # sha not in the clone: working tree
        assert has(res, "expected: the question set"), bad[:1]
        assert len(res.report.problems) == 1, "nothing is checked against a question set that cannot be read"


def _errored(rows, n=3):
    for r in rows[:n]:
        r.update(error="request failed: timed out", answer="", correct=False, citation_ok=False, evidence_match=False,
                 grounded_correct=False, citation_check_ok=False, abstained=False, finish_reason=None, degenerate=None,
                 min_logprob=None, logprob_ok=None)


def test_llm_error_turns_are_noted_not_dropped_and_only_land_as_a_failed_step(private, capsys):
    repo, sha, tmp, _ = private
    b = Bundle(sha, failed_step="eval-r0", reps=("r0",))  # evaluate run exits non-zero on any LLM error (D-13)
    b.edit_turns("r0", _errored)
    b.resummarize("r0")
    assert "prereg" not in b.json(f"{RUN}-r0/summary.json") and b.json(f"{RUN}-r0/summary.json")["n_llm_errors"] == 3
    b.write_zip(tmp / "n11_results.zip")
    assert land_mod.main([str(tmp / "n11_results.zip"), "--repo", str(repo), "--tag", TAG, "--check"]) == 0
    out = capsys.readouterr().out
    assert f"NOTE: {RUN}-r0: 3 of 100 turn(s) ended in an LLM error" in out and "every turn" not in out
    assert "PASS (partial: failed_step=eval-r0)" in out
    b = Bundle(sha, failed_step="eval-r0", reps=("r0",))
    b.edit_turns("r0", lambda rows: _errored(rows, 100))
    b.resummarize("r0")
    res = attempt(private, b, check_only=True)
    assert res.report.problems == [] and any("every turn: was the model server down?" in n for n in res.report.notes)


def test_a_complete_run_with_an_llm_error_is_refused(env):
    b = Bundle(env[1])
    b.edit_turns("r1", lambda rows: _errored(rows, 1))
    b.resummarize("r1")
    res = attempt(env, b)
    assert has(res, f"{RUN}-r1/summary.json: 1 LLM error(s) but failed_step is null") and refused(res, env)


def test_a_prereg_verdict_over_a_run_with_llm_errors_is_refused(env):
    b = Bundle(env[1], failed_step="eval-r0", reps=("r0",))
    b.edit_turns("r0", _errored)
    b.resummarize("r0")
    b.edit(f"{RUN}-r0/summary.json", lambda s: s.update(prereg={"answer_correctness_min": 0.8}))
    assert has(attempt(env, b), f"{RUN}-r0/summary.json: a prereg block over a run with 3 LLM error(s)")


def test_the_notebooks_tag_is_the_repo_tag_the_session_must_name_when_no_argument_is_given(env):
    b = Bundle(env[1])
    b.edit(f"{RUN}-session.json", lambda s: s.update(repo_tag="main"))
    assert has(attempt(env, b, tag=None), "repo_tag is 'main', expected 'n11-measured-v2'")
    assert not has(attempt(env, b, tag=None, expect_sha=env[1]), "repo_tag"), "a bare sha names no tag to compare"


def test_a_missing_tag_is_a_problem_unless_a_sha_is_given(env):
    res = attempt(env, tag="n11-nope")
    assert has(res, "does not exist") and refused(res, env)


def test_an_expected_sha_alone_works_and_must_be_40_hex(env):
    res = attempt(env, tag=None, expect_sha=env[1])
    assert res.report.problems == []
    res = attempt(env, tag=None, expect_sha="abc123")
    assert has(res, "not a 40-hex git sha")
    res = attempt(env, tag=None, expect_sha=env[1].upper())
    assert has(res, "not a 40-hex git sha")
    for bad in (env[1] + "0", env[1] + "z", "z" + env[1][1:], env[1][:39] + " "):
        assert has(attempt(env, tag=None, expect_sha=bad), "not a 40-hex git sha"), repr(bad)


def test_a_tag_and_a_sha_that_disagree_are_refused(env):
    res = attempt(env, tag=TAG, expect_sha="a" * 40)
    assert has(res, "but --expect-sha is")


def test_a_sha_outside_the_clone_falls_back_to_the_working_tree_files(private):
    unknown = "c" * 40
    res = attempt(private, bundle=Bundle(unknown), tag=None, expect_sha=unknown)
    assert res.report.problems == [] and res.expected.source.startswith("working tree")
    (private[0] / "data" / "questions" / "k8s_text_v1.jsonl").write_text("{}\n")  # no longer what the run used
    assert attempt(private, bundle=Bundle(unknown), tag=None, expect_sha=unknown).report.problems


# ---------- D-2: hosted output is refused ----------


def _hosted_turn_label(b):
    b.edit_turns("r1", lambda rows: rows[50].update(label=HOSTED_LABEL))


@pytest.mark.parametrize("name, mutate", [
    ("config label", lambda b: b.edit(f"{RUN}-r0/config.json", lambda c: c.update(label=HOSTED_LABEL))),
    ("summary label", lambda b: b.edit(f"{RUN}-r0/summary.json", lambda c: c.update(label=HOSTED_LABEL))),
    ("one turn label", _hosted_turn_label),
    ("backend", lambda b: b.edit(f"{RUN}-r0/config.json", lambda c: c.update(backend="hosted"))),
    ("nvidia url", lambda b: b.edit(f"{RUN}-r0/config.json", lambda c: c.update(llm_base_url="https://integrate.api.nvidia.com/v1"))),
    ("other public url", lambda b: b.edit(f"{RUN}-norerank/config.json", lambda c: c.update(llm_base_url="https://api.example.com/v1"))),
    ("session url", lambda b: b.edit(f"{RUN}-session.json", lambda s: s.update(llm_serve_args="--base-url https://build.nvidia.com/x"))),
])
def test_hosted_output_is_refused_and_nothing_lands(env, name, mutate):
    b = Bundle(env[1])
    mutate(b)
    res = attempt(env, b)
    assert has(res, "D-2") and refused(res, env), name
    assert not tmp_dirs_left(env[2])


def test_hosted_answer_text_never_reaches_results(env):
    b = Bundle(env[1])
    b.edit_turns("r0", lambda rows: rows[0].update(label=HOSTED_LABEL, answer="HOSTED ANSWER TEXT"))
    res = attempt(env, b)
    assert refused(res, env)
    assert not [p for p in env[2].rglob("*") if p.is_file() and p.suffix != ".zip" and b"HOSTED ANSWER TEXT" in p.read_bytes()]


def test_a_hosted_cache_folder_in_the_zip_is_refused(env):
    b = Bundle(env[1])
    res = attempt(env, entries={**b.entries(), "results/raw/cache/hosted/x/turns.jsonl": b"{}"})
    assert has(res, "hosted cache content (D-2)") and refused(res, env)


def test_a_label_that_is_not_open_weights_is_refused(env):
    b = Bundle(env[1])
    b.edit_turns("r0", lambda rows: rows[0].update(label="fake (simulated)"))
    assert has(attempt(env, b), "config_id or label differs")


# ---------- the zip is untrusted ----------


def _valid(env):
    return Bundle(env[1]).entries()


@pytest.mark.parametrize("name", [
    "../evil.json", "results/raw/../../evil.json", "/etc/evil.json", "/results/raw/x", "C:/evil.json", "C:evil.json",
    "results/raw/./x.json", "results\\raw\\x.json", "results/raw/" + RUN + "-r0/..",
])
def test_names_that_escape_are_refused_and_nothing_is_written(env, name):
    res = attempt(env, entries={**_valid(env), name: b"x"})
    assert refused(res, env) and any(w in p for p in res.report.problems for w in ("traversal", "absolute", "backslash")), name
    assert not (env[2] / "evil.json").exists() and not tmp_dirs_left(env[2])


def test_symlinks_are_refused(env):
    res = attempt(env, entries=_valid(env), symlinks={f"results/raw/{RUN}-r0/turns.link": "/etc/passwd"})
    assert has(res, "symlink") and refused(res, env)
    assert len(res.report.problems) == 1, "refused at the member check, before anything is extracted or validated"
    z = env[2] / "n11_results.zip"  # a symlink in the place of a real file
    entries = {k: v for k, v in _valid(env).items() if not k.endswith("-r0/summary.json")}
    write_zip(z, entries, {f"results/raw/{RUN}-r0/summary.json": "/etc/passwd"})
    assert has(land_mod.land(z, env[0], tag=TAG, raw=env[3]), "symlink")


def test_nothing_is_extracted_from_a_zip_with_a_bad_member(env, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("extract was called for a zip with a bad member")

    monkeypatch.setattr(land_mod, "extract", boom)
    res = attempt(env, entries=_valid(env), symlinks={f"results/raw/{RUN}-r0/turns.link": "/etc/passwd"})
    assert has(res, "symlink") and refused(res, env)
    assert has(attempt(env, entries={**_valid(env), "../evil.json": b"x"}), "traversal")


@pytest.mark.parametrize("kind", [stat.S_IFIFO, stat.S_IFCHR, stat.S_IFBLK, stat.S_IFSOCK])
def test_special_files_are_refused(env, kind):
    entries = {k: v for k, v in _valid(env).items() if not k.endswith("-vllm.log")}  # the special file takes its name
    z = env[2] / "n11_results.zip"
    write_zip(z, entries)
    with zipfile.ZipFile(z, "a") as zf:
        info = zipfile.ZipInfo(f"results/raw/{RUN}-vllm.log")  # an allowed name, so only the file type is wrong
        info.create_system = 3
        info.external_attr = (kind | 0o644) << 16
        zf.writestr(info, b"")
    res = land_mod.land(z, env[0], tag=TAG, raw=env[3])
    assert has(res, "special file") and refused(res, env)


def test_encrypted_members_are_refused(env):
    z = env[2] / "n11_results.zip"
    write_zip(z, {f"results/raw/{RUN}-vllm.log": b"x"}, dirs=False)
    data = bytearray(z.read_bytes())  # zipfile clears the bit on write, so set it in both headers by hand
    data[data.index(b"PK\x03\x04") + 6] |= 1
    data[data.index(b"PK\x01\x02") + 8] |= 1
    z.write_bytes(bytes(data))
    assert zipfile.ZipFile(z).infolist()[0].flag_bits & 1
    assert has(land_mod.land(z, env[0], tag=TAG, raw=env[3]), "encrypted")


def test_a_nul_in_a_name_cannot_smuggle_a_path(env):
    z = env[2] / "n11_results.zip"
    write_zip(z, {f"results/raw/{RUN}-vllm.log": b"x"}, dirs=False)
    data = z.read_bytes().replace(f"{RUN}-vllm.log".encode(), f"{RUN}-vl\x00m.log".encode())
    z.write_bytes(data)  # a NUL inside the stored name
    res = land_mod.land(z, env[0], tag=TAG, raw=env[3])
    assert res.report.problems and not env[3].exists()


def test_duplicate_members_are_refused(env):
    z = env[2] / "n11_results.zip"
    write_zip(z, _valid(env))
    with zipfile.ZipFile(z, "a") as zf, pytest.warns(UserWarning):
        zf.writestr(f"results/raw/{RUN}-vllm.log", b"second copy")
    assert has(land_mod.land(z, env[0], tag=TAG, raw=env[3]), "duplicate member")
    z2 = env[2] / "n11_results2.zip"
    write_zip(z2, {**_valid(env), f"results/raw/{RUN}-VLLM.log": b"x"})
    assert has(land_mod.land(z2, env[0], tag=TAG, raw=env[3]), "duplicate member")


@pytest.mark.parametrize("suffix", [".safetensors", ".bin", ".pt", ".gguf", ".pth", ".ckpt", ".onnx", ".h5", ".npz",
                                    ".SAFETENSORS", ".Gguf"])
def test_model_weights_are_refused(env, suffix):
    res = attempt(env, entries={**_valid(env), f"results/raw/{RUN}-r0/model{suffix}": b"\0" * 16})
    assert has(res, "model weights are never landed") and refused(res, env), suffix


@pytest.mark.parametrize("blob", [b"GGUF\x00\x03\x00\x00" + bytes(range(256)) * 4, b"{}\x00{}", b"\xff\xfe\x80 binary"])
def test_binary_content_under_an_allowed_name_is_refused(env, blob):
    b = Bundle(env[1])
    b.files[f"{RUN}-vllm.log"] = blob
    res = attempt(env, b)
    assert has(res, f"{RUN}-vllm.log", "model weights is never landed") and refused(res, env)


def test_weights_hidden_under_a_valid_looking_name_are_still_refused_by_layout(env):
    res = attempt(env, entries={**_valid(env), f"results/raw/{RUN}-r0/turns.jsonl.safetensors": b"x"})
    assert has(res, "model weights")
    res = attempt(env, entries={**_valid(env), "results/raw/weights/model-00001.shard": b"x"})
    assert has(res, "unexpected layout")


@pytest.mark.parametrize("name", [
    "README.txt", "evil.py", "results/evil.json", "results/raw/evil.json", f"results/raw/{RUN}-r0/run.py",
    f"results/raw/{RUN}-r0/json.py", f"results/raw/{RUN}-r2/turns.jsonl", f"results/raw/{RUN}-r0/sub/turns.jsonl",
    f"results/raw/{RUN}-r2/config.json", f"results/raw/{RUN}-r2/summary.json", f"results/raw/{RUN}-r2/spans.jsonl",
    f"results/raw/{RUN}-landing.json", "results/raw/n11-bad/turns.jsonl", f"results/raw/{RUN}-session.json.bak",
    "results/raw/n11-20261207T101500Z-r0", "sitecustomize.py", "results/raw/.hidden",
])
def test_an_unexpected_layout_is_refused(env, name):
    res = attempt(env, entries={**_valid(env), name: b"print('x')"})
    assert has(res, "unexpected layout") and refused(res, env), name


def test_a_second_run_in_the_zip_is_refused(env):
    other = "n11-20261208T101500Z"
    res = attempt(env, entries={**_valid(env), f"results/raw/{other}-vllm.log": b"x"})
    assert has(res, "more than one run") and refused(res, env)


def test_unexpected_folders_are_refused(env):
    z = env[2] / "n11_results.zip"
    write_zip(z, _valid(env))
    with zipfile.ZipFile(z, "a") as zf:
        zf.writestr(zipfile.ZipInfo("results/raw/other/"), b"")
    assert has(land_mod.land(z, env[0], tag=TAG, raw=env[3]), "unexpected folder")


def test_a_file_over_the_per_file_limit_is_refused(env):
    big = b"\0" * (land_mod.MAX_MEMBER_BYTES + 1)
    res = attempt(env, entries={**_valid(env), f"results/raw/{RUN}-vllm.log": big})
    assert has(res, "per file") and refused(res, env)
    ok = b"\0" * land_mod.MAX_MEMBER_BYTES  # exactly at the limit is fine for the size rule
    res = attempt(env, entries={**_valid(env), f"results/raw/{RUN}-vllm.log": ok})
    assert not has(res, "per file")


def test_a_zip_over_the_total_limit_is_refused(env):
    each = land_mod.MAX_MEMBER_BYTES - 1
    entries = _valid(env)
    for rep in ("r0", "r1", "norerank"):
        entries[f"results/raw/{RUN}-{rep}/spans.jsonl"] = b"\0" * each
    assert each * 3 > land_mod.MAX_TOTAL_BYTES
    res = attempt(env, entries=entries)
    assert has(res, "bytes uncompressed") and refused(res, env)


def test_too_many_members_are_refused(env):
    entries = {f"results/raw/{RUN}-vllm.log": b"x"}
    entries.update({f"extra/{i}.txt": b"x" for i in range(land_mod.MAX_MEMBERS)})
    res = attempt(env, entries=entries)
    assert has(res, "members, at most") and refused(res, env)


def test_a_big_archive_file_is_refused_before_it_is_opened(env, monkeypatch):
    monkeypatch.setattr(land_mod, "MAX_ARCHIVE_BYTES", 100)
    res = attempt(env)
    assert has(res, "zip:", "at most 100") and refused(res, env)


def test_the_size_limits_are_inclusive(env, monkeypatch):
    z = env[2] / "n11_results.zip"
    Bundle(env[1]).write_zip(z)
    infos = zipfile.ZipFile(z).infolist()
    total, members, archive = sum(i.file_size for i in infos), len(infos), z.stat().st_size
    for name, exact in (("MAX_TOTAL_BYTES", total), ("MAX_MEMBERS", members), ("MAX_ARCHIVE_BYTES", archive)):
        monkeypatch.setattr(land_mod, name, exact)
        assert land_mod.land(z, env[0], tag=TAG, check_only=True, raw=env[3]).report.problems == [], name
        monkeypatch.setattr(land_mod, name, exact - 1)
        assert land_mod.land(z, env[0], tag=TAG, check_only=True, raw=env[3]).report.problems, name
        monkeypatch.undo()


def test_extraction_stops_at_the_byte_cap_even_if_the_header_lied(env, monkeypatch):
    monkeypatch.setattr(land_mod, "MAX_MEMBER_BYTES", 10)  # headers pass (patched after inspection)
    z = env[2] / "n11_results.zip"
    write_zip(z, {f"results/raw/{RUN}-vllm.log": b"x" * 100})
    zf = zipfile.ZipFile(z)
    infos = [i for i in zf.infolist() if i.filename.endswith(".log")]
    rep = land_mod.Report()
    land_mod.extract(zf, infos, env[2] / "out", rep)
    assert any("more than 10 bytes when read" in p for p in rep.problems)


def test_not_a_zip_and_missing_files_are_problems_not_crashes(env):
    z = env[2] / "n11_results.zip"
    z.write_bytes(b"this is not a zip")
    res = land_mod.land(z, env[0], tag=TAG, raw=env[3])
    assert has(res, "cannot be read as a zip") and refused(res, env)
    res = land_mod.land(env[2] / "missing.zip", env[0], tag=TAG, raw=env[3])
    assert has(res, "cannot be read as a zip")


def test_the_extraction_folder_is_temporary_and_removed(env, monkeypatch):
    scratch = env[2] / "scratch"
    scratch.mkdir()
    monkeypatch.setattr("tempfile.tempdir", str(scratch))
    assert attempt(env).report.problems == []
    assert list(scratch.iterdir()) == []
    b = Bundle(env[1])
    b.edit(f"{RUN}-session.json", lambda s: s.update(provider="x"))
    assert attempt(env, b).report.problems and list(scratch.iterdir()) == []


@pytest.mark.parametrize("name, token", [
    ("hf", "hf_" + "A" * 34), ("nvapi", "nvapi-" + "b" * 30), ("anthropic", "sk-ant-" + "c" * 30),
    ("openai", "sk-" + "d" * 40), ("aws", "AKIA" + "E" * 16), ("github", "ghp_" + "f" * 36),
    ("pem", "-----BEGIN " + "PRIVATE KEY-----"),
])
def test_a_secret_in_any_file_is_refused(env, name, token):
    b = Bundle(env[1])
    b.files[f"{RUN}-vllm.log"] += f"env: {token}\n".encode()
    res = attempt(env, b)
    assert has(res, "never landed") and refused(res, env), name
    assert token not in " ".join(res.report.problems)  # the problem text never repeats the secret


# ---------- landing ----------


def test_an_existing_run_is_never_overwritten(env):
    raw = env[3]
    assert attempt(env).report.problems == []
    before = {p: p.read_bytes() for p in raw.rglob("*") if p.is_file()}
    b = Bundle(env[1])
    b.edit_turns("r0", lambda rows: rows[0].update(answer="different"))
    res = attempt(env, b)
    assert has(res, "refusing to overwrite") and not res.landed
    assert {p: p.read_bytes() for p in raw.rglob("*") if p.is_file()} == before


def test_any_leftover_of_the_same_run_blocks_landing(env):
    raw = env[3]
    (raw / f"{RUN}-r0").mkdir(parents=True)
    (raw / f"{RUN}-r0" / "mine.txt").write_text("keep")
    res = attempt(env)
    assert has(res, "refusing to overwrite") and (raw / f"{RUN}-r0" / "mine.txt").read_text() == "keep"
    assert sorted(p.name for p in raw.iterdir()) == [f"{RUN}-r0"]
    # a different run beside it is fine
    other = "n11-20260101T000000Z"
    (raw / f"{other}-r0").mkdir()
    shutil.rmtree(raw / f"{RUN}-r0")
    assert attempt(env).report.problems == [] and (raw / f"{other}-r0").is_dir()


@pytest.mark.parametrize("leftover", ["-landing.json", "-session.json", "-vllm.log", "-norerank"])
def test_any_single_leftover_file_of_the_run_blocks_landing(env, leftover):
    env[3].mkdir(parents=True)
    (env[3] / f"{RUN}{leftover}").mkdir() if leftover == "-norerank" else (env[3] / f"{RUN}{leftover}").write_text("mine")
    res = attempt(env)
    assert has(res, "refusing to overwrite", f"{RUN}{leftover}") and res.landed == []
    assert [p.name for p in env[3].iterdir()] == [f"{RUN}{leftover}"]


def test_a_results_folder_that_is_a_link_is_refused(env, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    env[3].symlink_to(outside)
    res = attempt(env)
    assert has(res, "link or resolves outside") and list(outside.iterdir()) == []


def test_a_results_parent_that_is_a_link_out_of_the_repo_is_refused(private, tmp_path):
    repo = private[0]
    outside = tmp_path / "outside"
    (outside / "raw").mkdir(parents=True)
    (repo / "results").symlink_to(outside)  # results/raw is a real folder, but it lives outside the repo
    res = attempt(private)
    assert has(res, "link or resolves outside") and list((outside / "raw").iterdir()) == []


def test_landing_is_all_or_nothing(env, monkeypatch):
    opened = []

    def flaky_open(path, mode="r", *a, **k):
        if str(path).startswith(str(env[3])):  # only the copy into results/raw, not the extraction
            opened.append(path)
            if len(opened) == 4:
                raise OSError("disk full")
        return open(path, mode, *a, **k)

    monkeypatch.setattr(land_mod, "open", flaky_open, raising=False)
    res = attempt(env)
    assert has(res, "copy failed and was undone") and len(opened) == 4
    assert [p for p in env[3].rglob("*") if p.is_file()] == []


def test_check_only_copies_nothing(env):
    res = attempt(env, check_only=True)
    assert res.report.problems == [] and res.landed == [] and not env[3].exists()


def test_the_tool_never_edits_the_compute_log_or_the_catalog(private):
    repo = private[0]
    log, cat = repo / "docs" / "compute-log.md", repo / "docs" / "graph" / "catalog.tsv"
    log.write_text("# Compute log\n")
    before = (log.read_bytes(), cat.read_bytes())
    attempt(private)
    assert (log.read_bytes(), cat.read_bytes()) == before
    status = subprocess.run(["git", "status", "--short"], cwd=repo, capture_output=True, text=True, check=True).stdout
    assert "results/" in status and "docs/graph/catalog.tsv" not in status and "compute-log" in status  # log edited by the test only
    assert subprocess.run(["git", "log", "--oneline"], cwd=repo, capture_output=True, text=True, check=True).stdout.count("\n") == 1


# ---------- committed results are re-checked ----------


def test_landed_results_pass_the_same_check_again(private):
    assert attempt(private).report.problems == []
    reports = land_mod.check_landed(private[0])
    assert list(reports) == [RUN] and reports[RUN].problems == []
    assert land_mod.check_landed(private[0] / "docs") == {}, "no results, no reports"


def test_a_landed_partial_run_checks_again_as_partial(private):
    assert attempt(private, Bundle(private[1], failed_step="eval-r1", reps=("r0",))).report.problems == []
    assert land_mod.check_landed(private[0])[RUN].problems == []


@pytest.mark.parametrize("name, tamper, needle", [
    ("hosted label", lambda raw: _rewrite(raw / f"{RUN}-r0" / "turns.jsonl", b'"label": "open weights, self-run"', b'"label": "hosted, network included"'), "D-2"),
    ("a file removed", lambda raw: (raw / f"{RUN}-r1" / "spans.jsonl").unlink(), "not the ones that landed"),
    ("a file added", lambda raw: (raw / f"{RUN}-r1" / "extra.txt").write_text("x"), "not the ones that landed"),
    ("a turn dropped", lambda raw: _rewrite(raw / f"{RUN}-r0" / "turns.jsonl", None, None), "question(s) missing"),
    ("status edited", lambda raw: _rewrite(raw / f"{RUN}-landing.json", b'"status": "complete"', b'"status": "partial"'), "status is 'partial'"),
    ("secret", lambda raw: (raw / f"{RUN}-vllm.log").write_text("token " + "hf_" + "A" * 34), "never landed"),
    ("tag edited", lambda raw: _rewrite(raw / f"{RUN}-session.json", b'"repo_tag": "n11-measured-v2"', b'"repo_tag": "main"'), "repo_tag is 'main'"),
    ("a stray run", lambda raw: (raw / "n11-20260101T000000Z-vllm.log").write_text("x"), "without a landing record"),
])
def test_tampered_landed_results_are_reported(private, name, tamper, needle):
    assert attempt(private).report.problems == []
    tamper(private[3])
    problems = [p for r in land_mod.check_landed(private[0]).values() for p in r.problems]
    assert any(needle in p for p in problems), (name, problems)


def _rewrite(path, old, new):
    data = path.read_bytes()
    if old is None:  # drop the last line
        path.write_bytes(b"".join(data.splitlines(keepends=True)[:-1]))
        return
    assert old in data
    path.write_bytes(data.replace(old, new))


def test_a_stray_run_is_reported_on_its_own_and_does_not_taint_the_landed_one(private):
    assert attempt(private).report.problems == []
    (private[3] / "n11-20260101T000000Z-vllm.log").write_text("x")
    reports = land_mod.check_landed(private[0])
    assert reports[RUN].problems == [] and len(reports["n11-20260101T000000Z"].problems) == 1


def test_a_landing_record_with_an_unusable_commit_is_a_problem_not_a_crash(private):
    assert attempt(private).report.problems == []
    rec = private[3] / f"{RUN}-landing.json"
    record = json.loads(rec.read_text())
    record["expected_git_sha"], record["expected_tag"] = "zz", None
    rec.write_text(json.dumps(record))
    reports = land_mod.check_landed(private[0])
    assert any("not a 40-hex git sha" in p for p in reports[RUN].problems)


def test_an_unreadable_landing_record_is_a_problem_not_a_crash(private):
    raw = private[3]
    raw.mkdir(parents=True)
    (raw / f"{RUN}-landing.json").write_text("{not json")
    reports = land_mod.check_landed(private[0])
    assert any("unreadable landing record" in p for r in reports.values() for p in r.problems)
    (raw / f"{RUN}-landing.json").write_text('{"run": "x"}')  # no expected_git_sha
    assert any("unreadable landing record" in p for r in land_mod.check_landed(private[0]).values() for p in r.problems)


def test_a_landing_record_whose_commit_is_unknown_is_checked_against_the_working_tree(private):
    unknown = "e" * 40
    assert attempt(private, Bundle(unknown), tag=None, expect_sha=unknown).report.problems == []
    assert land_mod.check_landed(private[0])[RUN].problems == []


# ---------- what it tells the owner ----------


def test_the_compute_log_row_and_next_commands(private, capsys):
    repo, sha, tmp, _ = private
    Bundle(sha).write_zip(tmp / "n11_results.zip")
    assert land_mod.main([str(tmp / "n11_results.zip"), "--repo", str(repo), "--tag", TAG]) == 0
    out = capsys.readouterr().out
    assert out.splitlines()[0].startswith("zip: ")
    assert "PASS (complete)" in out and f"run {RUN}" in out
    row = [ln for ln in out.splitlines() if ln.startswith("| 2026-12-07 | Kaggle |")]
    want = ("| 2026-12-07 | Kaggle | 2 x Tesla T4 (driver 580.178.04) | 1.234 | 0 | N1.1 text RAG baseline on "
            f"{EXPECTED_LLM}: baseline, seeded rerun, no-rerank run; tag {TAG} | {RUN}-r0, {RUN}-r1, {RUN}-norerank |")
    assert row == [want]
    gates = next(ln.split("\t")[2] for ln in (repo / "harness" / "gates.tsv").read_text().splitlines() if ln.startswith("tests\t"))
    assert f"  {gates} tests/test_n11_cite.py::test_citation_check_truth_table" in out
    assert "tests/test_n11_pipeline.py::test_text_rag_returns_checked_cited_answer_and_eval_scores" in out
    assert "tests/test_n11_hosted.py::test_hosted_outputs_never_land_in_committed_paths" in out
    for line in ("  uv run ruff check .", "  python3 harness/node_converge.py N1.1", f"  git add results/raw/{RUN}-* docs/compute-log.md",
                 f'  git commit -m "N1.1: measured baseline results ({RUN})"'):
        assert line in out.splitlines()
    assert "git push" not in out.replace("Do not push", "") and "only the verifier flips VR-01" in out
    assert "seeded rerun answer_correctness: 0.0 pp apart (prereg bound 2 pp: ok)" in out


def test_the_next_commands_follow_the_gates_file(private):
    repo = private[0]
    (repo / "harness" / "gates.tsv").write_text("name\twhen\tcommand\ntests\tboth\tmy-test-command --flag\n")
    res = attempt(private)
    assert "my-test-command --flag tests/test_n11_cite.py::test_citation_check_truth_table" in "\n".join(land_mod.next_commands(res, repo))


def test_a_partial_run_prints_a_partial_row_and_commit_message(private, capsys):
    repo, sha, tmp, _ = private
    Bundle(sha, failed_step="eval-r1", reps=("r0",)).write_zip(tmp / "n11_results.zip")
    assert land_mod.main([str(tmp / "n11_results.zip"), "--repo", str(repo), "--tag", TAG]) == 0
    out = capsys.readouterr().out
    assert "PASS (partial: failed_step=eval-r1)" in out and "PARTIAL, failed at eval-r1" in out
    assert f'git commit -m "N1.1: partial baseline results ({RUN})"' in out
    assert f"| {RUN}-r0 |" in out and f"{RUN}-r1 |" not in out


def test_a_failing_zip_prints_every_problem_and_exits_1(private, capsys):
    repo, sha, tmp, _ = private
    b = Bundle(sha)
    b.edit(f"{RUN}-session.json", lambda s: s.update(provider="colab", prereg_sha256="0" * 64))
    b.edit_turns("r0", lambda rows: rows.pop())
    b.write_zip(tmp / "n11_results.zip")
    assert land_mod.main([str(tmp / "n11_results.zip"), "--repo", str(repo), "--tag", TAG]) == 1
    out = capsys.readouterr().out
    assert "FAIL: " in out and "nothing landed" in out and "PASS" not in out
    assert out.count("\n  - ") >= 3 and "provider must be" in out and "prereg_sha256" in out and "question(s) missing" in out
    assert "next commands" not in out


def test_check_through_the_command_line_copies_nothing(private, capsys):
    repo, sha, tmp, _ = private
    Bundle(sha).write_zip(tmp / "n11_results.zip")
    assert land_mod.main([str(tmp / "n11_results.zip"), "--repo", str(repo), "--tag", TAG, "--check"]) == 0
    assert not (repo / "results").exists() and "checked only" in capsys.readouterr().out
    assert land_mod.main([str(tmp / "n11_results.zip"), "--repo", str(repo), "--tag", TAG]) == 0  # without it, it lands
    assert (repo / "results" / "raw").is_dir()


def test_a_pipe_in_a_cell_cannot_break_the_compute_log_row(env):
    b = Bundle(env[1], failed_step="eval-r1", reps=("r0",))  # a complete run must have T4s; a failed one records any
    b.edit(f"{RUN}-session.json", lambda s: s.update(gpus=["Tesla | T4, 550.54.15, 15360 MiB"]))
    res = attempt(env, b, check_only=True)
    assert res.report.problems == []
    row = land_mod.compute_log_row(res)
    assert row.count("|") == 8 and "Tesla / T4" in row  # 7 cells, 8 separators


def test_the_command_line_entry_points(env):
    repo, sha, tmp, _ = env
    Bundle(sha).write_zip(tmp / "n11 results.zip")  # a space in the path, as in this workspace
    cmd = [sys.executable, "-m", "vrag.land", str(tmp / "n11 results.zip"), "--repo", str(repo), "--check"]
    done = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True, check=False, timeout=120)
    assert done.returncode == 0 and "PASS (complete)" in done.stdout and "checked only" in done.stdout, done.stderr
    bad = subprocess.run([*cmd[:3], str(tmp / "missing.zip"), *cmd[4:]], cwd=tmp, capture_output=True, text=True, check=False, timeout=120)
    assert bad.returncode == 1 and "FAIL" in bad.stdout


def test_make_land_runs_the_tool():
    if shutil.which("make") is None:
        pytest.skip("make is not installed")
    out = subprocess.run(["make", "-n", "land", "ZIP=a b.zip", "TAG=t1"], cwd=ROOT, capture_output=True, text=True, check=False)
    assert out.returncode == 0, out.stderr
    assert 'python -m vrag.land "a b.zip" --tag t1' in " ".join(out.stdout.split())
    out = subprocess.run(["make", "-n", "land", "ZIP=x.zip", "SHA=" + "a" * 40], cwd=ROOT, capture_output=True, text=True, check=False)
    assert f'python -m vrag.land "x.zip" --expect-sha {"a" * 40}' in " ".join(out.stdout.split())
    assert subprocess.run(["make", "-n", "land"], cwd=ROOT, capture_output=True, text=True, check=False).returncode != 0


def test_the_question_set_the_fixtures_use_is_the_committed_one():
    assert len(questions()) == 100  # the contract is 100 questions, ids k8s-001..k8s-100
    assert [q["id"] for q in questions()] == [f"k8s-{i:03d}" for i in range(1, 101)]


# ---------- pre-run review 1 (D-12, D-13): the contract the notebook now writes ----------


SERVE_FLAGS = ["--no-enable-prefix-caching", "--generation-config vllm", "--attention-backend TRITON_ATTN", "--dtype half",
               "--seed 0", f"--revision {REVISION[EXPECTED_LLM]}", f"--tokenizer-revision {REVISION[EXPECTED_LLM]}"]


def test_the_required_serve_flags_are_the_ones_the_notebook_passes():
    assert sorted(land_mod.REQUIRED_SERVE_ARGS) == sorted(SERVE_FLAGS)


@pytest.mark.parametrize("flag", SERVE_FLAGS)
def test_each_engine_setting_must_be_explicit_in_the_serve_args(env, flag):
    b = Bundle(env[1])
    b.edit(f"{RUN}-session.json", lambda s: s.update(llm_serve_args=" ".join(s["llm_serve_args"].replace(flag, " ").split())))
    assert has(attempt(env, b), f"llm_serve_args lacks {flag!r}"), flag


def test_a_flag_inside_another_flag_does_not_count(env):
    b = Bundle(env[1])
    rev = REVISION[EXPECTED_LLM]
    b.edit(f"{RUN}-session.json", lambda s: s.update(llm_serve_args=s["llm_serve_args"].replace(f"--revision {rev} ", "")))
    assert has(attempt(env, b), f"llm_serve_args lacks '--revision {rev}'"), "--tokenizer-revision is not --revision"
    b = Bundle(env[1])
    b.edit(f"{RUN}-session.json", lambda s: s.update(llm_serve_args=s["llm_serve_args"].replace("--seed 0", "--seed 01")))
    assert has(attempt(env, b), "llm_serve_args lacks '--seed 0'")


@pytest.mark.parametrize("model", [EXPECTED_LLM, EXPECTED_EMBED, EXPECTED_RERANK])
def test_each_model_licence_must_be_the_data_card_one(env, model):
    b = Bundle(env[1])
    b.edit(f"{RUN}-session.json", lambda s: s["model_licences"].update({model: "MIT"}))
    assert has(attempt(env, b), f"model_licences[{model!r}]")
    b = Bundle(env[1])
    b.edit(f"{RUN}-session.json", lambda s: s["model_licences"].pop(model))
    assert has(attempt(env, b), f"model_licences[{model!r}]")


def test_model_licences_must_be_an_object(env):
    b = Bundle(env[1])
    b.edit(f"{RUN}-session.json", lambda s: s.update(model_licences=["Apache-2.0"]))
    assert has(attempt(env, b), "model_licences must map")


@pytest.mark.parametrize("key", ["error", "error_tail"])
def test_a_run_where_nothing_failed_carries_no_error(env, key):
    b = Bundle(env[1])
    b.edit(f"{RUN}-session.json", lambda s: s.update({key: "boom" if key == "error" else ["boom"]}))
    res = attempt(env, b)
    assert has(res, f"{key} must be null when nothing failed") and res.status == "complete"


@pytest.mark.parametrize("value", [None, "Traceback", [1, "x"]])
def test_a_failed_run_carries_its_error_tail_as_lines(env, value):
    b = Bundle(env[1], failed_step="eval-r0", reps=())
    b.edit(f"{RUN}-session.json", lambda s: s.update(error_tail=value))
    assert has(attempt(env, b), "error_tail must be a list of text lines")


def test_an_empty_error_tail_is_still_a_list(env):
    b = Bundle(env[1], failed_step="vllm-start", reps=())
    b.edit(f"{RUN}-session.json", lambda s: s.update(error_tail=[]))
    assert attempt(env, b).report.problems == []


def test_failed_step_must_be_a_notebook_step(env):
    b = Bundle(env[1], failed_step="generate", reps=())
    assert has(attempt(env, b), "failed_step 'generate' is not a step of the notebook")
    for step in land_mod.STEPS:
        res = attempt(env, Bundle(env[1], failed_step=step, reps=()), check_only=True)
        assert res.report.problems == [] and res.status == "partial", step


@pytest.mark.parametrize("value, needle", [
    ([1], "steps_min must map"), ({"eval-r0": -1}, "steps_min must map"), ({"eval-r0": "3"}, "steps_min must map"),
    ({"eval-r0": True}, "steps_min must map"), ({"generate": 3.0}, "steps_min names 'generate'"),
])
def test_steps_min_maps_notebook_steps_to_minutes(env, value, needle):
    b = Bundle(env[1])
    b.edit(f"{RUN}-session.json", lambda s: s.update(steps_min=value))
    assert has(attempt(env, b), needle)


@pytest.mark.parametrize("key", sorted(land_mod.PARTIAL_MAY_BE_NULL))
def test_environment_fields_may_be_null_only_in_a_failed_run(env, key):
    b = Bundle(env[1], failed_step="clone", reps=())
    b.edit(f"{RUN}-session.json", lambda s: s.update({key: None}))
    res = attempt(env, b, check_only=True)
    assert res.report.problems == [] and res.status == "partial", (key, res.report.problems)
    b = Bundle(env[1])
    b.edit(f"{RUN}-session.json", lambda s: s.update({key: None}))
    assert has(attempt(env, b), f"session.json: {key}"), key


def test_the_null_environment_fields_are_the_ones_a_failed_setup_cannot_know():
    assert land_mod.PARTIAL_MAY_BE_NULL == {"commit", "prereg_sha256", "driver_cuda", "gpus", "vllm_spec", "vllm", "torch",
                                            "torch_cuda", "transformers", "sentence_transformers", "install_branch"}


# ---------- config: precision, revisions, sampling ----------


PRECISION_BREAKS = [
    ("requested", "float32", "requested"), ("used", "float32", "used"), ("finite", "yes", "finite"),
    ("agreement", "high", "agreement"), ("minimum", 0.5, "minimum"), ("fallback", True, "fallback"),
]


@pytest.mark.parametrize("which", ["embed", "rerank"])
@pytest.mark.parametrize("key, value, needle", PRECISION_BREAKS)
def test_each_precision_check_field_is_checked(env, which, key, value, needle):
    b = Bundle(env[1])
    b.edit(f"{RUN}-r0/config.json", lambda c: c[f"{which}_precision_check"].update({key: value}))
    assert has(attempt(env, b), f"{RUN}-r0/config.json: {which}_precision_check", needle), (which, key)


@pytest.mark.parametrize("which", ["embed", "rerank"])
@pytest.mark.parametrize("key", ["requested", "used", "finite", "agreement", "minimum", "fallback"])
def test_each_precision_check_field_is_required(env, which, key):
    b = Bundle(env[1])
    b.edit(f"{RUN}-r1/config.json", lambda c: c[f"{which}_precision_check"].pop(key))
    assert has(attempt(env, b), f"{RUN}-r1/config.json: {which}_precision_check"), (which, key)


def test_the_precision_check_must_be_an_object_and_match_the_name(env):
    b = Bundle(env[1])
    b.edit(f"{RUN}-r0/config.json", lambda c: c.update(embed_precision_check="float16"))
    assert has(attempt(env, b), "embed_precision_check must be the T4 precision check record")
    b = Bundle(env[1])
    b.edit(f"{RUN}-norerank/config.json", lambda c: c.update(rerank_precision_check={"used": "float16"}))
    assert has(attempt(env, b), f"{RUN}-norerank/config.json: rerank_precision_check must be null without a reranker")


def test_a_float32_fallback_is_a_consistent_record(env):
    b = Bundle(env[1])

    def fallback(c):
        c.update(rerank_precision="float32")
        c["rerank_precision_check"].update(used="float32", fallback=True, finite=False, agreement=None)

    for rep in ("r0", "r1"):  # the rerun compares precision with the baseline
        b.edit(f"{RUN}-{rep}/config.json", fallback)
    assert attempt(env, b).report.problems == []


def test_the_real_writer_wrote_the_precision_fields_the_tool_checks():
    b = Bundle("a" * 40)
    cfg = b.json(f"{RUN}-r0/config.json")
    assert cfg["embed_precision"] == "float16" and set(cfg["embed_precision_check"]) == set(land_mod.PRECISION_CHECK_KEYS)
    assert cfg["rerank_precision_check"]["used"] == cfg["rerank_precision"] == "float16"
    assert b.json(f"{RUN}-norerank/config.json")["rerank_precision_check"] is None


@pytest.mark.parametrize("key, value", [("embed_revision", "2" * 40), ("embed_revision", None), ("rerank_revision", "main"),
                                        ("rerank_revision", None), ("llm_revision", "1" * 40), ("llm_revision", None)])
def test_each_config_revision_must_be_the_pinned_one(env, key, value):
    b = Bundle(env[1])
    b.edit(f"{RUN}-r0/config.json", lambda c: c.update({key: value}))
    assert has(attempt(env, b), f"{RUN}-r0/config.json: {key}"), key


def test_the_no_rerank_run_has_no_rerank_revision(env):
    b = Bundle(env[1])
    b.edit(f"{RUN}-norerank/config.json", lambda c: c.update(rerank_revision=REVISION[EXPECTED_RERANK]))
    assert has(attempt(env, b), f"{RUN}-norerank/config.json: rerank_revision")


@pytest.mark.parametrize("key, value", [("temperature", 0.7), ("top_p", 0.8), ("top_k", 20), ("repetition_penalty", 1.05),
                                        ("seed", 1)])
def test_each_sampling_setting_must_be_neutral(env, key, value):
    b = Bundle(env[1])
    b.edit(f"{RUN}-r0/config.json", lambda c: c["sampling"].update({key: value}))
    assert has(attempt(env, b), f"{RUN}-r0/config.json: sampling"), key
    b = Bundle(env[1])
    b.edit(f"{RUN}-r0/config.json", lambda c: c["sampling"].pop(key))
    assert has(attempt(env, b), f"{RUN}-r0/config.json: sampling"), key


def test_the_token_cap_is_pinned(env):
    b = Bundle(env[1])
    b.edit(f"{RUN}-r0/config.json", lambda c: c.update(max_tokens=4096))
    assert has(attempt(env, b), f"{RUN}-r0/config.json: max_tokens is 4096, expected 512")


# ---------- turns and summary: finish reason, counts, errors ----------


def test_finish_reason_is_text_on_an_answered_turn_and_null_on_an_errored_one(env):
    for value in (None, "", 7):
        b = Bundle(env[1])
        b.edit_turns("r0", lambda rows, value=value: rows[0].update(finish_reason=value))
        assert has(attempt(env, b), "k8s-001: finish_reason must be the engine's finish reason"), value
    b = Bundle(env[1], failed_step="eval-r0", reps=("r0",))
    b.edit_turns("r0", lambda rows: (_errored(rows, 1), rows[0].update(finish_reason="stop")))
    b.resummarize("r0")
    assert has(attempt(env, b), "k8s-001: finish_reason must be null on an LLM error")


@pytest.mark.parametrize("field_", sorted(land_mod.SUMMARY_RATES.values()))
def test_each_summary_count_must_match_the_turns(env, field_):
    b = Bundle(env[1])
    b.edit(f"{RUN}-r0/summary.json", lambda s: s["counts"].update({field_: s["counts"][field_] + 1}))
    assert has(attempt(env, b), f"{RUN}-r0/summary.json: counts.{field_}"), field_


def test_the_summary_counts_must_be_an_object(env):
    b = Bundle(env[1])
    b.edit(f"{RUN}-r0/summary.json", lambda s: s.update(counts=[1, 2]))
    assert has(attempt(env, b), f"{RUN}-r0/summary.json: counts must be an object")


@pytest.mark.parametrize("key", ["n_llm_errors", "n_truncated"])
def test_the_error_and_truncation_counts_must_match_the_turns(env, key):
    b = Bundle(env[1])
    b.edit(f"{RUN}-r1/summary.json", lambda s: s.update({key: 5}))
    assert has(attempt(env, b), f"{RUN}-r1/summary.json: {key} is 5 but the turns give 0")
    b = Bundle(env[1])
    b.edit(f"{RUN}-r1/summary.json", lambda s: s.pop(key))
    assert has(attempt(env, b), f"{RUN}-r1/summary.json: {key} is None")


def test_truncated_turns_are_counted(env):
    b = Bundle(env[1])
    b.edit_turns("r0", lambda rows: [r.update(finish_reason="length") for r in rows[:4]])
    b.resummarize("r0")
    res = attempt(env, b, check_only=True)
    assert res.report.problems == [] and any(f"{RUN}-r0: 4 of 100 answer(s) hit the 512-token cap" in n for n in res.report.notes)


# ---------- <RUN>-prereg.json and <RUN>-llm-smoke.json ----------


def test_a_complete_run_carries_its_verdict_file(env):
    b = Bundle(env[1])
    del b.files[f"{RUN}-prereg.json"]
    assert has(attempt(env, b), f"zip: {RUN}-prereg.json is missing")


@pytest.mark.parametrize("key", ["run", "rubric_version", "reading", "thresholds", "runs", "baseline", "baseline_pass",
                                 "rerun", "rerun_pass", "reranker_gain_pp", "reranker_gain_unavailable", "prereg_pass"])
def test_the_verdict_file_must_match_the_summaries(env, key):
    b = Bundle(env[1])
    b.edit(f"{RUN}-prereg.json", lambda v: v.update({key: "edited"}))
    assert has(attempt(env, b), f"{RUN}-prereg.json: {key} does not match the summaries"), key


def test_the_verdict_file_is_read_from_counts_not_floats(env):
    b = Bundle(env[1])
    _set_rates(b, "r0", 81, 81)
    _set_rates(b, "r1", 83, 83)
    res = attempt(env, b, check_only=True)
    assert res.report.problems == []
    v = json.loads(b.files[f"{RUN}-prereg.json"])
    assert v["rerun"]["answer_correctness"] == {"diff": 2, "diff_pp": 2.0, "pass": True}
    assert "seeded rerun answer_correctness: 2.0 pp apart (prereg bound 2 pp: ok)" in "\n".join(land_mod.results_table(res))


def test_a_partial_run_may_lack_the_verdict_but_a_present_one_is_still_checked(env):
    b = Bundle(env[1], failed_step="eval-r1", reps=("r0",))
    assert f"{RUN}-prereg.json" not in b.files and attempt(env, b, check_only=True).report.problems == []
    b = Bundle(env[1], failed_step="eval-norerank", reps=("r0", "r1"))
    b.files[f"{RUN}-prereg.json"] = b"{}\n"
    assert has(attempt(env, b), f"{RUN}-prereg.json")


def test_a_verdict_file_that_is_not_json_is_a_problem(env):
    b = Bundle(env[1])
    b.files[f"{RUN}-prereg.json"] = b"{not json"
    assert has(attempt(env, b), f"{RUN}-prereg.json: not valid JSON")


def test_a_complete_run_carries_a_passing_smoke(env):
    b = Bundle(env[1])
    del b.files[f"{RUN}-llm-smoke.json"]
    assert has(attempt(env, b), f"zip: {RUN}-llm-smoke.json is missing")
    b = Bundle(env[1])
    b.edit(f"{RUN}-llm-smoke.json", lambda s: s.update(ok=False))
    assert has(attempt(env, b), f"{RUN}-llm-smoke.json: the smoke failed, so failed_step must be 'llm-smoke'")


def test_a_failed_smoke_lands_as_a_partial_run(env):
    b = Bundle(env[1], failed_step="llm-smoke", reps=())
    smoke = Bundle(env[1]).json(f"{RUN}-llm-smoke.json")
    b.set_json(f"{RUN}-llm-smoke.json", dict(smoke, ok=False, problems=["k8s-001: DEGENERATE: no letters"]))
    res = attempt(env, b, check_only=True)
    assert res.report.problems == [] and res.status == "partial"


@pytest.mark.parametrize("edit, needle", [
    (lambda s: s.update(llm_base_url="https://integrate.api.nvidia.com/v1"), "D-2"),
    (lambda s: s.update(llm_base_url="https://api.example.com/v1"), "D-2"),
    (lambda s: s.update(label=HOSTED_LABEL), "D-2"),
    (lambda s: s.update(llm_model="other/llm"), "llm_model is 'other/llm'"),
    (lambda s: s.update(llm_revision="main"), "llm_revision"),
    (lambda s: s.update(ok="yes"), "ok must be true or false"),
    (lambda s: s.update(results="x"), "results must be a list"),
])
def test_the_smoke_record_is_checked(env, edit, needle):
    b = Bundle(env[1])
    b.edit(f"{RUN}-llm-smoke.json", edit)
    res = attempt(env, b)
    assert has(res, f"{RUN}-llm-smoke.json", needle) and refused(res, env)


def test_the_smoke_record_must_be_an_object(env):
    b = Bundle(env[1])
    b.files[f"{RUN}-llm-smoke.json"] = b"[1]\n"
    assert has(attempt(env, b), f"{RUN}-llm-smoke.json: not an object")


def test_the_pip_freeze_travels_with_the_run(env):
    b = Bundle(env[1])
    del b.files[f"{RUN}-pip-freeze.txt"]
    assert has(attempt(env, b), f"zip: {RUN}-pip-freeze.txt is missing")
    b = Bundle(env[1], failed_step="clone", reps=())
    b.files[f"{RUN}-pip-freeze.txt"] = b""  # the venv never existed: an empty freeze is still the record
    assert attempt(env, b, check_only=True).report.problems == []


def test_a_tampered_landed_verdict_is_reported(private):
    assert attempt(private).report.problems == []
    path = private[3] / f"{RUN}-prereg.json"
    path.write_text(path.read_text().replace('"prereg_pass": false', '"prereg_pass": true'))
    problems = [p for r in land_mod.check_landed(private[0]).values() for p in r.problems]
    assert any("prereg.json: prereg_pass does not match the summaries" in p for p in problems), problems


# ---------- re-review of 9d829d6 (D-13, D-14) ----------


TORCH_DRIVER = ("RuntimeError: The NVIDIA driver on your system is too old (found version 11040). Please update your GPU "
                "driver by downloading and installing a new version from the URL: http://www.nvidia.com/Download/index.aspx "
                "Alternatively, go to: https://pytorch.org to install a PyTorch version that has been compiled with your "
                "version of the CUDA driver.")


def test_nvidia_links_in_a_failed_runs_error_do_not_refuse_its_zip(env):
    b = Bundle(env[1], failed_step="venv-check", reps=())
    b.edit(f"{RUN}-session.json", lambda s: s.update(
        error=f"step venv-check failed (exit 1): {TORCH_DRIVER}",
        error_tail=[TORCH_DRIVER, "see https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html",
                    "https://developer.nvidia.com/cuda-downloads"]))
    res = attempt(env, b, check_only=True)
    assert res.report.problems == [] and res.status == "partial"


@pytest.mark.parametrize("host", sorted(__import__("vrag.hosted", fromlist=["x"]).HOSTED_ENDPOINT_HOSTS))
def test_each_hosted_endpoint_host_named_anywhere_refuses_the_zip(env, host):
    b = Bundle(env[1], failed_step="eval-r0", reps=())
    b.edit(f"{RUN}-session.json", lambda s: s.update(error_tail=[f"POST https://{host}/v1/chat/completions"]))
    res = attempt(env, b)
    assert has(res, "D-2", host) and refused(res, env)
    b = Bundle(env[1])
    b.edit(f"{RUN}-llm-smoke.json", lambda s: s.update(problems=[f"see http://{host.upper()}/v1"]))
    assert has(attempt(env, b), f"{RUN}-llm-smoke.json", "D-2")


def test_the_hosted_hosts_include_the_one_the_hosted_backend_calls():
    hosted = __import__("vrag.hosted", fromlist=["x"])
    assert "integrate.api.nvidia.com" in hosted.HOSTED_ENDPOINT_HOSTS and "build.nvidia.com" in hosted.HOSTED_ENDPOINT_HOSTS
    assert land_mod.evaluate.HOSTED_BASE_URL.split("/")[2] in hosted.HOSTED_ENDPOINT_HOSTS


@pytest.mark.parametrize("edit, needle", [
    ({"degenerate": 7}, "degenerate must be null or text"),
    ({"min_logprob": "low"}, "min_logprob must be a number or null"),
    ({"logprob_ok": "yes"}, "logprob_ok must be true, false or null"),
    ({"logprob_ok": None}, "logprob_ok must be true or false on an answered turn"),
    ({"logprob_ok": True, "min_logprob": -25.0}, "logprob_ok is true but min_logprob"),
    ({"logprob_ok": True, "min_logprob": None}, "logprob_ok is true but min_logprob"),
])
def test_each_numerics_field_of_a_turn_is_checked(env, edit, needle):
    b = Bundle(env[1])
    b.edit_turns("r0", lambda rows: rows[0].update(edit))
    assert has(attempt(env, b), "k8s-001", needle)


def test_an_errored_turn_has_no_numerics_verdict(env):
    b = Bundle(env[1], failed_step="eval-r0", reps=("r0",))
    b.edit_turns("r0", lambda rows: (_errored(rows, 1), rows[0].update(logprob_ok=True, min_logprob=-0.1)))
    b.resummarize("r0")
    assert has(attempt(env, b), "k8s-001: logprob_ok must be null on an LLM error")
    b = Bundle(env[1], failed_step="eval-r0", reps=("r0",))
    b.edit_turns("r0", lambda rows: (_errored(rows, 1), rows[0].update(logprob_ok=None, degenerate="no letters")))
    b.resummarize("r0")
    assert has(attempt(env, b), "k8s-001: degenerate must be null on an LLM error")


def _bad_numerics(rows, n=2, key="logprob_ok"):
    for r in rows[:n]:
        if key == "logprob_ok":
            r.update(logprob_ok=False, min_logprob=None)
        else:
            r.update(degenerate="no letters", answer="!!!!!!!!")


@pytest.mark.parametrize("key, field_", [("n_bad_logprob", "logprob_ok"), ("n_degenerate", "degenerate")])
def test_a_numerics_failure_only_lands_as_a_failed_step_and_is_never_judged(env, key, field_):
    b = Bundle(env[1])
    b.edit_turns("r1", lambda rows: _bad_numerics(rows, 2, field_))
    b.resummarize("r1")
    assert b.json(f"{RUN}-r1/summary.json")[key] == 2 and "prereg" not in b.json(f"{RUN}-r1/summary.json")
    res = attempt(env, b)
    assert has(res, f"{RUN}-r1/summary.json: 2 numerics failure(s)", "failed_step is null") and refused(res, env)
    b = Bundle(env[1], failed_step="eval-r0", reps=("r0",))
    b.edit_turns("r0", lambda rows: _bad_numerics(rows, 2, field_))
    b.resummarize("r0")
    assert attempt(env, b, check_only=True).report.problems == []
    b.edit(f"{RUN}-r0/summary.json", lambda s: s.update(prereg={"answer_correctness_min": 0.8}))
    assert has(attempt(env, b), "a prereg block over a run with 2 numerics failure(s)")


@pytest.mark.parametrize("key", ["n_degenerate", "n_bad_logprob"])
def test_the_numerics_counts_must_match_the_turns(env, key):
    b = Bundle(env[1])
    b.edit(f"{RUN}-r0/summary.json", lambda s: s.update({key: 1}))
    assert has(attempt(env, b), f"{RUN}-r0/summary.json: {key} is 1 but the turns give 0")


# ---------- a budget kill leaves an incomplete run folder ----------


def test_a_run_stopped_mid_way_lands_partial_with_the_answers_it_gave(private):
    repo, sha, _, raw = private
    b = Bundle(sha, failed_step="eval-r1", reps=("r0", "r1"))
    b.make_incomplete("r1", 40)
    res = attempt(private, b)
    assert res.report.problems == [] and res.status == "partial" and res.incomplete == ["r1"]
    assert any(f"{RUN}-r1: incomplete, 40 of 100 questions answered" in n for n in res.report.notes)
    record = json.loads((raw / f"{RUN}-landing.json").read_text())
    assert record["incomplete_runs"] == ["r1"] and record["status"] == "partial"
    assert land_mod.check_landed(repo)[RUN].problems == []
    path = raw / f"{RUN}-landing.json"
    path.write_text(path.read_text().replace('"incomplete_runs": [\n  "r1"\n ]', '"incomplete_runs": []'))
    assert any("incomplete_runs is []" in p for p in land_mod.check_landed(repo)[RUN].problems)


def test_only_the_failed_steps_run_may_be_incomplete(env):
    b = Bundle(env[1], failed_step="eval-r1", reps=("r0", "r1"))
    b.make_incomplete("r0", 40)
    assert has(attempt(env, b), f"zip: {RUN}-r0 lacks summary.json")
    b = Bundle(env[1], reps=("r0", "r1", "norerank"))
    b.make_incomplete("norerank", 40)
    assert has(attempt(env, b), f"zip: {RUN}-norerank lacks summary.json")


def test_an_incomplete_run_still_needs_its_config_and_typed_turns(env):
    b = Bundle(env[1], failed_step="eval-r0", reps=("r0",))
    b.make_incomplete("r0", 10)
    del b.files[f"{RUN}-r0/config.json"]
    assert has(attempt(env, b), f"zip: {RUN}-r0 lacks config.json")
    b = Bundle(env[1], failed_step="eval-r0", reps=("r0",))
    b.make_incomplete("r0", 10)
    b.edit_turns("r0", lambda rows: rows.append(dict(rows[0])))
    assert has(attempt(env, b), "duplicate question id")
    b = Bundle(env[1], failed_step="eval-r0", reps=("r0",))
    b.make_incomplete("r0", 10)
    b.edit_turns("r0", lambda rows: rows[3].update(correct="yes"))
    assert has(attempt(env, b), "correct must be true or false")
    b = Bundle(env[1], failed_step="eval-r0", reps=("r0",))
    b.make_incomplete("r0", 10)
    b.edit(f"{RUN}-r0/config.json", lambda c: c.update(label=HOSTED_LABEL))
    assert has(attempt(env, b), "D-2")


def test_an_incomplete_run_may_end_in_a_half_written_line(env):
    b = Bundle(env[1], failed_step="eval-r0", reps=("r0",))
    b.make_incomplete("r0", 10)
    b.files[f"{RUN}-r0/turns.jsonl"] += b'{"trace_id": "baseline-k8s-0'
    b.files[f"{RUN}-r0/spans.jsonl"] += b'{"stage": "em'
    res = attempt(env, b, check_only=True)
    assert res.report.problems == [] and any("half-written last line" in n for n in res.report.notes)
    b = Bundle(env[1], failed_step="eval-r0", reps=("r0",))
    b.make_incomplete("r0", 10)
    lines = b.files[f"{RUN}-r0/turns.jsonl"].splitlines(keepends=True)
    b.files[f"{RUN}-r0/turns.jsonl"] = b"".join([lines[0], b"{not json\n", *lines[1:]])
    assert has(attempt(env, b), "turns.jsonl: line 2 is not valid JSON"), "only the last line may be cut"


def test_an_incomplete_run_keeps_spans_of_the_question_in_flight(env):
    b = Bundle(env[1], failed_step="eval-r0", reps=("r0",))
    b.make_incomplete("r0", 10)
    b.files[f"{RUN}-r0/spans.jsonl"] += (json.dumps({"trace_id": "baseline-k8s-011", "stage": "embed", "start_ms": 1.0,
                                                     "dur_ms": 1.0, "ok": True, "config_id": "baseline"}) + "\n").encode()
    assert attempt(env, b, check_only=True).report.problems == []
    b.edit_turns("r0", lambda rows: rows.pop())  # a turn whose spans are there but the turn is not, twice over
    assert has(attempt(env, b), "spans of 2 question(s) with no turn")


def test_a_failed_no_rerank_run_lands_with_its_verdict(env):
    b = Bundle(env[1], failed_step="eval-norerank", reps=("r0", "r1"))
    v = json.loads(b.files[f"{RUN}-prereg.json"])
    assert v["reranker_gain_pp"] is None and "no summary" in v["reranker_gain_unavailable"]
    assert attempt(env, b, check_only=True).report.problems == []
    b.edit(f"{RUN}-prereg.json", lambda v: v.update(reranker_gain_unavailable=None))
    assert has(attempt(env, b), "reranker_gain_unavailable does not match the summaries")


# ---------- diff check of 0380905 ----------


def test_a_failed_no_rerank_run_still_needs_its_verdict(env):
    b = Bundle(env[1], failed_step="eval-norerank", reps=("r0", "r1"))
    del b.files[f"{RUN}-prereg.json"]
    assert has(attempt(env, b), f"zip: {RUN}-prereg.json is missing")


@pytest.mark.parametrize("text", ["see user:pw@build.nvidia.com:443/v1", "POST new-endpoint.NVIDIA.com/v1",
                                  "https://abc.invocation.api.nvcf.nvidia.com/v2", "https://integrate.api.nvidia.com./v1"])
def test_any_non_text_nvidia_host_in_the_records_refuses_the_zip(env, text):
    b = Bundle(env[1], failed_step="eval-r0", reps=())
    b.edit(f"{RUN}-session.json", lambda s: s.update(error_tail=[text]))
    res = attempt(env, b)
    assert has(res, "D-2") and refused(res, env), text


@pytest.mark.parametrize("text", ["https://build.nvidia.com.example.org/v1", "https://build.nvidia.com-x.example.org/v1",
                                  "https://evilnvidia.com/x", "https://download.nvidia.com/XFree86/", "nvidia.com"])
def test_lookalikes_and_text_hosts_do_not_refuse_a_failed_run(env, text):
    b = Bundle(env[1], failed_step="eval-r0", reps=())
    b.edit(f"{RUN}-session.json", lambda s: s.update(error_tail=[TORCH_DRIVER, text]))
    assert attempt(env, b, check_only=True).report.problems == [], text


def test_degenerate_set_on_an_answer_that_is_not_degenerate_is_refused(env):
    b = Bundle(env[1], failed_step="eval-r0", reps=("r0",))
    b.edit_turns("r0", lambda rows: rows[0].update(degenerate="no letters"))
    b.resummarize("r0")
    assert has(attempt(env, b), "k8s-001: degenerate is set, but the answer is not degenerate")


@pytest.mark.parametrize("low, ok", [(-20.0, False), (-0.5, False), (-20.000001, True), (None, True)])
def test_logprob_ok_false_needs_a_low_or_missing_logprob(env, low, ok):
    b = Bundle(env[1], failed_step="eval-r0", reps=("r0",))
    b.edit_turns("r0", lambda rows: rows[0].update(logprob_ok=False, min_logprob=low))
    b.resummarize("r0")
    res = attempt(env, b, check_only=True)
    assert (res.report.problems == []) is ok, (low, res.report.problems)
    if not ok:
        assert has(res, "k8s-001: logprob_ok is false but min_logprob")


def test_logprob_ok_true_at_exactly_the_bound_is_accepted(env):
    b = Bundle(env[1])
    b.edit_turns("r0", lambda rows: rows[0].update(logprob_ok=True, min_logprob=-20.0))
    assert attempt(env, b, check_only=True).report.problems == []


def test_a_corrupt_last_line_that_ends_in_a_newline_is_not_a_cut_line(env):
    b = Bundle(env[1], failed_step="eval-r0", reps=("r0",))
    b.make_incomplete("r0", 10)
    b.files[f"{RUN}-r0/turns.jsonl"] += b"{not json\n"
    assert has(attempt(env, b), "turns.jsonl: line 11 is not valid JSON")


@pytest.mark.parametrize("gpus, ok", [
    (["Tesla T4, 550.54.15, 15360 MiB"] * 2, True), (["NVIDIA T4, 550.54.15, 15360 MiB"] * 2, True),
    (["T4, 550.54.15, 15360 MiB"] * 2, True), (["Tesla T4, 550.54.15, 15360 MiB"], False),
    (["Tesla P100-PCIE-16GB, 550.54.15, 16384 MiB"] * 2, False), (["Tesla T4X, 550.54.15, 15360 MiB"] * 2, False),
])
def test_the_session_gpus_must_be_two_t4s(env, gpus, ok):
    b = Bundle(env[1])
    b.edit(f"{RUN}-session.json", lambda s: s.update(gpus=gpus))
    res = attempt(env, b, check_only=True)
    assert (res.report.problems == []) is ok and (ok or has(res, "gpus must be 2 x T4")), res.report.problems
