"""N3.1 logical: the five changes are flags (D-28), and the `baseline` configuration reproduces N2.1 exactly: the same
engine flags, prompt, sampling, token cap, passages, rerank depth and batch and speak mode that run
n21-20261210T190959Z recorded, and on stand-ins the same requests and turns as the N2.1 code path. Nothing is a result."""
import dataclasses
import inspect
import json
import shlex
import subprocess
from pathlib import Path

import pytest
from n11_fakes import LLMServer

from vrag import backends, llm, optim, optim_prereg, voice_eval

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = Path(__file__).parent / "fixtures"
N21 = ROOT / "results" / "raw" / "n21-20261210T190959Z"
TIMING = {"ttft_ms", "ttfa_ms", "voice_to_voice_ms", "trace_id", "config_id", "min_logprob"}
OPT_TURN = {"search_ids", "rerank_scores", "n_spoken", "partial_spoken", "speak_error"}


def _fields(cfg):
    return {k: v for k, v in dataclasses.asdict(cfg).items() if k not in ("name", "flags")}


def test_the_seven_configurations_and_their_order():
    assert optim.CHANGES == ("short-answer", "spec-decode", "rerank-fewer", "ttft", "per-sentence")
    assert tuple(optim.CONFIGS) == ("baseline", "o1-short", "o2-specdec", "o3-rerank", "o4-ttft", "o5-sentence",
                                    "combined")
    assert optim.CONFIGS["baseline"].flags == () and optim.CONFIGS["combined"].flags == optim.CHANGES
    assert {optim.CHANGE_CONFIG[c] for c in optim.CHANGES} == set(optim.CONFIGS) - {"baseline", "combined"}


@pytest.mark.parametrize("change", optim.CHANGES)
def test_each_change_alone_differs_from_the_baseline_in_its_own_fields_only(change):
    base, cfg = _fields(optim.CONFIGS["baseline"]), _fields(optim.CONFIGS[optim.CHANGE_CONFIG[change]])
    assert {k for k in base if base[k] != cfg[k]} == set(optim.FIELDS_OF[change])
    assert optim.CONFIGS[optim.CHANGE_CONFIG[change]].flags == (change,)


def test_the_combined_configuration_has_every_change():
    base, comb = _fields(optim.CONFIGS["baseline"]), _fields(optim.CONFIGS["combined"])
    assert {k for k in base if base[k] != comb[k]} == {f for c in optim.CHANGES for f in optim.FIELDS_OF[c]}


def test_the_values_are_d28s():
    c = optim.CONFIGS
    assert (c["o1-short"].prompt, c["o1-short"].max_tokens) == ("short-v1", 128)
    assert c["o2-specdec"].spec_decode == {"method": "ngram", "num_speculative_tokens": 4, "prompt_lookup_max": 4,
                                           "prompt_lookup_min": 2}
    assert (c["o3-rerank"].rerank_candidates, c["o3-rerank"].rerank_batch) == (10, 10)
    assert (c["o4-ttft"].k_final, c["o4-ttft"].prefix_caching) == (3, True)
    assert c["o5-sentence"].speak_mode == "per-sentence-pass"


def test_the_engine_groups_cover_every_configuration_once():
    groups = optim.ENGINE_GROUPS
    assert tuple(groups) == ("base", "spec", "prefix", "both")
    assert sorted(n for names in groups.values() for n in names) == sorted(optim.CONFIGS)
    for g, names in groups.items():
        assert {optim.engine_group(optim.CONFIGS[n]) for n in names} == {g}


# ---------- the baseline is N2.1 ----------


def test_the_baseline_engine_flags_are_n21s_word_for_word():
    session = json.loads((N21.parent / f"{N21.name}-session.json").read_text())
    assert optim.serve_args(optim.CONFIGS["baseline"]) == session["llm_serve_args"] == optim.N21_SERVE_ARGS
    assert optim.serve_env(optim.CONFIGS["baseline"]) == {}


def test_the_engine_side_changes_add_only_their_flags():
    base = shlex.split(optim.N21_SERVE_ARGS)
    spec = shlex.split(optim.serve_args(optim.CONFIGS["o2-specdec"]))
    i = spec.index("--speculative-config")
    assert json.loads(spec[i + 1]) == optim.NGRAM and spec[:i] + spec[i + 2:] == base
    pre = shlex.split(optim.serve_args(optim.CONFIGS["o4-ttft"]))
    assert pre == [("--enable-prefix-caching" if a == "--no-enable-prefix-caching" else a) for a in base]
    assert optim.serve_env(optim.CONFIGS["o4-ttft"]) == {"VLLM_SERVER_DEV_MODE": "1"}
    both = shlex.split(optim.serve_args(optim.CONFIGS["combined"]))
    assert "--enable-prefix-caching" in both and "--speculative-config" in both and "--no-enable-prefix-caching" not in both
    for name in ("o1-short", "o3-rerank", "o5-sentence"):
        assert optim.serve_args(optim.CONFIGS[name]) == optim.N21_SERVE_ARGS, name


@pytest.mark.parametrize("rep", ["v0", "v1", "v2"])
def test_the_baseline_client_settings_are_what_n21_recorded(rep):
    c = json.loads((ROOT / "results" / "raw" / f"{N21.name}-{rep}" / "config.json").read_text())
    b = optim.CONFIGS["baseline"]
    assert (c["max_tokens"], c["k_search"], c["k_final"], c["speak_mode"]) == (b.max_tokens, b.k_search, b.k_final,
                                                                               b.speak_mode)
    assert b.rerank_candidates is None and c["sampling"] == {**llm.NEUTRAL_SAMPLING, "seed": 0}
    default_batch = inspect.signature(backends.NemotronReranker.__init__).parameters["batch_size"].default
    assert b.rerank_batch == default_batch == 8


def test_the_baseline_prompt_is_the_one_n21_ran():
    assert optim.PROMPTS["n11"] is llm.SYSTEM_PROMPT
    commit = json.loads((N21.parent / f"{N21.name}-session.json").read_text())["commit"]
    old = subprocess.run(["git", "show", f"{commit}:src/vrag/llm.py"], cwd=ROOT, capture_output=True, text=True,
                         check=True).stdout
    now = (ROOT / "src" / "vrag" / "llm.py").read_text()

    def block(src):
        start = src.index("SYSTEM_PROMPT = (")
        return src[start:src.index("\n)\n", start)]

    assert block(old) == block(now)


def test_the_short_prompt_changes_only_the_length_rule():
    old, new = optim.PROMPTS["n11"].splitlines(), optim.PROMPTS["short-v1"].splitlines()
    diff = [(a, b) for a, b in zip(old, new, strict=True) if a != b]
    assert diff == [("- Keep the answer short: one to three sentences.", "- Keep the answer short: one or two sentences.")]


# ---------- the CLI: requests and turns ----------


def _fixture_audio(tmp_path):
    spoken, audio = tmp_path / "spoken.jsonl", tmp_path / "audio"
    for cmd in (["spoken", "--questions", str(FIXTURE / "questions.jsonl"), "--out", str(spoken), "--write"],
                ["make-audio", "--spoken", str(spoken), "--questions", str(FIXTURE / "questions.jsonl"), "--tts", "fake",
                 "--out", str(audio)]):
        assert voice_eval.main(cmd) == 0
    return spoken, audio


@pytest.fixture
def readings_set(monkeypatch):
    monkeypatch.setattr(optim_prereg, "READINGS", {k: v[0] for k, v in optim_prereg.CHOICES.items()})


def _run(tmp_path, srv, out, opt=None, warmup="1", extra=()):
    spoken, audio = _fixture_audio(tmp_path)
    args = ["run", "--backend", "local", "--retrieval", "fake", "--asr", "fake", "--tts", "fake", "--llm-model", "m",
            "--llm-base-url", srv.url, "--docs", str(FIXTURE / "k8s_docs"), "--questions", str(FIXTURE / "questions.jsonl"),
            "--spoken", str(spoken), "--audio-dir", str(audio), "--out", str(out), "--root", str(tmp_path),
            "--warmup", warmup, *extra]
    if opt:
        args += ["--opt-config", opt]
    return voice_eval.main(args)


def _turns(out):
    return [json.loads(x) for x in (out / "turns.jsonl").read_text().splitlines()]


def test_the_baseline_sends_n21s_requests_and_gives_n21s_turns(tmp_path, readings_set):
    with LLMServer() as srv:
        assert _run(tmp_path / "a", srv, tmp_path / "n21") == 0
        n21_bodies = list(srv.bodies)
    with LLMServer() as srv:
        assert _run(tmp_path / "b", srv, tmp_path / "base", opt="baseline") == 0
        base_bodies = list(srv.bodies)
        assert srv.httpd.resets == 0, "no prefix caching in the baseline"
    assert base_bodies == n21_bodies, "the same request bodies, messages included"
    a, b = _turns(tmp_path / "n21"), _turns(tmp_path / "base")
    assert [{k: v for k, v in t.items() if k not in TIMING} for t in a] == \
           [{k: v for k, v in t.items() if k not in TIMING | OPT_TURN} for t in b]
    c = json.loads((tmp_path / "base" / "config.json").read_text())
    assert c["opt_config"] == "baseline" and c["opt_flags"] == [] and c["serve_args"] == optim.N21_SERVE_ARGS
    assert c["system_prompt_sha256"] == optim.prompt_sha256("n11") and c["max_tokens"] == 512 and c["k_final"] == 5
    # Rerank depth and batch (the criterion's words): all 20 search candidates, in N2.1's reranker batch (the
    # NemotronReranker default N2.1 ran with); a batch of 10, the o3-rerank value, must fail here (verifier, 2026-12-12).
    n21_batch = inspect.signature(backends.NemotronReranker.__init__).parameters["batch_size"].default
    assert (c["k_search"], c["rerank_candidates"], c["rerank_batch"]) == (20, None, n21_batch) == (20, None, 8)
    s = json.loads((tmp_path / "base" / "summary.json").read_text())
    assert s["opt_config"] == "baseline" and s["n_speak_errors"] == 0 and len(s["answers_sha256"]) == 4
    assert (tmp_path / "base" / "engine.json").is_file()


def test_each_client_side_change_reaches_the_engine_and_the_records(tmp_path, readings_set):
    with LLMServer() as srv:
        assert _run(tmp_path / "1", srv, tmp_path / "o1", opt="o1-short") == 0
        assert all(b["max_tokens"] == 128 for b in srv.bodies)
        assert all(b["messages"][0]["content"] == optim.PROMPTS["short-v1"] for b in srv.bodies)
    with LLMServer() as srv:
        assert _run(tmp_path / "3", srv, tmp_path / "o3", opt="o3-rerank") == 0
    for t in _turns(tmp_path / "o3"):
        scored = [x for x in t["rerank_scores"] if x is not None]
        assert len(scored) == 10 and t["rerank_scores"][:10] == scored and set(t["retrieved_ids"]) <= set(t["search_ids"][:10])
    with LLMServer() as srv:
        assert _run(tmp_path / "4", srv, tmp_path / "o4", opt="o4-ttft") == 0
        assert srv.httpd.resets == 1, "the cache is emptied after the warm-up, once"
        assert all(b["messages"][1]["content"].count("(source: ") == 3 for b in srv.bodies)
    with LLMServer() as srv:
        assert _run(tmp_path / "5", srv, tmp_path / "o5", opt="o5-sentence") == 0
    c = json.loads((tmp_path / "o5" / "config.json").read_text())
    assert c["speak_mode"] == "per-sentence-pass" and c["opt_flags"] == ["per-sentence"]
    eng = json.loads((tmp_path / "o4" / "engine.json").read_text())
    assert eng["counters"]["vllm:prefix_cache_queries"] > 0


def test_an_optimised_measured_run_refuses_while_the_n31_readings_are_unset(tmp_path, monkeypatch):
    monkeypatch.setattr(optim_prereg, "READINGS", dict.fromkeys(optim_prereg.CHOICES, optim_prereg.OWNER_TO_SET))
    with LLMServer() as srv:
        assert _run(tmp_path, srv, tmp_path / "o", opt="o1-short") == 2
    assert not (tmp_path / "o").exists()


def test_a_failed_prefix_cache_reset_stops_the_repeat_before_its_first_turn(tmp_path, readings_set):
    with LLMServer(mode="reset-fail") as srv:
        assert _run(tmp_path, srv, tmp_path / "o", opt="o4-ttft") == voice_eval.EXIT_DOWN
    assert not (tmp_path / "o" / "summary.json").exists()
    assert not (tmp_path / "o" / "turns.jsonl").exists() or not (tmp_path / "o" / "turns.jsonl").read_text()
