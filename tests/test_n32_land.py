"""N3.2 safety: vrag.land_opt2 checks the Kaggle zip as untrusted input with N3.1's rules (vrag.land_opt), plus N3.2's
own: the readings (D-36), the seed in the manifest, the seed check's record, every turn's question-audio checksum and
the N3.2 verdict recomputed. The zip comes from the notebook run end to end on CPU with stand-ins (tests/n32_fakes.py),
then is broken one rule at a time (L-11). Nothing here is a result."""
import json
import zipfile

import pytest
from n32_fakes import N32_READINGS, make_piper_hub, make_remote, run_notebook

from vrag import land_opt2


@pytest.fixture(scope="module")
def hub(tmp_path_factory):
    return make_piper_hub(tmp_path_factory.mktemp("hub"))


@pytest.fixture(scope="module")
def remote(tmp_path_factory, hub):
    return make_remote(tmp_path_factory.mktemp("remote"), N32_READINGS, hub[1])


@pytest.fixture(scope="module")
def good(tmp_path_factory, hub, remote):
    with pytest.MonkeyPatch.context() as mp:
        run = run_notebook(tmp_path_factory.mktemp("run"), mp, remote, hub[0])
    return run.zip, run.ns["RUN"]


def _check(path, remote, readings=N32_READINGS):
    return land_opt2.check(path, remote[0], readings=readings, expect_commit=remote[1])


def _members(path):
    with zipfile.ZipFile(path) as zf:
        return {i.filename: zf.read(i) for i in zf.infolist()}


def _edit(good, tmp, rel, fn):
    zpath, rid = good
    m = _members(zpath)
    name = f"results/raw/{rid}-{rel}"
    m[name] = fn(m[name].decode()).encode()
    out = tmp / "edited.zip"
    with zipfile.ZipFile(out, "w") as zf:
        for k, v in m.items():
            zf.writestr(k, v)
    return out


def _json_edit(fn):
    return lambda text: json.dumps(fn(json.loads(text)), indent=1, sort_keys=True) + "\n"


def _jsonl_edit(fn, n=0):
    def edit(text):
        rows = [json.loads(x) for x in text.splitlines()]
        rows[n] = fn(rows[n])
        return "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)
    return edit


def _refused(res, needle):
    assert res.status is None and any(needle in p for p in res.problems), res.problems


def test_the_good_zip_checks_complete(good, remote):
    res = _check(good[0], remote)
    assert res.problems == [] and res.status == "complete" and res.run == good[1], res.problems


def test_a_hosted_llm_url_in_a_config_is_refused(good, remote, tmp_path):
    z = _edit(good, tmp_path, "combined-v0/config.json",
              _json_edit(lambda c: c | {"llm_base_url": "https://integrate.api.nvidia.com/v1"}))
    _refused(_check(z, remote), "hosted")


def test_a_public_llm_url_the_whole_zip_scan_does_not_know_is_refused_by_the_config_check(good, remote, tmp_path):
    """The per-config check alone (land_opt2's is_hosted_url on llm_base_url): a public host that is not NVIDIA's names
    no hosted inference domain, so the whole-zip scan (check_hosted) passes it, and llm_base_url is not a CONFIG_KEYS
    key, so only the config check refuses it (N3.2 verifier, 2026-12-12)."""
    z = _edit(good, tmp_path, "combined-v0/config.json",
              _json_edit(lambda c: c | {"llm_base_url": "https://llm.example.org/v1"}))
    _refused(_check(z, remote), "the voice loop is self-run")


@pytest.mark.parametrize("suffix", [".wav", ".flac", ".safetensors", ".onnx"])
def test_audio_and_weights_are_refused(good, remote, tmp_path, suffix):
    m = _members(good[0])
    m[f"results/raw/{good[1]}-x{suffix}"] = b"RIFF"
    out = tmp_path / "w.zip"
    with zipfile.ZipFile(out, "w") as zf:
        for k, v in m.items():
            zf.writestr(k, v)
    _refused(_check(out, remote), "never landed")


def test_the_readings_must_be_the_owners(good, remote, tmp_path):
    z = _edit(good, tmp_path, "session.json", _json_edit(lambda s: s | {"readings": s["readings"] | {"n32": {}}}))
    _refused(_check(z, remote), "readings")


@pytest.mark.parametrize("key, value, needle", [
    ("record_audio_sha", None, "record_audio_sha"),
    ("opt_config", "baseline", "opt_config"),
])
def test_each_new_config_rule_refuses_its_own_case(good, remote, tmp_path, key, value, needle):
    z = _edit(good, tmp_path, "combined-v1/config.json", _json_edit(lambda c: c | {key: value}))
    _refused(_check(z, remote), needle)


@pytest.mark.parametrize("edit, needle", [
    (lambda m: {k: v for k, v in m.items() if k != "seed"}, "manifest: seed"),
    (lambda m: m | {"seed": 7}, "manifest: seed"),
])
def test_the_manifest_must_record_the_seed(good, remote, tmp_path, edit, needle):
    z = _edit(good, tmp_path, "audio-manifest.json", _json_edit(edit))
    _refused(_check(z, remote), needle)


@pytest.mark.parametrize("edit, needle", [
    (lambda r: r | {"ok": False}, "the seed check did not pass"),
    (lambda r: r | {"seed": 7}, "seed 7"),
    (lambda r: r | {"loads": [r["loads"][0], ["0" * 64] * len(r["loads"][0])]}, "the two loads differ"),
    (lambda r: r | {"loads": [["0" * 64] * r["n"]] * 2}, "not the manifest's first"),
    (lambda r: r | {"n": 0, "ids": [], "loads": [[], []]}, "n 0, expected the fixed 3"),
    (lambda r: r | {"n": 2, "ids": r["ids"][:2], "loads": [x[:2] for x in r["loads"]]}, "n 2, expected the fixed 3"),
    (lambda r: r | {"n": 4}, "n 4, expected the fixed 3"),
    (lambda r: r | {"loads": [x[:2] for x in r["loads"]]}, "each load holds n files"),
    (lambda r: r | {"ids": r["ids"][:2]}, "n question ids"),
    (lambda r: r | {"ids": list(reversed(r["ids"]))}, "question ids are not the manifest's first"),
])
def test_each_seed_check_rule_refuses_its_own_case(good, remote, tmp_path, edit, needle):
    z = _edit(good, tmp_path, "seed-check.json", _json_edit(edit))
    _refused(_check(z, remote), needle)


def test_a_seed_check_of_no_questions_is_refused_without_a_manifest_too():
    rec = {"ok": True, "seed": 0, "n": 0, "ids": [], "loads": [[], []], "problems": []}
    assert any("n 0" in p for p in land_opt2.seed_check_problems(rec, None, None))


@pytest.mark.parametrize("edit, needle", [
    (lambda t: {k: v for k, v in t.items() if k != "question_audio_sha256"}, "question_audio_sha256"),
    (lambda t: t | {"question_audio_sha256": "f" * 64}, "verdict"),
])
def test_every_turn_must_carry_its_question_audio_checksum(good, remote, tmp_path, edit, needle):
    z = _edit(good, tmp_path, "o3-rerank-v1/turns.jsonl", _jsonl_edit(edit, 4))
    _refused(_check(z, remote), needle)


@pytest.mark.parametrize("missing", ["seed-check.json", "verdict.json", "audio-manifest.json"])
def test_a_complete_run_needs_every_file(good, remote, tmp_path, missing):
    m = _members(good[0])
    del m[f"results/raw/{good[1]}-{missing}"]
    out = tmp_path / "m.zip"
    with zipfile.ZipFile(out, "w") as zf:
        for k, v in m.items():
            zf.writestr(k, v)
    res = _check(out, remote)
    assert res.status is None and any(missing in p for p in res.problems), res.problems


def test_the_verdict_marks_a_configuration_with_other_audio_not_judged(good, remote):
    """The verdict path itself (vrag.n32): one turn of o3-rerank-v1 heard other audio, so o3-rerank is not judged."""
    import tempfile
    from pathlib import Path

    from vrag import n32, optim
    from vrag.voice_eval import REPEATS

    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(good[0]) as zf:
        zf.extractall(tmp)
        raw = Path(tmp) / "results" / "raw"
        rid = good[1]
        summaries = {n: {r: json.loads((raw / f"{rid}-{n}-{r}" / "summary.json").read_text()) for r in REPEATS}
                     for n in optim.CONFIGS}
        turns = {f"{n}-{r}": [json.loads(x) for x in (raw / f"{rid}-{n}-{r}" / "turns.jsonl").read_text().splitlines()]
                 for n in optim.CONFIGS for r in REPEATS}
        manifest = json.loads((raw / f"{rid}-audio-manifest.json").read_text())["rows"]
    turns["o3-rerank-v1"][4]["question_audio_sha256"] = "f" * 64
    v = n32.verdict(summaries, rid, N32_READINGS, manifest, turns)
    assert v["same_audio"]["not_judged"] == ["o3-rerank"] and not v["configs"]["o3-rerank"]["judged"]
    assert v["configs"]["combined"]["judged"]
    rerank = [d for d in v["changes"].values() if d["config"] == "o3-rerank"]
    assert len(rerank) == 1 and rerank[0]["after_ms"] is None and rerank[0]["pass"] is None
    assert v["configs"]["o3-rerank"]["guard"]["judged"] is False
    lines = v["configs"]["combined"]["guard"]["lines"]
    assert lines and {ln["reference"] for ln in lines} == {"in-session-baseline"} and {ln["repeat"] for ln in lines} == {"v0"}
    assert {ln["metric"] for ln in lines} == {"correct", "grounded_correct", "citation_check_ok"}


@pytest.mark.parametrize("key, value", [("configs", "baseline+combined"), ("guard_reference", "in-session+n21-reported"),
                                        ("same_audio_proof", "manifest"), ("max_drop", "5")])
def test_the_verdict_refuses_a_reading_that_is_not_built(key, value):
    from vrag import n32
    from vrag.optim import VerdictError

    with pytest.raises(VerdictError, match="not built"):
        n32.verdict({}, "n32-x", N32_READINGS | {key: value}, [], {})
