"""N3.2: tools/n32_compare.py, the independent check. N3.1's recomputation (p50s, counts, before -> after) plus N3.2's
own: the same-audio check against the session manifest and the guard against the in-session baseline. It imports
nothing from vrag and reaches nothing by name. Run on the notebook's own output on stand-ins; nothing is a result."""
import ast
import importlib.util
import json
import shutil
from pathlib import Path

import pytest
from n32_fakes import N32_READINGS, make_piper_hub, make_remote, run_notebook

from vrag import optim, same_audio
from vrag.voice_eval import REPEATS

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "n32_compare.py"


def _tool():
    spec = importlib.util.spec_from_file_location("n32_compare", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    hub, pins = make_piper_hub(tmp_path_factory.mktemp("hub"))
    remote = make_remote(tmp_path_factory.mktemp("remote"), N32_READINGS, pins)
    with pytest.MonkeyPatch.context() as mp:
        r = run_notebook(tmp_path_factory.mktemp("run"), mp, remote, hub)
    assert r.session["failed_step"] is None and r.session["group_failed"] == {}
    return r


def test_the_tool_imports_nothing_from_vrag_and_reaches_nothing_by_name():
    src = TOOL.read_text(encoding="utf-8")
    names = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            names |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            names.add(node.module or "")
        elif isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", "")) in (
                "__import__", "import_module", "spec_from_file_location", "run_path", "run_module"):
            raise AssertionError(f"dynamic import in the tool: line {node.lineno}")
    assert not [n for n in names if n == "vrag" or n.startswith("vrag.") or n in ("importlib", "runpy")], names
    assert "sys.path" not in src
    assert _tool().REPEATS == REPEATS and tuple(_tool().CONFIGS) == tuple(optim.CONFIGS)


def test_the_tool_reproduces_the_verdict(run):
    rid = run.ns["RUN"]
    c = _tool().compare_n32(run.raw, rid)
    v = json.loads((run.raw / f"{rid}-verdict.json").read_text())
    for name in optim.CONFIGS:
        assert c["configs"][name]["pooled"]["voice_to_voice"]["p50"] == v["configs"][name]["p50_ms"], name
        assert c["configs"][name]["counts"] == v["configs"][name]["counts"], name
        lines = {ln["metric"]: ln for ln in v["configs"][name]["guard"]["lines"]}
        for metric, g in c["guard_in_session"][name].items():
            assert (g["drop"], g["pass"]) == (lines[metric]["drop"], lines[metric]["pass"]), (name, metric)
    for change, d in v["changes"].items():
        assert c["before_after"][d["config"]]["delta_ms"] == pytest.approx(d["delta_ms"]), change
    assert c["overall"]["pass"] == v["overall"]["pass"] and c["overall"]["latency_pass"] == v["overall"]["latency_pass"]


def test_the_tool_checks_the_same_audio_as_vrag_does(run, tmp_path):
    rid = run.ns["RUN"]
    c = _tool().compare_n32(run.raw, rid)
    man = json.loads((run.raw / f"{rid}-audio-manifest.json").read_text())["rows"]
    turns = {f"{n}-{r}": [json.loads(x) for x in (run.raw / f"{rid}-{n}-{r}" / "turns.jsonl").read_text().splitlines()]
             for n in optim.CONFIGS for r in REPEATS}
    assert c["same_audio"]["problems"] == same_audio.problems(man, turns) == []
    assert c["same_audio"]["turns_checked"] == sum(len(t) for t in turns.values())
    turns["o4-ttft-v2"][7]["question_audio_sha256"] = "e" * 64
    mine = _tool().same_audio_problems(man, turns)
    assert mine == same_audio.problems(man, turns) and len(mine) == 1 and mine[0].startswith("o4-ttft-v2: ")


@pytest.mark.parametrize("fall, passes", [(2, True), (3, False)])
def test_the_guard_allows_a_fall_of_2_and_not_3(run, tmp_path, fall, passes):
    """The owner's OD-3 bound at its edge: the in-session baseline's v0 gains `fall` correct answers, so the
    combined configuration falls `fall` below it (the stand-ins answer none correctly)."""
    rid = run.ns["RUN"]
    raw = tmp_path / "raw"
    shutil.copytree(run.raw, raw)
    path = raw / f"{rid}-baseline-v0" / "turns.jsonl"
    turns = [json.loads(x) for x in path.read_text().splitlines()]
    hit = [t for t in turns if not t["correct"]][:fall]
    assert len(hit) == fall
    for t in hit:
        t["correct"] = True
    path.write_text("".join(json.dumps(t, sort_keys=True) + "\n" for t in turns))
    c = _tool().compare_n32(raw, rid)
    g = c["guard_in_session"]["combined"]["correct"]
    assert g["drop"] == fall and g["pass"] is passes and c["overall"]["guard_pass"] is passes


def _vrag_verdict(raw, rid):
    from vrag import n32, n32_prereg

    summaries, turns, rows = n32._load(raw, rid)
    return n32.verdict(summaries, rid, n32_prereg.READINGS, rows, turns)


def _broken(run, tmp_path, rel, edit):
    rid = run.ns["RUN"]
    raw = tmp_path / "raw"
    shutil.copytree(run.raw, raw)
    edit(raw / f"{rid}-{rel}")
    return raw, rid


def _other_audio(n):
    def edit(path):
        turns = [json.loads(x) for x in path.read_text().splitlines()]
        turns[n]["question_audio_sha256"] = "e" * 64
        path.write_text("".join(json.dumps(t, sort_keys=True) + "\n" for t in turns))
    return edit


@pytest.mark.parametrize("rel, edit, not_judged", [
    ("baseline-v1/turns.jsonl", _other_audio(3), ["baseline"]),
    ("o4-ttft-v2/turns.jsonl", _other_audio(7), ["o4-ttft"]),
    ("combined-v0/turns.jsonl", _other_audio(0), ["combined"]),
    ("o3-rerank-v2/turns.jsonl", lambda p: p.unlink(), ["o3-rerank"]),
    ("baseline-v0/turns.jsonl", lambda p: p.unlink(), ["baseline"]),
])
def test_the_tool_and_the_verdict_agree_on_what_is_judged_and_on_the_pass(run, tmp_path, rel, edit, not_judged):
    """The pre-run review's finding 3: the N3.2 pass is on the same audio as its baseline, so one baseline turn on other
    audio leaves the pass unjudged in both; a repeat with a summary but no turns has no audio proof in both; and the
    tool reports no guard, rerun or before -> after for a configuration vrag does not judge."""
    raw, rid = _broken(run, tmp_path, rel, edit)
    c, v = _tool().compare_n32(raw, rid), _vrag_verdict(raw, rid)
    assert c["same_audio"]["problems"] == v["same_audio"]["problems"] and c["same_audio"]["problems"]
    assert c["same_audio"]["not_judged"] == v["same_audio"]["not_judged"] == not_judged
    assert c["overall"]["pass"] == v["overall"]["pass"]
    assert c["overall"]["latency_pass"] == v["overall"]["latency_pass"]
    if {"baseline", "combined"} & set(not_judged):
        assert c["overall"]["pass"] is None
    for name in optim.CONFIGS:
        g = v["configs"][name]["guard"]
        assert (name in c["guard_in_session"]) is g["judged"], name
        if g["judged"]:
            lines = {ln["metric"]: (ln["drop"], ln["pass"]) for ln in g["lines"]}
            assert {m: (x["drop"], x["pass"]) for m, x in c["guard_in_session"][name].items()} == lines, name
        assert c["rerun"].get(name) == v["configs"][name]["rerun"]["pass"], name
    for d in v["changes"].values():
        ba = c["before_after"].get(d["config"]) or {}
        assert (ba.get("before_ms"), ba.get("after_ms")) == (d["before_ms"], d["after_ms"]), d["config"]


def test_an_empty_manifest_judges_nothing_in_the_tool_or_the_verdict(run, tmp_path):
    raw, rid = _broken(run, tmp_path, "audio-manifest.json",
                       lambda p: p.write_text(json.dumps(json.loads(p.read_text()) | {"rows": []})))
    c, v = _tool().compare_n32(raw, rid), _vrag_verdict(raw, rid)
    assert c["same_audio"]["problems"] == v["same_audio"]["problems"] == ["manifest: no rows"]
    assert c["same_audio"]["not_judged"] == v["same_audio"]["not_judged"] == list(optim.CONFIGS)
    assert c["overall"]["pass"] is v["overall"]["pass"] is None and c["guard_in_session"] == {}
