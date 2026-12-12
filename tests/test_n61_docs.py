"""N6.1: the README, the case study, portfolio.yml, the diagrams, how it was built and the walkthrough.

Every number a reader sees must come from a committed source: the rendered docs quote only display strings in
results/n61-site/summary.json, each naming its source file and pointer (tests/test_n61_summary.py resolves them); the
hand-written docs quote only numbers that appear in a committed source. Reader-facing text follows the owner's page
rules; each rule has a test that shows it catches its own breach.
"""
from __future__ import annotations

import json
import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import yaml

from vrag import diagrams, docs, summary

ROOT = Path(__file__).resolve().parents[1]
SVG_NS = "{http://www.w3.org/2000/svg}"
REPO = "https://github.com/biplob819/voice-rag-reference"
SITE = "https://biplob819.github.io/voice-rag-reference/"
READER_MD = ["README.md", "docs/case-study.md", "docs/how-i-built-it.md", "docs/walkthrough.md"]
PLAIN = ["docs/case-study.md", "docs/how-i-built-it.md"]       # no paths, even in code
RENDERED = ["README.md", "docs/case-study.md", "portfolio.yml"]


def read(rel: str) -> str:
    return (ROOT / rel).read_text()


def q() -> dict[str, str]:
    return {k: v["text"] for k, v in json.loads(read(summary.SUMMARY))["display"].items()}


# ---------------------------------------------------------------- readability (the owner's page rules)

IDS = re.compile(r"\b(?:OD|D|L)-\d+\b")
NODES = re.compile(r"\b[NW]\d\.\d\b")
CAPS_IDS = re.compile(r"\b(?:VR|HAR)-\d{2}\b")
SESSIONS = re.compile(r"\bsessions? s\d\b|\bn\d{2}-s\d\b", re.IGNORECASE)
CAPS = re.compile(r"\bSIMULATED\b|\bSYNTHETIC\b")
PATHS = re.compile(r"(?<![\w/.:-])(?:results|src|docs|configs|specs|tests|harness|tools|notebooks|data)/[\w./-]+")
MODULES = re.compile(r"\bvrag\.\w+")
# The repo's make targets: commands live in how-i-built-it and the README's "How to run it", never in the page, the
# case study or portfolio.yml (the owner's rule: no internal make targets in rendered text). Plain "make" is a word.
MAKE = re.compile(r"\bmake (?:-s )?(?:test|lint|land|deck-pdf|kit-check|site|docs|diagrams|all-local|check|"
                  r"walkthrough|screenshots)\b")
# The scale-and-speech caveat: said once per document, at the top; later places link back to it.
CAVEAT = re.compile(r"\bsynthetic\b|\bsynthesi[sz]ed (?:speech|for the loop)\b", re.IGNORECASE)
HIRING = ("hiring manager", "recruiter", "job application", "interview", "employer", "résumé")


def strip_links(text: str) -> str:
    text = re.sub(r"\]\([^)]*\)", "]", text)                   # markdown link targets
    return re.sub(r"https?://\S+", " ", text)


def strip_code(text: str) -> str:
    return re.sub(r"`[^`\n]*`", " ", re.sub(r"```.*?```", " ", text, flags=re.DOTALL))


def readability_problems(text: str, *, allow_code_paths: bool = True, allow_commands: bool = True) -> list[str]:
    body = strip_links(text)
    probs = [f"id {m}" for m in IDS.findall(body)] + [f"node {m}" for m in NODES.findall(body)]
    probs += [f"capability {m}" for m in CAPS_IDS.findall(body)] + [f"session {m}" for m in SESSIONS.findall(body)]
    probs += [f"capitals {m}" for m in CAPS.findall(body)]
    low = body.lower()
    probs += [f"hiring word {w}" for w in HIRING if w in low]
    code_free = strip_code(body) if allow_code_paths else body
    probs += [f"path {m.rstrip('.')}" for m in PATHS.findall(code_free)]
    probs += [f"module {m}" for m in MODULES.findall(code_free)]
    if not allow_commands:
        probs += [f"command {m}" for m in MAKE.findall(body)]
    return probs


def test_the_readability_check_catches_each_breach():
    clean = "The re-run passed (see [the prereg](docs/prereg.md)). Run `make site` to rebuild results/x."
    assert readability_problems(clean.replace(" results/x.", ".")) == []
    assert readability_problems(clean) == ["path results/x"]                    # a path in plain text
    assert readability_problems("Decided in D-22.") == ["id D-22"]
    assert readability_problems("OD-4 asked") == ["id OD-4"]
    assert readability_problems("see L-18") == ["id L-18"]
    assert readability_problems("node N3.2 built it") == ["node N3.2"]
    assert readability_problems("row VR-06 is green") == ["capability VR-06"]
    assert readability_problems("in session s8 it ran") == ["session session s8"]
    assert readability_problems("SYNTHETIC load") == ["capitals SYNTHETIC"]
    assert readability_problems("for a hiring manager") == ["hiring word hiring manager"]
    assert readability_problems("built by vrag.site") == ["module vrag.site"]
    assert readability_problems("`results/raw/x.json`", allow_code_paths=False) != []
    assert readability_problems("run n32-20261212T112024Z passed") == []        # run ids are allowed
    assert readability_problems("rebuild with `make all-local`", allow_commands=False) == ["command make all-local"]
    assert readability_problems("then make -s check", allow_commands=False) == ["command make -s check"]
    assert readability_problems("rebuild with `make all-local`") == []          # allowed where commands may live
    assert readability_problems("to make upgrades safer", allow_commands=False) == []   # plain make is a word


@pytest.mark.parametrize("rel", READER_MD)
def test_reader_facing_docs_follow_the_readability_rule(rel):
    assert readability_problems(read(rel), allow_code_paths=rel not in PLAIN,
                                allow_commands=rel != "docs/case-study.md") == []


def test_portfolio_and_diagrams_follow_the_readability_rule():
    body = "\n".join(re.sub(r'src: "[^"]*"', "", ln) for ln in read("portfolio.yml").splitlines()  # paths are fields
                     if not ln.lstrip().startswith(("#", "source:", "url:")))
    assert readability_problems(body, allow_code_paths=False, allow_commands=False) == []
    for name in diagrams.BUILDERS:
        texts = " ".join(t.text or "" for t in ET.fromstring(read(f"docs/assets/{name}")).iter(f"{SVG_NS}text"))
        assert readability_problems(texts, allow_code_paths=False) == [], name


def _top(text: str) -> str:
    return text[:text.index("\n## ")] if "\n## " in text else text


@pytest.mark.parametrize("rel", ["README.md", "docs/case-study.md"])
def test_synthetic_load_and_single_node_are_said_plainly_once_at_the_top(rel):
    text = read(rel)
    top = _top(text).lower()
    assert "synthetic load" in top and "single node" in top, rel
    assert text.lower().index("synthetic") < 1500, rel
    assert not CAPS.search(text)


def test_the_scripted_user_is_said_once_and_plainly_where_the_agent_step_is_reported():
    readme = read("README.md").lower()
    assert readme.count("scripted") == 1 and "the agent step's user is scripted" in readme
    p = read("portfolio.yml").lower()
    assert p.count("scripted") == 1 and "a scripted user" in p
    case = read("docs/case-study.md").lower()
    assert case.count("scripted") == 1 and "clarifying questions is scripted" in case


@pytest.mark.parametrize("rel", ["README.md", "docs/case-study.md", "portfolio.yml"])
def test_the_scale_and_speech_caveat_is_said_exactly_once_per_document(rel):
    text = read(rel)
    if rel == "portfolio.yml":
        text = "\n".join(ln for ln in text.splitlines() if not ln.lstrip().startswith("#"))
    assert len(CAVEAT.findall(text)) == 1, (rel, CAVEAT.findall(text))


def test_the_caveat_check_catches_a_second_mention():
    once = "Measured under synthetic load. Later: results."
    assert len(CAVEAT.findall(once)) == 1
    assert len(CAVEAT.findall(once + " Limits: synthetic load.")) == 2
    assert len(CAVEAT.findall(once + " The loop heard synthesised speech.")) == 2
    assert len(CAVEAT.findall(once + " Audio synthesised in another session.")) == 1    # a different point


def test_readme_limits_link_back_to_the_caveat_at_the_top():
    readme = read("README.md")
    limits = readme[readme.index("## Limits"):readme.index("Read [the case study]")]
    assert "](#voice-rag-reference)" in limits and not CAVEAT.search(limits)


def test_portfolio_yaml_labels_are_quoted():
    """Unquoted flow mappings once dropped "(fail)" qualifiers on a live page: every label and value is quoted."""
    for ln in read("portfolio.yml").splitlines():
        m = re.match(r"\s*(?:- )?\{?\s*(label|value|text|result|note|headline|alt|caption|before|after|target|"
                     r"current|tagline|who|cost):\s*(.+)$", ln)
        if m:
            assert m.group(2).startswith(('"', "'", ">")), ln
        for m in re.finditer(r"\b(label|value|alt|caption): ([^\"'{\s][^,}]*)", ln):
            raise AssertionError(f"unquoted {m.group(1)} in: {ln}")


# ---------------------------------------------------------------- numbers trace to committed sources

NUM = re.compile(r"(?<![\w.])\$?\d[\d,]*(?:\.\d+)?%?")
IDENT = re.compile(r"\b(?:[NW]\d\.\d|D-\d+|L-\d+|OD-\d+|p50|p95|v?\d+\.\d+\.\d+(?:-[\w.]+)?|\d{4}-\d{2}-\d{2}\w*|"
                   r"\d{8}T\d{6}Z\w*|[\w-]*\d+[\w-]*-[\w-]+|[A-Za-z]+\d+[\w.]*|\d+x\b|\d+-\d+%?|\d+(?:\.\d+)?[BM]\b)")
TOKEN = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")
SMALL = {"0", "1", "2", "3"}


def numbers_in(text: str) -> list[str]:
    text = re.sub(r"`[^`]*`", " ", text)
    text = re.sub(r"\]\([^)]*\)", "]", text)
    text = re.sub(r"https?://\S+", " ", text)
    text = IDENT.sub(" ", text)
    return [m.group(0) for m in NUM.finditer(text)]


def canonical(number: str) -> str:
    n = number.replace(",", "")
    return n.rstrip("0").rstrip(".") if "." in n else n


def display_numbers() -> set[str]:
    return {canonical(v) for v in q().values() if re.fullmatch(r"[\d.,+-]+", v)}


def test_the_number_check_catches_an_invented_number():
    known = {"2312", "5.54"}
    pick = lambda t: [n for n in numbers_in(t) if canonical(n.strip("$%")) not in known | SMALL]
    assert pick("a median of 2,312 ms and 5.54%") == []
    assert pick("a median of 2,313 ms") == ["2,313"]
    assert pick("within 5.5% here") == ["5.5%"]
    assert pick("model Qwen3-4B-Instruct-2507 and run n32-20261212T112024Z") == []


@pytest.mark.parametrize("rel", RENDERED)
def test_rendered_docs_quote_only_display_strings_that_name_their_source(rel):
    """README, the case study and portfolio.yml are rendered from the summary's display strings, each naming its
    source file and pointer; a number that is not one of them fails, and the committed file must be the fresh render
    (so a changed number in it fails too)."""
    text = read(rel)
    if rel == "portfolio.yml":
        text = "\n".join(ln for ln in text.splitlines() if not ln.lstrip().startswith(("#", "year:", "order:")))
    known = display_numbers()
    bad = [n for n in numbers_in(text) if canonical(n.strip("$%")) not in known | SMALL]
    assert bad == [], (rel, bad)
    assert docs.build(ROOT)[rel] == read(rel), f"{rel} is stale: run make docs"


def tracked() -> list[str]:
    return subprocess.run(["git", "ls-files", "results", "docs/compute-log.md", "docs/prereg.md"],
                          cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines()


def source_corpus() -> str:
    parts = [read("changelog.md"), read("docs/decisions.md"), read("docs/lessons.md")]
    for f in tracked():
        if f.endswith((".json", ".md")) and (ROOT / f).stat().st_size < 5_000_000:
            parts.append(read(f))
    return "\n".join(parts)


@pytest.mark.parametrize("rel", ["docs/how-i-built-it.md", "docs/walkthrough.md"])
def test_hand_written_numbers_come_from_committed_sources(rel):
    known = {canonical(m.group(0)) for m in TOKEN.finditer(source_corpus())}
    bad = [n for n in numbers_in(read(rel)) if canonical(n.strip("$%")) not in known | SMALL]
    assert bad == [], (rel, bad)


# ---------------------------------------------------------------- what the docs say

def test_readme_leads_with_the_same_audio_rerun_then_the_failures_and_the_dashboard():
    d = q()
    top = _top(read("README.md"))
    head = top[top.index("**Headline:**"):top.index("**What failed")]
    assert "same audio" in head and "quality held" in head
    for k in ("n32_p50", "target_ms", "n32_combined_grounded_correct", "n32_baseline_grounded_correct", "verdict_n32"):
        assert d[k] in head, k
    fails = top[top.index("**What failed"):top.index("**Dashboard:**")]
    for k in ("verdict_n11", "verdict_n21_first", "verdict_n21", "verdict_n31", "verdict_n41", "verdict_n42"):
        assert f"({d[k]})" in fails or d[k] in fails, k
    assert fails.count("(FAIL)") == 4 and "partial" in fails
    assert SITE in top
    assert top.index("system-design.svg") > top.index("**Dashboard:**")


def test_readme_and_case_study_publish_every_verdict_and_the_cost():
    d = q()
    readme, case = read("README.md"), read("docs/case-study.md")
    table = readme[readme.index("## Results, as published"):readme.index("## How to run it")]
    for run in summary.RUNS.values():
        assert run in table, run
    assert table.count("| FAIL:") == 4 and table.count("| PASS:") == 2 and "| partial:" in table
    for text in (readme, case):
        assert f"${d['gpu_usd']}" in text and d["gpu_usd"] == "0"
        assert "What the results show a platform owner should do" in text
        for k in ("n21_p50", "n31_p50", "n11_grounded", "n41_grounded_correct_with"):
            assert d[k] in text, k


def test_case_study_uses_the_sites_fixed_headings():
    heads = re.findall(r"^## (.+)$", read("docs/case-study.md"), re.MULTILINE)
    assert heads == ["What I built", "Decisions and trade-offs", "What failed", "Cost and how to reproduce"]


def test_how_i_built_it_has_plain_lessons_and_no_orchestration_wording():
    text = read("docs/how-i-built-it.md").lower()
    assert "## lessons worth keeping" in text
    for word in ("orchestrat", "subagent", "claude", "session name", "node "):
        assert word not in text, word


def test_walkthrough_is_a_real_recording_that_names_its_tool():
    w = read("docs/walkthrough.md")
    gif = (ROOT / "docs/assets/walkthrough.gif").read_bytes()
    assert gif[:6] in (b"GIF87a", b"GIF89a") and len(gif) > 20_000
    assert "pillow==13.0.0" in w and "no GPU" in w and "$0" in w and "simulated" in w
    script = read("scripts/walkthrough.py")
    assert "--fake" in script and "leaks" in script and "Path.home()" in script


# ---------------------------------------------------------------- diagrams

@pytest.mark.parametrize("name", sorted(diagrams.BUILDERS))
def test_each_diagram_is_committed_valid_svg_and_a_fresh_build(name):
    svg, boxes = diagrams.BUILDERS[name]()
    assert read(f"docs/assets/{name}") == svg, f"{name} is stale: run make diagrams"
    root = ET.fromstring(svg)
    assert root.tag == f"{SVG_NS}svg" and root.find(f"{SVG_NS}title") is not None
    assert "href" not in svg and "<script" not in svg and "@import" not in svg
    for b in boxes:
        for line in [b.title, *b.lines]:
            assert len(line) * diagrams.CHAR_W + 2 * diagrams.PAD <= b.w, (name, b.id, line)
    height = float(root.get("height"))
    assert all(b.y + b.h <= height - 34 for b in boxes), name             # clear of the legend row


def test_the_system_design_is_the_decision_view_with_built_and_not_built():
    sd = read("docs/assets/system-design.svg")
    for part in ("Users", "Too slow", "Answers that drift", "Misheard", "Speed levers", "Check before speaking",
                 "Trade-offs", "not built", "stroke-dasharray"):
        assert part in sd, part
    assert "notbuilt" in sd and "vLLM" not in sd and "0.34" not in sd          # no versions in the decision view
    arch = read("docs/assets/architecture.svg")
    for part in ("parakeet-tdt-0.6b-v3", "llama-nemotron-embed-1b-v2", "llama-nemotron-rerank-1b-v2",
                 "Qwen3-4B-Instruct-2507", "vLLM 0.34.0", "Kokoro-82M", "Citation check", "Kaggle", "Pages"):
        assert part in arch, part
    flow = read("docs/assets/dataflow.svg")
    for part in ("Question set", "Question audio", "Spans and turns", "Verdict", "Derived numbers", "Dashboard"):
        assert part in flow, part
    assert diagrams.main(["check"]) == 0


# ---------------------------------------------------------------- portfolio.yml

STORY = ["overview", "impact", "pain", "bet", "priorities", "evals", "improvements", "monitoring", "learnings", "next"]


def test_portfolio_has_the_site_shape():
    p = yaml.safe_load(read("portfolio.yml"))
    for k in ("slug", "title", "tagline", "kind", "status", "year", "links", "story", "headline", "metrics"):
        assert p.get(k), k
    assert p["kind"] == "case-study" and p["status"] in ("live", "launching", "shipped", "building", "design")
    assert p["license"] == "Apache-2.0" and p["slug"] == "voice-rag-reference"
    assert len(p["tagline"]) < 200 and p["links"]["repo"] == REPO and p["links"]["site"] == SITE
    for k, v in p["links"].items():
        assert v.startswith("https://"), k
    assert p["links"]["howBuilt"].endswith("docs/how-i-built-it.md")
    st = p["story"]
    assert [k for k in st if k in STORY] == STORY
    assert st["pain"]["who"] and st["pain"]["problem"] and st["pain"]["evidence"]
    assert {x["call"] for x in st["priorities"]} == {"built", "cut", "later"}
    for x in st["priorities"]:
        assert x["item"] and x["why"] and x.get("source"), x
    assert {e["status"] for e in st["evals"]} >= {"pass", "fail"}
    for e in st["evals"]:
        assert e["name"] and e["data"] and e["method"] and e["result"] and e["status"] in (
            "pass", "final", "provisional", "fail", "pending")
    for m in st["monitoring"]:
        assert m["metric"] and m["how"] and m["kind"] in ("north-star", "adoption", "quality", "guardrail", "cost")
    for x in st["learnings"]:
        assert x["lesson"] and x["now"]
    for x in st["improvements"]:
        assert x["metric"] and x["before"] and x["after"] and x["change"]
    assert st["next"]
    d = q()
    assert d["n32_p50"] in p["headline"]["value"] and "pass" in p["headline"]["label"]
    assert any("fail" in m["label"] for m in p["metrics"])
    assert any(x.startswith("What the results show") or "platform owner" in x for x in st["impact"]) or \
        len(st["impact"]) >= 4


def test_portfolio_evals_carry_each_runs_published_verdict():
    p = yaml.safe_load(read("portfolio.yml"))
    want = {v["run"]: v["verdict"].lower() for v in json.loads(read(summary.SUMMARY))["verdicts"]}
    for e in p["story"]["evals"]:
        run = re.search(r"(n\d{2}-\d{8}T\d{6}Z)", e["url"]).group(1)
        assert e["status"] == want[run], (e["name"], e["status"], want[run])
    assert sorted(e["status"] for e in p["story"]["evals"]) == ["fail", "fail", "fail", "fail", "pass", "pass"]


BLOB = REPO + "/blob/main"


def test_portfolio_has_screenshots_result_charts_the_walkthrough_datasets_and_proof():
    p = yaml.safe_load(read("portfolio.yml"))
    kinds = [i["kind"] for i in p["images"]]
    assert kinds[:3] == ["system", "architecture", "dataflow"]
    assert {"screenshot", "walkthrough"} <= set(kinds) and kinds.count("result") >= 2
    for im in p["images"]:
        path = ROOT / im["src"]
        assert path.is_file() and im["alt"], im
        if path.suffix == ".png":
            head = path.read_bytes()[:24]
            assert head[:8] == b"\x89PNG\r\n\x1a\n", im["src"]
            assert int.from_bytes(head[16:20], "big") >= 800, im["src"]          # a readable width
        if im["kind"] in ("result", "screenshot"):
            assert im.get("caption"), im
    assert next(i for i in p["images"] if i["kind"] == "walkthrough")["src"] == "docs/assets/walkthrough.gif"
    ds = {d["name"]: d for d in p["datasets"]}
    assert ds["Kubernetes documentation (kubernetes/website)"]["url"] == "https://github.com/kubernetes/website"
    assert "CC-BY-4.0" in ds["Kubernetes documentation (kubernetes/website)"]["note"]
    assert ds["HeySQuAD_human, validation split"]["url"] == "https://huggingface.co/datasets/yijingwu/HeySQuAD_human"
    assert "CC-BY-4.0" in ds["HeySQuAD_human, validation split"]["note"]
    assert "CC-BY-4.0" in ds["LibriSpeech ASR corpus, test-clean"]["note"]
    qs = ds["Kubernetes question set v1"]
    assert qs["url"] == f"{BLOB}/data/questions/k8s_text_v1.jsonl" and "Apache-2.0" in qs["note"]
    for d in p["datasets"]:
        assert d["url"].startswith("https://") and d["note"], d
    urls = {x["url"] for x in p["proof"]}
    for rel in ("results/raw/n32-20261212T112024Z-verdict.json", "results/raw/n31-20261212T000812Z-verdict.json",
                "results/raw/n21-20261210T190959Z-prereg.json", "results/raw/n11-20261209T131404Z-prereg.json",
                "docs/compute-log.md", "docs/prereg.md"):
        assert f"{BLOB}/{rel}" in urls and (ROOT / rel).is_file(), rel
    assert SITE in urls and all(x["label"] for x in p["proof"])


def test_portfolio_priority_sources_exist():
    decisions = read("docs/decisions.md")
    for x in yaml.safe_load(read("portfolio.yml"))["story"]["priorities"]:
        for ref in re.findall(r"\bD-\d+\b", x["source"]):
            assert f"## {ref}:" in decisions, ref
        for f in re.findall(r"[\w ]+\.md", x["source"]):
            assert (ROOT / f.strip()).is_file(), f


def test_the_screenshots_are_rebuilt_by_a_pinned_make_target():
    mk = read("Makefile")
    m = re.search(r"^screenshots:.*\n((?:\t.*\n)+)", mk, re.MULTILINE)
    assert m and "pillow==13.0.0" in m.group(1) and "scripts/screenshots.py" in m.group(1)
    for name in ("dashboard.png", "result-budget.png", "result-runs.png"):
        assert name in read("scripts/screenshots.py"), name


# ---------------------------------------------------------------- make and CI

def test_make_targets_rebuild_everything_from_committed_results():
    mk = read("Makefile")
    for target, cmd in (("site", "vrag.site build"), ("docs", "vrag.docs build"), ("diagrams", "vrag.diagrams build"),
                        ("walkthrough", "scripts/walkthrough.py")):
        m = re.search(rf"^{target}:.*\n((?:\t.*\n)+)", mk, re.MULTILINE)
        assert m and cmd in m.group(1), target
    assert re.search(r"^all-local: site docs diagrams$", mk, re.MULTILINE)
    m = re.search(r"^check:.*\n((?:\t.*\n)+)", mk, re.MULTILINE)
    for cmd in ("vrag.site check", "vrag.docs check", "vrag.diagrams check", "vrag.kit check"):
        assert cmd in m.group(1), cmd
    assert "- run: make check" in read(".github/workflows/ci.yml")
    assert docs.main(["check"]) == 0
