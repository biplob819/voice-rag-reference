"""N6.1: the static dashboard (site/index.html) shows only numbers read from committed files.

The checker here resolves every traced element on its own (its own JSON pointer and its own .jsonl reader), so a bug
in vrag.site's resolver cannot agree with itself. Any digit in the visible text outside a traced element or an
identifier (<code>, or class "id") fails. Charts carry their scale in data attributes, and each bar is re-derived here.
"""
from __future__ import annotations

import json
import re
import subprocess
from html.parser import HTMLParser
from pathlib import Path

import pytest

from vrag import site

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "site" / "index.html"
VOID = {"meta", "br", "hr", "img", "input", "link", "circle", "line", "rect", "polyline", "path"}
N32 = "n32-20261212T112024Z"
V32 = f"results/raw/{N32}-verdict.json"
SUM = "results/n61-site/summary.json"
VERDICTS = {f"results/raw/{r}-{k}.json": key for r, k, key in (
    ("n11-20261209T131404Z", "prereg", "/prereg_pass"), ("n21-20261210T190959Z", "prereg", "/prereg_pass"),
    ("n31-20261212T000812Z", "verdict", "/overall/pass"), (N32, "verdict", "/overall/pass"),
    ("n41-20261211T090649Z", "verdict", "/pass"), ("n42-20261211T154853Z", "verdict", "/pass"))}


def git_tracked(root: Path) -> set[str]:
    return set(subprocess.run(["git", "ls-files"], cwd=root, capture_output=True, text=True,
                              check=True).stdout.splitlines())


def read_source(root: Path, src: str):
    text = (root / src).read_text()
    if src.endswith(".jsonl"):
        return [json.loads(x) for x in text.splitlines() if x.strip()]
    if src.endswith(".json"):
        return json.loads(text)
    raise AssertionError(f"unknown source kind {src}")


NONE = object()


def at(doc, ptr: str):
    for k in [p.replace("~1", "/").replace("~0", "~") for p in ptr[1:].split("/")]:
        if isinstance(doc, list):
            i = int(k)
            if not -len(doc) <= i < len(doc):
                return NONE
            doc = doc[i]
        elif isinstance(doc, dict) and k in doc:
            doc = doc[k]
        else:
            return NONE
    return doc


def expected_text(doc, attrs: dict) -> str | None:
    v = at(doc, attrs["data-ptr"])
    if v is NONE:
        return None
    fmt = attrs["data-fmt"]
    if fmt == "s":
        return str(v)
    assert not isinstance(v, bool) and v is not None, attrs
    x = float(v) * float(attrs.get("data-scale", 1))
    if fmt.endswith("d"):
        assert x == int(x), attrs
        return format(int(x), fmt)
    return format(x, fmt)


class Reader(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack: list[tuple[str, dict]] = []
        self.traced: list[tuple[dict, list[str]]] = []
        self.loose: list[str] = []
        self.elements: list[tuple[str, dict]] = []
        self.visible: list[str] = []
        self.scripts: list[str] = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        self.elements.append((tag, a))
        if tag in VOID:
            return
        self.stack.append((tag, a))
        if "data-src" in a and "data-fmt" in a:
            self.traced.append((a, []))

    def handle_startendtag(self, tag, attrs):
        self.elements.append((tag, dict(attrs)))

    def handle_endtag(self, tag):
        while self.stack:
            t, _ = self.stack.pop()
            if t == tag:
                break

    def handle_data(self, data):
        tags = [t for t, _ in self.stack]
        if "style" in tags or "title" in tags and "svg" not in tags:
            return
        if "script" in tags:
            self.scripts.append(data)
            return
        self.visible.append(data)
        for t, a in reversed(self.stack):
            if "data-src" in a and "data-fmt" in a:
                for ta, texts in reversed(self.traced):
                    if ta is a:
                        texts.append(data)
                        return
            if t == "code" or "id" in a.get("class", "").split():
                return
        if re.search(r"\d", data):
            self.loose.append(data.strip())


def parse(text: str) -> Reader:
    r = Reader()
    r.feed(text)
    return r


def page_problems(text: str, root: Path, tracked: set[str], extra: dict | None = None) -> list[str]:
    r = parse(text)
    problems = [f"untraced number in text: {t[:80]!r}" for t in r.loose]
    docs: dict[str, object] = dict(extra or {})
    for attrs, texts in r.traced:
        src = attrs["data-src"]
        if not src.startswith("results/"):
            problems.append(f"source outside results/: {src}")
            continue
        if src not in tracked and src not in docs:
            problems.append(f"source not committed: {src}")
            continue
        if src not in docs:
            docs[src] = read_source(root, src)
        want = expected_text(docs[src], attrs)
        got = "".join(texts)
        if want is None:
            problems.append(f"{src} has nothing at {attrs['data-ptr']}")
        elif got != want:
            problems.append(f"{src} {attrs['data-ptr']}: page shows {got!r}, the file gives {want!r}")
    return problems


TEXT = PAGE.read_text() if PAGE.exists() else ""


def section(name: str) -> str:
    body = TEXT[TEXT.index(f'<section id="{name}">'):]
    return body[:body.index("</section>")]


# ---------------------------------------------------------------- the committed page

def test_every_number_on_the_page_is_traced_to_a_committed_result():
    assert page_problems(TEXT, ROOT, git_tracked(ROOT)) == []
    r = parse(TEXT)
    assert len(r.traced) >= 300, len(r.traced)
    srcs = {a["data-src"] for a, _ in r.traced}
    for f in [*VERDICTS, SUM, f"results/raw/{N32}-combined-v0/turns.jsonl",
              "results/raw/n21-20261210T160806Z-landing.json"]:
        assert f in srcs, f


def test_the_checker_fails_an_untraced_digit_a_wrong_value_and_an_uncommitted_source():
    tracked = git_tracked(ROOT)
    good = f'<p>Median <span class="n" data-src="{V32}" data-ptr="/overall/max_ms" data-fmt=",.0f">2,500</span>.</p>'
    assert page_problems(good, ROOT, tracked) == []
    assert page_problems(good.replace("Median <", "Median 7 <"), ROOT, tracked) != []
    assert page_problems(good.replace("/overall/max_ms", "/overall/max"), ROOT, tracked) != []
    assert page_problems(good.replace(">2,500<", ">2,400<"), ROOT, tracked) != []
    assert page_problems(good.replace(V32, "results/raw/nope.json"), ROOT, tracked) != []
    assert page_problems(good.replace(V32, "README.md"), ROOT, tracked) != []
    row = f'<td><span class="n" data-src="results/raw/{N32}-combined-v0/turns.jsonl" data-ptr="/0/question_id" ' \
          'data-fmt="s">k8s-001</span></td>'
    assert page_problems(row, ROOT, tracked) == []
    assert page_problems(row.replace("k8s-001<", "k8s-002<"), ROOT, tracked) != []
    svg = '<svg><text class="lbl">2 s</text></svg>'
    assert page_problems(svg, ROOT, tracked) != []
    assert page_problems(svg.replace('"lbl"', '"lbl id"'), ROOT, tracked) == []


def test_the_committed_page_is_a_fresh_build():
    assert site.build(ROOT) == TEXT, "site/index.html is stale: run make site"


def test_the_page_has_no_script_and_makes_no_external_request():
    r = parse(TEXT)
    assert not any(t in ("script", "link", "img", "iframe", "object", "embed") for t, _ in r.elements)
    for tag, a in r.elements:
        for k, v in a.items():
            if k in ("src", "srcset", "data", "action", "poster") or (k == "href" and tag != "a"):
                raise AssertionError(f"{tag} {k}={v}")
    assert "url(" not in TEXT and "@import" not in TEXT
    links = [a["href"] for t, a in r.elements if t == "a"]
    assert links and all(h.startswith(("#", site.REPO + "/")) or h == site.REPO for h in links), links


def test_the_sections_are_the_prds_and_lead_with_the_headline():
    order = ["headline", "lessons", "prereg", "budget", "runs", "quality", "changes", "agent", "errors", "cost",
             "data", "limits"]
    pos = [TEXT.index(f'<section id="{s}">') for s in order]
    assert pos == sorted(pos)


def test_the_headline_is_the_same_audio_rerun_and_the_failures_follow_it():
    paras = re.findall(r"<p[^>]*>.*?</p>", section("headline"), re.DOTALL)
    first, second = paras[0], paras[1]
    shown = {(a["data-src"], a["data-ptr"]): "".join(t) for a, t in parse(first).traced}
    assert shown[(V32, "/overall/p50_ms")] == "2,312" and shown[(V32, "/overall/max_ms")] == "2,500"
    assert f'data-src="{V32}" data-ptr="/overall/pass">PASS<' in first
    assert "same audio" in first and "quality held" in first
    for src, ptr in VERDICTS.items():
        if src != V32:
            assert f'data-src="{src}" data-ptr="{ptr}"' in second, src
    assert second.count(">FAIL<") == 4 and "failures stay published" in second


def test_what_the_results_show_a_platform_owner_should_do():
    sec = section("lessons")
    assert "What the results show a platform owner should do" in sec
    assert sec.count("<li>") >= 3
    assert page_problems(sec, ROOT, git_tracked(ROOT)) == []


def _bools(text: str) -> list[tuple[dict, str]]:
    return [(dict(re.findall(r'([\w-]+)="([^"]*)"', m.group(1))), m.group(2))
            for m in re.finditer(r'<span ([^>]*data-bool="1"[^>]*)>([^<]*)</span>', text)]


def test_every_prereg_verdict_file_appears_with_its_published_verdict():
    sec = section("prereg")
    shown = {(a["data-src"], a["data-ptr"]): w for a, w in _bools(sec)}
    for src, ptr in VERDICTS.items():
        v = at(read_source(ROOT, src), ptr)
        assert shown[(src, ptr)] == ("PASS" if v is True else "FAIL"), src
    assert [shown[(s, p)] for s, p in VERDICTS.items()] == ["FAIL", "FAIL", "FAIL", "PASS", "FAIL", "PASS"]
    # each part of a run is shown too, each from its own file
    for src, ptr in (("results/raw/n21-20261210T190959Z-prereg.json", "/latency/pass"),
                     ("results/raw/n21-20261210T190959Z-prereg.json", "/wer/pass"),
                     ("results/raw/n31-20261212T000812Z-verdict.json", "/overall/guard_pass"),
                     ("results/raw/n31-20261212T000812Z-verdict.json", "/overall/latency_pass"),
                     ("results/raw/n11-20261209T131404Z-prereg.json", "/baseline/grounded_correct_pass"),
                     ("results/raw/n41-20261211T090649Z-verdict.json", "/guard/pass"),
                     (V32, "/overall/guard_pass")):
        assert shown[(src, ptr)] == ("PASS" if at(read_source(ROOT, src), ptr) else "FAIL"), (src, ptr)
    # the first voice-loop attempt landed partial: shown as partial, from its landing record
    land = "results/raw/n21-20261210T160806Z-landing.json"
    assert f'class="chip partial" data-src="{land}" data-ptr="/status" data-fmt="s">partial<' in sec


def test_every_true_or_false_is_shown_as_pass_or_fail_from_its_source():
    chips = _bools(TEXT)
    assert len(chips) >= 30
    for a, word in chips:
        v = at(read_source(ROOT, a["data-src"]), a["data-ptr"])
        assert isinstance(v, bool), a
        assert word == ("PASS" if v else "FAIL"), a
        assert a["class"] == f"chip {'pass' if v else 'fail'}", a
    vis = " ".join(parse(TEXT).visible)
    assert not re.search(r"\b(?:True|False|true|false|None|null)\b", vis)


def test_the_dashboard_follows_the_readability_rule():
    from test_n61_docs import readability_problems  # pytest puts tests/ on the path

    text = " ".join(parse(TEXT).visible)
    assert readability_problems(text, allow_code_paths=False, allow_commands=False) == []
    top = text[:text.index("The re-run on the same audio")]
    assert "synthetic load" in top and "single" in top
    from test_n61_docs import CAVEAT
    assert len(CAVEAT.findall(text)) == 1, ("said once, at the top", CAVEAT.findall(text))
    assert len(re.findall(r"\bscripted\b", text)) == 1 and "simulated" in section("agent")
    assert 'id="scale"' in TEXT[:TEXT.index('<section id="headline">')] and 'href="#scale"' in section("limits")


def test_each_runs_seeded_repeat_bar_comes_from_its_own_amendment_or_verdict():
    """N1.1's and N2.1's bars are in their own verdict files; the later runs' verdict files hold none, so each bar is
    read from that run's own amendment in docs/prereg.md (via the summary) and links to that line."""
    sec = section("prereg")
    s = read_source(ROOT, SUM)
    for run in ("n31-20261212T000812Z", N32, "n41-20261211T090649Z", "n42-20261211T154853Z"):
        bar = s["rerun_bars"][run]
        head = sec.index(f"<code>{run}</code>")
        row = sec[sec.index("Seeded repeat", head):]
        row = row[:row.index("</tr>")]
        assert f'data-src="{SUM}" data-ptr="/rerun_bars/{run}/max_diff"' in row, run
        assert f'href="{site.REPO}/blob/main/docs/prereg.md#L{bar["line"]}"' in row, run
    for run, src in (("n11-20261209T131404Z", "prereg"), ("n21-20261210T190959Z", "prereg")):
        head = sec.index(f"<code>{run}</code>")
        row = sec[sec.index("Seeded repeat", head):]
        row = row[:row.index("</tr>")]
        assert f'data-src="results/raw/{run}-{src}.json" data-ptr="/thresholds/rerun_max_diff_count"' in row, run


# ---------------------------------------------------------------- charts

def charts(kind: str) -> list[tuple[dict, list[tuple[str, dict]]]]:
    r = parse(TEXT)
    out, cur = [], None
    for tag, a in r.elements:
        if tag == "svg":
            cur = (a, []) if a.get("data-chart") == kind else None
            if cur:
                out.append(cur)
        elif cur is not None:
            cur[1].append((tag, a))
    return out


def _x(svg: dict, v: float) -> float:
    return float(svg["data-x0"]) + v / float(svg["data-xmax"]) * float(svg["data-w"])


def test_the_latency_budget_stacks_each_configurations_parts_and_marks_its_median():
    (svg, inner), = charts("budget")
    s = read_source(ROOT, SUM)
    v32 = read_source(ROOT, V32)
    rects = [a for t, a in inner if t == "rect" and "data-part" in a]
    assert len(rects) == 7 * 8
    for c in s["budget"]["configs"]:
        mine = [a for a in rects if a["data-config"] == c["config"]]
        assert [a["data-part"] for a in mine] == ["asr", "embed", "search", "rerank", "llm", "cite", "tts", "gaps"]
        x = float(svg["data-x0"])
        for a in mine:
            assert float(a["x"]) == pytest.approx(x, abs=0.05)
            v = at(s, a["data-ptr"])
            assert v == c["parts_ms"][a["data-part"]]
            assert float(a["width"]) == pytest.approx(v / float(svg["data-xmax"]) * float(svg["data-w"]), abs=0.01)
            x += float(a["width"])
        assert x == pytest.approx(_x(svg, c["mean_ms"]), abs=0.2)
    ticks = [a for t, a in inner if t == "line" and "p50" in a.get("class", "")]
    assert len(ticks) == 7
    for a in ticks:
        assert float(a["x1"]) == pytest.approx(_x(svg, at(v32, a["data-ptr"])), abs=0.01)
    (target,) = [a for t, a in inner if t == "line" and "target" in a.get("class", "")]
    assert float(target["x1"]) == pytest.approx(_x(svg, v32["overall"]["max_ms"]), abs=0.01)


def test_the_before_and_after_chart_draws_each_median_from_its_file_and_flags_each_failure():
    (svg, inner), = charts("runs")
    bars = [a for t, a in inner if t == "rect" and "bar" in a.get("class", "")]
    assert len(bars) == 1 + 7 * 2
    flagged = 0
    for a in bars:
        doc = read_source(ROOT, a["data-src"])
        assert float(a["width"]) == pytest.approx(at(doc, a["data-ptr"]) / float(svg["data-xmax"])
                                                  * float(svg["data-w"]), abs=0.01)
        ok = at(doc, a["data-ok-ptr"])
        assert isinstance(ok, bool) and a["data-ok"] == ("PASS" if ok else "FAIL")
        assert ("flag" in a["class"].split()) == (not ok), a
        flagged += not ok
    assert flagged == 1 + 7                       # the voice loop, and every configuration of the first run
    sec = section("runs")
    assert sec.count("> FAIL</tspan>") == flagged


def test_each_chart_axis_fits_its_data_and_labels_do_not_collide():
    for kind in ("budget", "runs"):
        (svg, inner), = charts(kind)
        xmax = float(svg["data-xmax"])
        if kind == "budget":
            vals = [c["mean_ms"] for c in read_source(ROOT, SUM)["budget"]["configs"]]
            vals += [at(read_source(ROOT, V32), a["data-ptr"]) for t, a in inner if t == "line" and "data-ptr" in a]
        else:
            vals = [at(read_source(ROOT, a["data-src"]), a["data-ptr"]) for t, a in inner
                    if t == "rect" and "data-ptr" in a]
        assert max(vals) <= xmax < max(vals) * 1.25, (kind, xmax, max(vals))
        labels = [(float(a["x"]), float(a["y"]), a) for t, a in inner if t == "text"]
        rows = [(x, y) for x, y, a in labels if a.get("text-anchor") == "end"]
        for i, (x1, y1) in enumerate(rows):
            for x2, y2 in rows[i + 1:]:
                assert abs(y1 - y2) >= 12, (kind, y1, y2)
        legend = [(x, y) for x, y, a in labels if "lbl" in a.get("class", "") and a.get("text-anchor") is None]
        assert all(x < float(svg["viewbox"].split()[2]) - 40 for x, _ in legend), (kind, legend)


# ---------------------------------------------------------------- the error browser

def test_the_error_browser_shows_every_failed_question_with_its_stages():
    sec = section("errors")
    rows = re.findall(r'<tr data-row="(\d+)" data-labels="([^"]*)">(.*?)</tr>', sec, re.DOTALL)
    s = read_source(ROOT, SUM)["errors"]
    assert [(int(i), labs.split("|")) for i, labs, _ in rows] == [(r["row"], r["labels"]) for r in s["rows"]]
    turns = read_source(ROOT, s["src"])
    for i, labs, body in rows:
        t = turns[int(i)]
        assert not t["grounded_correct"]
        for lab in labs.split("|"):
            assert f'<span class="chip lab">{lab}</span>' in body
        assert f'data-ptr="/{i}/answer"' in body and f'data-ptr="/{i}/question"' in body
        assert ("Heard:" in body) == ("misheard" in labs)
        assert ("fallback line" in body) == bool(t["fallback"])
    assert len(rows) == 100 - read_source(ROOT, V32)["configs"]["combined"]["counts"]["v0"]["grounded_correct"]


# ---------------------------------------------------------------- the builder

def test_the_builder_refuses_sources_outside_results_or_not_committed():
    s = site.Sources(ROOT)
    with pytest.raises(site.SiteError, match="results/"):
        s.doc("README.md")
    s.tracked = s.tracked - {V32}
    with pytest.raises(site.SiteError, match="not committed"):
        s.doc(V32)
    with pytest.raises(site.SiteError):
        site.shown(2.5, "d")
    pg = site.Page(site.Sources(ROOT))
    with pytest.raises(site.SiteError, match="true or false"):
        pg.ok(V32, "/overall/p50_ms")


def test_make_site_builds_and_checks_the_page():
    mk = (ROOT / "Makefile").read_text()
    m = re.search(r"^site:.*\n((?:\t.*\n)+)", mk, re.MULTILINE)
    assert m and "vrag.site build" in m.group(1)
    assert site.main(["check"]) == 0
