"""N6.1: the static dashboard, one self-contained site/index.html built from committed results only (D-39).

Every number in the page's visible text sits in an element that names where it comes from:

    <span class="n" data-src="results/raw/...-verdict.json" data-ptr="/overall/p50_ms" data-fmt=",.0f">2,312</span>

- `data-src`: a file git tracks under `results/`. A `.jsonl` file reads as a list of rows.
- `data-ptr`: a JSON pointer into it; `data-scale` a factor; `data-fmt` a Python format spec (`s` shows a string).
- A true/false verdict shows as PASS or FAIL in a chip with `data-bool`.
Model names, run ids and other identifiers sit in `<code>` or class "id". tests/test_n61_site.py resolves every traced
element with its own reader and fails on a digit anywhere else in the visible text. Charts are plain SVG and carry their
scale in data attributes, so the tests re-derive each bar. The page has no script and makes no outside request.

    python -m vrag.site build    # writes results/n61-site/summary.json and site/index.html
    python -m vrag.site check    # exit 1 if either differs from a fresh build
"""
from __future__ import annotations

import html
import json
import math
import subprocess
import sys
from pathlib import Path

from vrag import summary
from vrag.summary import (
    CONFIG_NAME,
    CONFIGS,
    N11,
    N21,
    N21A,
    N31,
    N32,
    N41,
    N42,
    PART_NAME,
    PARTS,
    raw,
    verdict_src,
)

PAGE = "site/index.html"
REPO = "https://github.com/biplob819/voice-rag-reference"
SUM = summary.SUMMARY
V11, V21, V31, V32, V41, V42 = (verdict_src(r) for r in (N11, N21, N31, N32, N41, N42))
CHANGE = {"o1-short": "short-answer", "o2-specdec": "spec-decode", "o3-rerank": "rerank-fewer", "o4-ttft": "ttft",
          "o5-sentence": "per-sentence"}
COLOURS = {"asr": "#7b61c9", "embed": "#2f9e8f", "search": "#8fbf4d", "rerank": "#e0a030", "llm": "#2f6fb5",
           "cite": "#c2410c", "tts": "#b83280", "gaps": "#9aa3b5"}


class SiteError(Exception):
    pass


# ---------------------------------------------------------------- sources

def tracked_files(root: Path) -> set[str]:
    out = subprocess.run(["git", "ls-files", "results"], cwd=root, capture_output=True, text=True, check=True).stdout
    return set(out.splitlines())


def shown(value, fmt: str, scale: float | None = None) -> str:
    if fmt == "s":
        return str(value)
    if isinstance(value, bool) or value is None:
        raise SiteError(f"not a number: {value!r}")
    v = float(value) * (scale if scale is not None else 1)
    if fmt.endswith("d"):
        if v != int(v):
            raise SiteError(f"{v!r} is not a whole number for format {fmt!r}")
        return format(int(v), fmt)
    return format(v, fmt)


class Sources:
    def __init__(self, root: Path, extra: dict[str, object] | None = None):
        self.root = Path(root)
        self.tracked = tracked_files(self.root)
        self._docs: dict[str, object] = dict(extra or {})

    def doc(self, src: str):
        if not src.startswith("results/"):
            raise SiteError(f"{src}: the dashboard reads results/ only")
        if src in self._docs:
            return self._docs[src]
        if src not in self.tracked:
            raise SiteError(f"{src} is not committed (git ls-files)")
        text = (self.root / src).read_text(encoding="utf-8")
        self._docs[src] = ([json.loads(x) for x in text.splitlines() if x.strip()] if src.endswith(".jsonl")
                           else json.loads(text))
        return self._docs[src]

    def get(self, src: str, ptr: str):
        try:
            return summary.resolve(self.doc(src), ptr)
        except (KeyError, IndexError, ValueError, TypeError) as exc:
            raise SiteError(f"{src} has nothing at {ptr}") from exc


# ---------------------------------------------------------------- pieces

def esc(s) -> str:
    return html.escape(str(s), quote=True)


def code(s) -> str:
    return f"<code>{esc(s)}</code>"


def ident(s) -> str:
    return f'<span class="id">{esc(s)}</span>'


class Page:
    def __init__(self, sources: Sources):
        self.s = sources

    def n(self, src: str, ptr: str, fmt: str, scale: float | None = None, tag: str = "span", cls: str = "n",
          extra: str = "") -> str:
        text = shown(self.s.get(src, ptr), fmt, scale)
        attrs = f'data-src="{esc(src)}" data-ptr="{esc(ptr)}" data-fmt="{esc(fmt)}"'
        if scale is not None:
            attrs += f' data-scale="{scale!r}"'
        return f'<{tag} class="{cls}" {attrs}{extra}>{esc(text)}</{tag}>'

    def v(self, src: str, ptr: str):
        return self.s.get(src, ptr)

    def ok(self, src: str, ptr: str) -> str:
        """A true/false verdict in a file, shown as PASS or FAIL (the element names its source)."""
        v = self.v(src, ptr)
        if not isinstance(v, bool):
            raise SiteError(f"{src} {ptr} is not true or false: {v!r}")
        word, kind = ("PASS", "pass") if v else ("FAIL", "fail")
        return f'<span class="chip {kind}" data-bool="1" data-src="{esc(src)}" data-ptr="{esc(ptr)}">{word}</span>'

    def status(self, src: str, ptr: str) -> str:
        word = str(self.v(src, ptr))
        kind = {"PASS": "pass", "FAIL": "fail", "partial": "partial"}.get(word, "info")
        return self.n(src, ptr, "s", cls=f"chip {kind}")


def _nice_step(top: float) -> float:
    raw_step = top / 5
    mag = 10 ** math.floor(math.log10(raw_step))
    return next(m * mag for m in (1, 2, 5, 10) if m * mag >= raw_step)


def axis_max(values: list[float]) -> tuple[float, float]:
    """The smallest multiple of a round step at or above the largest value: the axis fits the data."""
    step = _nice_step(max(values))
    return step * math.ceil(max(values) / step), step


def _x(v: float, x0: float, w: float, xmax: float) -> float:
    return round(x0 + v / xmax * w, 2)


def _ticks(x0: float, w: float, xmax: float, step: float, top: float, base: float) -> str:
    out, v = [], 0.0
    while v <= xmax + 1e-9:
        x = _x(v, x0, w, xmax)
        out.append(f'<line class="grid" x1="{x}" y1="{top}" x2="{x}" y2="{base}"/>'
                   f'<text class="tick id" x="{x}" y="{base + 14}" text-anchor="middle">{v / 1000:g} s</text>')
        v += step
    return "".join(out)


# ---------------------------------------------------------------- charts

def budget_chart(pg: Page) -> str:
    """Each configuration's mean voice-to-voice time, stacked by stage; the median as a dark tick; the target line."""
    b = pg.v(SUM, "/budget")
    target = pg.v(V32, "/overall/max_ms")
    p50 = [pg.v(V32, f"/configs/{c}/p50_ms") for c in CONFIGS]
    xmax, step = axis_max([c["mean_ms"] for c in b["configs"]] + p50 + [target])
    x0, w, row, top = 250, 560, 30, 10
    base = top + row * len(CONFIGS)
    width = x0 + w + 20
    out = [(f'<svg class="chart" role="img" aria-label="Where the voice-to-voice time goes, per configuration" '
            f'viewBox="0 0 {width} {base + 74}" data-chart="budget" data-x0="{x0}" data-w="{w}" '
            f'data-xmax="{xmax!r}" data-src="{SUM}">'), _ticks(x0, w, xmax, step, top, base)]
    for i, c in enumerate(b["configs"]):
        y = top + i * row + 6
        out.append(f'<text class="lbl" x="{x0 - 8}" y="{y + 13}" text-anchor="end">{esc(CONFIG_NAME[c["config"]])}'
                   "</text>")
        x = float(x0)
        for p in PARTS:
            wd = round(c["parts_ms"][p] / xmax * w, 2)
            out.append(f'<rect class="part" x="{round(x, 2)}" y="{y}" width="{wd}" height="18" fill="{COLOURS[p]}" '
                       f'data-config="{c["config"]}" data-part="{p}" data-ptr="/budget/configs/{i}/parts_ms/{p}"/>')
            x += wd
        mx = _x(p50[i], x0, w, xmax)
        out.append(f'<line class="p50" x1="{mx}" y1="{y - 3}" x2="{mx}" y2="{y + 21}" data-src="{V32}" '
                   f'data-ptr="/configs/{c["config"]}/p50_ms"/>')
    tx = _x(target, x0, w, xmax)
    out.append(f'<line class="target" x1="{tx}" y1="{top - 4}" x2="{tx}" y2="{base}" data-src="{V32}" '
               'data-ptr="/overall/max_ms"/>')
    out.append(f'<line class="axis" x1="{x0}" y1="{base}" x2="{x0 + w}" y2="{base}"/>')
    lx, ly = 10.0, base + 30
    for p in PARTS:
        span = 22 + 5.6 * len(PART_NAME[p])
        if lx + span > width - 40:                       # wrap the legend inside the chart
            lx, ly = 10.0, ly + 18
        out.append(f'<rect x="{round(lx, 2)}" y="{ly}" width="10" height="10" fill="{COLOURS[p]}"/>'
                   f'<text class="lbl" x="{round(lx + 14, 2)}" y="{ly + 9}">{esc(PART_NAME[p])}</text>')
        lx += span
    out.append("</svg>")
    return "".join(out)


def runs_chart(pg: Page) -> str:
    """The median voice-to-voice time of every configuration in both speed runs, and the voice loop before them, with
    the target line; a bar whose pre-registered check failed is outlined in red and labelled FAIL."""
    bars = [("voice", "Voice loop, before the changes", V21, "/latency/p50_ms", "/latency/pass")]
    for c in CONFIGS:
        for run, v, who in (("first", V31, "first run"), ("rerun", V32, "re-run")):
            if c == "baseline":
                ptr, ok = "/configs/baseline/p50_ms", "/configs/baseline/guard/pass"
            elif c == "combined":
                ptr, ok = "/overall/p50_ms", "/overall/pass"
            else:
                ptr, ok = f"/changes/{CHANGE[c]}/after_ms", f"/changes/{CHANGE[c]}/pass"
            bars.append((run, f"{CONFIG_NAME[c]}, {who}", v, ptr, ok))
    target = pg.v(V32, "/overall/max_ms")
    xmax, step = axis_max([pg.v(s, p) for _, _, s, p, _ in bars] + [target])
    x0, w, row, top = 330, 470, 20, 10
    base = top + row * len(bars) + 8
    out = [(f'<svg class="chart" role="img" aria-label="Median voice-to-voice time, before and after each change, '
            f'in both runs" viewBox="0 0 {x0 + w + 60} {base + 40}" data-chart="runs" data-x0="{x0}" data-w="{w}" '
            f'data-xmax="{xmax!r}">'), _ticks(x0, w, xmax, step, top, base)]
    tx = _x(target, x0, w, xmax)                          # drawn first, so the bars and their labels sit on top
    out.append(f'<line class="target" x1="{tx}" y1="{top - 4}" x2="{tx}" y2="{base}" data-src="{V32}" '
               'data-ptr="/overall/max_ms"/>')
    for i, (kind, name, src, ptr, ok) in enumerate(bars):
        y = top + i * row + (8 if kind != "voice" else 0)
        val, passed = pg.v(src, ptr), pg.v(src, ok)
        cls = f"bar {kind}" + ("" if passed else " flag")
        wd = round(val / xmax * w, 2)
        out.append(f'<text class="lbl" x="{x0 - 8}" y="{y + 12}" text-anchor="end">{esc(name)}</text>')
        out.append(f'<rect class="{cls}" x="{x0}" y="{y}" width="{wd}" height="15" data-src="{src}" data-ptr="{ptr}" '
                   f'data-ok-ptr="{ok}" data-ok="{"PASS" if passed else "FAIL"}"/>')
        label = pg.n(src, ptr, ",.0f", tag="tspan", cls="n")
        flag = '<tspan class="failword"> FAIL</tspan>' if not passed else ""
        out.append(f'<text class="val" x="{round(x0 + wd + 4, 2)}" y="{y + 12}">{label}{flag}</text>')
    out.append(f'<line class="axis" x1="{x0}" y1="{base}" x2="{x0 + w}" y2="{base}"/>')
    out.append(f'<text class="axlbl" x="{x0 + w / 2}" y="{base + 32}" text-anchor="middle">median voice-to-voice time;'
               ' the red line is the target</text>')
    out.append("</svg>")
    return "".join(out)


# ---------------------------------------------------------------- sections

def section_headline(pg: Page) -> str:
    c, b = "/configs/combined/counts/v0", "/configs/baseline/counts/v0"
    return f"""
<section id="headline">
<p class="headline">The re-run on the same audio met the voice-to-voice target with quality held. The median time from
the end of a spoken question to the first audio of its answer was {pg.n(V32, '/overall/p50_ms', ',.0f')} ms, against a
target of under {pg.n(V32, '/overall/max_ms', ',.0f')} ms, with all five speed changes on; and the answers were no
worse: {pg.n(V32, f'{c}/correct', 'd')} correct, {pg.n(V32, f'{c}/grounded_correct', 'd')} grounded-correct and
{pg.n(V32, f'{c}/citation_check_ok', 'd')} citation-check passes out of {pg.n(V32, '/configs/combined/n_questions', 'd')},
against {pg.n(V32, f'{b}/correct', 'd')}, {pg.n(V32, f'{b}/grounded_correct', 'd')} and
{pg.n(V32, f'{b}/citation_check_ok', 'd')} for the unchanged pipeline measured in the same session on the same audio.
Pre-registered result: {pg.ok(V32, '/overall/pass')}.</p>
<p class="second">The failures stay published. The text baseline grounded {pg.n(raw(f'{N11}-r0/summary.json'),
'/counts/grounded_correct', 'd')} of {pg.n(raw(f'{N11}-r0/summary.json'), '/n_questions', 'd')} answers in the gold evidence, against a target of
{pg.n(V11, '/thresholds/grounded_correct_min_count', 'd')}: {pg.ok(V11, '/prereg_pass')}. The voice loop before the speed
changes took {pg.n(V21, '/latency/p50_ms', ',.0f')} ms: {pg.ok(V21, '/prereg_pass')}. The first speed run met the target
({pg.n(V31, '/overall/p50_ms', ',.0f')} ms) but failed its quality guard, because it compared against scores measured on
other audio: {pg.ok(V31, '/overall/pass')}. The first agent step never acted and cost answers:
{pg.ok(V41, '/pass')}; its redesign lost none: {pg.ok(V42, '/pass')}.</p>
</section>"""


def section_lessons(pg: Page) -> str:
    ch = "/changes"
    return f"""
<section id="lessons"><h2>What the results show a platform owner should do</h2>
<ul>
<li><b>Cut the wait before the first word.</b> In the re-run the largest single savings came from sending fewer passages with
prefix caching ({pg.n(V32, f'{ch}/ttft/delta_ms', ',.0f', -1)} ms faster) and from speaking each sentence once its
citation passes ({pg.n(V32, f'{ch}/per-sentence/delta_ms', ',.0f', -1)} ms), off a
{pg.n(V32, '/configs/baseline/p50_ms', ',.0f')} ms baseline; all five changes together reached
{pg.n(V32, '/overall/p50_ms', ',.0f')} ms.</li>
<li><b>Check grounding, not only correctness.</b> The text baseline answered
{pg.n(raw(f'{N11}-r0/summary.json'), '/counts/correct', 'd')} of {pg.n(raw(f'{N11}-r0/summary.json'), '/n_questions', 'd')} questions correctly, but only
{pg.n(raw(f'{N11}-r0/summary.json'), '/counts/grounded_correct', 'd')} cited a passage holding the gold evidence.</li>
<li><b>Judge a quality guard on the same input.</b> The first speed run compared its answers with scores measured on
audio synthesised in another session, so even its unchanged baseline failed. A baseline in the same session, on the same
audio, made the comparison fair.</li>
<li><b>Make an agent's choice a separate, forced call.</b> Offered inside the answer prompt, the model never took an
action and lost answers; a separate router call acted, lost none, and cost
{pg.n(raw(f'{N42}-step-r0/summary.json'), '/router/ms/p50', ',.0f')} ms per turn at the median.</li>
</ul></section>"""


def _row(name: str, target: str, measured: str, result: str) -> str:
    return f"<tr><td>{name}</td><td>{target}</td><td>{measured}</td><td>{result}</td></tr>"


def section_prereg(pg: Page) -> str:
    s11 = raw(f"{N11}-r0/summary.json")
    land = raw(f"{N21A}-landing.json")
    of = pg.n(V11, "/thresholds/n_questions", "d")
    drop41, drop42 = pg.n(V41, "/guard/max_drop", "d"), pg.n(V42, "/guard/max_drop", "d")

    def bar(run: str) -> str:
        """A later run's seeded-repeat bar: its own amendment sets it (its verdict file holds none)."""
        line = pg.v(SUM, f"/rerun_bars/{run}/line")
        return (f"within {pg.n(SUM, f'/rerun_bars/{run}/max_diff', 'd')}, as "
                f'<a href="{REPO}/blob/main/docs/prereg.md#L{line}">its amendment</a> sets')

    def head(name: str, run: str, chip: str) -> str:
        return f'<tr class="run"><th colspan="3">{name} {code(run)}</th><th>{chip}</th></tr>'

    rows = [head("Text baseline", N11, pg.ok(V11, "/prereg_pass")),
            _row("Answer correctness", f"at least {pg.n(V11, '/thresholds/answer_correctness_min_count', 'd')} of "
                 f"{of}", f"{pg.n(s11, '/counts/correct', 'd')} of {of}", pg.ok(V11, "/baseline/answer_correctness_pass")),
            _row("Grounded-correct", f"at least {pg.n(V11, '/thresholds/grounded_correct_min_count', 'd')} of {of}",
                 f"{pg.n(s11, '/counts/grounded_correct', 'd')} of {of}",
                 pg.ok(V11, "/baseline/grounded_correct_pass")),
            _row("Seeded repeat", f"within {pg.n(V11, '/thresholds/rerun_max_diff_count', 'd')}",
                 f"{pg.n(V11, '/rerun/grounded_correct/diff', 'd')} apart", pg.ok(V11, "/rerun_pass")),
            head("Voice loop, first attempt", N21A, pg.status(land, "/status")),
            _row("The run", "every step completes", "the first evaluation step ran out of GPU memory; no verdict",
                 pg.status(land, "/status")),
            head("Voice loop", N21, pg.ok(V21, "/prereg_pass")),
            _row("Voice-to-voice median", f"under {pg.n(V21, '/latency/max_ms', ',.0f')} ms",
                 f"{pg.n(V21, '/latency/p50_ms', ',.0f')} ms", pg.ok(V21, "/latency/pass")),
            _row("Word error rate (human speech)", f"under {pg.n(V21, '/thresholds/wer_max_pct', '.0f')}%",
                 f"{pg.n(V21, '/wer/corpus_pct', '.2f')}%", pg.ok(V21, "/wer/pass")),
            _row("Seeded repeat", f"within {pg.n(V21, '/thresholds/rerun_max_diff_count', 'd')}",
                 f"{pg.n(V21, '/rerun/grounded_correct/diff', 'd')} apart", pg.ok(V21, "/rerun_pass")),
            _row("Answer quality", "reported, not judged",
                 f"{pg.n(V21, '/quality/answer_correctness', 'd')} correct, "
                 f"{pg.n(V21, '/quality/grounded_correct', 'd')} grounded-correct", '<span class="chip info">reported'
                 "</span>")]
    for name, run, v in (("Speed changes, first run", N31, V31), ("Speed changes, re-run on the same audio", N32, V32)):
        ref = "/reference/counts" if v == V31 else "/configs/baseline/counts/v0"
        refname = "the voice loop's published" if v == V31 else "the same session's baseline:"
        c = "/configs/combined/counts/v0"
        rows += [head(name, run, pg.ok(v, "/overall/pass")),
                 _row("All five together, voice-to-voice median", f"under {pg.n(v, '/overall/max_ms', ',.0f')} ms",
                      f"{pg.n(v, '/overall/p50_ms', ',.0f')} ms", pg.ok(v, "/overall/latency_pass")),
                 _row("Quality guard", f"at most {pg.n(v, '/owner_set/guard_max_drop', 'd')} below {refname} "
                      f"{pg.n(v, f'{ref}/correct', 'd')} correct, {pg.n(v, f'{ref}/grounded_correct', 'd')} "
                      f"grounded-correct, {pg.n(v, f'{ref}/citation_check_ok', 'd')} citation-check passes",
                      f"{pg.n(v, f'{c}/correct', 'd')}, {pg.n(v, f'{c}/grounded_correct', 'd')} and "
                      f"{pg.n(v, f'{c}/citation_check_ok', 'd')}", pg.ok(v, "/overall/guard_pass")),
                 _row("Seeded repeat", bar(run),
                      f"{pg.n(v, '/configs/combined/rerun/diffs/grounded_correct', 'd')} apart",
                      pg.ok(v, "/overall/rerun_pass"))]
    rows.append(_row("Same audio in every configuration", "every turn heard the session's audio",
                     f"{pg.n(V32, '/same_audio/turns_checked', ',d')} turns checked; "
                     + ("none differed" if not pg.v(V32, "/same_audio/problems") else "some differed"),
                     '<span class="chip info">checked</span>'))
    for name, run, v, drop in (("Agent step, first design", N41, V41, drop41), ("Agent step, redesign", N42, V42,
                                                                                 drop42)):
        g = "/guard/checks"
        rows += [head(name, run, pg.ok(v, "/pass")),
                 _row("Quality guard, with the step against without it", f"at most {drop} below on each",
                      "; ".join(f"{nm} {pg.n(v, f'{g}/{i}/without', 'd')} to {pg.n(v, f'{g}/{i}/with', 'd')}"
                                for i, nm in enumerate(("correct", "grounded-correct", "citation-check passes"))),
                      pg.ok(v, "/guard/pass")),
                 _row("Seeded repeat", bar(run),
                      f"{pg.n(v, '/rerun/metrics/grounded_correct/diff', 'd')} apart", pg.ok(v, "/rerun/pass"))]
    smoke = raw(f"{N42}-action-smoke.json")
    rows.append(_row("Action check on the real engine, before the run",
                     f"at least {pg.n(smoke, '/min_actions', 'd')} of {pg.n(smoke, '/n_rows', 'd')} rows act",
                     f"{pg.n(smoke, '/n_actions', 'd')} acted", pg.ok(smoke, "/ok")))
    return f"""
<section id="prereg"><h2>Pre-registered results, as published</h2>
<p>Every target was written down before its run, and every run is published as it came out, pass or fail. A run passes
only if every part of it passed. Grounded-correct means correct and citing a passage that holds the gold evidence.</p>
<table><thead><tr><th>What was checked</th><th>Target</th><th>Measured</th><th>Result</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></section>"""


def section_budget(pg: Page) -> str:
    sb, sc = raw(f"{N32}-baseline-v0/summary.json"), raw(f"{N32}-combined-v0/summary.json")
    stages = [("asr", "ASR"), ("embed", "Embed"), ("search", "Search"), ("rerank", "Rerank"),
              ("ttft", "LLM, first token"), ("llm", "LLM, whole answer"), ("cite", "Citation check"),
              ("ttfa", "TTS, first audio"), ("voice_to_voice", "Voice-to-voice")]
    fmt = lambda src, p: pg.n(src, p, ",.1f")
    rows = "".join(f"<tr><td>{nm}</td><td>{fmt(sb, f'/latency_ms/{k}/p50')}</td><td>{fmt(sb, f'/latency_ms/{k}/p95')}"
                   f"</td><td>{fmt(sc, f'/latency_ms/{k}/p50')}</td><td>{fmt(sc, f'/latency_ms/{k}/p95')}</td></tr>"
                   for k, nm in stages)
    return f"""
<section id="budget"><h2>Latency budget: where the time goes</h2>
<p>Each bar is one configuration of the re-run on the same audio, over its three repeats of {pg.n(V32, '/configs/baseline/n_questions', 'd')} questions. Each turn's
voice-to-voice time is split exactly into its stages, from the start of speech recognition to the first audio of the
answer, and the bar stacks their means, which add up to the mean voice-to-voice time. Medians do not add up, so the
judged median is the dark tick on each bar; the red line is the target. The model's whole answer counts only until the
assistant starts speaking.</p>
{budget_chart(pg)}
<p>Each stage's median and {ident('p95')} in milliseconds, first repeat, before and after all five changes:</p>
<table><thead><tr><th>Stage</th><th>Baseline, median</th><th>Baseline, {ident('p95')}</th><th>All five, median</th>
<th>All five, {ident('p95')}</th></tr></thead><tbody>{rows}</tbody></table></section>"""


def section_runs(pg: Page) -> str:
    return f"""
<section id="runs"><h2>Before and after</h2>
<p>The median voice-to-voice time of every configuration in both speed runs, beside the voice loop before them. A
bar outlined in red and marked FAIL failed its pre-registered check: in the first run every configuration failed its quality guard,
the unchanged baseline included, because the guard compared against scores measured on other audio.</p>
{runs_chart(pg)}</section>"""


def section_quality(pg: Page) -> str:
    cols = [(raw(f"{N11}-r0/summary.json"), "Text baseline"), (raw(f"{N21}-v0/summary.json"), "Voice loop"),
            (raw(f"{N32}-baseline-v0/summary.json"), "Re-run baseline"),
            (raw(f"{N32}-combined-v0/summary.json"), "All five together")]
    metrics = [("correct", "Answer correctness"), ("grounded_correct", "Grounded-correct"),
               ("citation_ok", "Citation accuracy"), ("citation_check_ok", "Citation check passes"),
               ("evidence_retrieved", "Retrieval hit (gold evidence among the passages given)"),
               ("evidence_match", "Exact evidence match")]
    rows = "".join(f"<tr><td>{nm}</td>" + "".join(f"<td>{pg.n(s, f'/counts/{k}', 'd')}</td>" for s, _ in cols)
                   + "</tr>" for k, nm in metrics)
    head = "".join(f"<th>{nm}</th>" for _, nm in cols)
    w = "/wer_reported"
    return f"""
<section id="quality"><h2>Quality</h2>
<p>Counts out of {pg.n(V32, '/configs/baseline/n_questions', 'd')} questions, first repeat. The voice columns hear the questions spoken.</p>
<table><thead><tr><th>Metric</th>{head}</tr></thead><tbody>{rows}</tbody></table>
<ul>
<li>Word error rate, judged on human speech (HeySQuAD, {pg.n(V21, '/wer/n_rows', ',d')} spoken questions):
{pg.n(V21, '/wer/corpus_pct', '.2f')}%, against a target of under {pg.n(V21, '/thresholds/wer_max_pct', '.0f')}%:
{pg.ok(V21, '/wer/pass')}.</li>
<li>Reported, not judged: LibriSpeech test-clean {pg.n(V21, f'{w}/librispeech-test-clean/corpus_pct', '.2f')}%, beside
the model's published {pg.n(V21, f'{w}/librispeech-test-clean/published_pct', '.2f')}%; the Kubernetes questions as
spoken by the speech synthesiser, {pg.n(V21, f'{w}/k8s-loop-piper/corpus_pct', '.2f')}%.</li>
<li>Reranker gain, text baseline, with the reranker against without it:
{pg.n(V11, '/reranker_gain_pp/grounded_correct', '+.0f')} grounded-correct,
{pg.n(V11, '/reranker_gain_pp/answer_correctness', '+.0f')} correct and
{pg.n(V11, '/reranker_gain_pp/retrieval_hit_at_k', '+.0f')} retrieval hit, in points.</li>
</ul></section>"""


def section_changes(pg: Page) -> str:
    rows = []
    for c in CONFIGS:
        cells = []
        for v in (V31, V32):
            if c == "baseline":
                cells.append(f"<td>{pg.n(v, '/configs/baseline/p50_ms', ',.0f')}</td><td></td>"
                             f"<td>{pg.ok(v, '/configs/baseline/guard/pass')}</td>")
            elif c == "combined":
                cells.append(f"<td>{pg.n(v, '/overall/p50_ms', ',.0f')}</td><td></td><td>{pg.ok(v, '/overall/pass')}"
                             "</td>")
            else:
                k = f"/changes/{CHANGE[c]}"
                cells.append(f"<td>{pg.n(v, f'{k}/after_ms', ',.0f')}</td>"
                             f"<td>{pg.n(v, f'{k}/delta_ms', ',.0f', -1)}</td><td>{pg.ok(v, f'{k}/pass')}</td>")
        q = f"/configs/{c}/counts/v0"
        cells.append(f"<td>{pg.n(V32, f'{q}/correct', 'd')} / {pg.n(V32, f'{q}/grounded_correct', 'd')} / "
                     f"{pg.n(V32, f'{q}/citation_check_ok', 'd')}</td>")
        rows.append(f"<tr><td>{esc(CONFIG_NAME[c])}</td>{''.join(cells)}</tr>")
    return f"""
<section id="changes"><h2>Optimisation log</h2>
<p>Five changes, each measured alone against a baseline in the same session, then all together; twice. Median
voice-to-voice time in milliseconds over three repeats, how much faster than that session's baseline, and the
pre-registered check (speed and quality guard). The last column is the re-run's quality, first repeat: correct /
grounded-correct / citation-check passes of {pg.n(V32, '/configs/combined/n_questions', 'd')}.</p>
<table><thead><tr><th>Change</th><th>First run</th><th>Faster by</th><th>Check</th><th>Re-run, same audio</th>
<th>Faster by</th><th>Check</th><th>Re-run quality</th></tr></thead><tbody>{''.join(rows)}</tbody></table>
<p>Shorter answers cap the answer at a short length; speculative decoding guesses tokens from the prompt; the reranker
scores fewer candidates in one batch; fewer passages, with prefix caching, shorten the prompt; and the per-sentence
change speaks each sentence as soon as its citation passes instead of waiting for the whole answer.</p></section>"""


def section_agent(pg: Page) -> str:
    rows = []
    for name, v in (("First design: the actions offered inside the answer prompt", V41),
                    ("Redesign: a separate router call with a constrained output", V42)):
        a = "/actions/answer"
        rows.append(f"<tr><td>{name}</td><td>{pg.n(v, f'{a}/clarify', 'd')}</td><td>{pg.n(v, f'{a}/lookup', 'd')}"
                    f"</td><td>{pg.n(v, f'{a}/fallback', 'd')}</td>"
                    f"<td>{pg.n(v, '/trigger/without/grounded_correct', 'd')} to "
                    f"{pg.n(v, '/trigger/with/grounded_correct', 'd')}</td><td>{pg.ok(v, '/guard/pass')}</td></tr>")
    return f"""
<section id="agent"><h2>Agent step</h2>
<p>The assistant may ask one clarifying question or look up one page per turn. <b>The user in these runs is scripted:
when the assistant asks a clarifying question, a script gives the reply, so that part is simulated.</b> Both designs ran
in text mode on the same {pg.n(V42, '/n_questions/original', 'd')} questions plus
{pg.n(V42, '/n_questions/trigger', 'd')} questions written to need a clarification or a lookup.</p>
<table><thead><tr><th>Design</th><th>Clarifying questions asked (of the first set)</th><th>Lookups</th>
<th>Fallbacks</th><th>Grounded-correct on the second set, without to with</th><th>Quality guard</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>
<p>The redesign's router call took {pg.n(raw(f'{N42}-step-r0/summary.json'), '/router/ms/p50', ',.0f')} ms per turn at
the median. A lookup fired only {pg.n(V42, '/actions/answer/lookup', 'd')} time on the first set, so the lookup path is
still unproven.</p></section>"""


def section_errors(pg: Page) -> str:
    e = pg.v(SUM, "/errors")
    src = e["src"]
    rows = []
    for r in e["rows"]:
        i = r["row"]
        labels = "".join(f'<span class="chip lab">{esc(lab)}</span>' for lab in r["labels"])
        heard = ""
        if "misheard" in r["labels"]:
            heard = f'<div class="heard">Heard: {pg.n(src, f"/{i}/transcript", "s")}</div>'
        spoken = (' <span class="note">Not spoken: the assistant said its fixed fallback line instead.</span>'
                  if r["fallback"] else "")
        rows.append(f'<tr data-row="{i}" data-labels="{esc("|".join(r["labels"]))}"><td>'
                    f'{pg.n(src, f"/{i}/question_id", "s", tag="code", cls="n")}</td>'
                    f'<td>{pg.n(src, f"/{i}/question", "s")}{heard}</td><td>{labels}</td>'
                    f'<td><details><summary>Answer</summary>{pg.n(src, f"/{i}/answer", "s")}{spoken}</details></td>'
                    "</tr>")
    counts = ", ".join(f"{esc(lab)} {pg.n(SUM, f'/errors/counts/{lab}', 'd')}" for lab in summary.LABELS)
    return f"""
<section id="errors"><h2>Error browser</h2>
<p>Every question that all five changes together did not answer grounded-correct, in the re-run on the same audio,
first repeat: {pg.n(SUM, '/errors/failed', 'd')} of {pg.n(SUM, '/errors/n', 'd')}. Each carries every stage that went
wrong, in pipeline order: <b>misheard</b> (the transcript has at least one word wrong; that need not be why the answer
failed), <b>wrong passage</b> (the gold evidence was not among the passages the model saw), <b>wrong answer</b> (a key
fact missing, or no answer) and <b>bad citation</b> (correct, but the citation check failed or no cited passage holds the
gold evidence). Counts: {counts}. The answers are the open model's own, self-run.</p>
<table class="errors"><thead><tr><th>Question</th><th>Asked</th><th>Stages</th><th>The model's answer</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></section>"""


def section_cost(pg: Page) -> str:
    return f"""
<section id="cost"><h2>Cost</h2>
<p>GPU spend: {pg.n(SUM, '/compute/usd', '.0f')} US dollars. Every one of the {pg.n(SUM, '/compute/sessions', 'd')}
sessions ran on Kaggle's free tier, {pg.n(SUM, '/compute/hours', '.1f')} GPU-session hours in all. No price is quoted:
no hosted endpoint's price was used, so there is no price to turn into a cost per thousand questions. One repeat of the
voice loop's {pg.n(V21, '/n_questions', 'd')} questions took {pg.n(raw(f'{N21}-session.json'), '/steps_min/eval-v0', '.2f')} minutes of session time,
including model loading and two warm-up turns; price it on your own hardware from that.</p></section>"""


SOURCES = [(V11, "Text baseline: verdict"), (raw(f"{N21A}-landing.json"), "Voice loop, first attempt: landing record"),
           (V21, "Voice loop: verdict, word error rates"), (V31, "Speed changes, first run: verdict"),
           (V32, "Speed changes, re-run on the same audio: verdict"), (V41, "Agent step, first design: verdict"),
           (V42, "Agent step, redesign: verdict"), (summary.turns_src(), "The error browser's turns"),
           (SUM, "The page's derived numbers: latency budget, error browser, GPU totals")]


def section_data() -> str:
    items = "".join(f'<li><a href="{REPO}/blob/main/{s}">{esc(name)}</a></li>' for s, name in SOURCES)
    return f"""
<section id="data"><h2>Raw data</h2>
<p>Every number on this page is read from one of the committed results files when the page is built, and a test checks
each one against its file. Each run's folder also holds every turn and every stage's timing.</p>
<ul>{items}</ul>
<p>The page is rebuilt from the committed results by one command, given in
<a href="{REPO}/blob/main/docs/how-i-built-it.md">how it was built</a>; the code is at
<a href="{REPO}">{code('biplob819/voice-rag-reference')}</a>.</p></section>"""


def section_limits() -> str:
    return """
<section id="limits"><h2>Limits</h2>
<ul>
<li>Scale and speech: see <a href="#scale">the note at the top</a>. Nothing here speaks to production scale, and
the word error rate is judged on human speech from a public dataset.</li>
<li>NVIDIA's packaged services were not measured; their licence forbids publishing benchmark results without NVIDIA's
permission. No hosted endpoint's output appears here.</li>
<li>The laptop deployment in the reference kit runs stand-in models and is simulated.</li>
</ul></section>"""


CSS = """body{font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif;max-width:1000px;margin:0 auto;padding:24px;
color:#1d2433;background:#fff}h1{font-size:26px;margin:0 0 6px}h2{margin-top:34px;border-bottom:1px solid #dde;
padding-bottom:4px}table{border-collapse:collapse;width:100%;margin:10px 0;font-size:13px}th,td{border-bottom:1px
solid #e6e8ef;padding:4px 6px;text-align:left;vertical-align:top}tr.run th{background:#f3f5fa;padding-top:8px}
code{font-size:12px;background:#f3f4f8;padding:0 3px;border-radius:3px}.chip{display:inline-block;border-radius:10px;
padding:0 8px;font-size:12px}.chip.pass{background:#dff3e4;color:#17602f}.chip.fail{background:#fde3e1;color:#8c1d18;
font-weight:600}.chip.partial{background:#fff1d6;color:#7a4b00}.chip.info,.chip.lab{background:#e8ecf6;color:#2b3a67}
.chip.lab{margin:1px 2px}.headline{font-size:18px}.second{border-left:3px solid #c0392b;padding-left:10px}
.chart{width:100%;height:auto;margin:6px 0}.axis{stroke:#556;stroke-width:1}.grid{stroke:#eef}.tick,.lbl,.axlbl,.val{
font-size:10px;fill:#445}.p50{stroke:#111;stroke-width:2.5}.target{stroke:#c0392b;stroke-width:1.5;
stroke-dasharray:5 3}.bar.voice{fill:#6b7280}.bar.first{fill:#9db7d8}.bar.rerun{fill:#2f6fb5}.bar.flag{
stroke:#8c1d18;stroke-width:1.5;fill-opacity:.55}.failword{fill:#8c1d18;font-weight:700}.val{paint-order:stroke;stroke:#fff;stroke-width:3px}.heard{color:#6b4a00;
font-size:12px}.note{color:#555;font-size:12px}details summary{cursor:pointer;color:#2f6fb5}.lead{color:#445}"""


def build(root: Path) -> str:
    root = Path(root)
    s = summary.build(root)
    pg = Page(Sources(root, {SUM: json.loads(json.dumps(s))}))
    body = "".join([section_headline(pg), section_lessons(pg), section_prereg(pg), section_budget(pg),
                    section_runs(pg), section_quality(pg), section_changes(pg), section_agent(pg), section_errors(pg),
                    section_cost(pg), section_data(), section_limits()])
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Voice RAG Reference: a voice assistant with checked citations, measured stage by stage</title>
<style>{CSS}</style></head><body>
<h1>Voice RAG Reference</h1>
<p class="lead" id="scale">A voice assistant that answers questions about the Kubernetes documentation out loud, and checks every
answer's citations before it speaks. Open-weight models ran directly on two of Kaggle's free {ident("T4")} GPUs: a single
node under synthetic load, where the spoken questions were synthesised by a speech model rather than recorded from
callers. Every number below is read from a committed results file.</p>
{body}
</body></html>
"""


def write(root: Path) -> None:
    root = Path(root)
    summary.write(root)
    out = root / PAGE
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build(root), encoding="utf-8")


def main(argv: list[str] | None = None, root: Path | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    root = Path(root or Path(__file__).resolve().parents[2])
    cmd = argv[0] if argv else "build"
    if cmd == "build":
        write(root)
        print(f"wrote {summary.SUMMARY} and {PAGE}")
        return 0
    if cmd == "check":
        stale = []
        sp = root / summary.SUMMARY
        if not sp.is_file() or json.loads(sp.read_text()) != json.loads(json.dumps(summary.build(root))):
            stale.append(summary.SUMMARY)
        if not (root / PAGE).is_file() or (root / PAGE).read_text(encoding="utf-8") != build(root):
            stale.append(PAGE)
        print("stale: " + ", ".join(stale) if stale else "site is a fresh build")
        return 1 if stale else 0
    raise SystemExit(f"unknown command {cmd!r}: build | check")


if __name__ == "__main__":
    sys.exit(main())
