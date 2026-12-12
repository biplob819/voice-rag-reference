"""N6.1: the system design, architecture and data-flow diagrams, written as SVG from the boxes and arrows below.

    python -m vrag.diagrams build      # docs/assets/system-design.svg, architecture.svg, dataflow.svg
    python -m vrag.diagrams check      # exit 1 if a committed SVG differs from a fresh build

Two views, on the owner's rule for portfolio pages: the system design is the decision view for PMs and AI architects
(users, problems, levers, trade-offs and the evidence), with no versions or module names; the architecture is the
build view for engineers (components, boundaries and pinned models). Solid boxes are built and tested here; dashed boxes
are not built. Plain SVG with no fonts, links or scripts; text sizes assume a 13 px sans-serif at about 7 px a
character, and tests/test_n61_docs.py checks every line fits its box.
"""
from __future__ import annotations

import html
import sys
from dataclasses import dataclass, field
from pathlib import Path

ASSETS = "docs/assets"
CHAR_W = 7.0
LINE_H = 17
PAD = 10


@dataclass
class Box:
    id: str
    x: float
    y: float
    w: float
    title: str
    lines: list[str] = field(default_factory=list)
    kind: str = "built"           # built | data | out | gpu | notbuilt
    fill: int = 0

    @property
    def h(self) -> float:
        return PAD * 2 + LINE_H * (1 + max(len(self.lines), self.fill))


@dataclass
class Arrow:
    a: str
    b: str
    label: str = ""
    side: str = "right"           # right | left | down


@dataclass
class Group:
    x: float
    y: float
    w: float
    h: float
    title: str
    tx: float = 12


STYLE = """
text{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;font-size:13px;fill:#191919}
.t{font-weight:600}.small{font-size:11px;fill:#555555}.gt{font-weight:700;font-size:14px}
.box{stroke-width:1.5}.built{fill:#eef5fd;stroke:#257de0}.gpu{fill:#fff1e8;stroke:#f47230}
.data{fill:#e8f8f3;stroke:#00a888}.out{fill:#f4f4f4;stroke:#666666}
.notbuilt{fill:#ffffff;stroke:#888888;stroke-dasharray:6 4}
.grp{fill:none;stroke-width:1.2;stroke-dasharray:6 4;stroke:#9aa3b5}
.arrow{stroke:#444444;stroke-width:1.5;fill:none;marker-end:url(#head)}
"""


def _esc(s: str) -> str:
    return html.escape(s, quote=True)


def render(title: str, width: int, height: int, boxes: list[Box], arrows: list[Arrow], legend: list[tuple[str, str]],
           subtitle: tuple[str, ...] = (), groups: tuple[Group, ...] = ()) -> str:
    by = {b.id: b for b in boxes}
    out = [(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
            f'height="{height}" role="img" aria-label="{_esc(title)}">'),
           f"<title>{_esc(title)}</title><style>{STYLE}</style>",
           ('<defs><marker id="head" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
            'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#444444"/></marker></defs>'),
           f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>',
           f'<text class="gt" x="16" y="24">{_esc(title)}</text>']
    for i, line in enumerate(subtitle):
        out.append(f'<text class="small" x="16" y="{42 + 15 * i}">{_esc(line)}</text>')
    for g in groups:
        out.append(f'<rect class="grp" x="{g.x}" y="{g.y}" width="{g.w}" height="{g.h}" rx="10"/>')
        out.append(f'<text class="gt" x="{g.x + g.tx}" y="{g.y + 20}">{_esc(g.title)}</text>')
    for ar in arrows:
        a, b = by[ar.a], by[ar.b]
        if ar.side == "right":
            x1, y1, x2, y2 = a.x + a.w, a.y + a.h / 2, b.x, b.y + b.h / 2
            mid = (x1 + x2) / 2
            path = f"M{x1},{y1} H{mid} V{y2} H{x2 - 2}"
            lx, ly = x1 + 4, min(y1, y2) - 6
        elif ar.side == "left":
            x1, y1, x2, y2 = a.x, a.y + a.h / 2, b.x + b.w, b.y + b.h / 2
            mid = (x1 + x2) / 2
            path = f"M{x1},{y1} H{mid} V{y2} H{x2 + 2}"
            lx, ly = x2 + 4, min(y1, y2) - 6
        else:
            x1, y1, x2, y2 = a.x + a.w / 2, a.y + a.h, b.x + b.w / 2, b.y
            mid = (y1 + y2) / 2
            path = f"M{x1},{y1} V{mid} H{x2} V{y2 - 2}"
            lx, ly = max(x1, x2) + 6, mid - 4
        out.append(f'<path class="arrow" d="{path}"/>')
        if ar.label:
            out.append(f'<text class="small" x="{lx}" y="{ly}">{_esc(ar.label)}</text>')
    for b in boxes:
        out.append(f'<rect class="box {b.kind}" x="{b.x}" y="{b.y}" width="{b.w}" height="{b.h}" rx="6"/>')
        out.append(f'<text class="t" x="{b.x + PAD}" y="{b.y + PAD + 13}">{_esc(b.title)}</text>')
        for i, line in enumerate(b.lines):
            out.append(f'<text x="{b.x + PAD}" y="{b.y + PAD + 13 + LINE_H * (i + 1)}">{_esc(line)}</text>')
    lx = 16
    for kind, label in legend:
        out.append(f'<rect class="box {kind}" x="{lx}" y="{height - 26}" width="14" height="14" rx="3"/>')
        out.append(f'<text class="small" x="{lx + 20}" y="{height - 15}">{_esc(label)}</text>')
        lx += 30 + CHAR_W * len(label)
    out.append("</svg>")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------- the system design: the decision view

def system_design() -> tuple[str, list[Box]]:
    w = 250
    boxes = [
        Box("who", 40, 70, 1100, "Users: a support or field team asking its own documents out loud, and the architect",
            ["who deploys it. They need an answer fast enough to feel like a conversation, and one they can trust."],
            "out"),
        Box("p-slow", 40, 170, w, "Too slow to talk to", ["every stage adds time before", "the first word is heard"],
            fill=3),
        Box("p-ground", 320, 170, w, "Answers that drift", ["a fluent answer the documents", "do not support"],
            fill=3),
        Box("p-hear", 600, 170, w, "Misheard questions", ["speech recognition errors", "reach retrieval silently"],
            fill=3),
        Box("p-vague", 880, 170, w, "Vague questions", ["the assistant guesses instead", "of asking"], fill=3),
        Box("l-speed", 40, 300, w, "Speed levers", ["speak each sentence once it", "checks; fewer passages;",
                                                    "rerank fewer; shorter answers"], fill=3),
        Box("l-cite", 320, 300, w, "Check before speaking", ["every claim must cite a passage", "it was given; else one",
                                                             "fixed fallback line"], fill=3),
        Box("l-wer", 600, 300, w, "Measure the error rate", ["on human speech, not only on", "synthesised questions"],
            fill=3),
        Box("l-agent", 880, 300, w, "Agent step", ["one clarifying question or one", "page lookup, by a separate",
                                                   "forced decision"], fill=3),
        Box("e-budget", 40, 440, w, "Latency budget per stage", ["a timing span per stage;", "before and after each change"],
            "data", fill=2),
        Box("e-quality", 320, 440, w, "Grounded-correct score", ["correct and citing the gold", "evidence, per question"],
            "data", fill=2),
        Box("e-wer", 600, 440, w, "Word error rate", ["judged on human-read questions;", "the loop's own reported"],
            "data", fill=2),
        Box("e-guard", 880, 440, w, "Quality guard", ["no change may cost more than", "a set number of answers"],
            "data", fill=2),
        Box("t-trade", 40, 560, 1100, "Trade-offs", [
            ("Checking before speaking costs time, so speech starts per sentence; a router call costs time on every turn,"
            " but leaves answers unchanged.")], "out"),
        Box("o-kit", 40, 660, 520, "Reference kit", ["a reference architecture, a docker compose deployment",
                                                     "and a workshop, from the published results"], "out"),
        Box("o-page", 620, 660, 520, "Published results", ["a dashboard, an error browser of every failed",
                                                           "question, pass and fail as they came out"], "out"),
        Box("x-tel", 40, 780, 340, "Telephony (not built)", ["browser push-to-talk only"], "notbuilt"),
        Box("x-nim", 420, 780, 340, "Packaged containers (not built)", ["licence forbids publishing numbers"],
            "notbuilt"),
        Box("x-lang", 800, 780, 340, "Other languages (not built)", ["English only, for now"], "notbuilt"),
    ]
    arrows = [Arrow("p-slow", "l-speed", side="down"), Arrow("p-ground", "l-cite", side="down"),
              Arrow("p-hear", "l-wer", side="down"), Arrow("p-vague", "l-agent", side="down"),
              Arrow("l-speed", "e-budget", side="down"), Arrow("l-cite", "e-quality", side="down"),
              Arrow("l-wer", "e-wer", side="down"), Arrow("l-agent", "e-guard", side="down")]
    legend = [("out", "users, trade-offs and what readers use"), ("built", "problems and levers, built here"),
              ("data", "evidence (committed results)"), ("notbuilt", "not built")]
    subtitle = ("For a PM or AI architect: each column follows a problem to the lever that answers it and the evidence.",
                "Measured on two free T4 GPUs on one node, under synthetic load.")
    return render("System design: a voice assistant over a team's own documents", 1180, 900, boxes, arrows, legend,
                  subtitle), boxes


# ---------------------------------------------------------------- the architecture: the build view

def architecture() -> tuple[str, list[Box]]:
    boxes = [
        Box("browser", 40, 110, 200, "Browser", ["push-to-talk page;", "plays the answer"], "out", fill=2),
        Box("asr", 300, 110, 240, "ASR on GPU 0", ["parakeet-tdt-0.6b-v3,", "batch, via transformers"], "gpu",
            fill=2),
        Box("ret", 580, 110, 270, "Retrieval on GPU 0", ["llama-nemotron-embed-1b-v2;", "in-process vector search;",
                                                         "llama-nemotron-rerank-1b-v2"], "gpu", fill=3),
        Box("llm", 890, 110, 250, "LLM on GPU 1", ["Qwen3-4B-Instruct-2507", "served by vLLM 0.34.0;",
                                                   "OpenAI-compatible"], "gpu", fill=3),
        Box("router", 890, 250, 250, "Router call, agent step", ["the same engine; constrained", "JSON: answer, clarify, lookup"],
            "gpu", fill=2),
        Box("cite", 580, 250, 270, "Citation check", ["a fixed rule, no model: cited", "passages, numbers, words"],
            fill=2),
        Box("tts", 300, 250, 240, "TTS on GPU 0", ["Kokoro-82M; speaks each", "sentence once it checks"], "gpu",
            fill=2),
        Box("spans", 40, 250, 200, "Spans and turns", ["a timing span per stage;", "a scored record per turn"],
            "data", fill=2),
        Box("land", 40, 450, 250, "Landing check", ["the results zip checked;", "hosted output refused"], fill=2),
        Box("verdict", 330, 450, 250, "Verdicts", ["each run judged against", "its pre-registration"], "data", fill=2),
        Box("builder", 620, 450, 250, "Page and docs builder", ["every number names its", "file; checked by tests"],
            fill=2),
        Box("pages", 910, 450, 230, "Dashboard on Pages", ["static, built from", "committed results"], "out", fill=2),
        Box("kit", 330, 590, 540, "Reference kit", ["docker compose: a laptop profile (stand-in models, simulated)",
                                                    "and a GPU profile on the measured versions"], "out"),
    ]
    arrows = [Arrow("browser", "asr", "audio"), Arrow("asr", "ret", "text"), Arrow("ret", "llm"),
              Arrow("llm", "cite", "answer", side="down"), Arrow("cite", "tts", side="left"),
              Arrow("tts", "spans", side="left"),
              Arrow("land", "verdict"), Arrow("verdict", "builder"), Arrow("builder", "pages"),
              Arrow("spans", "land", side="down")]
    groups = (Group(20, 76, 1140, 290, "Kaggle notebook session: two free T4 GPUs, one run at a time", tx=560),
              Group(20, 416, 1140, 120, "Laptop or CI: CPU only, from committed files", tx=560))
    legend = [("gpu", "runs on the Kaggle GPUs"), ("built", "CPU code in this repo"), ("data", "records and results"),
              ("out", "what users and readers see")]
    return render("Architecture: how the measured voice loop is built", 1180, 730, boxes, arrows, legend,
                  ("Components, boundaries and pinned models; the LLM answers, the citation check gates the speech.",),
                  groups), boxes


# ---------------------------------------------------------------- the data flow

def dataflow() -> tuple[str, list[Box]]:
    w = 200
    boxes = [
        Box("q", 40, 80, w, "Question set", ["questions with gold", "pages and key facts"], "data", fill=2),
        Box("audio", 270, 80, w, "Question audio", ["synthesised by seed;", "checksum per turn"], "data", fill=2),
        Box("turn", 500, 80, w, "One turn", ["hear, retrieve, answer,", "check, speak"], fill=2),
        Box("rec", 730, 80, w, "Spans and turns", ["timings per stage;", "the scored answer"], "data", fill=2),
        Box("land", 960, 80, w, "Landed results", ["checked zip in the", "repo, pass or fail"], "data", fill=2),
        Box("verdict", 270, 240, w, "Verdict", ["against the targets", "written before the run"], fill=2),
        Box("derive", 500, 240, w, "Derived numbers", ["latency budget, error", "browser, GPU totals"], "data", fill=2),
        Box("page", 730, 240, w, "Dashboard", ["every number names", "its file and place"], "out", fill=2),
        Box("docs", 960, 240, w, "README and pages", ["rendered from the", "same sourced numbers"], "out", fill=2),
    ]
    arrows = [Arrow("q", "audio"), Arrow("audio", "turn"), Arrow("turn", "rec"), Arrow("rec", "land"),
              Arrow("land", "verdict", side="down"), Arrow("verdict", "derive"), Arrow("derive", "page"),
              Arrow("page", "docs")]
    legend = [("data", "data"), ("built", "step"), ("out", "published")]
    return render("Data flow: from a spoken question to the published page", 1200, 380, boxes, arrows, legend,
                  ("Every step after the landed results runs on CPU from committed files.",)), boxes


BUILDERS = {"system-design.svg": system_design, "architecture.svg": architecture, "dataflow.svg": dataflow}


def main(argv: list[str] | None = None, root: Path | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    root = Path(root or Path(__file__).resolve().parents[2])
    cmd = argv[0] if argv else "build"
    bad = 0
    for name, fn in BUILDERS.items():
        svg, _ = fn()
        path = root / ASSETS / name
        if cmd == "build":
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(svg, encoding="utf-8")
            print(f"wrote {ASSETS}/{name}")
        elif not path.is_file() or path.read_text(encoding="utf-8") != svg:
            print(f"{ASSETS}/{name} differs from a fresh build: run make diagrams", file=sys.stderr)
            bad = 1
    if cmd != "build" and not bad:
        print("diagrams are a fresh build")
    return bad


if __name__ == "__main__":
    sys.exit(main())
