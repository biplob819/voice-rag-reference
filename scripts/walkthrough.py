"""Record docs/assets/walkthrough.gif on the laptop: no GPU, no network beyond the loopback address, no paid call.

Each command runs for real and its output is captured as it comes; the frames are drawn from that text with Pillow.
Run it with Pillow pinned, outside the project's environment:

    uv run --no-project --with pillow==13.0.0 python scripts/walkthrough.py      # make walkthrough

Scenes:
1. A simulated turn on the laptop: the demo's stand-in models (fake ASR, word-hashing retrieval, an LLM that copies the
   best passage, fake TTS) over the test fixture docs, asked one typed question through the deployment guide's curl
   command. The response is shown with its audio and answer text left out; its timings are simulated, not results.
2. `make -s site docs diagrams`: the dashboard, the README, the case study, portfolio.yml and the diagrams, rebuilt from the
   committed results.
3. `make -s check`: every generated file equals a fresh build, and the reference kit's numbers trace to the results.
Local paths are replaced before drawing: the repo by `.`, the home folder by `~`.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "assets" / "walkthrough.gif"
W, H, PAD, LH, SIZE, WRAP = 1100, 560, 18, 19, 14, 120
BG, FG, PROMPT, DIM = (24, 27, 34), (225, 228, 235), (120, 200, 140), (140, 150, 170)
FONT = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", SIZE)
MAX_LINES = (H - 2 * PAD) // LH - 1
PORT = 8765
QUESTION = "What port range does a NodePort Service use?"
CURL = (f"curl -s http://127.0.0.1:{PORT}/api/turn-text -H 'Content-Type: application/json' "
        f"-d '{{\"text\": \"{QUESTION}\"}}'")


def env() -> dict[str, str]:
    # the recording's own environment is uv's throwaway one; the commands use the project's
    e = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT")}
    e["NO_COLOR"] = "1"
    return e


def clean(text: str) -> str:
    return text.replace(str(ROOT), ".").replace(str(Path.home()), "~")


def run(cmd: str) -> list[str]:
    p = subprocess.run(cmd, shell=True, cwd=ROOT, capture_output=True, text=True, env=env(), check=False)
    lines = clean(p.stdout + p.stderr).splitlines()
    if p.returncode != 0:
        raise SystemExit(f"{cmd} failed:\n" + "\n".join(lines[-20:]))
    return lines


def simulated_turn() -> list[str]:
    server = subprocess.Popen([*["uv", "run", "python", "-m", "vrag.demo", "--fake", "--port"], str(PORT)], cwd=ROOT, env=env(),
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(120):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/", timeout=1)
                break
            except OSError:
                time.sleep(0.5)
        else:
            raise SystemExit("the simulated demo did not start")
        out = subprocess.run(CURL, shell=True, capture_output=True, text=True, check=True).stdout
    finally:
        server.terminate()
        server.wait(timeout=20)
    r = json.loads(out)
    shown = {"transcript": r["transcript"], "citation_check_ok": r["citation_check_ok"],
             "citations": [c["id"] for c in r["citations"]], "fallback": r["fallback"],
             "spans_ms": {s["stage"]: round(s["dur_ms"], 1) for s in r["spans"]},
             "voice_to_voice_ms": round(r["voice_to_voice_ms"], 1), "simulated": r["simulated"], "label": r["label"]}
    return ["(the response, with its audio and answer text left out)",
            *clean(json.dumps(shown, indent=2)).splitlines()]


def frame(title: str, lines: list[tuple[str, tuple]]) -> Image.Image:
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.text((PAD, PAD - 4), title, font=FONT, fill=DIM)
    wrapped = [(text[j:j + WRAP], colour) for text, colour in lines for j in range(0, max(len(text), 1), WRAP)]
    for i, (text, colour) in enumerate(wrapped[-MAX_LINES:]):
        d.text((PAD, PAD + LH * (i + 1)), text, font=FONT, fill=colour)
    return im


def main() -> int:
    scenes = [
        ("1. A simulated turn on the laptop: stand-in models, no GPU (its timings are simulated, not results)",
         CURL, simulated_turn),
        ("2. The dashboard, the README, the case study and the diagrams, rebuilt from committed results",
         "make -s site docs diagrams", None),
        ("3. Every generated file is a fresh build, and the kit's numbers trace to the results", "make -s check", None),
    ]
    frames, durations, drawn = [], [], []
    for title, cmd, fn in scenes:
        shown = [("$ " + cmd, PROMPT)]
        frames.append(frame(title, shown))
        durations.append(1400)
        out = fn() if fn else run(cmd)
        drawn += [title, cmd, *out]
        step = max(1, len(out) // 6)
        for i in range(0, len(out), step):
            frames.append(frame(title, shown + [(ln, FG) for ln in out[: i + step]]))
            durations.append(500)
        frames.append(frame(title, shown + [(ln, FG) for ln in out]))
        durations.append(3600)
    leaks = [ln for ln in drawn if str(Path.home()) in ln or "/Users/" in ln or str(ROOT) in ln]
    if leaks:
        raise SystemExit(f"a local path would be drawn: {leaks[:3]}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(OUT, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
    print(f"wrote {OUT.relative_to(ROOT)}: {len(frames)} frames")
    return 0


if __name__ == "__main__":
    sys.exit(main())
