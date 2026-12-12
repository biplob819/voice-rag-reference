"""Take the portfolio screenshots from the built dashboard (site/index.html) with headless Chrome; no network.

    uv run --no-project --with pillow==13.0.0 python scripts/screenshots.py      # make screenshots

- docs/assets/dashboard.png: the top of the page at a fixed 1200 x 1000 window, no browser chrome;
- docs/assets/result-budget.png: the latency budget, its chart and legend (the stage table left out);
- docs/assets/result-runs.png: before and after, every median with each failed check flagged.
Each section is cut from the committed page into a standalone file with the page's own styles, rendered at a 1100 px
wide window and trimmed to its content with Pillow.
"""
from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "site" / "index.html"
ASSETS = ROOT / "docs" / "assets"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def shot(html: Path, out: Path, width: int, height: int, profile: str) -> None:
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=1",
                    f"--user-data-dir={profile}", f"--screenshot={out}", f"--window-size={width},{height}",
                    html.as_uri()], check=True, capture_output=True)


def trim(path: Path, pad: int = 16) -> None:
    im = Image.open(path).convert("RGB")
    box = ImageChops.difference(im, Image.new("RGB", im.size, (255, 255, 255))).getbbox()
    if box:
        im.crop((max(box[0] - pad, 0), max(box[1] - pad, 0), min(box[2] + pad, im.width),
                 min(box[3] + pad, im.height))).save(path, optimize=True)


def section(text: str, sid: str) -> str:
    body = re.search(rf'<section id="{sid}">.*?</section>', text, re.DOTALL).group(0)
    body = re.sub(r"<table>.*?</table>", "", body, flags=re.DOTALL)
    body = re.sub(r"<p>Each stage's median.*?</p>", "", body, flags=re.DOTALL)
    head = text[:text.index("<body>") + len("<body>")]
    return f"{head}\n{body}\n</body></html>\n"


def main() -> int:
    text = PAGE.read_text(encoding="utf-8")
    ASSETS.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="vrag-shots-") as tmp:
        shot(PAGE, ASSETS / "dashboard.png", 1200, 1000, f"{tmp}/profile")
        for sid, name in (("budget", "result-budget.png"), ("runs", "result-runs.png")):
            html = Path(tmp) / f"{sid}.html"
            html.write_text(section(text, sid), encoding="utf-8")
            shot(html, ASSETS / name, 1100, 2000, f"{tmp}/profile")
            trim(ASSETS / name)
    for name in ("dashboard.png", "result-budget.png", "result-runs.png"):
        im = Image.open(ASSETS / name)
        print(f"wrote docs/assets/{name}: {im.width} x {im.height}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
