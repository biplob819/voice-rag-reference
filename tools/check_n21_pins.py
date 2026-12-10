"""Re-read the N2.1 D-22 pins from the Hugging Face API and PyPI, and compare them with the committed ones.

    python3 tools/check_n21_pins.py        # online; downloads metadata and the two small voice files only

For each WER set (src/vrag/wer_sets.py) and the Piper voice (src/vrag/tts_questions.py): the pinned commit still
resolves, every pinned file is in the tree at that commit, and its sha256 (the LFS oid, or the hash of the small
non-LFS file fetched at the commit) is the pinned one. Then the piper-tts version and licence on PyPI. No dataset
shard, voice model or other weights are downloaded. Exit 0 when everything matches, 1 otherwise.
"""
from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vrag import tts_questions as tq
from vrag import wer_sets

HUB = "https://huggingface.co"
AGENT = {"User-Agent": "vrag-pin-check"}


def _get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=60) as r:
        return r.read()


def _tree(kind: str, repo: str, rev: str, folder: str) -> dict[str, dict]:
    items = json.loads(_get(f"{HUB}/api/{kind}/{repo}/tree/{rev}/{folder}"))
    return {f["path"]: f for f in items if f.get("type") == "file"}


def _check(kind: str, repo: str, rev: str, pins: dict[str, str], raw_prefix: str) -> list[str]:
    bad = []
    info = json.loads(_get(f"{HUB}/api/{kind}/{repo}/revision/{rev}"))
    if info.get("sha") != rev:
        bad.append(f"{repo}: revision {rev} resolves to {info.get('sha')}")
    for fn, want in pins.items():
        tree = _tree(kind, repo, rev, fn.rsplit("/", 1)[0])
        f = tree.get(fn)
        if f is None:
            bad.append(f"{repo}/{fn}: not in the tree at {rev[:12]}")
            continue
        got = (f.get("lfs") or {}).get("oid") or hashlib.sha256(_get(f"{HUB}/{raw_prefix}{repo}/raw/{rev}/{fn}")).hexdigest()
        print(f"  {repo}/{fn}: {'ok' if got == want else 'MISMATCH ' + got}")
        if got != want:
            bad.append(f"{repo}/{fn}: sha256 {got}, pinned {want}")
    return bad


def main() -> int:
    bad: list[str] = []
    for ws in wer_sets.WER_SETS.values():
        print(f"{ws.name}: {ws.repo_id} at {ws.revision}")
        bad += _check("datasets", ws.repo_id, ws.revision, wer_sets.pins_for(ws), "datasets/")
    print(f"piper voice: {tq.PIPER_VOICES_REPO} at {tq.PIPER_VOICES_REVISION}")
    bad += _check("models", tq.PIPER_VOICES_REPO, tq.PIPER_VOICES_REVISION, tq.PIPER_VOICE_FILES, "")
    name, version = tq.PIPER_PACKAGE.split("==")
    meta = json.loads(_get(f"https://pypi.org/pypi/{name}/{version}/json"))["info"]
    licence = meta.get("license_expression") or meta.get("license")
    print(f"{name} {version} on PyPI: licence {licence}")
    if meta.get("version") != version or licence != tq.PIPER_LICENCE:
        bad.append(f"{name} {version}: PyPI says version {meta.get('version')}, licence {licence}")
    for b in bad:
        print("FAIL:", b)
    print("pins: OK" if not bad else f"pins: {len(bad)} problem(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
