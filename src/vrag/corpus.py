"""Snapshot of the Kubernetes docs at a pinned commit (D-6).

    python -m vrag.corpus snapshot [--dest data/corpus/k8s] [--commit SHA]

Fetches only content/en/docs/{concepts,tasks,tutorials} (sparse, blobless, depth 1) and writes
<dest>/manifest.json with the commit, the licence and a sha256 per file. The snapshot is gitignored;
the pinned commit in this module and in DATA_CARD.md is what makes it reproducible.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

REPO_URL = "https://github.com/kubernetes/website"
PINNED_COMMIT = "31bcbb60202f8148265e25efcbba08bf9c0596b5"  # main on 2026-12-05
DOCS_SUBDIR = "content/en/docs"
SECTIONS = ("concepts", "tasks", "tutorials")
LICENCE = "CC-BY-4.0"
LICENCE_URL = "https://github.com/kubernetes/website/blob/main/LICENSE"
ATTRIBUTION = "Kubernetes documentation, (c) The Kubernetes Authors, CC-BY-4.0, https://kubernetes.io/docs/"
DEFAULT_DEST = Path("data/corpus/k8s")


class SnapshotError(RuntimeError):
    pass


def select_docs(docs_root: Path, sections: tuple[str, ...] = SECTIONS) -> list[str]:
    """English markdown pages under the chosen sections, as sorted paths relative to content/en/docs."""
    docs_root = Path(docs_root)
    out = []
    for section in sections:
        base = docs_root / section
        if not base.is_dir():
            continue
        for p in base.rglob("*.md"):
            rel = p.relative_to(docs_root)
            if p.is_file() and not any(part.startswith(".") for part in rel.parts):
                out.append(rel.as_posix())
    return sorted(out)


def snapshot_commands(dest: Path, commit: str) -> list[list[str]]:
    d = str(dest)
    return [
        ["git", "init", "-q", d],
        ["git", "-C", d, "remote", "add", "origin", REPO_URL],
        ["git", "-C", d, "sparse-checkout", "set", "--no-cone", *[f"{DOCS_SUBDIR}/{s}" for s in SECTIONS]],
        ["git", "-C", d, "fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", commit],
        ["git", "-C", d, "checkout", "-q", "FETCH_HEAD"],
    ]


def build_manifest(docs_root: Path, commit: str) -> dict:
    files = [{"path": rel, "sha256": hashlib.sha256((docs_root / rel).read_bytes()).hexdigest()}
             for rel in select_docs(docs_root)]
    return {
        "repo": REPO_URL,
        "commit": commit,
        "docs_subdir": DOCS_SUBDIR,
        "sections": list(SECTIONS),
        "licence": LICENCE,
        "licence_url": LICENCE_URL,
        "attribution": ATTRIBUTION,
        "snapshot_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "n_files": len(files),
        "files": files,
    }


def _git(cmd: list[str]) -> str:
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def snapshot(dest: Path = DEFAULT_DEST, commit: str = PINNED_COMMIT,
             run: Callable[[list[str]], str] = _git) -> dict:
    """Fetch the docs at `commit` into `dest` and write dest/manifest.json. Refuses any other commit."""
    dest = Path(dest)
    if dest.exists() and any(dest.iterdir()):
        raise SnapshotError(f"{dest} is not empty; remove it or choose another --dest")
    dest.parent.mkdir(parents=True, exist_ok=True)
    for cmd in snapshot_commands(dest, commit):
        run(cmd)
    head = run(["git", "-C", str(dest), "rev-parse", "HEAD"]).strip()
    if head != commit:
        raise SnapshotError(f"checked out {head or 'nothing'}, not the pinned commit {commit}")
    manifest = build_manifest(dest / DOCS_SUBDIR, commit)
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("snapshot", help="fetch the docs at the pinned commit")
    s.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    s.add_argument("--commit", default=PINNED_COMMIT)
    args = ap.parse_args(argv)
    m = snapshot(args.dest, args.commit)
    print(f"snapshot {m['commit'][:12]}: {m['n_files']} pages ({m['licence']}) -> {args.dest / DOCS_SUBDIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
