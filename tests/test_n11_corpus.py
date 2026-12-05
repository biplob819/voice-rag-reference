"""N1.1 corpus snapshot: pinned commit, sparse paths, manifest with licence; offline (fake git)."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from vrag import corpus

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = Path(__file__).parent / "fixtures" / "k8s_docs"


def test_snapshot_plan_pins_commit_and_sections(tmp_path):
    plan = corpus.snapshot_commands(tmp_path / "k8s", corpus.PINNED_COMMIT)
    flat = [" ".join(c) for c in plan]
    assert any("fetch" in c and corpus.PINNED_COMMIT in c and "--depth 1" in c for c in flat)
    assert any(corpus.REPO_URL in c for c in flat)
    sparse = next(c for c in plan if "sparse-checkout" in c)
    assert sparse[-3:] == [f"content/en/docs/{s}" for s in ("concepts", "tasks", "tutorials")]
    assert corpus.SECTIONS == ("concepts", "tasks", "tutorials")
    assert len(corpus.PINNED_COMMIT) == 40 and int(corpus.PINNED_COMMIT, 16) >= 0


class FakeGit:
    """Stands in for git: checkout copies the fixture; rev-parse reports `head`."""

    def __init__(self, dest: Path, head: str):
        self.dest, self.head, self.calls = dest, head, []

    def __call__(self, cmd):
        self.calls.append(cmd)
        if "checkout" in cmd:
            shutil.copytree(FIXTURE, self.dest / "content" / "en" / "docs")
        if "rev-parse" in cmd:
            return self.head + "\n"
        return ""


def test_snapshot_writes_manifest_with_commit_and_licence(tmp_path):
    dest = tmp_path / "k8s"
    fake = FakeGit(dest, corpus.PINNED_COMMIT)
    manifest = corpus.snapshot(dest, run=fake)
    on_disk = json.loads((dest / "manifest.json").read_text())
    assert on_disk == manifest
    assert manifest["commit"] == corpus.PINNED_COMMIT
    assert manifest["repo"] == "https://github.com/kubernetes/website"
    assert manifest["licence"] == "CC-BY-4.0"
    assert manifest["licence_url"].startswith("https://")
    assert manifest["sections"] == ["concepts", "tasks", "tutorials"]
    paths = [f["path"] for f in manifest["files"]]
    assert paths == corpus.select_docs(dest / "content" / "en" / "docs")
    assert all(len(f["sha256"]) == 64 for f in manifest["files"])
    assert manifest["n_files"] == len(paths) > 0


def test_snapshot_refuses_a_different_commit(tmp_path):
    dest = tmp_path / "k8s"
    with pytest.raises(corpus.SnapshotError, match="pinned"):
        corpus.snapshot(dest, run=FakeGit(dest, "0" * 40))
    assert not (dest / "manifest.json").exists()


def test_pinned_commit_is_recorded_in_the_data_card():
    assert corpus.PINNED_COMMIT in (ROOT / "DATA_CARD.md").read_text()


def test_corpus_snapshot_and_hosted_cache_are_gitignored():
    for rel in ("data/corpus/k8s/content/en/docs/x.md", "cache/hosted/run/turns.jsonl"):
        assert subprocess.run(["git", "check-ignore", "-q", rel], cwd=ROOT, check=False).returncode == 0, rel
    assert subprocess.run(["git", "check-ignore", "-q", "data/questions/k8s_text_v1.jsonl"], cwd=ROOT, check=False).returncode == 1
