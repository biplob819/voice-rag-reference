"""Hosted-endpoint outputs stay out of committed paths (D-2).

NVIDIA API Trial Terms §4.2 forbid making Generated Content available. Hosted answers are therefore only
ever written under <repo>/cache/hosted/ (gitignored); results/ gets aggregates labelled HOSTED_LABEL.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
HOSTED_LABEL = "hosted, network included"
HOSTED_DIR = Path("cache") / "hosted"
# Hosts of NVIDIA's hosted endpoints. A URL on one of these in a run's records means hosted output (D-2); other
# nvidia.com links (driver downloads, docs.nvidia.com in an error message) are only text.
HOSTED_ENDPOINT_HOSTS = ("integrate.api.nvidia.com", "build.nvidia.com", "api.nvcf.nvidia.com", "grpc.nvcf.nvidia.com",
                         "ai.api.nvidia.com", "health.api.nvidia.com")


class HostedOutputError(RuntimeError):
    """Raised when hosted output would be written outside cache/hosted/."""


def check_root(root: Path) -> Path:
    """A root inside this repo must be the repo root itself: <repo>/results/cache/hosted/ would be committed."""
    r = Path(root).resolve()
    repo = REPO_ROOT.resolve()
    if r != repo and r.is_relative_to(repo):
        raise HostedOutputError(f"root {root} is inside the repo but is not its root; hosted output goes to "
                                f"{repo / HOSTED_DIR} only (D-2)")
    return r


def hosted_dir(root: Path = REPO_ROOT) -> Path:
    check_root(root)
    return Path(root) / HOSTED_DIR


def guard_hosted_path(path: Path, root: Path = REPO_ROOT) -> None:
    allowed = hosted_dir(root).resolve()
    if not Path(path).resolve().is_relative_to(allowed):
        raise HostedOutputError(f"hosted output may only be written under {allowed} (D-2), not {path}")


def _key(request: dict) -> str:
    return hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()


class HostedCache:
    """Response cache for hosted calls (rate limits are unpublished). Lives under cache/hosted/ only."""

    def __init__(self, root: Path = REPO_ROOT, directory: Path | None = None):
        self.directory = Path(directory) if directory is not None else hosted_dir(root) / "responses"
        guard_hosted_path(self.directory, root)

    def _file(self, request: dict) -> Path:
        return self.directory / f"{_key(request)}.json"

    def get(self, request: dict) -> str | None:
        f = self._file(request)
        return json.loads(f.read_text(encoding="utf-8"))["content"] if f.is_file() else None

    def put(self, request: dict, content: str) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        self._file(request).write_text(json.dumps({"content": content}) + "\n", encoding="utf-8")
