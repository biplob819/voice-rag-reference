"""N5.1 (VR-05): the checks the reference architecture and workshop kit must pass.

The kit is prose (the reference architecture, the deployment guide, the workshop deck and exercises) plus a docker
compose file. These checks keep it honest before and after its content is written:

- **Numbers trace to results.** Every number in a kit file is either a *fact* in the registry (docs/kit-facts.json),
  which names the committed results file, the JSON path and the exact value behind it, or a declared non-measured
  number (a port, a duration, a count of exercises) with the reason. Each is matched on its own line together with a
  context phrase, so a number cannot borrow another fact's trace from elsewhere in the file. A fact from a run that
  has not landed, from a hosted endpoint's output, or from a run still pending (N3.2) is refused.
- **Links resolve.** Relative links point at files the repo tracks, anchors at headings that exist; external links
  are https; nothing links into folders that are never committed (the hosted cache, the corpus snapshot).
- **The compose file pins its images.** Valid YAML, at least one service, every image (and every Dockerfile FROM a
  service builds) on a fixed version tag or a digest, never `latest` or another moving tag; secrets only from the
  environment.
- **Plain words.** No internal decision, lesson, node or capability ids in kit text, and no employer or job context.

    python -m vrag.kit check        # every check over the repo's kit; exit 1 on any problem
"""
from __future__ import annotations

import json
import math
import re
import subprocess
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = Path("results") / "raw"
FACTS = Path("docs") / "kit-facts.json"
COMPOSE = Path("docker-compose.yml")
KIT_DOCS = (Path("docs") / "reference-architecture.md", Path("docs") / "deployment-guide.md")
KIT_DIRS = (Path("docs") / "workshop",)

# Runs still pending: the kit must not assume their outcome, so no fact may come from one and no kit text may name one.
# N3.2 (the same-audio re-run, "n32-") was pending until run n32-20261212T112024Z landed on 2026-12-12; it was taken
# off in the same commit as the kit's text (L-10). A test fails if a prefix stays here once its run has landed.
PENDING_RUN_PREFIXES: tuple[str, ...] = ()
RUN_RE = re.compile(r"^n\d{2}-\d{8}T\d{6}Z$")
LANDED_STATUSES = ("complete", "partial")
MIN_REASON = 10

# ---------- numbers ----------

# Spans that hold digits but are not quoted measurements: removed before numbers are read. Run ids, versions such as
# 0.34.0 and commits need no pattern: a number joined to a letter, a hyphen or another dot-number is never read.
_NOT_NUMBERS = [
    re.compile(r"https?://[^\s)>\]]+"),                                   # URLs
    re.compile(r"\]\([^)]*\)"),                                           # markdown link targets
    re.compile(r"\b\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}(?::\d{2})?Z?)?"),    # dates
    re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?Z\b"),                         # UTC times
    re.compile(r"^\s*\d+\.(?=\s)"),                                       # ordered-list markers
]
_NUMBER = re.compile(r"(?<![\w.])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?(?![\w]|[.,]\d)")


def number_spans(line: str) -> list[tuple[int, str]]:
    """(position, number) for each number quoted in one line, as written ('4,878', '5.54%', '-995'), after blanking
    URLs, link targets, dates and times (with spaces of the same length, so positions are the line's own).

    A minus sign counts when it stands alone before the number (' -995'); a number joined to a word by a hyphen
    ('top-10') is part of a name and is not read.
    """
    blank = line
    for pat in _NOT_NUMBERS:
        blank = pat.sub(lambda m: " " * len(m.group()), blank)
    out = []
    for m in _NUMBER.finditer(blank):
        before = blank[: m.start()]
        if before.endswith(("-", "\u2212")):
            if len(before) >= 2 and (before[-2].isalnum() or before[-2] == "_"):
                continue
            out.append((m.start() - 1, "-" + m.group()))
        else:
            out.append((m.start(), m.group()))
    return out


def numbers_in(line: str) -> list[str]:
    """The numbers quoted in one line, as written (see number_spans)."""
    return [tok for _, tok in number_spans(line)]


def _value(token: str) -> Decimal:
    return Decimal(token.replace(",", "").rstrip("%"))


def _decimals(token: str) -> int:
    t = token.rstrip("%")
    return len(t.split(".", 1)[1]) if "." in t else 0


def nearest_rank(values: list[float], pct: float) -> float:
    """Nearest-rank percentile, as the runs compute it (D-18): always a measured value."""
    if not values:
        raise ValueError("no values")
    s = sorted(values)
    return s[max(0, math.ceil(pct / 100 * len(s)) - 1)]


def _dig(obj, path: list):
    for key in path:
        if isinstance(obj, list) and isinstance(key, int) or isinstance(obj, dict) and key in obj:
            obj = obj[key]
        else:
            raise KeyError(f"no {key!r} on the path {path}")
    return obj


def _load_raw(raw: Path, name: str):
    p = (raw / name).resolve()
    if raw.resolve() not in p.parents:
        raise ValueError(f"{name} is outside {RAW}")
    if not p.is_file():
        raise FileNotFoundError(f"{name} is not in {RAW}")
    if p.suffix == ".jsonl":
        return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
    return json.loads(p.read_text(encoding="utf-8"))


def _hosted(obj) -> bool:
    return isinstance(obj, dict) and "hosted" in str(obj.get("label", "")).lower()


def run_hosted_problem(raw: Path, run: str) -> str | None:
    """Why a run cannot be quoted under D-2 (None when it can): any of its summaries or configs labelled hosted, or no
    record at all that it was self-run (a labelled summary, or a session that served the LLM itself). A prereg or
    verdict file carries no label of its own, so the run is judged, not only the file a fact reads (verifier, N5.1)."""
    labels = []
    for p in sorted(raw.glob(f"{run}-*/summary.json")) + sorted(raw.glob(f"{run}-*/config.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except ValueError:
            continue
        if isinstance(d, dict) and d.get("label"):
            labels.append(str(d["label"]).lower())
    hosted = f"{run}: labelled hosted; a hosted endpoint's output is never published (D-2)"
    if any("hosted" in label for label in labels):
        return hosted
    if labels:
        return None
    try:
        session = json.loads((raw / f"{run}-session.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        session = None
    if isinstance(session, dict):
        if _hosted(session) or session.get("backend") == "hosted":
            return hosted
        if session.get("llm_serve_args") or session.get("serve_args"):
            return None
    return f"{run}: no labelled summary or self-served engine record shows it was self-run (D-2)"


def fact_problems(fact: dict, raw: Path) -> list[str]:
    """Why one registry fact does not trace to the committed results (empty when it does)."""
    fid = fact.get("id") or "<no id>"
    out = []
    for key in ("id", "run", "value", "shown", "context"):
        if key not in fact or fact[key] in ("", None):
            out.append(f"{fid}: missing {key}")
    if out:
        return out
    if isinstance(fact["value"], bool) or not isinstance(fact["value"], (int, float)):
        return [f"{fid}: value must be a number, not {fact['value']!r}"]
    cols = fact.get("columns")
    if cols is not None and (not isinstance(cols, list) or not all(isinstance(c, str) and c for c in cols)):
        out.append(f"{fid}: columns must be a list of column headings")
    for key in ("before", "after"):
        if key in fact and not (isinstance(fact[key], str) and fact[key]):
            out.append(f"{fid}: {key} must be text")
    spans = number_spans(str(fact["shown"]))
    if spans and spans[0][0] != 0:
        out.append(f"{fid}: shown {fact['shown']!r} must start with its number")
    run = fact["run"]
    if not RUN_RE.match(run):
        return [f"{fid}: {run!r} is not a run id"]
    if run.startswith(PENDING_RUN_PREFIXES):
        return [f"{fid}: {run} is pending its run; the kit must not assume its outcome"]
    try:
        landing = _load_raw(raw, f"{run}-landing.json")
    except (OSError, ValueError) as exc:
        return [f"{fid}: {run} has no landing record ({exc})"]
    status = landing.get("status")
    if status not in LANDED_STATUSES:
        return out + [f"{fid}: {run} landed as {status!r}"]
    if status != "complete" and fact.get("landing") != status:
        out.append(f"{fid}: {run} landed {status}; say so with \"landing\": \"{status}\"")
    hosted_run = run_hosted_problem(raw, run)
    if hosted_run:
        return out + [f"{fid}: {hosted_run}"]
    derive = fact.get("derive")
    files = fact.get("files") if derive else [fact.get("file")]
    if not files or not all(isinstance(f, str) and f for f in files):
        return out + [f"{fid}: no results file named"]
    for f in files:
        if not f.startswith(run + "-"):
            out.append(f"{fid}: {f} is not a file of run {run}")
    path = fact.get("path")
    if not isinstance(path, list) or not path:
        return out + [f"{fid}: path must be a non-empty list of keys"]
    try:
        docs = [_load_raw(raw, f) for f in files]
        if any(_hosted(d) for d in docs):
            return out + [f"{fid}: a hosted endpoint's output is never published (D-2)"]
        if derive is None:
            got = _dig(docs[0], path)
        elif derive == "pooled_p50":
            got = nearest_rank([v for d in docs for v in _dig(d, path)], 50)
        else:
            return out + [f"{fid}: unknown derive {derive!r}"]
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        return out + [f"{fid}: {exc}"]
    if isinstance(got, bool) or not isinstance(got, (int, float)) or got != fact["value"]:
        out.append(f"{fid}: the results hold {got!r}, the registry says {fact['value']!r}")
    shown = numbers_in(fact["shown"])
    if len(shown) != 1:
        out.append(f"{fid}: shown {fact['shown']!r} must hold exactly one number")
    else:
        scaled = Decimal(str(fact["value"])) * Decimal(str(fact.get("scale", 1)))
        q = Decimal(1).scaleb(-_decimals(shown[0]))
        if scaled.quantize(q, rounding=ROUND_HALF_UP) != _value(shown[0]):
            out.append(f"{fid}: {fact['shown']!r} is not {scaled} rounded")
    return out


def load_registry(path: Path) -> dict:
    reg = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(reg, dict) or set(reg) != {"facts", "not_measured"}:
        raise ValueError("the registry holds exactly 'facts' and 'not_measured'")
    return reg


def registry_problems(reg: dict, raw: Path) -> list[str]:
    out = []
    ids = [f.get("id") for f in reg["facts"]]
    out += [f"fact id {i} is used twice" for i in sorted({i for i in ids if ids.count(i) > 1})]
    for fact in reg["facts"]:
        out += fact_problems(fact, raw)
    for entry in reg["not_measured"]:
        if len(str(entry.get("why", "")).strip()) < MIN_REASON:
            out.append(f"not_measured {entry.get('token')!r} in {entry.get('file')}: say why it is not measured")
        if not entry.get("context"):
            out.append(f"not_measured {entry.get('token')!r} in {entry.get('file')}: missing context")
    return out


_TABLE_RULE = re.compile(r"^\|\s*:?-{3,}")


def _cells(line: str) -> list[str]:
    return [c.strip().strip("*").strip() for c in line.strip().strip("|").split("|")]


def _matches(line: str, low: str, pos: int, tok: str, shown: str, entry: dict, column: str | None,
             crowded: bool) -> bool:
    """Whether a registry entry (a fact, or a declared non-measured number) traces the number `tok` at `pos`: its
    shown form sits exactly there, its context is on the line, and in a table its column is the cell's column and, when
    the cell holds several numbers, its neighbouring text (`before` or `after`) is the one next to it."""
    if numbers_in(shown)[:1] != [tok] or line[pos:pos + len(shown)] != shown:
        return False
    if str(entry.get("context", "")).lower() not in low:
        return False
    if column is not None and column not in (entry.get("columns") or []):
        return False
    before, after = entry.get("before"), entry.get("after")
    if crowded and not (before or after):
        return False
    if before and not line[:pos].endswith(before):
        return False
    return not (after and not line[pos + len(shown):].startswith(after))


def number_problems(files: dict[str, str], reg: dict) -> list[str]:
    """Every number in every kit file is a fact or a declared non-measured number, traced where it stands.

    In prose, the entry's shown form must sit at the number and its context be on the line. In a table, the entry
    must also name the cell's column (`columns`), and when a cell holds several numbers it must name the text next to
    it (`before` or `after`), so a number moved to another column or swapped within a cell traces to nothing
    (verifier, N5.1). `files` maps a repo-relative path to its text. Facts never quoted and non-measured entries that
    match nothing are problems too, so the registry cannot drift from the kit.
    """
    out = []
    used_facts: set[int] = set()
    used_allow: set[int] = set()
    for name, text in files.items():
        lines = text.splitlines()
        header: list[str] | None = None
        for n, line in enumerate(lines, start=1):
            stripped = line.strip()
            if _TABLE_RULE.match(stripped):
                header = _cells(lines[n - 2]) if n >= 2 else None
                continue
            if not stripped.startswith("|"):
                header = None
            in_table = header is not None
            low = line.lower()
            spans = number_spans(line)
            for pos, tok in spans:
                column, crowded = None, False
                if in_table:
                    idx = line[:pos].count("|") - 1
                    column = header[idx] if 0 <= idx < len(header) else ""
                    lo, hi = line.rfind("|", 0, pos), line.find("|", pos)
                    hi = len(line) if hi < 0 else hi
                    crowded = sum(1 for p, _ in spans if lo < p < hi) > 1
                hit = False
                for i, f in enumerate(reg["facts"]):
                    if _matches(line, low, pos, tok, str(f.get("shown", "")), f, column, crowded):
                        used_facts.add(i)
                        hit = True
                for i, a in enumerate(reg["not_measured"]):
                    if a.get("file") == name and _matches(line, low, pos, tok, str(a.get("token", "")), a, column,
                                                          crowded):
                        used_allow.add(i)
                        hit = True
                if not hit:
                    where = f" (table column {column!r})" if in_table else ""
                    out.append(f"{name}:{n}: {tok}{where} traces to no fact in {FACTS} and is not declared "
                               f"non-measured")
    for i, f in enumerate(reg["facts"]):
        if i not in used_facts:
            out.append(f"fact {f.get('id')} is never quoted in the kit")
    for i, a in enumerate(reg["not_measured"]):
        if i not in used_allow:
            out.append(f"not_measured {a.get('token')!r} in {a.get('file')} matches nothing")
    return out


# ---------- links ----------

_LINK = re.compile(r"!?\[[^\]]*\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
_REF_LINK = re.compile(r"^\s*\[[^\]]+\]:\s*<?(\S+?)>?(?:\s|$)", re.MULTILINE)
_AUTOLINK = re.compile(r"<((?:https?|ftp|mailto):[^>\s]+)>")
_FENCE = re.compile(r"^(```|~~~).*?^\1", re.MULTILINE | re.DOTALL)
NEVER_LINKED = ("cache/hosted", "results/cache", "data/corpus", ".env")


def heading_anchors(md: str) -> set[str]:
    """GitHub's anchors for a markdown file's headings (lowercase, punctuation dropped, spaces to hyphens, -1 for
    repeats)."""
    seen: dict[str, int] = {}
    out = set()
    for m in re.finditer(r"^#{1,6}\s+(.+?)\s*#*\s*$", _FENCE.sub("", md), re.MULTILINE):
        text = re.sub(r"[`*_~]|<[^>]+>", "", m.group(1))
        text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
        slug = re.sub(r"[^\w\- ]", "", text.strip().lower()).replace(" ", "-")
        k = seen.get(slug, 0)
        seen[slug] = k + 1
        out.add(slug if k == 0 else f"{slug}-{k}")
    return out


def link_targets(md: str) -> list[str]:
    body = _FENCE.sub("", md)
    body = re.sub(r"`[^`\n]*`", "", body)
    return [m.group(1) for pat in (_LINK, _REF_LINK, _AUTOLINK) for m in pat.finditer(body)]


def link_problems(path: Path, root: Path, tracked: set[str] | None = None) -> list[str]:
    """Why a link in one markdown file would be broken or not allowed. `tracked` is the set of files the repo
    tracks (git ls-files); a link to an untracked file works locally and breaks on GitHub."""
    md = path.read_text(encoding="utf-8")
    rel = path.relative_to(root).as_posix()
    out = []
    for target in link_targets(md):
        if target.startswith("https://"):
            continue
        if re.match(r"^[a-z][a-z0-9+.-]*:", target, re.IGNORECASE):
            out.append(f"{rel}: {target}: only https:// external links")
            continue
        file_part, _, anchor = target.partition("#")
        here = path.resolve()
        dest = here if not file_part else (here.parent / file_part).resolve()
        if root.resolve() not in [dest, *dest.parents]:
            out.append(f"{rel}: {target}: points outside the repo")
            continue
        dest_rel = dest.relative_to(root.resolve()).as_posix()
        if any(dest_rel == p or dest_rel.startswith(p + "/") for p in NEVER_LINKED):
            out.append(f"{rel}: {target}: links into a folder that is never committed")
            continue
        if not dest.exists():
            out.append(f"{rel}: {target}: no such file")
            continue
        if tracked is not None and dest.is_file() and dest_rel not in tracked:
            out.append(f"{rel}: {target}: the file is not committed")
            continue
        if anchor and dest.suffix == ".md" and anchor not in heading_anchors(dest.read_text(encoding="utf-8")):
            out.append(f"{rel}: {target}: no heading with the anchor #{anchor}")
    return out


# ---------- compose ----------

_SECRET_KEY = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD|PASSWD)", re.IGNORECASE)
_ENV_REF = re.compile(r"^\$\{[A-Za-z_][A-Za-z0-9_]*(?:(?::?[-?+])[^}]*)?\}$")


def image_problem(ref: str) -> str | None:
    """Why an image reference is not pinned to a fixed version (None when it is)."""
    if not isinstance(ref, str) or not ref.strip():
        return "no image named"
    if "$" in ref:
        return f"{ref}: a variable image cannot be checked"
    name, at, digest = ref.partition("@")
    if at and not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
        return f"{ref}: a digest must be sha256:<64 hex>"
    last = name.rsplit("/", 1)[-1]
    if ":" not in last:
        return None if at else f"{ref}: no tag, so it means latest"
    tag = last.split(":", 1)[1]
    if not re.search(r"\d", tag):  # latest, main, nightly, stable, cuda...: a name, not a version, even beside a digest
        return f"{ref}: the tag {tag!r} moves; pin a version"
    return None


def _from_images(dockerfile: str) -> list[str]:
    stages: set[str] = set()
    refs = []
    for line in dockerfile.splitlines():
        parts = line.split()
        if not parts or parts[0].upper() != "FROM":
            continue
        args = [p for p in parts[1:] if not p.startswith("--")]
        if not args:
            refs.append("")
            continue
        if args[0].lower() not in stages and args[0] != "scratch":
            refs.append(args[0])
        if len(args) >= 3 and args[1].upper() == "AS":
            stages.add(args[2].lower())
    return refs


def _secret_problems(svc: str, env) -> list[str]:
    items: list[tuple[str, object]] = []
    if isinstance(env, dict):
        items = list(env.items())
    elif isinstance(env, list):
        for e in env:
            k, eq, v = str(e).partition("=")
            items.append((k, v if eq else None))
    return [f"service {svc}: {k} must come from the environment (${{{k}}}), not a value in the file"
            for k, v in items if _SECRET_KEY.search(str(k)) and v not in (None, "") and not _ENV_REF.match(str(v))]


def compose_problems(path: Path) -> list[str]:
    """Why a compose file is not valid YAML with every image pinned (empty when it is)."""
    import yaml

    try:
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        return [f"{path.name}: not valid YAML ({str(exc).splitlines()[0]})"]
    if not isinstance(doc, dict) or not isinstance(doc.get("services"), dict) or not doc["services"]:
        return [f"{path.name}: no services"]
    out = []
    for name, svc in doc["services"].items():
        if not isinstance(svc, dict):
            out.append(f"service {name}: not a mapping")
            continue
        p = image_problem(svc.get("image"))
        if p:
            out.append(f"service {name}: {p}")
        build = svc.get("build")
        if build is not None:
            ctx = build if isinstance(build, str) else (build or {}).get("context", ".")
            dfile = "Dockerfile" if isinstance(build, str) else (build or {}).get("dockerfile", "Dockerfile")
            df = (path.parent / str(ctx) / str(dfile)).resolve()
            if not df.is_file():
                out.append(f"service {name}: builds from {ctx}/{dfile}, which does not exist")
            else:
                refs = _from_images(df.read_text(encoding="utf-8"))
                if not refs:
                    out.append(f"service {name}: {dfile} has no FROM")
                for ref in refs:
                    p = image_problem(ref)
                    if p:
                        out.append(f"service {name}: {dfile} FROM {p}")
        out += _secret_problems(name, svc.get("environment"))
    return out


# ---------- plain words ----------

INTERNAL_ID = re.compile(r"\b(?:[DL]-\d+|OD-\d+|VR-\d{2}|HAR-\d{2}|[NW]\d\.\d)\b")
NOT_IN_A_PUBLIC_REPO = re.compile(r"\b(?:employer|job application|job hunt|interview|recruiter|hiring manager)s?\b",
                                  re.IGNORECASE)


def wording_problems(name: str, text: str) -> list[str]:
    out = []
    for n, line in enumerate(text.splitlines(), start=1):
        for m in INTERNAL_ID.finditer(line):
            out.append(f"{name}:{n}: {m.group()} is an internal id; say it in plain words")
        for p in PENDING_RUN_PREFIXES:
            for m in re.finditer(rf"\b{re.escape(p)}\d{{8}}T", line):
                out.append(f"{name}:{n}: {m.group()}: that run is pending; the kit must not assume its outcome")
        for m in NOT_IN_A_PUBLIC_REPO.finditer(line):
            out.append(f"{name}:{n}: {m.group()!r}: no employer or job context in this repo")
    return out


# ---------- the repo's kit ----------

def kit_files(root: Path = ROOT) -> list[Path]:
    files = [root / p for p in KIT_DOCS]
    for d in KIT_DIRS:
        files += sorted((root / d).rglob("*.md"))
    return files


def tracked_files(root: Path = ROOT) -> set[str] | None:
    try:
        p = subprocess.run(["git", "ls-files", "-z"], cwd=root, capture_output=True, text=True, check=False)
    except OSError:
        return None
    return set(filter(None, p.stdout.split("\0"))) if p.returncode == 0 else None


def check(root: Path = ROOT, tracked: set[str] | None = None) -> list[str]:
    out = []
    files = kit_files(root)
    out += [f"missing {f.relative_to(root)}" for f in files if not f.is_file()]
    texts = {f.relative_to(root).as_posix(): f.read_text(encoding="utf-8") for f in files if f.is_file()}
    try:
        reg = load_registry(root / FACTS)
    except (OSError, ValueError) as exc:
        out.append(f"{FACTS}: {exc}")
    else:
        out += registry_problems(reg, root / RAW)
        out += number_problems(texts, reg)
    for f in files:
        if f.is_file():
            out += link_problems(f, root, tracked)
    for name, text in texts.items():
        out += wording_problems(name, text)
    out += compose_problems(root / COMPOSE)
    return out


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if args != ["check"]:
        print(__doc__)
        return 2
    problems = check(ROOT, tracked_files(ROOT))
    for p in problems:
        print(p)
    print("kit check:", "OK" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
