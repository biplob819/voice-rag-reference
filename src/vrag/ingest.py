"""Chunk Kubernetes docs markdown by heading (D-6).

Each chunk keeps its source path (relative to content/en/docs), its heading path and the Hugo anchor of
its section, so a citation resolves to https://kubernetes.io/docs/<page>/#<anchor>.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from vrag.corpus import SECTIONS, select_docs

DOCS_URL = "https://kubernetes.io/docs/"
MAX_CHARS = 1500

FRONT_MATTER = re.compile(r"\A---[ \t]*\n(.*?)\n---[ \t]*\n", re.DOTALL)
COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
# {{% heading "whatsnext" %}} and friends: English text from kubernetes/website i18n/en/en.toml at the pin.
HEADING_TEXT = {"whatsnext": "What's next", "prerequisites": "Before you begin", "objectives": "Objectives",
                "cleanup": "Cleaning up", "seealso": "See Also"}
HEADING_SHORTCODE = re.compile(r'\{\{%\s*heading\s+"(\w+)"\s*%\}\}')
TOOLTIP = re.compile(r"\{\{<\s*glossary_tooltip\b(.*?)>\}\}", re.DOTALL)
SHORTCODE = re.compile(r"\{\{[<%].*?[%>]\}\}", re.DOTALL)
HTML_ANCHOR = re.compile(r"<a\s+id=\"[^\"]*\"\s*>\s*</a>")
LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*(?:\{#([A-Za-z0-9_-]+)\})?\s*$")
FENCE = re.compile(r"^\s*(```|~~~)")


@dataclass(frozen=True)
class Chunk:
    id: str
    source_path: str
    title: str
    heading_path: tuple[str, ...]
    anchor: str
    part: int
    text: str

    @property
    def url(self) -> str:
        page = self.source_path.removesuffix(".md").removesuffix("_index").rstrip("/")
        base = f"{DOCS_URL}{page}/" if page else DOCS_URL
        return f"{base}#{self.anchor}" if self.anchor else base

    @property
    def display_text(self) -> str:
        """What the LLM sees and what the citation check compares against: heading line + body."""
        return " > ".join([self.title, *self.heading_path]) + "\n" + self.text


def anchorize(text: str) -> str:
    """Hugo (goldmark 'github') heading id: lowercase, punctuation dropped except - and _, spaces to -."""
    t = re.sub(r"[`*]", "", text.strip().lower())
    t = re.sub(r"[^\w\- ]", "", t)
    return t.replace(" ", "-")


def _tooltip_text(match: re.Match) -> str:
    attrs = dict(re.findall(r'(\w+)="([^"]*)"', match.group(1)))
    return attrs.get("text") or attrs.get("term_id", "")


def clean_markdown(text: str) -> str:
    """Drop comments and Hugo shortcodes (glossary tooltips keep their text) and turn links into their text."""
    text = COMMENT.sub("", text)
    text = HEADING_SHORTCODE.sub(lambda m: HEADING_TEXT.get(m.group(1), m.group(1)), text)
    text = TOOLTIP.sub(_tooltip_text, text)
    text = SHORTCODE.sub("", text)
    text = HTML_ANCHOR.sub("", text)
    return LINK.sub(r"\1", text)


def _front_matter(text: str) -> tuple[str, str]:
    m = FRONT_MATTER.match(text)
    if not m:
        return "", text
    title = ""
    for line in m.group(1).splitlines():
        if line.startswith("title:"):
            title = line.split(":", 1)[1].strip().strip("\"'")
    return title, text[m.end():]


def _split_parts(text: str, max_chars: int) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n[ \t]*\n", text) if p.strip()]
    pieces: list[str] = []
    for para in paragraphs:
        if len(para) <= max_chars:
            pieces.append(para)
            continue
        line = ""
        for word in para.split():
            while len(word) > max_chars:  # a single unbroken token longer than a chunk
                if line:
                    pieces.append(line)
                    line = ""
                pieces.append(word[:max_chars])
                word = word[max_chars:]
            if line and len(line) + 1 + len(word) > max_chars:
                pieces.append(line)
                line = word
            else:
                line = f"{line} {word}" if line else word
        if line:
            pieces.append(line)
    parts: list[str] = []
    for piece in pieces:
        if parts and len(parts[-1]) + 2 + len(piece) <= max_chars:
            parts[-1] = f"{parts[-1]}\n\n{piece}"
        else:
            parts.append(piece)
    return parts


def chunk_markdown(source_path: str, text: str, max_chars: int = MAX_CHARS) -> list[Chunk]:
    title, body = _front_matter(text)
    body = clean_markdown(body)
    sections: list[tuple[tuple[str, ...], str, list[str]]] = [((), "", [])]
    stack: list[tuple[int, str]] = []
    seen: dict[str, int] = {}
    in_fence = False
    for line in body.splitlines():
        if FENCE.match(line):
            in_fence = not in_fence
        m = None if in_fence else HEADING.match(line)
        if not m:
            sections[-1][2].append(line)
            continue
        level, heading, custom = len(m.group(1)), m.group(2).strip(), m.group(3)
        base = custom or anchorize(heading) or "section"
        n = seen.get(base, 0)
        seen[base] = n + 1
        anchor = base if n == 0 else f"{base}-{n}"
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, heading))
        sections.append((tuple(h for _, h in stack), anchor, []))
    chunks: list[Chunk] = []
    for heading_path, anchor, lines in sections:
        section_text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
        if not section_text:
            continue
        for part, piece in enumerate(_split_parts(section_text, max_chars)):
            cid = f"{source_path}#{anchor}" + (f"~{part}" if part else "")
            chunks.append(Chunk(cid, source_path, title, heading_path, anchor, part, piece))
    return chunks


def chunk_corpus(docs_root: Path, sections: tuple[str, ...] = SECTIONS, max_chars: int = MAX_CHARS) -> list[Chunk]:
    docs_root = Path(docs_root)
    chunks: list[Chunk] = []
    for rel in select_docs(docs_root, sections):
        chunks.extend(chunk_markdown(rel, (docs_root / rel).read_text(encoding="utf-8"), max_chars))
    return chunks
