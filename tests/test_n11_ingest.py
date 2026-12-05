"""N1.1 chunking: chunks keep source path, heading path and Hugo anchors; output is deterministic."""
from pathlib import Path

from vrag.corpus import select_docs
from vrag.ingest import anchorize, chunk_corpus, chunk_markdown

FIXTURE = Path(__file__).parent / "fixtures" / "k8s_docs"


def _by_heading(chunks, heading):
    return [c for c in chunks if c.heading_path and c.heading_path[-1] == heading]


def test_anchorize_matches_hugo_style():
    assert anchorize("Control Plane Components") == "control-plane-components"
    assert anchorize("`kubectl` and you") == "kubectl-and-you"
    assert anchorize("What's next?") == "whats-next"
    assert anchorize("Type: NodePort (default)") == "type-nodeport-default"
    assert anchorize("snake_case stays") == "snake_case-stays"


def test_chunks_keep_path_heading_anchor_and_url():
    chunks = chunk_corpus(FIXTURE)
    [restart] = _by_heading(chunks, "Restart policy")
    assert restart.source_path == "concepts/workloads/pods/pod-basics.md"
    assert restart.title == "Pod Basics"
    assert restart.heading_path == ("Restart policy",)
    assert restart.anchor == "restart-policy-field"  # the custom {#id} wins over the slug
    assert restart.id == "concepts/workloads/pods/pod-basics.md#restart-policy-field"
    assert restart.url == "https://kubernetes.io/docs/concepts/workloads/pods/pod-basics/#restart-policy-field"
    assert "default restart policy is Always" in restart.text
    assert restart.display_text.startswith("Pod Basics > Restart policy\n")
    [intro] = [c for c in chunks if c.source_path == "concepts/_index.md"]
    assert intro.anchor == "" and intro.url == "https://kubernetes.io/docs/concepts/"
    [nodeport] = _by_heading(chunks, "NodePort")
    assert nodeport.anchor == "type-nodeport"


def test_hugo_heading_shortcodes_become_their_english_headings():
    chunks = [c for c in chunk_corpus(FIXTURE) if c.source_path.endswith("service-types.md")]
    [nxt] = _by_heading(chunks, "What's next")
    assert nxt.anchor == "whats-next" and "fixture Ingress" in nxt.text
    [empty] = [c for c in chunks if "heading is empty" in c.text]
    assert empty.anchor == "section", "an empty heading must not reuse the page-intro id"


def test_duplicate_headings_get_suffixes():
    chunks = [c for c in chunk_corpus(FIXTURE) if c.source_path.endswith("pod-basics.md")]
    assert [c.anchor for c in _by_heading(chunks, "Examples")] == ["examples", "examples-1"]
    assert _by_heading(chunks, "What's next?")[0].anchor == "whats-next"


def test_heading_inside_code_fence_does_not_split():
    chunks = chunk_corpus(FIXTURE)
    [term] = _by_heading(chunks, "Termination")
    assert "# this line is a comment inside a code block" in term.text
    assert not _by_heading(chunks, "this line is a comment inside a code block, not a heading")


def test_shortcodes_front_matter_comments_and_links_are_cleaned():
    chunks = chunk_corpus(FIXTURE)
    text = "\n".join(c.text for c in chunks)
    assert "{{" not in text and "}}" not in text
    assert "reviewers" not in text and "content_type" not in text
    assert "<!--" not in text
    assert "](" not in text, "markdown links become their text"
    [intro] = [c for c in chunks if c.source_path.endswith("pod-basics.md") and c.anchor == ""]
    assert "Pods are the smallest deployable units" in intro.text  # glossary_tooltip keeps its text
    [term] = _by_heading(chunks, "Termination")
    assert "Read Pod termination for the details." in term.text


def test_chunking_is_deterministic_and_ids_unique():
    a, b = chunk_corpus(FIXTURE), chunk_corpus(FIXTURE)
    assert a == b
    ids = [c.id for c in a]
    assert len(ids) == len(set(ids))
    assert all(c.text.strip() for c in a), "no empty chunks"


def test_long_section_is_split_into_numbered_parts_within_max_chars():
    text = (FIXTURE / "tasks/configure-pod-container/configure-probes.md").read_text()
    chunks = chunk_markdown("tasks/configure-pod-container/configure-probes.md", text, max_chars=220)
    parts = _by_heading(chunks, "Long section")
    assert len(parts) == 3
    assert [p.part for p in parts] == [0, 1, 2]
    assert [p.id.rsplit("#", 1)[1] for p in parts] == ["long-section", "long-section~1", "long-section~2"]
    assert all(len(p.text) <= 220 for p in chunks)
    hard = chunk_markdown("concepts/x.md", "---\ntitle: X\n---\n\n## Big\n\n" + "word " * 200, max_chars=100)
    assert len(hard) > 1 and all(len(c.text) <= 100 for c in hard)


def test_select_docs_keeps_english_markdown_in_the_three_sections():
    docs = select_docs(FIXTURE)
    assert docs == sorted(docs)
    assert "concepts/_index.md" in docs
    assert "tutorials/hello-cluster.md" in docs
    assert not any(d.startswith("reference/") for d in docs)
    assert not any(not d.endswith(".md") for d in docs)
    assert {c.source_path for c in chunk_corpus(FIXTURE)} == set(docs)
