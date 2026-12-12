"""N5.1: the single-break mutation pass over the kit checks (L-2, L-11).

Each mutation breaks one thing (a kit file, the compose file, the fact registry, the OD list, or one key of one refusal
set in vrag.kit), runs the N5.1 tests (the kit checks and the kit content), and restores the file from the git index. Every mutation must be caught.

Run it from the repo root on a tree whose files it touches are committed or staged, with nothing else editing them:

    python3 tools/n51_mutations.py
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
env = dict(os.environ, HF_HUB_OFFLINE="1", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
CMD = ["uv", "run", "pytest", "-q", "-x", "-c", "pyproject.toml", "-o", "addopts=", "tests/test_n51_kit.py",
       "tests/test_n51_content.py"]


def sub(path, old, new):
    def f():
        p = ROOT / path; s = p.read_text()
        assert old in s, (path, old)
        p.write_text(s.replace(old, new, 1))
    return path, f

def append(path, text):
    def f():
        p = ROOT / path; p.write_text(p.read_text() + text)
    return path, f

K = "src/vrag/kit.py"
M = []
# repo-level breaks
M += [("compose latest", *sub("docker-compose.yml", "vllm/vllm-openai:v0.34.0", "vllm/vllm-openai:latest")),
      ("compose no tag", *sub("docker-compose.yml", "vllm/vllm-openai:v0.34.0", "vllm/vllm-openai")),
      ("compose digest dropped", *sub("docker-compose.yml", "@sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1", "")),
      ("dockerfile base unpinned", *sub("Dockerfile", "python:3.11.18-slim-bookworm@sha256:", "python:latest@sha256:")),
      ("cells: first run and re-run swapped", *sub("docs/reference-architecture.md",
                                                   "| Shorter answers | 4,422 | 398 | 4,441 | 472 |",
                                                   "| Shorter answers | 4,441 | 472 | 4,422 | 398 |")),
      ("cells: counts swapped in a cell", *sub("docs/reference-architecture.md", "2,237 ms; 70 correct, 62 grounded-correct",
                                               "2,237 ms; 62 correct, 70 grounded-correct")),
      ("prose: laptop runs the measured stack", *sub("docs/deployment-guide.md",
                                                     "- **`laptop`** runs on any CPU with stand-in models.",
                                                     "- **`laptop`** runs the measured stack on any CPU.")),
      ("prose: both runs passed", *sub("docs/reference-architecture.md",
                                       "The first run failed its quality check and the re-run passed: see the next section.",
                                       "Both runs passed: see the next section.")),
      ("prose: an added verdict", *append("docs/workshop/exercises.md", "\nBoth runs passed.\n")),
      ("hosted run label off", *sub(K, "    if any(\"hosted\" in label for label in labels):", "    if False:")),
      ("column check off", *sub(K, "    if column is not None and column not in (entry.get(\"columns\") or []):",
                                "    if False:")),
      ("neighbour check off", *sub(K, "    if crowded and not (before or after):", "    if False:")),
      ("compose bad yaml", *append("docker-compose.yml", "  bad: [\n")),
      ("compose literal key", *sub("docker-compose.yml", "${HF_TOKEN:-}", "hf_literal")),
      ("untraced number", *append("docs/reference-architecture.md", "\nVoice-to-voice p50 was 4,900 ms.\n")),
      ("missing link", *append("docs/reference-architecture.md", "\n[x](../MISSING.md)\n")),
      ("bad anchor", *sub("docs/deployment-guide.md", "#licences", "#licence")),
      ("http link", *append("docs/workshop/README.md", "\n[x](http://example.org)\n")),
      ("internal id", *append("docs/workshop/README.md", "\nAs D-3 says.\n")),
      ("job context", *append("docs/workshop/README.md", "\nAn interview prep.\n")),
      ("wrong fact", *sub("docs/kit-facts.json", '"value": 4878.058', '"value": 4878.0')),
      ("OD has D-id", *sub("specs/N5.1-reference-kit/RUN-STATE.md", "Every workshop attendee can start something", "Every workshop attendee (D-2) can start something")),
      ("OD has path", *sub("specs/N5.1-reference-kit/RUN-STATE.md", "Every workshop attendee can start something", "Every workshop attendee can start docs/x.md")),
      ("OD not recommended", *sub("specs/N5.1-reference-kit/RUN-STATE.md", "**A (recommended): two profiles", "**A: two profiles")),
      ("OD no trade-off", *sub("specs/N5.1-reference-kit/RUN-STATE.md", "Trade-off: the simplest option and fully offline", "And: the simplest option and fully offline")),
      ("OD five options", *sub("specs/N5.1-reference-kit/RUN-STATE.md", "**OD-2. ", "- **E: more.** Trade-off: x.\n\n**OD-2. ")),
      ("OD numbering", *sub("specs/N5.1-reference-kit/RUN-STATE.md", "**OD-3. ", "**OD-4. ")),
      ]
# code single-key mutations
for k in ['"cache/hosted", ', '"results/cache", ', '"data/corpus", ', ', ".env"']:
    M.append((f"NEVER_LINKED drop {k}", *sub(K, 'NEVER_LINKED = ("cache/hosted", "results/cache", "data/corpus", ".env")',
              'NEVER_LINKED = (' + '"cache/hosted", "results/cache", "data/corpus", ".env"'.replace(k, "", 1) + ')')))
for alt in ["KEY|", "|TOKEN", "|SECRET", "|PASSWORD", "|PASSWD"]:
    M.append((f"secret drop {alt}", *sub(K, "(KEY|TOKEN|SECRET|PASSWORD|PASSWD)", "(KEY|TOKEN|SECRET|PASSWORD|PASSWD)".replace(alt, "", 1))))
for old, new in [("[DL]-", "[L]-"), ("[DL]-", "[D]-"), ("|OD-\\d+", ""), ("|VR-\\d{2}", ""), ("|HAR-\\d{2}", ""), ("[NW]\\d", "[N]\\d"), ("[NW]\\d", "[W]\\d")]:
    M.append((f"id {old}->{new}", *sub(K, old, new)))
for w in ["employer|", "|job application", "|job hunt", "|interview", "|recruiter", "|hiring manager"]:
    M.append((f"job drop {w}", *sub(K, "employer|job application|job hunt|interview|recruiter|hiring manager", "employer|job application|job hunt|interview|recruiter|hiring manager".replace(w, "", 1) if w != "employer|" else "job application|job hunt|interview|recruiter|hiring manager")))
M += [("pending off", *sub(K, "if run.startswith(PENDING_RUN_PREFIXES):", "if False:")),
      ("pending wording off", *sub(K, '            for m in re.finditer(rf"\\b{re.escape(p)}\\d{{8}}T", line):',
                                   "            for m in []:")),
      ("hosted off", *sub(K, 'and "hosted" in', 'and "nohosted" in')),
      ("landing status off", *sub(K, "if status not in LANDED_STATUSES:", "if False:")),
      ("partial flag off", *sub(K, 'if status != "complete" and fact.get("landing") != status:', "if False:")),
      ("own-run file off", *sub(K, 'if not f.startswith(run + "-"):', "if False:")),
      ("outside raw off", *sub(K, "if raw.resolve() not in p.parents:", "if False:")),
      ("value compare off", *sub(K, 'or got != fact["value"]:', "or False:")),
      ("rounding off", *sub(K, "if scaled.quantize(q, rounding=ROUND_HALF_UP) != _value(shown[0]):", "if False:")),
      ("context off", *sub(K, 'if str(entry.get("context", "")).lower() not in low:', "if False:")),
      ("shown-in-line off", *sub(K, " or line[pos:pos + len(shown)] != shown:", ":")),
      ("unused fact off", *sub(K, "        if i not in used_facts:", "        if False:")),
      ("stale allow off", *sub(K, "        if i not in used_allow:", "        if False:")),
      ("allow file off", *sub(K, 'if a.get("file") == name and _matches(', "if _matches(")),
      ("reason off", *sub(K, "< MIN_REASON:", "< 0:")),
      ("dup id off", *sub(K, "if ids.count(i) > 1", "if False")),
      ("tracked off", *sub(K, "if tracked is not None and dest.is_file() and dest_rel not in tracked:", "if False:")),
      ("anchor off", *sub(K, 'if anchor and dest.suffix == ".md" and', "if False and")),
      ("https only off", *sub(K, 'if re.match(r"^[a-z][a-z0-9+.-]*:", target, re.IGNORECASE):', "if False:")),
      ("outside repo off", *sub(K, "if root.resolve() not in [dest, *dest.parents]:", "if False:")),
      ("exists off", *sub(K, "if not dest.exists():", "if False:")),
      ("digit tag off", *sub(K, 'if not re.search(r"\\d", tag):', "if False:")),
      ("digest form off", *sub(K, 'if at and not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):', "if False:")),
      ("tagless digest off", *sub(K, 'return None if at else f"{ref}: no tag, so it means latest"', "return None")),
      ("variable image off", *sub(K, 'if "$" in ref:', "if False:")),
      ("dockerfile FROM off", *sub(K, "                for ref in refs:", "                for ref in []:")),
      ("no FROM off", *sub(K, "                if not refs:", "                if False:")),
      ("services off", *sub(K, 'if not isinstance(doc, dict) or not isinstance(doc.get("services"), dict) or not doc["services"]:', "if not isinstance(doc, dict):")),
      ("fence strip off", *sub(K, "    body = _FENCE.sub(\"\", md)\n", "    body = md\n")),
      ]
for i, pat in enumerate(["https?://", "\\]\\(", "\\b\\d{4}-\\d{2}-\\d{2}", "\\b\\d{1,2}:\\d{2}", "^\\s*\\d+\\."]):
    lines = [l for l in (ROOT / K).read_text().splitlines() if l.startswith("    re.compile(r\"") and pat in l]
    assert len(lines) == 1, pat
    M.append((f"NOT_NUMBERS drop {pat}", *sub(K, lines[0] + "\n", "")))

survived = []
for name, path, apply in M:
    apply()
    r = subprocess.run(CMD, check=False, cwd=ROOT, env=env, capture_output=True, text=True)
    subprocess.run(["git", "checkout", "--", path], cwd=ROOT, env=env, check=True)
    caught = r.returncode != 0
    print(("caught  " if caught else "SURVIVED"), name)
    if not caught:
        survived.append(name)
print(f"{len(M) - len(survived)} of {len(M)} caught")
sys.exit(1 if survived else 0)
