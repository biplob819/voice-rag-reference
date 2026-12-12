"""import os
from pathlib import Path
ROOT = Path.cwd()
env = dict(os.environ, HF_HUB_OFFLINE="1", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", DEVELOPER_DIR="/Library/Developer/CommandLineTools")
CMD = ["uv", "run", "pytest", "-q", "-x", "-c", "pyproject.toml", "-o", "addopts=", "tests/test_n51_kit.py"]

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
      ("compose bad yaml", *append("docker-compose.yml", "  bad: [\n")),
      ("compose literal key", *sub("docker-compose.yml", "${HF_TOKEN:-}", "hf_literal")),
      ("untraced number", *append("docs/reference-architecture.md", "\nVoice-to-voice p50 was 4,900 ms.\n")),
      ("n32 run id", *append("docs/reference-architecture.md", "\nSee run n32-20261213T000000Z.\n")),
      ("missing link", *append("docs/reference-architecture.md", "\n[x](../MISSING.md)\n")),
      ("bad anchor", *sub("docs/deployment-guide.md", "#licences", "#licence")),
      ("http link", *append("docs/workshop/README.md", "\n[x](http://example.org)\n")),
      ("internal id", *append("docs/workshop/README.md", "\nAs D-3 says.\n")),
      ("job context", *append("docs/workshop/README.md", "\nAn interview prep.\n")),
      ("wrong fact", *sub("docs/kit-facts.json", '"facts": []', '"facts": [{"id": "x", "run": "n21-20261210T190959Z", "file": "n21-20261210T190959Z-wer-heysquad.json", "path": ["wer"], "value": 0.05, "scale": 100, "shown": "5.00%", "context": "word error rate"}]')),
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
M += [("pending off", *sub(K, 'PENDING_RUN_PREFIXES = ("n32-",)', 'PENDING_RUN_PREFIXES = ("n99-",)')),
      ("hosted off", *sub(K, 'and "hosted" in', 'and "nohosted" in')),
      ("landing status off", *sub(K, "if status not in LANDED_STATUSES:", "if False:")),
      ("partial flag off", *sub(K, 'elif status != "complete" and fact.get("landing") != status:', "elif False:")),
      ("own-run file off", *sub(K, 'if not f.startswith(run + "-"):', "if False:")),
      ("outside raw off", *sub(K, "if raw.resolve() not in p.parents:", "if False:")),
      ("value compare off", *sub(K, 'or got != fact["value"]:', "or False:")),
      ("rounding off", *sub(K, "if scaled.quantize(q, rounding=ROUND_HALF_UP) != _value(shown[0]):", "if False:")),
      ("context off", *sub(K, 'and str(f.get("context", "")).lower() in low):', "):")),
      ("shown-in-line off", *sub(K, 'and f["shown"] in line', "")),
      ("unused fact off", *sub(K, "        if i not in used_facts:", "        if False:")),
      ("stale allow off", *sub(K, "        if i not in used_allow:", "        if False:")),
      ("allow file off", *sub(K, 'if (a.get("file") == name and', "if (")),
      ("reason off", *sub(K, "< MIN_REASON:", "< 0:")),
      ("dup id off", *sub(K, "if ids.count(i) > 1", "if False")),
      ("tracked off", *sub(K, "if tracked is not None and dest.is_file() and dest_rel not in tracked:", "if False:")),
      ("anchor off", *sub(K, 'if anchor and dest.suffix == ".md" and', "if False and")),
      ("https only off", *sub(K, 'if re.match(r"^[a-z][a-z0-9+.-]*:", target, re.IGNORECASE):', "if False:")),
      ("outside repo off", *sub(K, "if root.resolve() not in [dest, *dest.parents]:", "if False:")),
      ("exists off", *sub(K, "if not dest.exists():", "if False:")),
      ("digit tag off", *sub(K, 'if not re.search(r"\\d", tag):', "if False:")),
      ("digest form off", *sub(K, 'return None if re.fullmatch(r"sha256:[0-9a-f]{64}", digest) else', "return None if True else")),
      ("variable image off", *sub(K, 'if "$" in ref:', "if False:")),
      ("dockerfile FROM off", *sub(K, "                for ref in refs:", "                for ref in []:")),
      ("no FROM off", *sub(K, "                if not refs:", "                if False:")),
      ("services off", *sub(K, 'if not isinstance(doc, dict) or not isinstance(doc.get("services"), dict) or not doc["services"]:', "if not isinstance(doc, dict):")),
      ("fence strip off", *sub(K, "    body = _FENCE.sub(\"\", md)\n", "    body = md\n")),
      ]
for i, pat in enumerate(["https?://", "\\]\\(", "\\b\\d{4}-\\d{2}-\\d{2}", "\\b\\d{1,2}:\\d{2}"]):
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
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
env = dict(os.environ, HF_HUB_OFFLINE="1", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
CMD = ["uv", "run", "pytest", "-q", "-x", "-c", "pyproject.toml", "-o", "addopts=", "tests/test_n51_kit.py"]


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
      ("compose bad yaml", *append("docker-compose.yml", "  bad: [\n")),
      ("compose literal key", *sub("docker-compose.yml", "${HF_TOKEN:-}", "hf_literal")),
      ("untraced number", *append("docs/reference-architecture.md", "\nVoice-to-voice p50 was 4,900 ms.\n")),
      ("n32 run id", *append("docs/reference-architecture.md", "\nSee run n32-20261213T000000Z.\n")),
      ("missing link", *append("docs/reference-architecture.md", "\n[x](../MISSING.md)\n")),
      ("bad anchor", *sub("docs/deployment-guide.md", "#licences", "#licence")),
      ("http link", *append("docs/workshop/README.md", "\n[x](http://example.org)\n")),
      ("internal id", *append("docs/workshop/README.md", "\nAs D-3 says.\n")),
      ("job context", *append("docs/workshop/README.md", "\nAn interview prep.\n")),
      ("wrong fact", *sub("docs/kit-facts.json", '"facts": []', '"facts": [{"id": "x", "run": "n21-20261210T190959Z", "file": "n21-20261210T190959Z-wer-heysquad.json", "path": ["wer"], "value": 0.05, "scale": 100, "shown": "5.00%", "context": "word error rate"}]')),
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
M += [("pending off", *sub(K, 'PENDING_RUN_PREFIXES = ("n32-",)', 'PENDING_RUN_PREFIXES = ("n99-",)')),
      ("hosted off", *sub(K, 'and "hosted" in', 'and "nohosted" in')),
      ("landing status off", *sub(K, "if status not in LANDED_STATUSES:", "if False:")),
      ("partial flag off", *sub(K, 'elif status != "complete" and fact.get("landing") != status:', "elif False:")),
      ("own-run file off", *sub(K, 'if not f.startswith(run + "-"):', "if False:")),
      ("outside raw off", *sub(K, "if raw.resolve() not in p.parents:", "if False:")),
      ("value compare off", *sub(K, 'or got != fact["value"]:', "or False:")),
      ("rounding off", *sub(K, "if scaled.quantize(q, rounding=ROUND_HALF_UP) != _value(shown[0]):", "if False:")),
      ("context off", *sub(K, 'and str(f.get("context", "")).lower() in low):', "):")),
      ("shown-in-line off", *sub(K, 'and f["shown"] in line', "")),
      ("unused fact off", *sub(K, "        if i not in used_facts:", "        if False:")),
      ("stale allow off", *sub(K, "        if i not in used_allow:", "        if False:")),
      ("allow file off", *sub(K, 'if (a.get("file") == name and', "if (")),
      ("reason off", *sub(K, "< MIN_REASON:", "< 0:")),
      ("dup id off", *sub(K, "if ids.count(i) > 1", "if False")),
      ("tracked off", *sub(K, "if tracked is not None and dest.is_file() and dest_rel not in tracked:", "if False:")),
      ("anchor off", *sub(K, 'if anchor and dest.suffix == ".md" and', "if False and")),
      ("https only off", *sub(K, 'if re.match(r"^[a-z][a-z0-9+.-]*:", target, re.IGNORECASE):', "if False:")),
      ("outside repo off", *sub(K, "if root.resolve() not in [dest, *dest.parents]:", "if False:")),
      ("exists off", *sub(K, "if not dest.exists():", "if False:")),
      ("digit tag off", *sub(K, 'if not re.search(r"\\d", tag):', "if False:")),
      ("digest form off", *sub(K, 'return None if re.fullmatch(r"sha256:[0-9a-f]{64}", digest) else', "return None if True else")),
      ("variable image off", *sub(K, 'if "$" in ref:', "if False:")),
      ("dockerfile FROM off", *sub(K, "                for ref in refs:", "                for ref in []:")),
      ("no FROM off", *sub(K, "                if not refs:", "                if False:")),
      ("services off", *sub(K, 'if not isinstance(doc, dict) or not isinstance(doc.get("services"), dict) or not doc["services"]:', "if not isinstance(doc, dict):")),
      ("fence strip off", *sub(K, "    body = _FENCE.sub(\"\", md)\n", "    body = md\n")),
      ]
for i, pat in enumerate(["https?://", "\\]\\(", "\\b\\d{4}-\\d{2}-\\d{2}", "\\b\\d{1,2}:\\d{2}"]):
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
