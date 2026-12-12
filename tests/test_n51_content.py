"""N5.1 (VR-05): the kit's content follows the owner's answers (D-37) and says only what the landed runs say.

Each claim the kit makes is checked against the record it rests on (L-10, L-17): the results table against each run's
own prereg or verdict file, the compose file against the measured run's session record and pip freeze, the licence
table against the data card's cells.
"""
import json
import re
from pathlib import Path

import pytest
import yaml

from vrag import kit

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
ARCH = ROOT / "docs" / "reference-architecture.md"
GUIDE = ROOT / "docs" / "deployment-guide.md"
WORKSHOP = ROOT / "docs" / "workshop"
DECK = WORKSHOP / "deck.md"
EXERCISES = WORKSHOP / "exercises.md"
PREWORK = WORKSHOP / "pre-work.md"
COMPOSE = ROOT / "docker-compose.yml"
DOCKERFILE = ROOT / "Dockerfile"
LOCK = "notebooks/kaggle/venv-n21-cuda13.txt"
N21 = "n21-20261210T190959Z"
MARP_CLI = "@marp-team/marp-cli@4.5.1"
VLLM_IMAGE = "vllm/vllm-openai:v0.34.0@sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1"
PINNED = re.compile(r"^[\w./-]+(?::\d+)?/?[\w./-]*:[\w.-]*\d[\w.-]*@sha256:[0-9a-f]{64}$")


def _load(name):
    return json.loads((RAW / name).read_text())


def _section(path: Path, heading: str) -> str:
    text = path.read_text()
    m = re.search(rf"^## {re.escape(heading)}\n(.*?)(?=^## |\Z)", text, re.MULTILINE | re.DOTALL)
    assert m, f"{path.name} has no section '## {heading}'"
    return m.group(1)


def _rows(text: str) -> list[list[str]]:
    out = []
    for line in text.splitlines():
        if line.startswith("|") and not re.match(r"^\|\s*:?-{3,}", line):
            out.append([c.strip().strip("*").strip() for c in line.strip().strip("|").split("|")])
    return out


# ---------- the answers are recorded ----------

def test_the_owners_answer_is_recorded_word_for_word():
    text = (ROOT / "docs" / "decisions.md").read_text()
    m = re.search(r"^## D-(\d+): N5\.1 readings.*?(?=^## |\Z)", text, re.MULTILINE | re.DOTALL)
    assert m, "no N5.1 readings decision"
    assert 'Owner\'s answer, word for word:** "Accept all 9 (Recommended)"' in m.group(0)


# ---------- the results table (OD-7) ----------

# Each published verdict, read from the run's own record: (row label, run, published pass).
def _published():
    n11 = _load("n11-20261209T131404Z-prereg.json")
    n21 = _load(f"{N21}-prereg.json")
    return [
        ("Answer correctness, text", "n11-20261209T131404Z", n11["baseline"]["answer_correctness_pass"]),
        ("Grounded-correct, text", "n11-20261209T131404Z", n11["baseline"]["grounded_correct_pass"]),
        ("Voice-to-voice median", N21, n21["latency"]["pass"]),
        ("Word error rate", N21, n21["wer"]["pass"]),
        ("Speed changes, all five together", "n31-20261212T000812Z",
         _load("n31-20261212T000812Z-verdict.json")["overall"]["pass"]),
        ("Agent step, first design", "n41-20261211T090649Z", _load("n41-20261211T090649Z-verdict.json")["pass"]),
        ("Agent step, redesign", "n42-20261211T154853Z", _load("n42-20261211T154853Z-verdict.json")["pass"]),
        ("Speed changes re-run on identical audio", "n32-20261212T112024Z",
         _load("n32-20261212T112024Z-verdict.json")["overall"]["pass"]),
    ]


def _result_rows(text: str) -> dict[str, tuple[str, str]]:
    rows = {}
    for cells in _rows(text):
        runs = [c for c in cells if kit.RUN_RE.match(c)]
        if runs:
            rows[cells[0]] = (cells[3], runs[0])
    return rows


@pytest.mark.parametrize("path", [ARCH, DECK], ids=["architecture", "deck"])
def test_every_result_row_shows_the_published_verdict(path):
    rows = _result_rows(path.read_text())
    expected = {label: (("PASS" if ok else "FAIL"), run) for label, run, ok in _published()}
    assert rows == expected


@pytest.mark.parametrize("path", [ARCH, DECK], ids=["architecture", "deck"])
def test_the_same_audio_rerun_shows_its_published_result_once_landed(path):
    """Until it landed the kit marked it in progress (OD-7); once landed, nothing about it may still say so."""
    landed = any(RAW.glob("n32-*-landing.json"))
    lines = [ln for ln in path.read_text().splitlines() if "identical audio" in ln]
    assert lines
    assert any("in progress" in ln.lower() for ln in lines) is not landed


def test_every_runs_seeded_repeat_agreed_as_the_kit_says():
    """The kit says each run's seeded repeat agreed exactly; every run's record must say so."""
    assert all(v["diff"] == 0 for v in _load("n11-20261209T131404Z-prereg.json")["rerun"].values())
    assert all(v["diff"] == 0 for v in _load(f"{N21}-prereg.json")["rerun"].values())
    assert all(d == 0 for d in _load("n31-20261212T000812Z-verdict.json")["configs"]["combined"]["rerun"]["diffs"]
               .values())
    assert all(d == 0 for d in _load("n32-20261212T112024Z-verdict.json")["configs"]["combined"]["rerun"]["diffs"]
               .values())
    for run in ("n41-20261211T090649Z", "n42-20261211T154853Z"):
        assert all(m["diff"] == 0 for m in _load(f"{run}-verdict.json")["rerun"]["metrics"].values())
    assert "agreed exactly" in ARCH.read_text()


# ---------- the prose says what the records say ----------

def _sentences(text: str):
    text = re.sub(r"^(```|~~~).*?^\1", "", text, flags=re.MULTILINE | re.DOTALL)
    for para in re.split(r"\n\s*\n", text):
        if para.lstrip().startswith("|"):
            continue
        for part in re.split(r"\n(?=\s*(?:[-*] |\d+\. |#))", para):
            joined = " ".join(ln.strip() for ln in part.splitlines())
            yield from (x.strip() for x in re.split(r"(?<=[.!?:])\s+(?=[A-Z*`\[#])", joined) if x.strip())


def _verdicts():
    n31 = _load("n31-20261212T000812Z-verdict.json")
    return {"n31": n31["overall"]["pass"], "n31-guard": n31["configs"]["combined"]["guard"]["pass"],
            "n31-baseline-guard": n31["configs"]["baseline"]["guard"]["pass"],
            "n32": _load("n32-20261212T112024Z-verdict.json")["overall"]["pass"],
            "n41": _load("n41-20261211T090649Z-verdict.json")["pass"],
            "n42": _load("n42-20261211T154853Z-verdict.json")["pass"]}


# Every sentence that gives a run, a step or a baseline a verdict, with the verdicts it claims.
VERDICT_CLAIMS = {
    "The first run failed its quality check and the re-run passed": {"n31": False, "n32": True},
    "the first run failed and the re-run passed": {"n31": False, "n32": True},
    "Why the first speed run failed its quality check": {"n31-guard": False},
    "so even the unchanged baseline failed it": {"n31-baseline-guard": False},
    "so even the unchanged baseline failed.": {"n31-baseline-guard": False},
    "Even the unchanged baseline failed the check": {"n31-baseline-guard": False},
    "The re-run on identical audio, judged against a baseline in the same session, passed": {"n32": True},
    "2,312 ms and no loss of quality, so it passed": {"n32": True},
    "the longer prompt alone cost answers: published as a failure": {"n41": False},
    "sends the plain answer request unchanged: published as a pass": {"n42": True},
    "yet that run is published as a failure, while the re-run passed": {"n31": False, "n32": True},
    "Why is that run published as a failure, when the re-run passed?": {"n31": False, "n32": True},
    "The run failed its quality check because": {"n31-guard": False},
}
# Sentences with a verdict word and a run word that give no verdict: policy lines and questions.
NEUTRAL = {
    "Each target was written down before its run, and every run is published as it came out, pass or fail.",
    "Every number here comes from a published run, pass or fail.",
    "Predict which pass before you run it.",
    "**Question:** before you run it, which of the three answers will pass, and why will each of the others fail?",
}
VERDICT_WORD = re.compile(r"\b(pass(ed|es)?|fail(ed|s|ure)?)\b", re.IGNORECASE)
RUN_WORD = re.compile(r"\b(runs?|re-run|baseline|design|redesign|agent step)\b", re.IGNORECASE)


def test_every_verdict_in_the_kits_prose_is_the_published_one():
    v = _verdicts()
    for phrase, claims in VERDICT_CLAIMS.items():
        assert all(v[k] == want for k, want in claims.items()), phrase
    text = {f: f.read_text() for f in kit.kit_files(ROOT)}
    for phrase in VERDICT_CLAIMS:
        assert any(phrase in t for t in text.values()), f"unused claim: {phrase}"
    for f, t in text.items():
        for sent in _sentences(t):
            if VERDICT_WORD.search(sent) and RUN_WORD.search(sent) and sent not in NEUTRAL:
                assert any(p in sent for p in VERDICT_CLAIMS), f"{f.name}: an unchecked verdict: {sent!r}"


LAPTOP = re.compile(r"laptop (profile|deployment|container)|`laptop`", re.IGNORECASE)
REAL_STACK = re.compile(r"\bmeasured\b|same models|open[- ]weight|real (speech|answers?|models?)|parakeet|qwen|kokoro|"
                        r"nemo", re.IGNORECASE)


def test_every_mention_of_the_laptop_profile_keeps_it_simulated():
    for f in kit.kit_files(ROOT):
        for sent in _sentences(f.read_text()):
            if not LAPTOP.search(sent):
                continue
            assert not REAL_STACK.search(sent), f"{f.name}: the laptop profile is not the measured stack: {sent!r}"
            if re.search(r"\b(runs?|uses)\b", sent):
                assert re.search(r"stand-in|simulated", sent), f"{f.name}: say it is simulated: {sent!r}"


# ---------- the compose file (OD-1, OD-5) ----------

def _compose():
    return yaml.safe_load(COMPOSE.read_text())


def _session():
    return _load(f"{N21}-session.json")


def test_the_profiles_are_laptop_and_gpu_and_every_service_is_in_one():
    services = _compose()["services"]
    seen = set()
    for name, svc in services.items():
        assert len(svc.get("profiles", [])) == 1, name
        seen |= set(svc["profiles"])
    assert seen == {"laptop", "gpu"}


def test_every_pulled_image_and_every_base_image_is_pinned_by_tag_and_digest():
    for name, svc in _compose()["services"].items():
        if "build" not in svc:
            assert PINNED.match(svc["image"]), (name, svc["image"])
    froms = [ln.split()[1] for ln in DOCKERFILE.read_text().splitlines() if ln.startswith("FROM ")]
    stages = {ln.split()[-1] for ln in DOCKERFILE.read_text().splitlines() if ln.startswith("FROM ") and " AS " in ln}
    bases = [f for f in froms if f not in stages]
    assert bases and all(PINNED.match(b) for b in bases), bases


def test_the_llm_serves_the_measured_release_with_the_measured_arguments():
    llm = _compose()["services"]["llm"]
    assert llm["image"] == VLLM_IMAGE
    assert llm["entrypoint"] == ["vllm", "serve"]
    s = _session()
    assert s["vllm"] == "0.34.0"
    assert llm["command"] == [s["llm_model"], *s["llm_serve_args"].split(), "--host", "0.0.0.0", "--port", "8000"]


def test_the_app_installs_the_measured_lock_which_is_the_runs_pip_freeze():
    def pins(text):
        return {ln.split("#")[0].strip() for ln in text.splitlines()
                if ln.strip() and not ln.startswith(("#", "-e"))}
    assert pins((ROOT / LOCK).read_text()) == pins((RAW / f"{N21}-pip-freeze.txt").read_text())
    df = DOCKERFILE.read_text()
    assert f"-c {LOCK}" in df
    assert "Python 3.11" in (ROOT / LOCK).read_text() and "python:3.11." in df
    assert "piper" not in df.lower(), "the question-audio synthesiser is not part of the deployed app"


def test_the_model_revisions_are_the_measured_runs():
    from vrag import asr, backends, tts

    built = dict(backends.MODEL_REVISIONS)
    built["nvidia/parakeet-tdt-0.6b-v3"] = asr.ASR_REVISION
    built["hexgrad/Kokoro-82M"] = tts.TTS_REVISION
    assert built == _session()["model_revisions"]


def test_gpus_are_reserved_only_in_the_gpu_profile_as_the_runs_placed_them():
    services = _compose()["services"]
    placed = {}
    for name, svc in services.items():
        devices = svc.get("deploy", {}).get("resources", {}).get("reservations", {}).get("devices", [])
        if svc["profiles"] == ["laptop"]:
            assert not devices, name
        else:
            assert len(devices) == 1 and devices[0]["driver"] == "nvidia", name
            placed[name] = devices[0]["device_ids"]
    assert placed == {"llm": ["1"], "app-gpu": ["0"]}


def test_the_laptop_app_is_the_simulated_demo_and_the_gpu_app_is_the_open_weight_stack():
    services = _compose()["services"]
    laptop = services["app-laptop"]["command"]
    assert "--fake" in laptop
    gpu = services["app-gpu"]["command"]
    assert "--fake" not in gpu
    s = _session()
    assert gpu[gpu.index("--llm-model") + 1] == s["llm_model"]
    assert gpu[gpu.index("--llm-base-url") + 1] == "http://llm:8000/v1"
    assert gpu[gpu.index("--asr") + 1] == "parakeet" and gpu[gpu.index("--tts") + 1] == "kokoro"


def test_ports_are_on_loopback_and_weights_live_in_a_cache_volume():
    services = _compose()["services"]
    for name, svc in services.items():
        for p in svc.get("ports", []):
            assert str(p).startswith("127.0.0.1:"), (name, p)
    for name in ("llm", "app-gpu"):
        assert any("/root/.cache/huggingface" in str(v) for v in services[name].get("volumes", [])), name
    df = DOCKERFILE.read_text()
    assert "from_pretrained" not in df and "hf_hub_download" not in df and "huggingface-cli download" not in df


def test_the_env_example_names_every_variable_the_compose_file_reads_with_empty_values():
    env = (ROOT / ".env.example").read_text()
    keys = {}
    for ln in env.splitlines():
        if ln.strip() and not ln.startswith("#"):
            k, eq, v = ln.partition("=")
            assert eq and v == "", ln
            keys[k] = v
    used = set(re.findall(r"\$\{([A-Za-z_][A-Za-z0-9_]*)", COMPOSE.read_text()))
    assert used and used <= set(keys)


# ---------- the guide (OD-2) ----------

def test_the_guide_gives_both_starts_and_says_what_was_proven():
    g = GUIDE.read_text()
    assert "docker compose --profile laptop up" in g
    assert "docker compose --profile gpu up" in g
    assert "not yet run on a GPU" in g
    assert "simulated" in _section(GUIDE, "The laptop profile")
    assert "](../.env.example)" in g


def test_the_guide_records_the_laptop_profiles_clean_start():
    """OD-2: the laptop profile was started from scratch on a clean machine in review (2026-12-12), and the guide says so."""
    proof = _section(GUIDE, "What has and has not been proven")
    assert "started from scratch on 2026-12-12" in proof and "20d7d61" in proof
    assert "has not been started from this guide" not in proof
    assert "not yet run on a GPU" in proof


# ---------- the workshop (OD-3, OD-4) ----------

def test_the_deck_is_marp_markdown_with_three_exercises_and_a_pre_work_note():
    assert DECK.read_text().startswith("---\nmarp: true\n")
    assert len(re.findall(r"^## Exercise ", EXERCISES.read_text(), re.MULTILINE)) == 3
    assert len(re.findall(r"^# Exercise ", DECK.read_text(), re.MULTILINE)) == 3
    assert "Docker" in PREWORK.read_text()
    for page in (DECK, WORKSHOP / "README.md"):
        assert "](pre-work.md)" in page.read_text(), page.name


def test_the_pdf_comes_from_the_pinned_marp_cli_and_is_not_committed():
    make = (ROOT / "Makefile").read_text()
    target = make.split("deck-pdf:", 1)[1].split("\n\n", 1)[0]
    assert MARP_CLI in target and "docs/workshop/deck.md" in target and "--pdf" in target
    assert MARP_CLI in (WORKSHOP / "README.md").read_text()
    assert "docs/workshop/deck.pdf" in (ROOT / ".gitignore").read_text().splitlines()
    assert "docs/workshop/deck.pdf" not in (kit.tracked_files(ROOT) or set())


# ---------- no price figures (OD-6) ----------

def test_the_kit_quotes_no_price():
    for f in kit.kit_files(ROOT):
        assert not re.search(r"\$\s?\d|\bUSD\b|€|£|\bper hour\b", f.read_text()), f


# ---------- licences (OD-8) ----------

def _data_card_licences() -> dict[str, str]:
    out = {}
    for cells in _rows((ROOT / "DATA_CARD.md").read_text()):
        if len(cells) >= 3 and cells[0] not in ("Name", "Model", "Package"):
            name = cells[0].split(" (", 1)[0]
            lic = cells[2]
            if cells[0].startswith("Kubernetes documentation"):
                name = "Kubernetes documentation"
            out.setdefault(name, re.sub(r"\s*\(https://[^)]*\)", "", lic))
    return out


KIT_COMPONENTS = {"nvidia/parakeet-tdt-0.6b-v3", "nvidia/llama-nemotron-embed-1b-v2",
                  "nvidia/llama-nemotron-rerank-1b-v2", "Qwen/Qwen3-4B-Instruct-2507", "hexgrad/Kokoro-82M",
                  "kokoro", "misaki", "phonemizer-fork", "espeakng-loader", "num2words", "en-core-web-sm",
                  "Kubernetes documentation"}


def test_every_licence_cell_is_the_data_cards():
    card = _data_card_licences()
    rows = {c[0].strip("`"): c[1] for c in _rows(_section(ARCH, "Licences")) if c[0] != "Component"}
    assert set(rows) == KIT_COMPONENTS
    for comp in KIT_COMPONENTS:
        assert rows[comp] == card[comp], comp


def test_the_kit_says_what_the_images_and_the_licence_table_hold():
    df = DOCKERFILE.read_text()
    comments = " ".join(ln for ln in df.splitlines() if ln.startswith("#"))
    assert "never into the image" not in df
    assert "en_core_web_sm" in comments, "the one model the GPU image holds is said to be there"
    g = GUIDE.read_text()
    assert "every model, package and document" not in g
    assert "not tabulated" in g and "measured lock" in _section(GUIDE, "Licences")


def test_the_small_wording_fixes_hold():
    assert "including two warm-up turns and model loading" in ARCH.read_text()
    assert "60-minute workshop" in (WORKSHOP / "README.md").read_text()
    assert "POSIX shell" in EXERCISES.read_text() and "Git Bash or WSL" in EXERCISES.read_text()
    assert "A bare `docker compose up` starts nothing" in GUIDE.read_text()


# ---------- NVIDIA's packaged services (OD-9) ----------

def test_the_mapping_says_not_measured_on_every_row_and_quotes_no_number():
    sec = _section(ARCH, "Production packaging")
    rows = [r for r in _rows(sec) if r[0] != "Stage"]
    assert len(rows) == 5
    assert all(r[-1] == "Not measured" for r in rows)
    assert all(not kit.numbers_in(ln) for ln in sec.splitlines())


# ---------- size ----------

def test_the_reference_architecture_is_one_page():
    """Words, not table pipes or link targets: at most 1,500."""
    text = re.sub(r"https?://\S+", "", ARCH.read_text())
    assert len(re.findall(r"[A-Za-z0-9][\w'.,/-]*", text)) <= 1500
