"""Writes notebooks/kaggle/n32_optimisations_same_audio.ipynb from N3.1's notebook by a fixed transformation. Every
replacement must match exactly once; the output is byte-for-byte reproducible, and
tests/test_n32_notebook.py::test_the_committed_notebook_is_the_generators_output checks that the committed notebook is
this script's output (L-17). Change the notebook here, then regenerate; never hand-edit it.

    python3 tools/make_nb_n32.py [--check]     # --check: exit 1 if the committed notebook differs, write nothing
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = "notebooks/kaggle/n31_optimisations.ipynb"
OUT = "notebooks/kaggle/n32_optimisations_same_audio.ipynb"

# The seed match (the pre-run review's finding 4): a cheap setup step right after the question audio. It runs in the
# kernel's own Python, so it is defined in cell 1 (testable on its own) and called in cell 5.
SEED_MATCH_HELPER = '''def seed_match_problems(rec, rows, n: int = SEED_CHECK_N) -> list:
    """The seed check heard the run's question audio (D-36): it passed, it said exactly n questions (n >= 1), its
    question ids are the manifest's first n, and its first load's sha256s are the manifest's first n files. [] when
    they agree; vrag.land_opt2 checks the same after the run."""
    if not isinstance(rec, dict) or rec.get("ok") is not True:
        return ["the seed check did not pass"]
    out = []
    first = list(rows or [])[:n]
    if not isinstance(n, int) or n < 1 or rec.get("n") != n or len(first) != n:
        out.append(f"the seed check said n={rec.get('n')!r} questions and the manifest has {len(first)} of the "
                   f"first {n}; expected exactly {n} (at least 1)")
    if rec.get("ids") != [r.get("id") for r in first]:
        out.append("the seed check's question ids are not the manifest's first")
    loads = rec.get("loads")
    if not (isinstance(loads, list) and len(loads) == 2 and loads[0] == loads[1]
            and loads[0] == [r.get("sha256") for r in first]):
        out.append("what the seed check heard is not the manifest's first files: the run's audio is not the seed's")
    return out


'''
SEED_MATCH_STEP = '''# The seed match (D-36): what the seed check heard must be the first files of the question audio just made, in another
# process, or the run stops here, before any measured step (not only at landing, after the whole run).
def seed_match():
    with open(f"{RAW}/{RUN}-seed-check.json") as f:
        rec = json.load(f)
    with open(f"{RAW}/{RUN}-audio-manifest.json") as f:
        rows = json.load(f).get("rows")
    problems = seed_match_problems(rec, rows)
    if problems:
        raise RuntimeError("; ".join(problems) + ": the run stops before any measured step")
    print(f"seed-match: the seed check's {SEED_CHECK_N} files are the question audio's first {SEED_CHECK_N}", flush=True)


measured("seed-match", seed_match)
'''


def build(root: Path = ROOT) -> str:
    """The N3.2 notebook's text, from N3.1's at `root`."""
    nb = json.loads((Path(root) / SRC).read_text())

    def edit(cell: int, pairs):
        src = "".join(nb["cells"][cell]["source"])
        for a, b in pairs:
            assert src.count(a) == 1, (cell, a[:70], src.count(a))
            src = src.replace(a, b)
        nb["cells"][cell]["source"] = src.splitlines(keepends=True)

    edit(0, [
        ("# voice-rag-reference N3.1: five optimisations of the voice loop, each measured before → after (Kaggle, T4 x2)",
         "# voice-rag-reference N3.2: N3.1's five optimisations re-measured on the same audio, each before → after (Kaggle, T4 x2)"),
        ("after the owner's N3.1 readings (OD-1 to OD-5 in `specs/N3.1-optimisations/spec.md`) are set and a pre-run review (L-9).",
         ("after the owner's N3.2 readings (OD-1 to OD-10 in `specs/N3.2-optimisations-same-audio/spec.md`; set by the owner on "
         "2026-12-12, \"Accept all 10 (Recommended)\", D-36, in `src/vrag/n32_prereg.py`) and a pre-run review (L-9). N3.1 "
         "(run n31-20261212T000812Z) was published as FAIL: its quality guard compared each configuration with N2.1's published "
         "counts, measured on other question audio (L-22); the owner chose \"Redesign and re-run (Recommended)\" (D-35). This "
         "run judges every configuration against the in-session baseline, on the same audio: the question audio is made once "
         "with a fixed, recorded seed, a seed check first shows that the seed reproduces the audio on this machine, and every "
         "turn records the sha256 of the question audio it heard.")),
        ("What it measures (D-27, D-28; the prereg's N3.1 amendment):",
         "What it measures (D-27, D-28, D-36; the prereg's N3.1 and N3.2 amendments):"),
        (("At the end, `-m vrag.optim verdict` writes `<RUN>-verdict.json`: each change's voice-to-voice p50 before → after with "
         "its quality guard, and the combined p50 against the prereg's 2.5 s."),
         ("At the end, `-m vrag.n32 verdict` writes `<RUN>-verdict.json`: each change's voice-to-voice p50 before → after with "
         "its quality guard against the in-session baseline, and the combined p50 against the prereg's 2.5 s; a configuration "
         "whose repeats did not all hear the session's audio, by sha256, is not judged. Right after the question audio, the "
         "seed match stops the run before any measured step unless the seed check heard the question audio's first "
         "files.")),
        ("| question-audio | 10 |", "| seed-check | 5 |\n| question-audio | 10 |\n| seed-match | 1 |"),
        ("Worst case 505 min (8.4 h)", "Worst case 511 min (8.5 h)"),
        ("download **`n31_results.zip`**", "download **`n32_results.zip`**"),
    ])
    edit(1, [
        ('REPO_TAG = "n31-measured-v1"  # cut on the reviewed commit after the owner\'s N3.1 readings and the pre-run review (L-9)',
         'REPO_TAG = "n32-measured-v1"  # cut on the reviewed commit after the owner\'s N3.2 readings and the pre-run review (L-9)'),
        ("QUESTION_TTS = {'package': 'piper-tts==1.9.0',",
         ("AUDIO_SEED = 0  # the fixed, recorded seed of the question audio (D-36, OD-2; vrag.tts_questions.AUDIO_SEED)\n"
         "SEED_CHECK_N = 3  # the seed check's questions: the builder's call, named in D-36 (vrag.tts_questions.SEED_CHECK_N)\n"
         "QUESTION_TTS = {'package': 'piper-tts==1.9.0',")),
        ("def stale_files() -> list[str]:", SEED_MATCH_HELPER + "def stale_files() -> list[str]:"),
        ('ZIP = f"{WORK_DIR}/n31_results.zip"', 'ZIP = f"{WORK_DIR}/n32_results.zip"'),
        ('READINGS_FILE = f"{WORK_DIR}/readings.json"  # written by owner-set: the N3.1 and N2.1 readings as cloned',
         'READINGS_FILE = f"{WORK_DIR}/readings.json"  # written by owner-set: the N3.2, N3.1 and N2.1 readings as cloned'),
        (" 'question-audio': 10,", " 'seed-check': 5,\n 'question-audio': 10,\n 'seed-match': 1,"),
        ('RUN = time.strftime("n31-%Y%m%dT%H%M%SZ", time.gmtime())', 'RUN = time.strftime("n32-%Y%m%dT%H%M%SZ", time.gmtime())'),
    ])
    edit(3, [
        (("# The owner's readings: N3.1's OD-1 to OD-5 (src/vrag/optim_prereg.py) and N2.1's voice readings (src/vrag/voice_prereg.py)\n"
         "# at the tag. While any is OWNER TO SET the run stops here, before anything is installed. The kernel's own Python runs it."),
         ("# The owner's readings: N3.2's OD-1 to OD-10 (src/vrag/n32_prereg.py) with the prereg's filled N3.2 amendment, and the\n"
         "# N3.1 and N2.1 readings it runs on, at the tag. While any is unset the run stops here, before anything is installed.")),
        ("-m vrag.optim readings ", "-m vrag.n32 readings "),
    ])
    edit(5, [
        ("# Prereg first: the thresholds this run is judged against, as committed at the tag (its N3.1 amendment included).",
         "# Prereg first: the thresholds this run is judged against, as committed at the tag (its N3.2 amendment included)."),
        ('measured("question-audio", f"{VENV}/bin/python -m vrag.voice_eval make-audio --tts piper "\n',
         ('# The seed check (D-36): two fresh loads of Piper with the fixed seed must say the first 3 questions identically on\n'
         '# this machine, or the run stops here, before any measured step.\n'
         'measured("seed-check", f"{VENV}/bin/python -m vrag.voice_eval seed-check --seed {AUDIO_SEED} "\n'
         '                       f"--n {SEED_CHECK_N} "\n'
         '                       f"--piper-revision {QUESTION_TTS[\'revision\']} --questions data/questions/k8s_text_v1.jsonl "\n'
         '                       f"--spoken data/questions/k8s_voice_v1.jsonl --out {RAW}/{RUN}-seed-check.json")\n'
         'measured("question-audio", f"{VENV}/bin/python -m vrag.voice_eval make-audio --tts piper --seed {AUDIO_SEED} "\n')),
        ('measured("snapshot", ', SEED_MATCH_STEP + 'measured("snapshot", '),
    ])
    edit(6, [
        ('f"--seed {SEED} --warmup {WARMUP} --max-consecutive-errors {MAX_CONSECUTIVE_ERRORS}")',
         'f"--seed {SEED} --warmup {WARMUP} --max-consecutive-errors {MAX_CONSECUTIVE_ERRORS} --record-audio-sha")'),
    ])
    edit(7, [
        (("# The verdict (vrag.optim, the owner's readings): each change before -> after with its quality guard, and the combined\n"
         "# voice-to-voice p50 against the prereg's 2.5 s. Configurations with a missing or failed repeat are not judged."),
         ("# The verdict (vrag.n32, the owner's readings): each change before -> after with its quality guard against the in-session\n"
         "# baseline, and the combined p50 against the prereg's 2.5 s. A configuration with a missing or failed repeat, or whose\n"
         "# repeats did not all hear the session's audio by sha256, is not judged.")),
        ('-m vrag.optim verdict --raw {RAW} --run {RUN}', '-m vrag.n32 verdict --raw {RAW} --run {RUN}'),
        ('"N3.1 overall:"', '"N3.2 overall:"'),
    ])
    edit(8, [("vrag.land_opt need.", "vrag.land_opt2 need.")])
    edit(9, [
        ('print(f"download n31_results.zip from', 'print(f"download n32_results.zip from'),
        ("hand back n31_results.zip anyway", "hand back n32_results.zip anyway"),
        ('print("all steps passed; hand back n31_results.zip")', 'print("all steps passed; hand back n32_results.zip")'),
    ])
    edit(10, [
        ("`python -m vrag.land_opt path/to/n31_results.zip`", "`python -m vrag.land_opt2 path/to/n32_results.zip`"),
        ("the owner's readings, the verdict)", ("the owner's readings, the seed and the seed check, every turn's question-audio "
                                                "checksum, the verdict)")),
        ("`python3 tools/n31_compare.py --run <RUN>` for the before → after table",
         ("`python3 tools/n32_compare.py --run <RUN>` for the before → after table, the same-audio check and the guard against "
         "the in-session baseline; list the kernel's saved output (L-18)")),
        ("Only the verifier flips VR-03 green.", ("Only the verifier flips VR-08 green. The page shows N3.1's FAIL and this result "
                                                  "side by side (OD-10).")),
    ])
    return json.dumps(nb, indent=1) + "\n"


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    text = build()
    out = ROOT / OUT
    if "--check" in argv:
        same = out.is_file() and out.read_text() == text
        print(f"{OUT}: {'the generator output' if same else 'DIFFERS from the generator output'}")
        return 0 if same else 1
    out.write_text(text)
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
