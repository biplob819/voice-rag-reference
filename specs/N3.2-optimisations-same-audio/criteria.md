# N3.2 acceptance criteria

<!-- Name every capability id of this node; node_start.py checks they all appear. -->

- VR-08: Optimisations re-run on the same audio: N3.1's changes re-measured with the quality guard judged on the same question audio, proven by audio sha256; a fresh prereg; published next to N3.1's FAIL.
  - Readings: every reading N3.2 needs is the owner's (OD-1 to OD-10, answered "Accept all 10 (Recommended)", D-36) in `vrag.n32_prereg`; a measured run refuses while any is unset or while docs/prereg.md has no filled N3.2 amendment. The builder drafts no value.
  - Seeded audio (OD-2): the question audio is made with a fixed seed set before the voice loads and recorded in the manifest; a seed check inside the run (two fresh loads, the first 3 questions) stops the run before any measured step if the audio does not reproduce on its machine.
  - Per-turn checksums (OD-8): every turn of every repeat records the sha256 of the question audio it heard.
  - Verdict: the guard against the in-session baseline (at most 2 of 100 on correct, grounded-correct and citation-check passes, read on v0), the combined p50 strictly under 2,500 ms with its own guard required, the rerun on the combined configuration; a configuration whose audio fails the same-audio check is not judged.
  - Same audio (logical): every repeat of every judged configuration heard exactly the session manifest's question audio, each of the 100 files by sha256, once; a repeat that did not is never judged.
  - Landing and comparing: `vrag.land_opt2` treats the zip as untrusted input (N3.1's checks, plus the seed, the seed check, the per-turn checksums and the N3.2 verdict); `tools/n32_compare.py` recomputes the verdict's numbers and the same-audio check with no import from vrag.
  - Measured run (later, GPU turn, after the owner's answers and a pre-run review): published pass or fail, next to N3.1's FAIL.
