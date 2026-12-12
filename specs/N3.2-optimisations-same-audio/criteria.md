# N3.2 acceptance criteria

<!-- Name every capability id of this node; node_start.py checks they all appear. -->

- VR-08: Optimisations re-run on the same audio: N3.1's changes re-measured with the quality guard judged on the same question audio, proven by audio sha256; a fresh prereg; published next to N3.1's FAIL.
  - Readings: every reading N3.2 needs is the owner's, OWNER TO SET in `vrag.n32_prereg` until answered (OD-1 to OD-10); a measured run refuses while any is unset or while docs/prereg.md has no filled N3.2 amendment. The builder drafts no value.
  - Same audio (logical): every repeat of every judged configuration heard exactly the session manifest's question audio, each of the 100 files by sha256, once; a repeat that did not is never judged.
  - The rest (the run, the verdict on the owner's reference, the landing check, the notebook, the compare tool) is built after the owner's answers, tests first, each named here when built.
  - Measured run (later, GPU turn, after the owner's answers and a pre-run review): published pass or fail, next to N3.1's FAIL.
