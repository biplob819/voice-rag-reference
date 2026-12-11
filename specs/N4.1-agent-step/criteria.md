# N4.1 acceptance criteria

<!-- Name every capability id of this node; node_start.py checks they all appear. -->

- VR-04: Agent step: one clarifying question or one tool call, bounded; no quality regression.
  - The step (logical, D-30): one LLM call with the actions in the prompt; a reply that is exactly one `CLARIFY:` or `LOOKUP:` line is an action, anything else is an answer; at most one action and two LLM calls per turn; the second call uses N1.1's plain prompt; a malformed action or an unknown page falls back to N1.1's call on the same passages, with the reason recorded.
  - Clarify: the clarifying question goes to a user (scripted in the measured run, labelled simulated), retrieval runs again on the question and the reply, and the answer is checked and scored as N1.1's; the echo rule reads the question and the reply.
  - Lookup: a page path resolves to that page's chunks, the top 3 not already given are appended as the next labels, and citations to them pass the check.
  - The baseline: `--step off` is the N1.1 path, the same request bodies and turns as `vrag.evaluate run` on stand-ins.
  - Voice: the step sits in the voice loop too (ASR, the step, TTS of the clarifying question, ASR of the reply, the answer spoken only after it passes the check, D-20); tested with fakes, not measured (OD-8).
  - Trigger set: questions authored for this repo in N1.1's format with `expected_action`, each grounded verbatim in the pinned snapshot, the ambiguity of every clarify row shown by a second verbatim span, and no leak, duplicate or echo across the union with the 100.
  - Measurement (contract): one Kaggle session runs the same 124 questions without the step and with it, and the step again as the seeded rerun; every turn records its action, calls, fallback reason, user reply and time; the summary holds the counts per set and per action and the action table.
  - Readings: the "no quality regression" bar and every other reading the verdict needs are OWNER TO SET in `vrag.agent_prereg` (OD-1 to OD-8); the prereg's N4.1 amendment names them; the verdict and the notebook refuse while any is unset. The builder sets none of them.
  - Safety: self-run open weights only (D-2, D-3): a hosted URL is refused by the run and the landing check; the landing check treats the zip as untrusted input (layout, sizes, links, weights, audio, secrets, hosted output) before anything lands; the caps are checked on every landed turn.
  - Independent check: `tools/n41_compare.py` recomputes the counts with and without the step, the deltas, the action table and the caps from the committed turns, with no import from vrag.
  - Measured run (later, GPU turn, after the owner's readings and a pre-run review): published pass or fail.
