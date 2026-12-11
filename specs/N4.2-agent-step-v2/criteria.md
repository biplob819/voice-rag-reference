# N4.2 acceptance criteria

<!-- Name every capability id of this node; node_start.py checks they all appear. -->

- VR-07: Agent step v2: a router call decides answer, clarify or lookup; the answer prompt unchanged on turns without an action; an action smoke on the real engine first; no quality regression.
  - The router (logical, D-33): a separate call held to a JSON schema (`action` in answer, clarify, lookup; `question`; `page`) through vLLM's structured outputs; a reply that is not JSON or not the schema, a clarifying question that breaks N4.1's rules, or an unknown page falls back to N1.1's call with the reason recorded; at most one action and two calls per turn, the caps driving the logic.
  - No prompt drift: on every turn without an action the answer request is N1.1's byte for byte, and the turn equals the `--step off` turn on stand-ins; clarify and lookup answer with N1.1's system prompt.
  - The action smoke (L-21): the router alone on the first 8 clarify rows of the trigger set on the real engine, before any measured run; fewer than the owner's `smoke_min_actions` executable actions fail the step and stop the run, recorded and landed as partial.
  - Measurement (contract): one Kaggle session runs the same 124 questions without the step, with it, and with it again as the seeded rerun, on N1.1's engine flags; every turn records its router decision, action, calls, fallback reason, scripted reply and time.
  - Readings: every reading is OWNER TO SET in `vrag.agent2_prereg` (OD-1 to OD-10); the prereg's N4.2 amendment names them; the verdict, the smoke and the notebook refuse while any is unset. The builder sets none of them.
  - Safety: self-run open weights only (D-2, D-3); the landing check treats the zip as untrusted input (layout, sizes, links, weights, audio, secrets, hosted output) and checks the caps and the router record on every landed turn.
  - Independent check: `tools/n42_compare.py` recomputes the counts with and without the step, the deltas, the action table, the caps and the identical no-action answers from the committed turns, with no import from vrag.
  - Measured run (later, GPU turn, after the owner's readings and a pre-run review): published pass or fail.
