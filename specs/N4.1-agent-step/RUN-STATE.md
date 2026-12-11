# N4.1 run state

**Now:** CPU build in progress. No measured run, no tag, no push and no Kaggle session by the builder. VR-04 is `building`; only the verifier flips it green.

## Trigger set
`data/questions/k8s_agent_v1.jsonl`: 24 questions (16 clarify, 8 lookup), authored for this repo on 2026-12-11 against the pinned snapshot (31bcbb6), every evidence and alt-evidence span verbatim in one chunk (`python -m vrag.agent_eval verify-trigger`). Points for the owner's review: five clarify rows are about probes (a01, a03, a08, a09; a different fact and other reading each); a04 and a09 share the key fact pattern `3|three`; a15's key fact is `re:\begress\b`, so under D-10's negation rule an answer worded "not allowed egress traffic" would not be credited.
