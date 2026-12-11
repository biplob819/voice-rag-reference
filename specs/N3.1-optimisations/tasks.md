# N3.1 tasks

## CPU part (this build)
1. Spec, criteria, tasks; `node_start.py N3.1 --mark-building`; the owner's answers as D-27; the builder's design and values with their evidence as D-28 (`tools/n31_evidence.py`).
2. Failing tests first: the configs and flags, the baseline equal to N2.1, the per-claim check refactor, the sentence gate, the per-sentence voice loop, the prefix-cache reset and engine counters, the readings and the verdict, the landing check, the notebook as written and end to end, the compare tool, the prereg amendment. Record how many fail before the code.
3. Build `vrag.optim`, `vrag.optim_prereg`, `vrag.speak`, the per-sentence mode in `vrag.voice`, the flags in `voice_eval run`, `vrag.land_opt`, the notebook `notebooks/kaggle/n31_optimisations.ipynb`, and `tools/n31_compare.py`.
4. The prereg amendment for N3.1 (dated, before any measured N3.1 run); OD-1 to OD-5 OWNER TO SET.
5. The verifier's N2.1 nit: a [1,2,3,4,5] at p=50 case in the n21 tool's nearest-rank test.
6. Mutation pass over every new refusal set, one key per mutation (L-11), on a copy of the repo.
7. `python3 harness/node_converge.py N3.1` until it passes; changelog `[N3.1]`, RUN-STATE.

## Before the measured run
8. ~~The owner answers OD-1 to OD-5; the builder records them and sets `vrag.optim_prereg.READINGS`.~~ Done 2026-12-11: D-29, "Accept all (Recommended)".
9. Pre-run review of the notebook on the real stack (L-9): vLLM 0.34.0 with the ngram speculative config and with prefix caching on a T4 (TRITON_ATTN), `VLLM_SERVER_DEV_MODE=1` and `/reset_prefix_cache`, the `/metrics` counter names, logprobs on every streamed token with speculative decoding, the budgets.
10. Tag the reviewed commit `n31-measured-v1`; the notebook clones the tag. Push only under D-16 or an explicit go.

## Measured part (GPU turn)
11. Run the notebook on Kaggle T4 x2 (Save Version, Save & Run All); check and land the zip with `python -m vrag.land_opt`; compute log; commit `results/raw/<run>-*`; list the kernel's saved output (L-18).
12. Publish pass or fail; `tools/n31_compare.py` for the before → after table; hand off to the verifier. Only the verifier flips VR-03 green.
