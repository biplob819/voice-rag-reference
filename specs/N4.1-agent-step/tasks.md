# N4.1 tasks

## CPU part (this build): items 1 to 7 done 2026-12-11 (RUN-STATE)
1. Spec, criteria, tasks; `node_start.py N4.1 --mark-building`; the builder's design as D-30.
2. Failing tests first: the action grammar and caps, the fallback, clarify and lookup, the baseline equal to N1.1, the voice integration, the trigger set's checks, the readings and the verdict, the prereg amendment, the backend smoke's memory guard and the memory plan, the landing check, the notebook as written and end to end, the compare tool. Record how many fail before the code.
3. Build `vrag.agent`, `vrag.agent_prereg`, `vrag.agent_eval`, `vrag.land_agent`, the notebook `notebooks/kaggle/n41_agent_step.ipynb`, and `tools/n41_compare.py`.
4. Author the trigger set (`data/questions/k8s_agent_v1.jsonl`) against the pinned snapshot; record the licence (CC-BY-4.0 quotes, authored for this repo) in DATA_CARD.
5. The prereg amendment for N4.1 (dated, before any measured N4.1 run); OD-1 to OD-8 OWNER TO SET.
6. Mutation pass over every new refusal set and cap, one key per mutation (L-11), on a copy of the repo.
7. `python3 harness/node_converge.py N4.1` until it passes; the VR-04 proof cell; changelog `[N4.1]`, RUN-STATE.

## Before the measured run
8. The owner answers OD-1 to OD-8; the builder records them word for word and sets `vrag.agent_prereg.READINGS`.
9. Pre-run review of the notebook on the real stack (L-9): the agent prompt on Qwen3-4B through vLLM 0.34.0 (does it emit the action lines), the second call's request bodies, the budgets.
10. Tag the reviewed commit `n41-measured-v1`; the notebook clones the tag. Push only under D-16 or an explicit go.

## Measured part (GPU turn)
11. Run the notebook on Kaggle T4 x2 (Save Version, Save & Run All); check and land the zip with `python -m vrag.land_agent`; compute log; commit `results/raw/<run>-*`; list the kernel's saved output (L-18).
12. Publish pass or fail; `tools/n41_compare.py` for the with and without table; hand off to the verifier. Only the verifier flips VR-04 green.
