# N4.2 tasks

## CPU part (this build)
1. Graph row and catalog row (VR-07); spec, criteria, tasks; the owner's words as D-32; the builder's design and the options' evidence as D-33; `node_start.py N4.2 --mark-building` once N4.1 is green.
2. Failing tests first: the router's request and parsing, the fallback reasons, the caps, the byte-identical answer request on turns without an action, clarify and lookup with N1.1's prompt, the voice wiring, the action smoke and its bar, the readings and the verdict, the prereg amendment, the memory plan, the landing check, the notebook as written and end to end, the compare tool.
3. Build `vrag.agent2`, `vrag.agent2_prereg`, `vrag.agent2_eval`, `vrag.land_agent2`, the notebook `notebooks/kaggle/n42_agent_step_v2.ipynb` and `tools/n42_compare.py`.
4. The prereg amendment for N4.2 (dated, before any measured N4.2 run); OD-1 to OD-10 OWNER TO SET.
5. Mutation pass over every new refusal set and cap, one key per mutation (L-11), on copies of HEAD.
6. `python3 harness/node_converge.py N4.2` and N4.1 until both pass; changelog `[N4.2]`, RUN-STATE.

## Before the measured run
7. The owner answers OD-1 to OD-10; the builder records them word for word and sets `vrag.agent2_prereg.READINGS`.
8. Pre-run review on the real stack (L-9): structured outputs on vLLM 0.34.0 on a T4 (the default backend), the router's replies on a few rows, the action smoke, the budgets.
9. Tag the reviewed commit `n42-measured-v1`. Push only under D-16 or an explicit go.

## Measured part (GPU turn)
10. Run the notebook on Kaggle T4 x2; check and land the zip with `python -m vrag.land_agent2`; compute log; list the saved output (L-18).
11. Publish pass or fail; `tools/n42_compare.py`; hand off to the verifier.
