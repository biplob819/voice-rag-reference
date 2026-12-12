# N5.1 tasks

## Planning (this build)
1. Spec, criteria, tasks and RUN-STATE from the graph row, the PRD (goal 5, users, open source) and the Tech Spec (§2 layout, M5 acceptance). Every claim the kit may make is grounded in landed results: N1.1, N2.1, N3.1 (FAIL), N4.1 (FAIL) and N4.2 (PASS) as published. N3.2 is pending its run.
2. Run `python3 harness/node_start.py N5.1`; add `--mark-building` only on GO.
3. The OD list (OD-1 to OD-9) in RUN-STATE.md, in plain words, as it is put to the owner.
4. Failing tests first (`tests/test_n51_kit.py`), then `vrag.kit`:
   - the number trace against `docs/kit-facts.json`;
   - the link check;
   - the compose check;
   - the plain-words check;
   - the pending re-run refusal;
   - the OD list's form.

   Each check is also run against a deliberate break, one case per refused key (L-2, L-11).
5. Skeletons only: `docs/reference-architecture.md`, `docs/deployment-guide.md`, `docs/workshop/README.md`, `docs/kit-facts.json` (empty) and `docker-compose.yml`. The compose skeleton names only the LLM server at the measured runs' version, `vllm/vllm-openai:v0.34.0` (D-15), with the model at its pinned commit. It is a placeholder for the checks, not a chosen design.
6. Add PyYAML to the dev group so the compose check parses real YAML.
7. Changelog `[N5.1]`. Commit locally; no push.

## After the owner's answers
8. Record the answers word for word as a new D-entry, with the mapping only.
9. Write the kit's content to the answers, each number added to the registry with its run, file, path and value:
   - the one-page architecture;
   - the guide, the compose profiles and Dockerfile(s), and `.env.example`;
   - the deck and exercises in the chosen format;
   - the licence notes;
   - the results table, with N3.2 pending.
10. Tests for the content claims (L-10):
    - every published verdict the kit shows matches its verdict file;
    - the pending line is present while N3.2 has no landed run;
    - the compose file's versions equal the measured runs' session records, if OD-5 says so (L-17: read the run records, not the prose).
11. The clean-machine check that OD-2 sets, recorded in RUN-STATE with what was and was not proven. Any GPU spend only with the owner's go, logged in docs/compute-log.md.
12. `python3 harness/node_converge.py N5.1` until it passes; hand off to a fresh verifier.

## When N3.2 lands
13. Add its result as published, pass or fail, in the form OD-7 sets. The pending-run test and the kit's text change in the same commit. **Done 2026-12-12:** run n32-20261212T112024Z, PASS, in the results table, the speed table, the deck and the exercises.
