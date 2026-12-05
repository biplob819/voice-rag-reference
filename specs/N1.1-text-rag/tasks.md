# N1.1 tasks

## CPU part (this build)
1. Write the failing tests: chunker (anchors, determinism, paths), corpus snapshot (offline, fake git), citation check truth table, scorer, question-set shape, pipeline end to end with fakes, hosted isolation and key hygiene, notebook shape.
2. Build corpus, ingest, retrieve, backends, llm, cite, evaluate and rag until they pass.
3. Author 45 questions grounded in pages at the pinned commit; verify every gold quote against a real snapshot (`python -m vrag.evaluate verify-questions`).
4. Draft `notebooks/kaggle/n11_text_rag_baseline.ipynb` (not run).
5. Break the code under each VR-01 proof, confirm the proof fails, restore.
6. Run `python3 harness/node_converge.py N1.1` until it passes; record D-4..D-7, changelog `[N1.1]`, RUN-STATE.

## Measured part (GPU turn, after the owner's go)
7. Owner picks the open LLM (DATA_CARD candidates; D-7) and confirms the question set size for the baseline.
8. Grow the question set from 45 toward the PRD's 100-200: about 15 more per section group (workloads, networking, storage, configuration and security, scheduling, tasks, tutorials), same schema and provenance, every quote verified against the pinned snapshot, frozen and committed before the measured run.
9. Pre-run review of the notebook on the real stack (L-9): CUDA build of vLLM, fp16 on Turing for the Nemotron embed and rerank models, prefix caching set explicitly.
10. Run the notebook on Kaggle T4 (baseline + seeded rerun); log the session in docs/compute-log.md; commit `results/raw/<run_id>/`.
11. Compare with prereg; verifier pass; flip VR-01 green with its proofs.
