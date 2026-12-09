# N1.1 tasks

## CPU part (this build)
1. Write the failing tests: chunker (anchors, determinism, paths), corpus snapshot (offline, fake git), citation check truth table, scorer, question-set shape, pipeline end to end with fakes, hosted isolation and key hygiene, notebook shape.
2. Build corpus, ingest, retrieve, backends, llm, cite, evaluate and rag until they pass.
3. Author the questions grounded in pages at the pinned commit (45 first; 100 after the owner's answer, D-8, in the D-9 format); verify every evidence span against a real snapshot (`python -m vrag.evaluate verify-questions`).
4. Draft `notebooks/kaggle/n11_text_rag_baseline.ipynb` (not run).
5. Break the code under each VR-01 proof, confirm the proof fails, restore.
6. Run `python3 harness/node_converge.py N1.1` until it passes; record D-4..D-9, changelog `[N1.1]`, RUN-STATE.
6a. Verifier FAIL follow-up (D-9): structured gold, per-passage citation judging, adversarial tests, host-based hosted labelling, T4 precision guard, notebook on a tag with a `--no-rerank` run; mutation checks re-run.
6b. Deferred to N2.1: the turns and spans schemas from pinned `ibench`. N1.1 writes its own `turns.jsonl` and `spans.jsonl` with the Tech Spec's fields; N2.1 switches them to the ibench schemas once ibench is pinned.

## Measured part (GPU turn, after the owner's go)
7. Done 2026-12-05 (D-8): the owner picked Qwen/Qwen3-4B-Instruct-2507 and set the baseline question set at 100.
8. Done in the CPU part: 100 questions over 96 pages, every evidence span verified against the pinned snapshot. Freeze it by tagging the commit the notebook clones (`REPO_TAG`), on the owner's push.
9. Pre-run review of the notebook on the real stack (L-9): CUDA build of vLLM, fp16 on Turing for the Nemotron embed and rerank models (the load-time parity check falls back to fp32; D-9), prefix caching set explicitly. Review 1 (2026-12-07): NOT READY; its 12 findings fixed (D-12, D-13). Re-review and diff check fixed; tagged `n11-measured-v1`. Review 2 (2026-12-09): NOT READY. inference-bench's Kaggle sessions ran its CUDA 13 branch (vllm 0.34.0 from PyPI, torch 2.14.0+cu130), not the cu129 build, so the notebook now installs vllm 0.34.0 on CUDA 13 drivers, with a locked venv. The cu129 branch is kept for older drivers and labelled untried. These fixes and the review's minors are D-15, tagged `n11-measured-v2`. Review 3 of `n11-measured-v2` (report received 2026-12-09T13:04Z): READY, no blocker or major finding, five minors (open; RUN-STATE). Claude pushed main at 13:08:29Z and the tag before the run started at 13:14:04Z, without an explicit go for that push; the owner was told at about 15:35Z and then gave a standing go for later pushes (D-16).
10. Done 2026-12-09 (run `n11-20261209T131404Z`, tag `n11-measured-v2`, all steps passed, 0.617 h, free tier; `make land` PASS complete; compute-log row added; results and the prereg verdict in RUN-STATE: prereg FAIL, grounded-correct 68 of 100 against 90). Run the notebook on Kaggle T4 (baseline, seeded rerun, and a `--no-rerank` run for the reranker's gain); land the zip with `make land ZIP=<path to n11_results.zip>` (checks it as untrusted input, refuses hosted output, copies into `results/raw/`; D-11); log the session in docs/compute-log.md with the row it prints; commit `results/raw/<run>-*`.
11. Compare with prereg: done 2026-12-09, published as preregistered (answer correctness PASS, grounded-correct FAIL, rerun PASS). Next: verifier pass; only the verifier flips VR-01 green with its proofs.
