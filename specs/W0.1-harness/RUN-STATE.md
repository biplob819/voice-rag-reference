# W0.1 run state

**Now:** done. Next node: N1.1 (text-only RAG on open weights; hosted endpoints as a labelled comparison, D-3).

## History
- 2026-12-05: spec written.
- 2026-12-05: owner set prereg thresholds; node started. Tests taken from inference-bench W0.1 after its verifier fixes (L-2).
- 2026-12-05: criteria gap found: the graph's W0.1 deliverable includes the data choice with licences, but criteria.md did not. Added to VR-00 with test_data_card_names_dataset_and_models_with_licences (fails until DATA_CARD is filled).
- 2026-12-05: data card filled; owner chose the docs and models; NVIDIA terms recorded; owner decided D-2 (public examples from open weights) and D-3 (no NIM-container benchmarks).
- 2026-12-05: verifier FAIL; fixed as L-5 (shared with all four repos). Re-check pending.
- 2026-12-05: re-checks: FAIL (per-bullet terms, pytest.ini) then PASS after L-6. L-7 hardening from the train-to-serve round carried over.
- 2026-12-05: HAR-01, VR-00 green; converge PASS.
