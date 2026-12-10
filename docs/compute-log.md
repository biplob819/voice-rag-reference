# Compute log

Every GPU session, free or paid.

| Date | Provider | GPU | Hours | Cost (USD) | What ran | Run IDs |
| --- | --- | --- | --- | --- | --- | --- |
| 2026-12-09 | Kaggle (free tier) | 2 x Tesla T4 (driver 580.178.04) | 0.617 | 0 | N1.1 text RAG baseline on Qwen/Qwen3-4B-Instruct-2507: baseline, seeded rerun, no-rerank run; tag n11-measured-v2 (commit 0831fe0), kernel biplob819/voice-rag-reference-n11-text-rag; vllm 0.34.0 (cuda13-pypi); all steps passed; prereg FAIL (answer correctness 88/100 PASS, grounded-correct 68/100 FAIL against 90), rerun within 2 PASS (0 apart) | n11-20261209T131404Z-r0, n11-20261209T131404Z-r1, n11-20261209T131404Z-norerank |
| 2026-12-10 | Kaggle (free tier) | 2 x Tesla T4 (driver 580.178.04) | 0.484 | 0 | N2.1 voice loop, tag n21-measured-v1 (commit 4671c4b), kernel biplob819/voice-rag-reference-n21-voice-loop; vllm 0.34.0 (cuda13-pypi) on GPU 1; PARTIAL: eval-v0 failed (exit 1 after 0.55 min, torch.OutOfMemoryError on GPU 0 while the reranker's fp32 reference copy loaded; the embedder's fp32 reference copy was still allocated, L-20), so eval-v1, eval-v2 and the verdict did not run; wer-heysquad (9.01 min) and wer-librispeech (7.61 min) ran after it, complete and clean: HeySQuAD_human validation corpus WER 5.54% (2378/42916, 4,158 rows), LibriSpeech test-clean 2.12% (1114/52576, 2,620 rows, reported next to 1.93%); no voice-loop latency or quality data; no verdict | n21-20261210T160806Z |
