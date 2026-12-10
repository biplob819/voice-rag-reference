# N2.1 tasks

## CPU part (this build)
1. Write the failing tests: audio round-trip, WER (normaliser, alignment, aggregates), spoken question set, question audio manifests, streaming LLM and time to first token, the voice loop and its spans, every error path, the voice summary and verdict, the owner readings, the landing check, the demo, the notebook as written and end to end. Record how many fail before the code.
2. Build audio, asr, tts, voice, voice_eval, voice_prereg, land_voice, demo and the LLM streaming call until they pass.
3. Make `data/questions/k8s_voice_v1.jsonl` with the fixed rule (D-18).
4. Check each speech model's licence and pin its commit from the Hugging Face API (no weights); record in DATA_CARD and D-17.
5. Lock the venv (`tools/lock_kaggle_venv_n21.sh`) on top of the N1.1 lock; check that every shared pin is unchanged.
6. ~~Run the real Parakeet and Kokoro classes on random-weight copies on CPU (`tools/speech_code_check.py`).~~ Not done: no torch, kokoro or misaki in the laptop environment. Moved to the pre-run review on the Kaggle image (task 12).
7. Draft `notebooks/kaggle/n21_voice_loop.ipynb` (not run).
8. Break the code under each proof, confirm the proof fails, restore.
9. Run `python3 harness/node_converge.py N2.1` until it passes; record D-17, D-18, the changelog `[N2.1]` and RUN-STATE.

## Before the measured run
10. ~~The owner answers the open decisions (RUN-STATE). The builder records them (a new D entry) and sets `vrag.voice_prereg.READINGS` from them, and nothing else.~~ Done 2026-12-09: D-19; READINGS set; the recording kit in `docs/recording/`.
11. ~~The owner's recordings (D-19).~~ Withdrawn by D-21 and D-22 (2026-12-10): no recordings. Rebuilt for D-22 instead: 11a tests first (8b0bb2a); 11b the dated prereg amendment and readings (0f2307a); 11c `vrag.wer_sets`, `vrag.tts_questions`, voice_eval and land_voice (676fd34); 11d the notebook (f08aeaf); 11e the lock with piper-tts and pyarrow (100cd0f); 11f DATA_CARD (D-22 pins and licences); 11g the recording kit retired (825737c); 11h records, D-23, break checks, converge.
12. Pre-run review of the notebook on the real stack (L-9): the real Parakeet and Kokoro classes (`vrag.asr.ParakeetASR`, `vrag.tts.KokoroTTS`) against the real packages, Kokoro and misaki on the Kaggle image (spaCy model, espeak fallback), Parakeet through transformers 5.22.2 on a T4, GPU 0 memory with embed, rerank, ASR and TTS together, the budgets. For D-22 also: real Piper (`vrag.tts_questions.PiperQuestionTTS`) and onnxruntime 1.32.0 against the lock's numpy, pyarrow on the real HeySQuAD and LibriSpeech parquet (the audio struct), soundfile on FLAC, the WER-set run time against its 60 min budgets, disk for about 1.1 GB of parquet, and the open items in spec.md (OD-1, OD-2; answered in D-24).
12b. ~~Pre-run review 3 of df8d944 (READY, 2 majors, 5 minors) and the owner's answers (D-24).~~ Done 2026-12-10: D-24 (65f5ad9); tests first (137760b); the suspect list, tool and prereg amendment 2 (46a318e); WER after the loop, soft and checkpointed, the verdict gated only on the judged record, speech smoke with embed and rerank, pins read at the commit (D-23 addendum).
13. Tag the reviewed commit (`n21-measured-v1`); the notebook clones the tag. Push only under D-16 (a READY review) or an explicit go.

## Measured part (GPU turn)
14. Run the notebook on Kaggle T4 x2 (Save Version, Save & Run All). Check the zip with `python -m vrag.land_voice <zip> --check`, then land it with `python -m vrag.land_voice <zip>`; log the session in docs/compute-log.md; commit `results/raw/<run>-*`. List the kernel's saved output after the run (L-18).
14a. ~~Run 1 at n21-measured-v1~~: run n21-20261210T160806Z, 2026-12-10, partial: eval-v0 out of memory on GPU 0 (L-20); both WER sets complete; landed; compute log. Fixed tests first (D-25): 81389df tests, fc12e35 the fix, bb7a789 the tool. Next: a review of the fix, the tag n21-measured-v2, and the re-run.
14b. ~~The re-run at n21-measured-v2~~: run n21-20261210T190959Z, 2026-12-10, complete, landed (b477094); prereg FAIL on latency, WER and rerun PASS; per-stage breakdown in RUN-STATE (tools/n21_stage_breakdown.py).
15. Compare with the prereg: publish pass or fail; hand off to the verifier. Only the verifier flips VR-02 green.
