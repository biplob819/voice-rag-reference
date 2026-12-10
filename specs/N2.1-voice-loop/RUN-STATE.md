# N2.1 run state

**Now:** the CPU part is built and converged (2026-12-09). The owner answered the readings on 2026-12-09 at about 17:20Z (D-19); they are set in `src/vrag/voice_prereg.py`, and the recording kit is in `docs/recording/`. VR-02 stays `building`: nothing is measured yet. The measured run waits for the owner's recordings and their committed manifest, then a pre-run review (L-9), then the tag `n21-measured-v1`. Nothing was run on a GPU, nothing was tagged or pushed, no Kaggle session was started and no weights were downloaded.

## What is built (CPU part)
- Speech models (D-17), read from the Hugging Face API on 2026-12-09 with no weights downloaded: ASR nvidia/parakeet-tdt-0.6b-v3 (CC-BY-4.0, `541d1f99c6b0c3cd0b11a95167540bb8edefd82b`) through transformers 5.22.2's `AutoModelForTDT`; TTS hexgrad/Kokoro-82M (Apache-2.0, `f3ff3571791e39611d31c381e3a41a3af07b4987`) with kokoro 0.9.4, voice `af_heart`. parakeet v2 is excluded: its repo has only a `.nemo` file, so it needs NeMo.
- The voice loop (`vrag.voice`): ASR, N1.1's pipeline with the LLM streamed for the time to first token, the citation check, then TTS of the checked answer without its labels. One span per stage (`asr`, `embed`, `search`, `rerank`, `llm` + `ttft_ms`, `cite`, `tts` + `ttfa_ms`), and voice-to-voice from the end of the question to the first answer audio on one clock.
- WER (D-18), the spoken question set `data/questions/k8s_voice_v1.jsonl` (100 rows, rule `vrag-spoken-1`), the question audio check (`check-audio`) and maker (`make-audio`, fake synthesiser only), the voice run (exit 3 on any error count, exit 4 after 3 errored turns in a row or a failed warm-up), the summary, the speech smoke, the readings check and the verdict (`vrag.voice_eval`).
- The landing check of the Kaggle zip (`vrag.land_voice`), the local push-to-talk demo (`python -m vrag.demo --fake`), the notebook `notebooks/kaggle/n21_voice_loop.ipynb` (drafted, not run) and its lock `notebooks/kaggle/venv-n21-cuda13.txt` (the N1.1 lock plus 49 packages, all 204 N1.1 pins unchanged).

## Gates after D-19 (2026-12-09, judged by exit status)
- `HF_HUB_OFFLINE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest -q -c pyproject.toml -o addopts=`: exit 0, 1107 passed.
- `uv run ruff check .`: exit 0.
- `python3 harness/node_converge.py N2.1`: exit 0, RESULT PASS at a049f37 (proofs and proofs-run skip: no green row yet).

## Gates (2026-12-09, at the first converge, judged by exit status)
- `HF_HUB_OFFLINE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest -q -c pyproject.toml -o addopts=`: exit 0, 1078 passed.
- `uv run ruff check .`: exit 0.
- `python3 harness/node_converge.py N2.1`: exit 0, RESULT PASS (claims-work, eligibility, secrets, conftest, lint, tests, changed-tests, records pass; proofs and proofs-run skip: no green row yet).
- Break checks: each VR-02 proof fails under a break of the code it proves, and passes again when restored: alignment counts (2 breaks), the spoken answer without labels and voice-to-voice from the start of ASR (2 breaks), the hosted-LLM refusal; also the landing hosted scan, the landing WER recompute, the strict WER bar and the readings gate.

## Owner decisions (answered 2026-12-09, D-19)
The owner's answers in the question widget, 2026-12-09 at about 17:20Z, word for word in D-19: "I record, private (Recommended)"; "Parakeet v3 + Kokoro (Recommended)"; "Accept all (Recommended)". `READINGS` = `question_audio: recorded`, `wer_aggregate: corpus`, `latency_pooling: pooled`, `speak_mode: after-check`, `voice_quality: report`, `speech_models: confirmed`. The audio lives in a private Kaggle dataset; only its checksum manifest is committed.

The owner's answers of 2026-12-10 at about 03:20Z, word for word in D-20: "Speak a fixed fallback (Recommended)"; "No reuse granted (Recommended)". `speak_mode` is now `after-check-pass`: a failed answer is never spoken, `vrag.voice.FALLBACK_TEXT` is, and the turn scores as failed (spec, "Fallback turns"). The dataset licence is `copyright-authors`.

Settled by D-20: the question set has 100 questions, not 102 (the warm-ups reuse recorded questions); the gap between "only after the citation check passes" and the built mode is closed by the fallback.

## What the owner does next, in order
1. Record the 100 questions in `docs/recording/questions-to-read.txt`, one `k8s-NNN.wav` per id (16 kHz mono 16-bit), outside the repo (`docs/recording/README.md`, sections 1 and 2).
2. Run `uv run python -m vrag.voice_eval record-manifest --audio-dir <folder>` until it prints OK, then commit `data/questions/k8s_voice_v1_audio_manifest.json` (section 3).
3. Create the private dataset: copy `docs/recording/dataset-metadata.json` into the folder (licence `copyright-authors`, the owner's choice, D-20), `kaggle datasets create -p <folder>` without `-u`, `kaggle datasets status biplob819/vrag-voice-questions`, and check that the page says Private (section 4).
4. Attach `vrag-voice-questions` to the N2.1 notebook (Add Input → Your Datasets) when the run is set up (section 6).
5. Then the pre-run review (task 12), the tag `n21-measured-v1`, and the run.

## Run plan (measured part, later, in the GPU queue order)
- One Kaggle session, 2 x T4, free tier, $0. Estimate about 1.0 to 1.3 session hours (N1.1's run took 0.62 h): setup about 20 min (install with the speech packages, downloads including about 2.5 GB of Parakeet weights, both smokes, snapshot, vLLM start), then 3 repeats of 102 turns at an estimated 6 to 7 s per turn (N1.1's p50: LLM 3.4 s for the full answer, rerank 1.0 s; plus ASR, TTS and the check) is about 35 min. That is about 2 to 2.6 GPU-hours of the two T4s. The step budgets add up to 6.15 h and the session deadline is 9 h, inside Kaggle's 12.
- Allow one more session if the first fails a setup step (Kokoro or misaki on the Kaggle image, GPU 0 memory with four models).
- Before it: the recordings and their committed manifest (D-19), the pre-run review with the real Parakeet and Kokoro classes on the Kaggle image (task 12), then the tag.

## Notes for the engineering manager
- ibench (inference-bench at v0.3.0) has no spans or turns schema, so N2.1 keeps vrag's spans format (N1.1 task 6b). Moving both to ibench is an engineering call.
- Runtime speech dependencies include GPL-3.0 (phonemizer-fork, and the espeak-ng library behind espeakng-loader) and LGPL (num2words). They are installed on Kaggle only, never committed. A docker image for N5.1 would distribute them (DATA_CARD).

## History
- 2026-12-09: spec, criteria and tasks written; node started with `node_start.py N2.1 --mark-building` (cde16f6).
- 2026-12-09: tests first (e278191): 157 cases in 9 files; all 9 files failed at import before the code.
- 2026-12-09: one test input corrected before the verdict code passed it: `test_latency_pooling_readings` used nine values whose nearest-rank p50 is 2600, not the 2000 it asserted. The inputs now give 2000 pooled and 2600 for v2; the assertions are unchanged in strength.
- 2026-12-09: voice loop (1ceeaf7), demo (85a335b), notebook, lock and landing check (4fe2d1e) built; records (a66a131); D-17 and D-18 recorded; DATA_CARD updated. Task 6 (a CPU check of the real speech classes on random weights) was not done: the laptop environment has no torch, kokoro or misaki; it moves to the pre-run review.
- 2026-12-09: two proofs tightened after the break checks: the hosted-LLM run test now sets the readings, so only the hosted check can refuse; the landing WER case now matches the WER check's own message. Converge PASS.
- 2026-12-09: the owner answered the readings (D-19). READINGS set from the answers; docs/prereg.md gained a dated readings line (thresholds unchanged); recording kit (`docs/recording/`: reading list, guide, dataset metadata), `voice_eval record-manifest` and `reading-list`, audio gitignored, the notebook's `question-audio` step moved before the install and checks the dataset against the committed manifest; `land_voice` compares the zip's audio manifest with the committed one.
- 2026-12-10: the owner's answers of 2026-12-10 recorded (D-20). Tests first (2cc3f59), then the fallback: a failed-check answer is never sent to TTS, `FALLBACK_TEXT` is, the tts span and the turn record `fallback`, the turn scores as failed (`text_scores` keeps the text answer's), `n_fallback` and `voice_to_voice_answered` in the summary, the landing check refuses a spoken failed answer. `speak_mode` is `after-check-pass`; the prereg readings line says so. Fallback latency is a builder call, in D-18. Dataset licence `copyright-authors` confirmed.
