# N2.1 run state

**Now:** the CPU part is rebuilt for the owner's design D-22 (2026-12-10) and converged (gates below). No owner recordings are needed: the judged WER is on HeySQuAD_human validation and LibriSpeech test-clean is reported, both fetched from the Hub at pinned commits in the session, and the loop hears Piper's audio of the 100 questions. VR-02 stays `building`: nothing is measured yet. The measured run waits for a fresh pre-run review (L-9; task 12, now with the D-22 items), then the tag `n21-measured-v1`. Nothing was run on a GPU, nothing was tagged or pushed, no Kaggle session was started, and no weights, audio or dataset files were downloaded (only Hub and PyPI metadata, the small Piper config and card, and the datasets-server text rows for the probe in spec.md OD-1).

## What is built (CPU part)
- Speech models (D-17), read from the Hugging Face API on 2026-12-09 with no weights downloaded: ASR nvidia/parakeet-tdt-0.6b-v3 (CC-BY-4.0, `541d1f99c6b0c3cd0b11a95167540bb8edefd82b`) through transformers 5.22.2's `AutoModelForTDT`; TTS hexgrad/Kokoro-82M (Apache-2.0, `f3ff3571791e39611d31c381e3a41a3af07b4987`) with kokoro 0.9.4, voice `af_heart`. parakeet v2 is excluded: its repo has only a `.nemo` file, so it needs NeMo.
- The voice loop (`vrag.voice`): ASR, N1.1's pipeline with the LLM streamed for the time to first token, the citation check, then TTS of the checked answer without its labels. One span per stage (`asr`, `embed`, `search`, `rerank`, `llm` + `ttft_ms`, `cite`, `tts` + `ttfa_ms`), and voice-to-voice from the end of the question to the first answer audio on one clock.
- WER (D-18), the spoken question set `data/questions/k8s_voice_v1.jsonl` (100 rows, rule `vrag-spoken-1`), the question audio check (`check-audio`) and maker (`make-audio`, `--tts fake` or `--tts piper`, D-22), the WER sets (`vrag.wer_sets`, `voice_eval wer-set`: HeySQuAD_human validation judged, LibriSpeech test-clean reported, D-22), the voice run (exit 3 on any error count, exit 4 after 3 errored turns in a row or a failed warm-up), the summary, the speech smoke, the readings check and the verdict (`vrag.voice_eval`).
- The landing check of the Kaggle zip (`vrag.land_voice`), the local push-to-talk demo (`python -m vrag.demo --fake`), the notebook `notebooks/kaggle/n21_voice_loop.ipynb` (drafted, not run) and its lock `notebooks/kaggle/venv-n21-cuda13.txt` (the N1.1 lock plus 54 packages, all 204 N1.1 pins unchanged; 258 pins since piper-tts and pyarrow were added, D-23).
- Piper for the loop's question audio (`vrag.tts_questions`, D-22): piper-tts 1.9.0, `en_US-ljspeech-high` at rhasspy/piper-voices `3aa81dc90fa03bbac332095ba85e1f705d495d13`, every voice file checked against its sha256 before it loads, CPU only.

## Gates after D-22 (2026-12-10, judged by exit status)
- `HF_HUB_OFFLINE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest -q -c pyproject.toml -o addopts=`: exit 1 first (1171 passed, 1 failed: test_w01_scaffold's DATA_CARD check refused the new rows' licence cells, which were prose, not the exact `A + B` form). After the cells were fixed: exit 0 (the affected files 89 passed; the full suite passed inside converge's tests gate).
- `uv run ruff check .`: exit 0.
- `python3 harness/node_converge.py N2.1`: exit 0, RESULT PASS at b16c530 (claims-work, eligibility, secrets, conftest, lint, tests, changed-tests, records pass; proofs and proofs-run skip: no green row yet).
- `python3 tools/check_n21_pins.py`: exit 0 (every D-22 pin re-read from the Hub API and PyPI matches).
- VR-02 stays `building`; its three proofs are unchanged.

## Gates after D-19 (2026-12-09, judged by exit status)
- `HF_HUB_OFFLINE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest -q -c pyproject.toml -o addopts=`: exit 0, 1107 passed.
- `uv run ruff check .`: exit 0.
- `python3 harness/node_converge.py N2.1`: exit 0, RESULT PASS at a049f37 (proofs and proofs-run skip: no green row yet).

## Gates (2026-12-09, at the first converge, judged by exit status)
- `HF_HUB_OFFLINE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest -q -c pyproject.toml -o addopts=`: exit 0, 1078 passed.
- `uv run ruff check .`: exit 0.
- `python3 harness/node_converge.py N2.1`: exit 0, RESULT PASS (claims-work, eligibility, secrets, conftest, lint, tests, changed-tests, records pass; proofs and proofs-run skip: no green row yet).
- Break checks: each VR-02 proof fails under a break of the code it proves, and passes again when restored: alignment counts (2 breaks), the spoken answer without labels and voice-to-voice from the start of ASR (2 breaks), the hosted-LLM refusal; also the landing hosted scan, the landing WER recompute, the strict WER bar and the readings gate.

## Owner decisions (answered 2026-12-09, D-19; changed by D-20, D-21 and D-22)
The owner's answers in the question widget, 2026-12-09 at about 17:20Z, word for word in D-19: "I record, private (Recommended)"; "Parakeet v3 + Kokoro (Recommended)"; "Accept all (Recommended)". `READINGS` = `question_audio: recorded`, `wer_aggregate: corpus`, `latency_pooling: pooled`, `speak_mode: after-check`, `voice_quality: report`, `speech_models: confirmed`. The audio lives in a private Kaggle dataset; only its checksum manifest is committed.

The owner's answers of 2026-12-10 at about 03:20Z, word for word in D-20: "Speak a fixed fallback (Recommended)"; "No reuse granted (Recommended)". `speak_mode` is now `after-check-pass`: a failed answer is never spoken, `vrag.voice.FALLBACK_TEXT` is, and the turn scores as failed (spec, "Fallback turns"). The dataset licence is `copyright-authors`.

Settled by D-20: the question set has 100 questions, not 102 (the warm-ups reuse the questions); the gap between "only after the citation check passes" and the built mode is closed by the fallback.

D-21 (2026-12-10, about 08:10Z): the owner will not record the questions. D-22 (about 08:40Z, "A, go with the recommended design"): the 8% WER line is judged on HeySQuAD_human validation (all rows, pinned commit, reference `question`, corpus WER); LibriSpeech test-clean is reported; the loop's latency and quality use the 100 questions said by Piper `en_US-ljspeech-high`, their WER reported. `READINGS` now has `wer_set: heysquad-human-validation`, `wer_check: librispeech-test-clean`, `loop_audio: piper-ljspeech-high` in place of `question_audio`; the others are unchanged. The recording dataset's licence (D-20) no longer applies: there is no dataset.

Open for the owner, decided by D-22 as built: OD-1 (HeySQuAD rows that may not match their question) and OD-2 (what a LibriSpeech number far from 1.93% means), in spec.md with options and a recommendation. Neither blocks the review.

## What happens next, in order
1. The owner reads OD-1 and OD-2 in spec.md (nothing is needed unless the owner reopens either).
2. A fresh pre-run review of the notebook on the real stack (L-9, task 12), with the D-22 items.
3. The tag `n21-measured-v1` on the reviewed commit, then the run (free Kaggle; starts after the review, as the owner's standing rule says).

## Run plan (measured part, later, in the GPU queue order)
- One Kaggle session, 2 x T4, free tier, $0. Expected about 1.5 to 2.1 session hours (about 3 to 4.2 T4 GPU-hours): the earlier 1.0 to 1.3 h, plus Piper on the CPU (2 to 5 min) and the two WER sets (about 1.1 GB of parquet, 6,778 utterances, roughly 12 h of audio; estimated 10 to 25 min each, never measured). Worst case 8.1 session hours (about 16.1 T4 GPU-hours), the sum of the step budgets, under the 9 h deadline (spec.md, "GPU-hour estimate").
- Allow one more session if the first fails a setup step (Kokoro, misaki or Piper on the Kaggle image, GPU 0 memory with four models, the parquet reading). Worst case with it: 16.1 session hours, about 32.3 T4 GPU-hours.
- Before it: the pre-run review (task 12), then the tag.

## Notes for the engineering manager
- ibench (inference-bench at v0.3.0) has no spans or turns schema, so N2.1 keeps vrag's spans format (N1.1 task 6b). Moving both to ibench is an engineering call.
- Runtime speech dependencies include GPL-3.0 (phonemizer-fork, and the espeak-ng library behind espeakng-loader) and LGPL (num2words). They are installed on Kaggle only, never committed. A docker image for N5.1 would distribute them (DATA_CARD). piper-tts 1.9.0 (GPL-3.0-or-later) joins them (D-22, D-23).

## History
- 2026-12-09: spec, criteria and tasks written; node started with `node_start.py N2.1 --mark-building` (cde16f6).
- 2026-12-09: tests first (e278191): 157 cases in 9 files; all 9 files failed at import before the code.
- 2026-12-09: one test input corrected before the verdict code passed it: `test_latency_pooling_readings` used nine values whose nearest-rank p50 is 2600, not the 2000 it asserted. The inputs now give 2000 pooled and 2600 for v2; the assertions are unchanged in strength.
- 2026-12-09: voice loop (1ceeaf7), demo (85a335b), notebook, lock and landing check (4fe2d1e) built; records (a66a131); D-17 and D-18 recorded; DATA_CARD updated. Task 6 (a CPU check of the real speech classes on random weights) was not done: the laptop environment has no torch, kokoro or misaki; it moves to the pre-run review.
- 2026-12-09: two proofs tightened after the break checks: the hosted-LLM run test now sets the readings, so only the hosted check can refuse; the landing WER case now matches the WER check's own message. Converge PASS.
- 2026-12-09: the owner answered the readings (D-19). READINGS set from the answers; docs/prereg.md gained a dated readings line (thresholds unchanged); recording kit (`docs/recording/`: reading list, guide, dataset metadata), `voice_eval record-manifest` and `reading-list`, audio gitignored, the notebook's `question-audio` step moved before the install and checks the dataset against the committed manifest; `land_voice` compares the zip's audio manifest with the committed one.
- 2026-12-10: the owner's answers of 2026-12-10 recorded (D-20). Tests first (2cc3f59), then the fallback: a failed-check answer is never sent to TTS, `FALLBACK_TEXT` is, the tts span and the turn record `fallback`, the turn scores as failed (`text_scores` keeps the text answer's), `n_fallback` and `voice_to_voice_answered` in the summary, the landing check refuses a spoken failed answer. `speak_mode` is `after-check-pass`; the prereg readings line says so. Fallback latency is a builder call, in D-18. Dataset licence `copyright-authors` confirmed.
- 2026-12-10: D-21 and D-22 (the owner). Tests first (8b0bb2a): test_n21_prereg, test_n21_wer_sets, test_n21_tts_questions and test_n21_notebook failed at collection (no `vrag.wer_sets` or `vrag.tts_questions`), test_n21_land at its fixture; tests/test_n21_recording.py removed, its no-audio tests moved. Then the dated prereg amendment and readings (0f2307a); `vrag.wer_sets`, `vrag.tts_questions`, voice_eval and land_voice (676fd34); the notebook (f08aeaf); the lock (100cd0f); DATA_CARD (a205d0b); the recording kit retired (825737c). Builder calls in D-23.
- 2026-12-10: two test inputs corrected before the code passed them, assertions not weakened: in test_n21_prereg, the Piper needle searched the prereg for `piper-tts==1.9.0`, but the amendment's prose says `piper-tts 1.9.0` (the needle is now the package with a space); and one verdict break set the loop WER to 0.0, which changed nothing, so it now sets 0.5.
- 2026-12-10: break pass on the D-22 guards (each break applied, its test run, the code restored): the WER-set sha256 check, the Piper voice sha256 check, the `question` reference field, the record's reference-field check, the verdict judging the HeySQuAD record (not LibriSpeech), the strict bar, the landing and verdict checks of the Piper synthesiser, and the hosted-LLM proof. Every break fails its test. The record's reference-field check survived its first break: no case edited `reference_field`, so one was added (31e767e).
- 2026-12-10: pins re-read before writing: the three Hub commits (both datasets and piper-voices are still at the pinned `sha`), each file's LFS oid, the two small voice files hashed at the revision, and the five new packages' licences from PyPI. A text-only probe of the HeySQuAD validation rows (datasets-server, no audio) found 52 rows whose dataset transcription shares under a quarter of the question's words (spec.md OD-1).
