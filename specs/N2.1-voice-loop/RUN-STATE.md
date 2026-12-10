# N2.1 run state

**Now:** the re-run `n21-20261210T190959Z` (tag `n21-measured-v2`, commit c4c1a2a, with D-26 recorded before launch) ran clean on Kaggle and is landed complete (b477094). The results are published as preregistered: **prereg FAIL**, on the latency line. Voice-to-voice p50 is 4,878 ms against "under 2.5 seconds". The WER line passes (5.54% against under 8%), and the seeded rerun passes (0 apart). VR-02 stays `building` until the verifier's check; only the verifier flips it green. Nothing was tagged or pushed, and no Kaggle session was started by the builder.

## Results: the re-run (run n21-20261210T190959Z, 2026-12-10)
**Run.** Kaggle 2 x T4, free tier, kernel version 2, finished 2026-12-10T20:15:20Z, 1.089 session hours, $0, every step passed (`failed_step` null, `wer_failed` empty), including the verdict. vllm 0.34.0 (cuda13-pypi) on GPU 1. Kernel output: the zip, `readings.json`, `venv-versions.json`, `venv_check.py`, `vllm.log`, the same set as v1 (L-18).
**Step times (min):**
- install 1.83, smokes 2.24, Piper 3.76, vLLM start 3.37
- eval-v0 11.98, eval-v1 12.16, eval-v2 12.18
- wer-heysquad 9.35, wer-librispeech 7.93
These are inside the 1.1 to 1.5 h estimate.
**Landing.** `python -m vrag.land_voice --tag n21-measured-v2 <zip>`: exit 0, `complete`, 23 files (zip sha256 in `results/raw/n21-20261210T190959Z-landing.json`). The tool recomputes every summary from the turns and spans, and the verdict from the summaries and WER records. Secret scan OK; no hosted endpoint in any file; no audio or weights.

**The verdict** (`results/raw/n21-20261210T190959Z-prereg.json`; readings D-19 to D-24, D-26):

| Prereg line | Threshold | Measured | Result |
| --- | --- | --- | --- |
| Voice-to-voice latency p50, pooled over v0, v1, v2 (300 turns) | under 2,500 ms | 4,878.058 ms (v0 4,844.339, v1 4,878.058, v2 4,874.787) | **FAIL** (2,378 ms over) |
| ASR word error rate, HeySQuAD_human validation, corpus, all 4,158 rows | under 8% | 5.54% (2,378 of 42,916 words; mean per row 5.88%) | **PASS** |
| Seeded rerun, v1 against v0 | within 2 points | 0 apart on correctness and grounded-correct | **PASS** |
| Answer correctness and grounded-correct | 80% and 90% (N1.1's bars) | 73 and 66 of 100 | reported, not judged (`voice_quality: report`, D-19) |
| **Prereg as a whole** | | | **FAIL** (`prereg_pass` false) |

**Reported, not judged:**
- LibriSpeech test-clean 2.12% (1,114 of 52,576), next to the card's 1.93% (no bound, D-24).
- The 52 suspect HeySQuAD rows 64.68% (337 of 521).
- The loop's own WER on the Piper audio 6.76% (297 of 4,395 words over the three repeats).
- Both WER records are the same counts as run 1's, so the ASR is deterministic on these sets.

**Voice quality, reported next to N1.1's text results:**

| | Voice (v0; v1 and v2 identical) | N1.1 text (r0) |
| --- | --- | --- |
| Correct | 73 of 100 | 88 of 100 |
| Grounded-correct | 66 of 100 | 68 of 100 |
| Citation check pass | 85 of 100 | 81 of 100 |
| Retrieval hit at k | 0.97 | 0.99 |

Sources: `results/raw/n21-20261210T190959Z-v0/summary.json` and `results/raw/n11-20261209T131404Z-r0/summary.json` (`citation_check_pass_rate`, `retrieval_hit_at_k`).

- The 15 failed-check answers per repeat were spoken as the fallback line and scored as failed (D-20). 0 ASR, LLM or TTS errors, 0 bad audio.

**Where the 4.9 s goes** (`python3 tools/n21_stage_breakdown.py --run n21-20261210T190959Z`; tests/test_n21_results.py checks it):
- Pooled nearest-rank percentiles over 300 turns. Voice-to-voice runs from the end of the question to the first answer audio, and the answer is spoken only after the whole answer passes the citation check, so the whole LLM generation is on the path.
- Per-stage p50s do not add up to the voice-to-voice p50; the means do, so the shares are of the mean.
- The last column is the turn at the pooled p50 itself (one turn, 4,878.1 ms).

| Part of voice-to-voice | p50 ms | p95 ms | mean ms | share of mean | median turn ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| ASR (Parakeet TDT 0.6B v3, fp32, batch) | 147.2 | 181.9 | 148.6 | 2.9% | 150.2 |
| embed the transcript | 23.5 | 26.1 | 23.8 | 0.5% | 23.1 |
| search | 2.6 | 2.8 | 2.7 | 0.1% | 2.6 |
| rerank | 816.5 | 1,077.3 | 843.3 | 16.6% | 836.4 |
| LLM to first token | 1,194.5 | 2,324.9 | 1,294.5 | 25.5% | 1,839.2 |
| LLM, first token to last | 2,174.8 | 4,683.0 | 2,395.9 | 47.2% | 1,577.7 |
| citation check | 1.0 | 2.0 | 1.1 | 0.0% | 0.7 |
| TTS to first audio (Kokoro-82M) | 340.0 | 618.2 | 366.6 | 7.2% | 447.8 |
| between stages | 0.4 | 0.4 | 0.4 | 0.0% | 0.4 |
| **voice-to-voice** | **4,878.1** | 8,006.8 | 5,076.8 | 100% | 4,878.1 |
| voice-to-voice, answered turns only (255) | 4,996.8 | 8,035.8 | 5,146.3 | | |

- The LLM is about 73% of the mean (3.69 s): 1.29 s to the first token and 2.40 s more to the last.
- The reranker is 17% (0.84 s), TTS to first audio 7%, ASR 3%. Retrieval (embed and search) is 0.5%.
- These are the targets for N3.1: streaming the answer to TTS (which needs the owner's speak-mode decision), a shorter prompt or answer, a cheaper or smaller rerank step, and streaming ASR. Measured here, not decided here.
- Per-repeat stage p50s are each summary's `latency_ms` (v0: ASR 141.1, embed 22.6, search 2.6, rerank 810.3, LLM 3,462.1 with TTFT 1,194.2, citation check 1.0, TTS to first audio 339.6, voice-to-voice 4,844.3).

**The D-25 fix on the real stack.**
- The speech smoke loaded in the run's order and peaked at 12,172.7 of 14,911.7 MiB on GPU 0 (11.89 GiB), leaving 2,739.0 MiB free against the 1,024 MiB headroom bar (`gpu_memory` in `results/raw/n21-20261210T190959Z-speech-smoke.json`). The plan said about 12.1 GiB.
- D-25's reopen condition, a smoke peak over 13 GiB, is **not met**. eval-v0 to eval-v2 all ran.
- The fix worked on the real stack (torch 2.14.0+cu130, sentence-transformers 6.3, transformers 5.22.2): fp16 was kept for both backends, as in N1.1.

**Gates after the re-run's records (2026-12-11, judged by exit status):**
- `uv run ruff check .`: exit 0.
- `python3 harness/node_converge.py N2.1`: exit 0, RESULT PASS at d62744d. claims-work, eligibility, secrets, conftest, lint, tests (the full suite), changed-tests and records pass. proofs and proofs-run skip, because VR-02 is not green.
- Dry run with VR-02 treated as green in memory only (scratch script, catalog not edited): proofs PASS ("1 green rows, every dimension proven"); proofs-run PASS ("3 proof tests ran and passed, each checked by name"); exit 0.

**What comes next:** the verifier's check of the results and the records (task 15). Only the verifier flips VR-02 green. The owner-written decisions in docs/decisions.md are the owner's.

## Run 1: n21-20261210T160806Z (landed partial, 2026-12-10)
- `vrag.land_voice --tag n21-measured-v1`: exit 0, `partial`, 10 files. `failed_step` is `eval-v0` (exit 1 after 0.55 min). `eval-v1`, `eval-v2` and the verdict did not run: no repeat summary, no `prereg.json`, no verdict.
- **Measured on this run, reported as measured (records complete and clean at their pins, `wer_failed` empty):**
  - HeySQuAD_human validation: corpus WER 5.54% (2,378 errors in 42,916 reference words, 4,158 rows, 0 ASR errors, 1 empty transcript; mean of per-row WERs 5.88%; 7.24 h of audio in 8.5 min of ASR).
  - LibriSpeech test-clean: 2.12% (1,114 of 52,576, 2,620 rows), next to the card's 1.93%.
  - The 52 suspect HeySQuAD rows: 64.68% (337 of 521), reported (D-24).
  - The prereg's verdict was not computed for this run, because it needs the three repeats. So the WER line is not judged on this run, and nothing is said here about the voice-loop latency or the quality lines: there is no data for them.
- Setup steps all passed: install 2.02 min (cuda13-pypi, vllm 0.34.0, torch 2.14.0+cu130), backend smoke (fp16 kept, agreement 0.999999 and 1.0, as N1.1), speech smoke (WER 0.0, GPU 0 peak 14173.4 of 14911.7 MiB), Piper question audio 3.63 min, vLLM on GPU 1 up in 3.43 min, LLM smoke.
- **Root cause (L-20):** GPU 0 held only the eval process: the OOM line says "this process has 14.50 GiB" of 14.56, with 58.8 MiB free, and vLLM's own log shows it on GPU 1 with 14.41 GiB free there at start. The eval loads, in order, from the Hub API's parameter counts:

  | Model | GiB |
  | --- | --- |
  | Parakeet, fp32 | 2.34 |
  | Kokoro, fp32 | 0.30 |
  | Embedder, fp16 | 2.30 |
  | Embedder's fp32 reference copy | 4.60 |
  | Reranker, fp16 | 2.30 |
  | Reranker's fp32 reference copy | 4.60 |

  With the copies freed, the peak is 11.85 GiB. The failure came with 14.37 GiB allocated by PyTorch during the reranker's copy, which is only possible with the embedder's copy still allocated: 11.85 GiB resident, plus 2.52 of the 4.60 GiB copy. The full load needs 16.45 GiB. The smoke's 14173.4 MiB is 13.81 GiB, that is both fp16 models and both copies in the smoke's old order (embed and rerank first). Each copy freed would give 9.2 GiB.
  - So the reference copies were not freed when the next model loaded. `_release` ran while `pick_precision` still held the copy.
  - N1.1 (embed and rerank on GPU 0, no ASR or TTS) needs 13.81 GiB even with both copies kept, which fits the T4. That is why it never showed.
- Compute log row added (0.484 h, $0, Kaggle). The downloaded kernel output holds only the zip, `readings.json`, `venv-versions.json`, `venv_check.py` and `vllm.log`, next to the kernel log: no clone and no `.git` (L-18).

## Gates after the fix (2026-12-10, judged by exit status)
- Full suite (`HF_HUB_OFFLINE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest -q -c pyproject.toml -o addopts=`) at bb7a789 plus the records: exit 1, 1188 passed and 55 errors, all in tests/test_n21_land.py. Its fixture still cut the fake remote at `n21-measured-v1` while the notebook now clones v2, so the fake clone failed (exit 128). The fixture's tag was moved to v2 (125088b); test_n21_land.py then gave exit 0, 55 passed. A first full run was cut off by a pause with no summary.
- `uv run ruff check .`: exit 0.
- `python3 harness/node_converge.py N2.1`: exit 0, RESULT PASS at 2d75ce5. Gates claims-work, eligibility, secrets, conftest, lint, tests (the full suite), changed-tests and records pass; proofs and proofs-run skip, with no green row yet. VR-02 stays `building`. No tag, no push, no Kaggle.

## The fix (D-25, L-20; no owner question: no prereg reading, device, precision or check changes)
- `backends.pick_precision` drops every reference to the copy it discards, `_release` moves its tensors to the meta device, and `_collect` runs gc and `empty_cache`, before it returns. Planned peak on GPU 0: 11.85 GiB, with 7.25 GiB resident, of 14.56 GiB.
- The speech smoke loads ASR, TTS, then embed and rerank (the run's order). It fails when its peak leaves under 1 GiB of the GPU. The failed run's smoke peak would have failed it.
- `vrag.gpu_plan`: the notebook's GPU memory plan. A notebook end-to-end test checks every command it runs, with its `CUDA_VISIBLE_DEVICES`, against a T4 next to vLLM's 0.85 of GPU 1.
- The three review minors:
  - `prereg_pass` is false when a judged line failed, even with WER not judged (voice_eval.py).
  - decisions.md (D-23 addendum) and spec.md no longer name a check flag the suspect-row tool lacks. A test checks the flags the docs give the tool.
  - The suspect-row tool reads the pinned parquet (`--source parquet`, or `auto` when the head has moved). Checked on the real pinned files (downloaded to a scratch cache, never committed): 4,158 rows, 52 suspect, the committed input sha256, "suspect list: OK".
- Break pass on the new guards (each break applied, its tests run, the code restored), 11 breaks: collect before the reference is dropped, no collect, a backend not collecting, no meta move, the smoke's old order, the headroom not failing the smoke, the old `prereg_pass`, the plan always keeping the copies, no parquet fallback, `compare` checking the source, and vLLM on GPU 0 in the notebook. Every break fails its tests.

## What is built (CPU part)
- Speech models (D-17), read from the Hugging Face API on 2026-12-09 with no weights downloaded: ASR nvidia/parakeet-tdt-0.6b-v3 (CC-BY-4.0, `541d1f99c6b0c3cd0b11a95167540bb8edefd82b`) through transformers 5.22.2's `AutoModelForTDT`; TTS hexgrad/Kokoro-82M (Apache-2.0, `f3ff3571791e39611d31c381e3a41a3af07b4987`) with kokoro 0.9.4, voice `af_heart`. parakeet v2 is excluded: its repo has only a `.nemo` file, so it needs NeMo.
- The voice loop (`vrag.voice`): ASR, N1.1's pipeline with the LLM streamed for the time to first token, the citation check, then TTS of the checked answer without its labels. One span per stage (`asr`, `embed`, `search`, `rerank`, `llm` + `ttft_ms`, `cite`, `tts` + `ttfa_ms`), and voice-to-voice from the end of the question to the first answer audio on one clock.
- WER (D-18), the spoken question set `data/questions/k8s_voice_v1.jsonl` (100 rows, rule `vrag-spoken-1`), the question audio check (`check-audio`) and maker (`make-audio`, `--tts fake` or `--tts piper`, D-22), the WER sets (`vrag.wer_sets`, `voice_eval wer-set`: HeySQuAD_human validation judged, LibriSpeech test-clean reported, D-22), the voice run (exit 3 on any error count, exit 4 after 3 errored turns in a row or a failed warm-up), the summary, the speech smoke, the readings check and the verdict (`vrag.voice_eval`).
- The landing check of the Kaggle zip (`vrag.land_voice`), the local push-to-talk demo (`python -m vrag.demo --fake`), the notebook `notebooks/kaggle/n21_voice_loop.ipynb` (drafted, not run) and its lock `notebooks/kaggle/venv-n21-cuda13.txt` (the N1.1 lock plus 54 packages, all 204 N1.1 pins unchanged; 258 pins since piper-tts and pyarrow were added, D-23).
- Piper for the loop's question audio (`vrag.tts_questions`, D-22): piper-tts 1.9.0, `en_US-ljspeech-high` at rhasspy/piper-voices `3aa81dc90fa03bbac332095ba85e1f705d495d13`, every voice file checked against its sha256 before it loads, CPU only.

## Gates after D-24 and pre-run review 3 (2026-12-10, judged by exit status)
- `HF_HUB_OFFLINE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest -q -c pyproject.toml -o addopts=` at 851941f: exit 0, 1209 passed. The full suite passed again inside converge's tests gate at bf3b62c, after one new test was added.
- `uv run ruff check .`: exit 1 at 851941f (two RUF100 unused `noqa` in tools/heysquad_suspect_rows.py, committed in 46a318e, where ruff had been run on src only); after the fix, exit 0 (bf3b62c).
- Break pass on the new guards (each break applied, its tests run, the code restored), 19 breaks: the suspect-list sha256 check, the rule's `<` and its distinct-word share (against the token share), the checkpoint every 200 rows and on a failure, the atomic write, soft WER steps, WER after a loop failure, LibriSpeech never vetoing, not-judged never reading as a fail, land's `wer_failed` acceptance, refusal, partial status and shape check, the pins read at the commit, file_pins unlike the commit's, a WER set unlike the commit's, and the speech smoke loading the backends and recording the GPU peak. 17 failed their tests at once. Two still passed: the atomic write, and dropping `needs=WER_NEEDS`. Both now have a test (bf3b62c) and fail under their break.
- `python3 harness/node_converge.py N2.1`: exit 0, RESULT PASS at bf3b62c (claims-work, eligibility, secrets, conftest, lint, tests, changed-tests, records pass; proofs and proofs-run skip: no green row yet).
- VR-02 stays `building`; its three proofs are unchanged. No tag, no push, no Kaggle session.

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

D-24 (2026-12-10, about 09:35Z, the owner's answers in the question widget): "Keep all, report the 52 (Recommended)" and "Report only, no bound (Recommended)". Every HeySQuAD row stays judged; the WER on the frozen list of 52 of 4,158 suspect rows (data/wer/heysquad_suspect_rows_v1.json) is reported, not judged; LibriSpeech is reported with no bound. Readings `wer_suspect_rows: report`, `wer_check_bound: none`; prereg amendment 2. The reviewer's disclosure (40 judged rows scored on CPU, 7.2% on those 40, not a result) is in D-24; nothing is excluded, so it changes no rule.

## What happens next, in order
1. ~~A review of the fix~~ (pre-run review 4, READY), ~~the tag `n21-measured-v2`~~ (on c4c1a2a), ~~D-26~~, ~~the re-run~~ (n21-20261210T190959Z, landed complete, prereg FAIL on latency).
2. The verifier's check of the results and the records. Only the verifier flips VR-02 green (task 15).

## Re-run plan (tag n21-measured-v2)
- One Kaggle session, 2 x T4, free, $0.
- Expected about 1.1 to 1.5 session hours (2.2 to 3.0 T4 GPU-hours), from run 1's measured step times: setup through `llm-smoke` 11.8 min, the WER sets 16.6 min, and the three repeats, never measured, about 12 to 15 min each (N1.1's text repeats took 10.7 min).
- Worst case 8.1 session hours (the budgets, 484 min, unchanged), or 16.1 with one retry. A repeat of the memory failure now stops at `speech-smoke`, about 10 min in.

## Run plan (measured part, later, in the GPU queue order)
- One Kaggle session, 2 x T4, free tier, $0. Expected about 1.5 to 2.1 session hours (about 3 to 4.2 T4 GPU-hours): the earlier 1.0 to 1.3 h, plus Piper on the CPU (2 to 5 min), the speech smoke with embed and rerank loaded (1 to 2 min), and the two WER sets, now after the loop (about 1.1 GB of parquet, 6,778 utterances, roughly 12 h of audio; estimated 10 to 25 min each, never measured). Worst case 8.1 session hours (about 16.1 T4 GPU-hours), the sum of the step budgets, under the 9 h deadline (spec.md, "GPU-hour estimate"); the reorder changed no budget. A WER set killed at its budget now costs only itself: its rows up to the last 200-row checkpoint land as partial.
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
- 2026-12-10: the owner's answers to OD-1 and OD-2 recorded as D-24, with the pre-run reviewer's disclosure (65f5ad9). Tests first (137760b). The suspect-row list frozen (52 of 4,158; the rule and the reviewer's token-weighted 48 stated, L-12), with tools/heysquad_suspect_rows.py, prereg amendment 2 and two readings (46a318e). Then the review fixes: WER after the loop, soft, checkpointed every 200 rows, the verdict gated only on the judged record, the speech smoke with embed and rerank and GPU 0's peak, the landing reading the pins at the commit (D-23 addendum).
- 2026-12-10: run n21-20261210T160806Z (tag n21-measured-v1) on Kaggle: eval-v0 out of memory on GPU 0. Both WER sets complete; landed partial (1c8ea90); compute log. Cause found from the run's own records (L-20). Tests first (81389df; every new test failed, and the notebook tests failed on the tag until the notebook moved to v2). One existing assertion corrected, not weakened: test_n21_backends asserted the smoke loads the backends first, which was the bug. It now asserts the run's order. The fix (fc12e35), the tool (bb7a789), records (D-25, L-20).
- 2026-12-10: the re-run n21-20261210T190959Z (tag n21-measured-v2, D-26) ran clean on Kaggle (1.089 h, $0) and is landed complete (b477094). Prereg FAIL on latency (p50 4,878 ms), WER PASS (5.54%), rerun PASS. Speech smoke peak 12,172.7 MiB: D-25's fix held, and its reopen condition is not met. Tests first for the stage breakdown (6c47781; the two breakdown tests failed, the two verdict tests passed against the committed records), then tools/n21_stage_breakdown.py (6bea350). No new lesson: nothing went wrong in this run or its landing.
- 2026-12-11: the verifier's check returned FAIL with one blocker and four minors; it recomputed every published number and all of them hold, so no result changed. Blocker: tools/n21_stage_breakdown.py used vrag.voice_eval's own percentile and repeats to check what that code had computed. It now has its own nearest-rank and imports nothing from vrag. Tests first (f75d632), then the tool (e812e87); a break, round for ceil, fails the tests. Minors: N1.1's citation-check pass and retrieval hit at k in the quality table (from its r0 summary), the smoke's free memory against the 1,024 MiB bar, the changelog's fallback count, and the VR-02 catalog note rewritten for the measured runs, with the status left `building` for the verifier.
  - While break-checking, `git checkout` on the tool also discarded the uncommitted fix. It was reapplied and committed at once. No committed file was affected.
- 2026-12-11: fresh verifier: PASS on re-check at 4b6c14d.
  - The first pass found one blocker: the breakdown tool imported vrag's percentile. It was fixed in e812e87, plus four minors in 4b6c14d.
  - The verifier recomputed independently:
    - the landing is byte-identical to the run's zip, and the prereg sha256 is pinned;
    - the verdict: p50 4878.058 ms FAIL, WER 2378/42916 = 5.54% PASS, re-run diff 0 PASS, quality not judged, prereg_pass false;
    - the stage breakdown.
  - Proofs and proofs-run with VR-02 green in memory: PASS, 3 proof tests by name.
  - VR-02 is flipped to green: the node is complete, and its prereg verdict is published as FAIL on latency.
  - Nits for later: an edge case like [1,2,3,4,5] at p=50 in the tool's nearest-rank test, so a round-for-ceil break is caught without the run data; and string imports (importlib) are not seen by the AST import test.

