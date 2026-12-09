# N2.1 run state

**Now:** the CPU part is built and converged (2026-12-09). VR-02 stays `building`: nothing is measured yet. The measured run waits for the owner's readings (below; every one is OWNER TO SET in `src/vrag/voice_prereg.py`), then a pre-run review (L-9), then the tag `n21-measured-v1`. Nothing was run on a GPU, nothing was tagged or pushed, no Kaggle session was started and no weights were downloaded.

## What is built (CPU part)
- Speech models (D-17), read from the Hugging Face API on 2026-12-09 with no weights downloaded: ASR nvidia/parakeet-tdt-0.6b-v3 (CC-BY-4.0, `541d1f99c6b0c3cd0b11a95167540bb8edefd82b`) through transformers 5.22.2's `AutoModelForTDT`; TTS hexgrad/Kokoro-82M (Apache-2.0, `f3ff3571791e39611d31c381e3a41a3af07b4987`) with kokoro 0.9.4, voice `af_heart`. parakeet v2 is excluded: its repo has only a `.nemo` file, so it needs NeMo.
- The voice loop (`vrag.voice`): ASR, N1.1's pipeline with the LLM streamed for the time to first token, the citation check, then TTS of the checked answer without its labels. One span per stage (`asr`, `embed`, `search`, `rerank`, `llm` + `ttft_ms`, `cite`, `tts` + `ttfa_ms`), and voice-to-voice from the end of the question to the first answer audio on one clock.
- WER (D-18), the spoken question set `data/questions/k8s_voice_v1.jsonl` (100 rows, rule `vrag-spoken-1`), the question audio check (`check-audio`) and maker (`make-audio`, fake synthesiser only), the voice run (exit 3 on any error count, exit 4 after 3 errored turns in a row or a failed warm-up), the summary, the speech smoke, the readings check and the verdict (`vrag.voice_eval`).
- The landing check of the Kaggle zip (`vrag.land_voice`), the local push-to-talk demo (`python -m vrag.demo --fake`), the notebook `notebooks/kaggle/n21_voice_loop.ipynb` (drafted, not run) and its lock `notebooks/kaggle/venv-n21-cuda13.txt` (the N1.1 lock plus 49 packages, all 204 N1.1 pins unchanged).

## Gates (2026-12-09, judged by exit status)
- `HF_HUB_OFFLINE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest -q -c pyproject.toml -o addopts=`: exit 0, 1078 passed.
- `uv run ruff check .`: exit 0.
- `python3 harness/node_converge.py N2.1`: exit 0, RESULT PASS (claims-work, eligibility, secrets, conftest, lint, tests, changed-tests, records pass; proofs and proofs-run skip: no green row yet).
- Break checks: each VR-02 proof fails under a break of the code it proves, and passes again when restored: alignment counts (2 breaks), the spoken answer without labels and voice-to-voice from the start of ASR (2 breaks), the hosted-LLM refusal; also the landing hosted scan, the landing WER recompute, the strict WER bar and the readings gate.

## Owner decisions open (OWNER TO SET)
Each is one key of `vrag.voice_prereg.READINGS`. The builder sets none of them. Once answered, the builder records the answers (a new D entry) and sets the readings from them, and nothing else, in a commit that also changes `tests/test_n21_prereg.py::test_every_reading_is_owner_to_set_now`.
1. `question_audio`: how are the spoken questions made, and which audio is WER judged on? The prereg says "on the recorded questions".
   - `recorded` (recommended): the owner reads the 100 spoken forms, one 16 kHz mono WAV per id, with a manifest; WER is judged on them. Matches the prereg's words.
   - `synthesised`: a second TTS (not Kokoro) makes them; WER is judged on synthetic speech. Needs a question synthesiser added first (none is built).
   - `synthesised-then-recorded`: synthesised now for latency; WER not judged until recordings exist.
2. If recorded: where does the audio live? Options: a private Kaggle dataset with only the manifest (hashes) committed (recommended; the owner's voice stays off the public repo), or the audio in the repo.
3. `wer_aggregate`: `corpus` (total errors over total reference words; recommended, the usual reading) or `mean` of per-question WERs.
4. `latency_pooling`: `pooled` p50 over all 300 turns of the three repeats (recommended) or `each-repeat` (every repeat's p50 under 2.5 s).
5. `speak_mode`: `after-check` (recommended; built; the PRD's order: answer, check, speak) or `sentence-stream` (speak the first sentence before the check; faster, can speak an answer that then fails the check; not built).
6. `voice_quality`: `report` (recommended; the voice run's answer correctness and grounded-correct are reported next to N1.1's text verdict, which already judged them) or `judge` (judged against the 80% / 90% bars again on voice).
7. `speech_models`: `confirmed` (recommended: Parakeet TDT 0.6B v3 and Kokoro-82M, D-17), or name others (parakeet v2 through NeMo; Magpie TTS).

## Run plan (measured part, later, in the GPU queue order)
- One Kaggle session, 2 x T4, free tier, $0. Estimate about 1.0 to 1.3 session hours (N1.1's run took 0.62 h): setup about 20 min (install with the speech packages, downloads including about 2.5 GB of Parakeet weights, both smokes, snapshot, vLLM start), then 3 repeats of 102 turns at an estimated 6 to 7 s per turn (N1.1's p50: LLM 3.4 s for the full answer, rerank 1.0 s; plus ASR, TTS and the check) is about 35 min. That is about 2 to 2.6 GPU-hours of the two T4s. The step budgets add up to 6.15 h and the session deadline is 9 h, inside Kaggle's 12.
- Allow one more session if the first fails a setup step (Kokoro or misaki on the Kaggle image, GPU 0 memory with four models).
- Before it: the owner's readings, the question audio (if recorded), the pre-run review with the real Parakeet and Kokoro classes on the Kaggle image (task 12), then the tag.

## Notes for the engineering manager
- ibench (inference-bench at v0.3.0) has no spans or turns schema, so N2.1 keeps vrag's spans format (N1.1 task 6b). Moving both to ibench is an engineering call.
- Runtime speech dependencies include GPL-3.0 (phonemizer-fork, and the espeak-ng library behind espeakng-loader) and LGPL (num2words). They are installed on Kaggle only, never committed. A docker image for N5.1 would distribute them (DATA_CARD).

## History
- 2026-12-09: spec, criteria and tasks written; node started with `node_start.py N2.1 --mark-building` (cde16f6).
- 2026-12-09: tests first (e278191): 157 cases in 9 files; all 9 files failed at import before the code.
- 2026-12-09: one test input corrected before the verdict code passed it: `test_latency_pooling_readings` used nine values whose nearest-rank p50 is 2600, not the 2000 it asserted. The inputs now give 2000 pooled and 2600 for v2; the assertions are unchanged in strength.
- 2026-12-09: voice loop (1ceeaf7), demo (85a335b), notebook, lock and landing check (4fe2d1e) built; records (a66a131); D-17 and D-18 recorded; DATA_CARD updated. Task 6 (a CPU check of the real speech classes on random weights) was not done: the laptop environment has no torch, kokoro or misaki; it moves to the pre-run review.
- 2026-12-09: two proofs tightened after the break checks: the hosted-LLM run test now sets the readings, so only the hosted check can refuse; the landing WER case now matches the WER check's own message. Converge PASS.
