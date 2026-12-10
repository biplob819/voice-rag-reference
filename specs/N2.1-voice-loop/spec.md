# N2.1: Voice loop

## Problem
N1.1 measured the text pipeline: a typed question in, a cited answer out. A caller speaks and listens, so two more stages add latency and errors: speech recognition before retrieval, and speech synthesis after the answer. The PRD's headline numbers (voice-to-voice latency, ASR word error rate) and the latency budget per stage only exist once those stages are wired in and timed the same way as the text stages. Before any GPU time, the loop, the timing, the WER and the run's notebook have to be right on CPU, with fakes, so the measured run tests the models and not the plumbing (as in N1.1).

## Scope
This node has a CPU part (this build) and a measured part (later, in the GPU queue order, after the owner's decisions below and a pre-run review, L-9).

CPU part delivers:
- `vrag.audio`: 16-bit mono PCM WAV read and write in pure Python, with sha256 and duration.
- `vrag.asr`: a `Transcriber` interface, a deterministic fake, the open-weight Parakeet backend (nvidia/parakeet-tdt-0.6b-v3 through transformers, loaded lazily at a pinned commit, D-17), and the WER helpers (normaliser, word alignment, corpus and per-question WER).
- `vrag.tts`: a `Synthesizer` interface that streams audio chunks, a deterministic fake, the open-weight Kokoro backend (hexgrad/Kokoro-82M, Apache-2.0, pinned commit, D-17), and `speakable()` (an answer without its citation labels).
- `vrag.llm`: a streaming call on the same OpenAI-compatible client, which records the time to first token; `vrag.rag.TextRAG.answer(stream=True)` puts it on the `llm` span. The N1.1 path is unchanged.
- `vrag.voice`: the voice loop. Audio in, then ASR, then N1.1's pipeline (embed, search, rerank, LLM, citation check), then TTS, with one span per stage in N1.1's spans format and the voice-to-voice time.
- `vrag.voice_eval`: the spoken question set, the question audio (made or checked), the voice run writer and summary, the speech smoke, the owner's readings check and the voice verdict.
- `vrag.voice_prereg`: the readings of the prereg the voice verdict needs. Each was `OWNER TO SET` until the owner answered on 2026-12-09 (D-19); the verdict, a measured voice run (`--backend local`) and the notebook refuse while any is unset. A fake run is allowed, and is labelled simulated.
- `vrag.land_voice`: the check (and landing) of the N2.1 Kaggle zip as untrusted input.
- `vrag.demo` and `web/index.html`: the local voice-to-voice demo (push-to-talk in the browser, stdlib HTTP server).
- `data/questions/k8s_voice_v1.jsonl`: the spoken form of each of the 100 N1.1 questions (the text a reader or a TTS says; also the WER reference), made by a fixed rule (D-18).
- `notebooks/kaggle/n21_voice_loop.ipynb` and `notebooks/kaggle/venv-n21-cuda13.txt`: the measured run's notebook and its venv lock. Drafted, not run.

Measured part (later): the voice run on Kaggle T4s with open weights, the WER and voice-to-voice latency against the prereg, published pass or fail.

Not in this build: a CPU check of the real Parakeet and Kokoro classes on random-weight copies. The laptop environment has no torch, kokoro or misaki, so the real classes run first in the pre-run review on the Kaggle image (task 12); here they run against stand-ins of the same APIs (`tests/fakes/mods`). A question synthesiser other than the fake: none is built until the owner picks one (`question_audio`).

Does not deliver: streaming ASR (N3.1 lists it as an optimisation), speaking before the citation check (an owner decision, below), telephony, the agent step (N4.1), docker compose (N5.1), any NIM or Riva container (D-3), or any NVIDIA-hosted output (D-2).

## Design
- **One venv.** transformers 5.22.2, already in the N1.1 lock, ships `ParakeetForTDT`, so ASR runs without NeMo. Kokoro 0.9.4, misaki[en] 0.9.4, librosa and the spaCy English model resolve on top of the N1.1 lock with all 204 of its pins unchanged (`venv-n21-cuda13.txt`, D-17). Rejected: a second venv with NeMo for parakeet-tdt-0.6b-v2 (the v2 repo holds only a `.nemo` file). NeMo pulls its own torch, lightning and hydra pins, which is the kind of clash L-17 warns about, and it would need a separate service process.
- **In-process stages.** ASR and TTS run in the eval process on GPU 0, next to embed and rerank; vLLM keeps GPU 1. Rejected for the measured path: HTTP services per stage. They are the N5.1 packaging, and on one machine they add only loopback time.
- **Batch ASR.** The whole question audio is handed to ASR when the speaker stops, so the `asr` span starts at the end of the question (Tech Spec risk: "batch mode, stated"). Streaming ASR is an N3.1 optimisation.
- **Speak only a passing answer** (`speak_mode` `after-check-pass`, the only mode built; D-20). The full answer streams in (for the time to first token), the citation check runs, and then TTS speaks the answer without its labels if it passed. An answer that fails the check is never sent to TTS: the voice says the one fixed line `vrag.voice.FALLBACK_TEXT`. This is the PRD's order (answer, check, speak). Speaking the first sentence before the check is faster but can speak an answer that later fails it; it is not built.
- **Voice-to-voice time** = the time from the start of ASR (the end of the question) to the first audio chunk out of TTS, on one `perf_counter` clock. Per turn it is at least the sum of the stage spans before TTS, plus TTS's time to first audio.
- **Spans.** N1.1's format (`trace_id`, `stage`, `start_ms`, `dur_ms`, `ok`, `config_id`), with the stages `asr`, `embed`, `search`, `rerank`, `llm`, `cite`, `tts`. The `llm` span adds `ttft_ms` and the `tts` span adds `ttfa_ms` (time to first audio). Retrieval is `embed` plus `search`.
- **Percentiles** are nearest-rank (sorted values, index ceil(p/100 x n) - 1), so every reported p50 and p95 is a measured value and is reproducible from the spans.
- **WER** is computed against the spoken form of each question, after one normaliser on both sides (D-18): case, punctuation and hyphens folded, camelCase split, letters and digits split, digits written as words. The corpus WER is total word errors over total reference words; the mean of per-question WERs is reported next to it. Which one carries the prereg bar is the owner's reading.
- **Question audio.** How the spoken questions are made (recorded by the owner, synthesised with a TTS other than the answer TTS, or both) is open; it decides what the WER means. The code supports both: `make-audio` writes a synthesised set with its synthesiser in the manifest, `check-audio` checks a recorded set against its hashes, and every manifest row is labelled `recorded` or `synthesised`. A synthesised set made by the answer TTS is refused.
- **Repeats.** Three repeats (`v0`, `v1`, `v2`) of the 100 questions with the same seed (Tech Spec §5). Two warm-up turns before each repeat are not recorded. `v1` against `v0` is the seeded rerun.
- **Hosted endpoints are refused** by the voice run and the landing check: the loop is self-run on open weights only (D-2, D-3).
- **Spans and ibench.** N1.1 task 6b deferred moving the turns and spans files to ibench's schemas. ibench (inference-bench at v0.3.0) has run, request, GPU, quality and cost tables but no spans or turns table, so N2.1 keeps vrag's format. That is an engineering item for the engineering manager, not a change made here.

## Owner decisions this node needs (answered 2026-12-09, D-19)
The builder never sets these. They were asked as questions with options and a recommendation; the owner's answers of 2026-12-09 are in D-19, and `vrag.voice_prereg.READINGS` holds them. While any is OWNER TO SET, `voice_eval readings` exits 1, and so do the notebook's `owner-set` step (before anything is installed), a measured voice run (`--backend local`, exit 2) and the verdict.
- `question_audio`: `recorded`. The owner reads the questions; the audio sits in a private Kaggle dataset and the repo holds only its checksum manifest (`docs/recording/`).
- `wer_aggregate`: `corpus` (total errors over total reference words).
- `latency_pooling`: `pooled` (one p50 over all three repeats' turns).
- `speak_mode`: `after-check-pass` (built): a failed answer is never spoken; one fixed fallback line is (D-20, 2026-12-10; it was `after-check` in D-19).
- `voice_quality`: `report` (next to N1.1's text results, not judged again).
- `speech_models`: `confirmed` (Parakeet TDT 0.6B v3 and Kokoro-82M, D-17).
The prereg thresholds themselves are not changed: "End-to-end voice-to-voice latency p50 under 2.5 seconds" and "ASR word error rate under 8% on the recorded questions" stay as written; docs/prereg.md has a dated line with the readings.

## Recorded question audio (D-19)
- The owner records `k8s-001.wav` ... `k8s-100.wav` (16 kHz mono 16-bit PCM) outside the repo, following `docs/recording/README.md`, and reads `docs/recording/questions-to-read.txt` (`voice_eval reading-list` checks it against the spoken set).
- `python -m vrag.voice_eval record-manifest --audio-dir <folder>` checks the folder (every id, no other audio, format, a duration that fits the question, not silent or very quiet) and writes the folder's `manifest.json` and the committed copy `data/questions/k8s_voice_v1_audio_manifest.json`. It writes nothing when any check fails.
- The folder goes to the private Kaggle dataset `biplob819/vrag-voice-questions` (`kaggle datasets create` without `-u`; private is the CLI's default).
- The notebook's `question-audio` step runs right after `owner-set`, before the install. It finds the dataset under `/kaggle/input` and runs `check-audio --expect-manifest`: every file against the dataset's manifest, and that manifest byte for byte against the committed one. `vrag.land_voice` checks the zip's audio manifest against the committed one at the run's commit.
- Audio files are gitignored, and a test fails if any is tracked.

## Fallback turns (D-20; latency is a builder call, in D-18)
- A turn whose answer fails the citation check says `FALLBACK_TEXT`. Its `tts` span has `fallback: true`; every other turn that reaches TTS has `fallback: false`. The turn records `fallback` and `spoken_text`.
- It is scored as failed: `correct`, `evidence_match`, `citation_ok` and `grounded_correct` are false. The text answer's own `correct` and `evidence_match` are kept in `text_scores`, which is null on other turns. The text answer stays in `answer`, for the record.
- `n_fallback` in the summary counts them. A fallback is a result, not an error, and never fails the step.
- Voice-to-voice runs to the first fallback audio, and fallback turns stay in the pooled p50 the bar is read on. `latency_ms.voice_to_voice_answered` is the same distribution without fallback turns, reported next to it.
- `vrag.land_voice` refuses a turn that failed the check and was spoken, a fallback on a passing answer, a fallback whose spoken text is not `FALLBACK_TEXT`, and a fallback scored as correct.

## Metrics on errors, timeouts and retries
No stage is retried. A failure of the infrastructure is never scored as a result (as D-13 did for the LLM).
- **ASR error** (`ASRError` from the backend): the turn records `asr_error`, an empty transcript, a failed `asr` span, and no retrieval, LLM or TTS. It counts in `n_asr_errors`.
- **LLM error**: as in N1.1. The turn records `error`, no TTS runs, and it counts in `n_llm_errors`.
- **TTS error** (`TTSError`): the turn records `tts_error` and a failed `tts` span. It counts in `n_tts_errors`.
- **Bad audio**: an answer whose TTS output is empty, silent or not finite records `bad_audio` and counts in `n_bad_audio`.
- **Numerics** (`n_degenerate`, `n_bad_logprob`): as in N1.1, on every answer.
- Any of these above 0: the run exits 3 with the summary written, and no verdict is computed over it. Three turns in a row with any error stop the run at once (exit 4, no summary); the turns so far stay on disk. A warm-up turn with any error stops the repeat before its first recorded turn (exit 4, nothing recorded).
- **Empty transcript** (ASR returned no words): a result, not an error. Its WER is 1.0 (every reference word deleted) and the pipeline still runs on it.
Per metric, on a turn with an error:
- `wer`: the transcript of a turn with an ASR error is empty, so its WER is 1.0 and its words count as deletions. A turn with an LLM or TTS error keeps its WER (ASR ran).
- `answer_correctness`, `grounded_correct`, `citation_accuracy`, `exact_evidence_match`, `citation_check_pass_rate`: not correct, not accurate, no match, check failed (as N1.1).
- `retrieval_hit_at_k`, `retrieval_hit_at_search_k`: measured when retrieval ran (LLM or TTS error); false on an ASR error.
- Latency percentiles (`latency_ms`): over turns whose stage ran and succeeded. `voice_to_voice` is over turns with no error of any kind; a turn with any error has `voice_to_voice_ms` null. A run with an error is never judged, so its percentiles are reported but carry no verdict.
- `n_questions` is always the size of the question set; an errored turn keeps its place in every denominator.
