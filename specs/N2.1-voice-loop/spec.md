# N2.1: Voice loop

## Problem
N1.1 measured the text pipeline: a typed question in, a cited answer out. A caller speaks and listens, so two more stages add latency and errors: speech recognition before retrieval, and speech synthesis after the answer. The PRD's headline numbers (voice-to-voice latency, ASR word error rate) and the latency budget per stage only exist once those stages are wired in and timed the same way as the text stages. Before any GPU time, the loop, the timing, the WER and the run's notebook have to be right on CPU, with fakes, so the measured run tests the models and not the plumbing (as in N1.1).

## Scope
This node has a CPU part (this build) and a measured part (later, in the GPU queue order, after the owner's decisions below and a pre-run review, L-9). The CPU part was rebuilt on 2026-12-10 for the owner's design D-22: the judged WER is measured on a public human-read set, not on recordings of the 100 questions.

CPU part delivers:
- `vrag.audio`: 16-bit mono PCM WAV read and write in pure Python, with sha256 and duration.
- `vrag.asr`: a `Transcriber` interface, a deterministic fake, the open-weight Parakeet backend (nvidia/parakeet-tdt-0.6b-v3 through transformers, loaded lazily at a pinned commit, D-17), and the WER helpers (normaliser, word alignment, corpus and per-question WER).
- `vrag.tts`: a `Synthesizer` interface that streams audio chunks, a deterministic fake, the open-weight Kokoro backend (hexgrad/Kokoro-82M, Apache-2.0, pinned commit, D-17), and `speakable()` (an answer without its citation labels).
- `vrag.llm`: a streaming call on the same OpenAI-compatible client, which records the time to first token; `vrag.rag.TextRAG.answer(stream=True)` puts it on the `llm` span. The N1.1 path is unchanged.
- `vrag.voice`: the voice loop. Audio in, then ASR, then N1.1's pipeline (embed, search, rerank, LLM, citation check), then TTS, with one span per stage in N1.1's spans format and the voice-to-voice time.
- `vrag.voice_eval`: the spoken question set, the question audio (made or checked), the WER-set command, the voice run writer and summary, the speech smoke, the owner's readings check and the voice verdict.
- `vrag.wer_sets` (D-22): the two WER sets pinned to Hugging Face commits, HeySQuAD_human validation (judged) and LibriSpeech test-clean (reported): fetch with a sha256 check per file, row reading, audio decode, the WER record (ids and counts only) and its checks.
- `vrag.tts_questions` (D-22): Piper (piper-tts 1.9.0, voice `en_US-ljspeech-high` at a pinned rhasspy/piper-voices commit), which says the 100 spoken questions for the loop.
- `vrag.voice_prereg`: the readings of the prereg the voice verdict needs. Each was `OWNER TO SET` until the owner answered on 2026-12-09 (D-19); D-20 and D-22 changed some since; the verdict, a measured voice run (`--backend local`) and the notebook refuse while any is unset. A fake run is allowed, and is labelled simulated.
- `vrag.land_voice`: the check (and landing) of the N2.1 Kaggle zip as untrusted input.
- `vrag.demo` and `web/index.html`: the local voice-to-voice demo (push-to-talk in the browser, stdlib HTTP server).
- `data/questions/k8s_voice_v1.jsonl`: the spoken form of each of the 100 N1.1 questions (the text a reader or a TTS says; also the WER reference), made by a fixed rule (D-18).
- `notebooks/kaggle/n21_voice_loop.ipynb` and `notebooks/kaggle/venv-n21-cuda13.txt`: the measured run's notebook and its venv lock. Drafted, not run. The notebook attaches no input: the WER sets come from the Hub, the loop audio from Piper in the session.

Measured part (later): the voice run on Kaggle T4s with open weights, the HeySQuAD_human WER and voice-to-voice latency against the prereg, LibriSpeech and the loop's WER reported, published pass or fail.

Not in this build: a CPU check of the real Parakeet and Kokoro classes on random-weight copies. The laptop environment has no torch, kokoro or misaki, so the real classes run first in the pre-run review on the Kaggle image (task 12); here they run against stand-ins of the same APIs (`tests/fakes/mods`). Real Piper and real parquet reading: on the laptop they run against stand-ins too (`piper_tts`, `onnxruntime`, `pyarrow` and `soundfile` in `tests/fakes/mods`); the real packages run first in the pre-run review.

Does not deliver: streaming ASR (N3.1 lists it as an optimisation), speaking before the citation check (an owner decision, below), telephony, the agent step (N4.1), docker compose (N5.1), any NIM or Riva container (D-3), or any NVIDIA-hosted output (D-2).

## Design
- **One venv.** transformers 5.22.2, already in the N1.1 lock, ships `ParakeetForTDT`, so ASR runs without NeMo. Kokoro 0.9.4, misaki[en] 0.9.4, librosa and the spaCy English model resolve on top of the N1.1 lock with all 204 of its pins unchanged (`venv-n21-cuda13.txt`, D-17). piper-tts 1.9.0 and pyarrow add 5 packages on top of that with no earlier pin moved (258 pins; D-23). Rejected: a second venv with NeMo for parakeet-tdt-0.6b-v2 (the v2 repo holds only a `.nemo` file). NeMo pulls its own torch, lightning and hydra pins, which is the kind of clash L-17 warns about, and it would need a separate service process.
- **In-process stages.** ASR and TTS run in the eval process on GPU 0, next to embed and rerank; vLLM keeps GPU 1. Rejected for the measured path: HTTP services per stage. They are the N5.1 packaging, and on one machine they add only loopback time.
- **Batch ASR.** The whole question audio is handed to ASR when the speaker stops, so the `asr` span starts at the end of the question (Tech Spec risk: "batch mode, stated"). Streaming ASR is an N3.1 optimisation.
- **Speak only a passing answer** (`speak_mode` `after-check-pass`, the only mode built; D-20). The full answer streams in (for the time to first token), the citation check runs, and then TTS speaks the answer without its labels if it passed. An answer that fails the check is never sent to TTS: the voice says the one fixed line `vrag.voice.FALLBACK_TEXT`. This is the PRD's order (answer, check, speak). Speaking the first sentence before the check is faster but can speak an answer that later fails it; it is not built.
- **Voice-to-voice time** = the time from the start of ASR (the end of the question) to the first audio chunk out of TTS, on one `perf_counter` clock. Per turn it is at least the sum of the stage spans before TTS, plus TTS's time to first audio.
- **Spans.** N1.1's format (`trace_id`, `stage`, `start_ms`, `dur_ms`, `ok`, `config_id`), with the stages `asr`, `embed`, `search`, `rerank`, `llm`, `cite`, `tts`. The `llm` span adds `ttft_ms` and the `tts` span adds `ttfa_ms` (time to first audio). Retrieval is `embed` plus `search`.
- **Percentiles** are nearest-rank (sorted values, index ceil(p/100 x n) - 1), so every reported p50 and p95 is a measured value and is reproducible from the spans.
- **WER** uses one normaliser on both sides (D-18): case, punctuation and hyphens folded, camelCase split, letters and digits split, digits written as words. The corpus WER is total word errors over total reference words (the owner's reading, D-19); the mean of per-row WERs is reported next to it. Three WERs are measured (D-22):
  - **judged**: HeySQuAD_human validation, all 4,158 rows at the pinned commit, Parakeet against each row's `question` text (never the dataset's own `transcription`). The prereg's "under 8%" is read on its corpus WER, strictly, from the integer counts.
  - **reported**: LibriSpeech test-clean, all 2,620 rows, against `text`, next to the 1.93% the Parakeet v3 card states.
  - **reported**: the voice loop's own WER on the Piper audio of the 100 k8s questions, against their spoken form (`k8s-loop-piper` in the verdict).
  Each set's record (`<RUN>-wer-heysquad.json`, `<RUN>-wer-librispeech.json`) holds the set's pins, the ASR model and commit, and per row only `[id, substitutions, deletions, insertions, reference words]`: no audio, no reference text, no transcript. The landing check recomputes both aggregates from the rows and the verdict from the records.
- **Loop audio (D-22).** The 100 spoken questions are said by Piper (`make-audio --tts piper`), on the CPU, in the Kaggle session, into `/tmp/vragclone/question-audio`. Each voice file is checked against its sha256 before the voice loads; the voice config's own synthesis settings are used; output is resampled from 22,050 Hz to 16 kHz. The manifest labels each row `synthesised` with the synthesiser (package, model, revision, licence) and its sha256, and records `repeat_identical` (the first question said twice; Piper's noise can make the takes differ). A set made by the answer TTS (Kokoro) is refused. `check-audio` still checks any set against its manifest. Only the manifest goes into the zip.
- **Repeats.** Three repeats (`v0`, `v1`, `v2`) of the 100 questions with the same seed (Tech Spec §5). Two warm-up turns before each repeat are not recorded. `v1` against `v0` is the seeded rerun.
- **Hosted endpoints are refused** by the voice run and the landing check: the loop is self-run on open weights only (D-2, D-3).
- **Spans and ibench.** N1.1 task 6b deferred moving the turns and spans files to ibench's schemas. ibench (inference-bench at v0.3.0) has run, request, GPU, quality and cost tables but no spans or turns table, so N2.1 keeps vrag's format. That is an engineering item for the engineering manager, not a change made here.

## Owner decisions this node needs (answered 2026-12-09, D-19; changed by D-20 and D-22)
The builder never sets these. They were asked as questions with options and a recommendation; the owner's answers are in D-19, D-20 and D-22, and `vrag.voice_prereg.READINGS` holds them. While any is OWNER TO SET, `voice_eval readings` exits 1, and so do the notebook's `owner-set` step (before anything is installed), a measured voice run (`--backend local`, exit 2) and the verdict.
- `wer_set`: `heysquad-human-validation` (D-22; it replaces D-19's `question_audio: recorded`, which D-21 withdrew). The 8% line is judged on it.
- `wer_check`: `librispeech-test-clean`, reported, not judged (D-22).
- `loop_audio`: `piper-ljspeech-high`: the loop's question audio, its WER reported, not judged (D-22).
- `wer_aggregate`: `corpus` (total errors over total reference words).
- `latency_pooling`: `pooled` (one p50 over all three repeats' turns).
- `speak_mode`: `after-check-pass` (built): a failed answer is never spoken; one fixed fallback line is (D-20, 2026-12-10; it was `after-check` in D-19).
- `voice_quality`: `report` (next to N1.1's text results, not judged again).
- `speech_models`: `confirmed` (Parakeet TDT 0.6B v3 and Kokoro-82M, D-17).
The prereg thresholds themselves are not changed: "End-to-end voice-to-voice latency p50 under 2.5 seconds" and "under 8%" stay as written. docs/prereg.md has a dated readings line, and a dated amendment of 2026-12-10 (D-22) that says the 8% is read on HeySQuAD_human, not on "the recorded questions", which will not exist.

## WER sets and loop audio in the run (D-22)
- No input is attached to the notebook and no owner recording is needed. The recording kit (D-19) is retired: `docs/recording/`, `record-manifest`, `reading-list` and the committed recording manifest are gone.
- Step order: `prereg`, then `question-audio` (Piper, CPU), `wer-heysquad` and `wer-librispeech` (Parakeet on GPU 0), all before the docs snapshot and the vLLM start, so nothing is measured before the prereg is recorded and the WER sets have GPU 0 to themselves.
- `python -m vrag.voice_eval wer-set --set <name> --asr parakeet ...` fetches the set's files at the pinned commit with `hf_hub_download(repo_type="dataset", revision=...)`, checks each against its sha256, reads the parquet in batches (only the id, reference and audio columns), decodes each row's WAV or FLAC to 16 kHz mono 16-bit, and runs every row. Exit 0 clean; 1 when a file, a row count, an id or a decode is not as pinned (nothing written); 3 when any row had an ASR error (record written, never judged); 4 when 3 rows in a row errored (record written, stopped).
- An empty transcript is a result (every reference word a deletion), as for the loop.
- Audio, parquet, ONNX and arrow files are gitignored, and a test fails if any is tracked.

## Fallback turns (D-20; latency is a builder call, in D-18)
- A turn whose answer fails the citation check says `FALLBACK_TEXT`. Its `tts` span has `fallback: true`; every other turn that reaches TTS has `fallback: false`. The turn records `fallback` and `spoken_text`.
- It is scored as failed: `correct`, `evidence_match`, `citation_ok` and `grounded_correct` are false. The text answer's own `correct` and `evidence_match` are kept in `text_scores`, which is null on other turns. The text answer stays in `answer`, for the record.
- `n_fallback` in the summary counts them. A fallback is a result, not an error, and never fails the step.
- Voice-to-voice runs to the first fallback audio, and fallback turns stay in the pooled p50 the bar is read on. `latency_ms.voice_to_voice_answered` is the same distribution without fallback turns, reported next to it.
- `vrag.land_voice` refuses a turn that failed the check and was spoken, a fallback on a passing answer, a fallback whose spoken text is not `FALLBACK_TEXT`, and a fallback scored as correct.

## Metrics on errors, timeouts and retries
No stage is retried. A failure of the infrastructure is never scored as a result (as D-13 did for the LLM). The WER sets follow the same rule per row (above); the verdict is computed only when both records are complete and clean.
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

## GPU-hour estimate (D-22 run)
- **Worst case per session: 8.1 session hours**, the sum of the notebook's step budgets (`BUDGET_MIN`, 484 min: install 40, the two WER sets 60 each, the three repeats 60 each, the rest 144), inside the 9 h deadline and Kaggle's 12 h. On 2 x T4 that is about 16.1 T4 GPU-hours. If the one allowed retry session also runs to its cap, 16.1 session hours, about 32.3 T4 GPU-hours.
- **Expected: about 1.5 to 2.1 session hours** (about 3 to 4.2 T4 GPU-hours): N2.1's earlier estimate of 1.0 to 1.3 h, plus Piper on the CPU for 100 short questions (about 2 to 5 min), plus the two WER sets (about 1.1 GB of parquet to fetch; 6,778 utterances, roughly 12 h of audio (about 6.5 h HeySQuAD from the parquet size at 16 kHz 16-bit, 5.4 h LibriSpeech test-clean), through Parakeet in fp32 on one T4, estimated 10 to 25 min each). The WER-set times are estimates from no measurement; the first run records `audio_s_total` and `asr_s_total` per set.
- Free tier (Kaggle), $0. No paid GPU time.

## Open decisions (OD)
D-22 decides the design slot by slot; nothing the build needs is left undecided. The two items below are decided by D-22 as built. They are listed because the builder found new evidence on 2026-12-10 that the owner may want to see before the run. Neither changes anything unless the owner reopens it.
- **OD-1: HeySQuAD_human rows that may not match their question.** A text-only probe of the validation split (the datasets-server rows, no audio) found 52 of 4,158 rows whose dataset `transcription` shares under a quarter of the words of the `question`. At least one (row 0: a question on integer factorisation, transcribed as one about Chopin) is a different question. Others look like truncated or very poor audio, or the dataset's own transcriber failing; this was not checked by listening. Some SQuAD questions also have typos (for example "obediant"). If Parakeet got every word of those 52 rows wrong, they would add about 1.2 points of corpus WER against the 8% line.
  - Options: (a) keep all rows, as D-22 says, and add the 52 ids as a reported diagnostic next to the judged WER; (b) amend the prereg before the run to exclude rows by a fixed rule (for example the 52 ids above), and judge on the rest; (c) keep all rows and report nothing extra.
  - Recommendation: (a). D-22 chose all rows, and an exclusion rule chosen after looking at the data is the kind of choice a prereg exists to prevent. The diagnostic would be a reported number only, added after the owner's go.
- **OD-2: what a LibriSpeech number far from 1.93% means.** D-22 makes LibriSpeech test-clean a reported check. If the run's number is far from the card's 1.93%, the setup may be wrong (resampling, decoding, the normaliser), and the judged HeySQuAD number would rest on that setup. The card also lists 1.93% under "LibriSpeech (clean)" while its machine-readable results give config `other`, so 1.93% is not a firm target.
  - Options: (a) report it, as D-22 says, with no bound; (b) amend the prereg before the run with a sanity bound (for example, LibriSpeech above 4% makes the run not judged).
  - Recommendation: (a). D-22 made it a reported check, and the card's own number is ambiguous; a bound picked now would be the builder's number, not the owner's.
