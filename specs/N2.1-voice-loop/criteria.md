# N2.1 acceptance criteria

<!-- Name every capability id of this node; node_start.py checks they all appear. -->

- VR-02: Voice loop: Parakeet ASR and TTS; voice-to-voice demo; WER; per-stage spans.
  - Models (D-17): ASR nvidia/parakeet-tdt-0.6b-v3 (CC-BY-4.0) through transformers, TTS hexgrad/Kokoro-82M (Apache-2.0), each loaded at a 40-hex Hugging Face commit; the licences and commits are in DATA_CARD with the date and the source read; no weights in git.
  - Audio: 16-bit mono PCM WAV round-trips byte for byte; anything else is refused with a reason.
  - WER (D-18): the normaliser folds case, punctuation, hyphens, camelCase and digits the same way on both sides; the word alignment counts substitutions, deletions and insertions exactly on known pairs; corpus WER is total errors over total reference words, and the mean of per-question WERs is reported next to it.
  - Spoken question set: one row per N1.1 question (100), tied to it by the question's sha256, made by the fixed rule; the committed file equals what the rule makes.
  - Question audio: every manifest row is labelled `recorded` or `synthesised` and carries the audio's sha256; a recorded set is checked against its hashes; a synthesised set names its synthesiser and is refused if that is the answer TTS.
  - Voice loop (contract): audio in gives a transcript, a checked cited answer from N1.1's pipeline, spoken audio without the citation labels, and one span per stage (`asr`, `embed`, `search`, `rerank`, `llm` with `ttft_ms`, `cite`, `tts` with `ttfa_ms`) in N1.1's spans format; the voice-to-voice time is at least the stages before TTS plus the time to first audio.
  - Errors (spec, "Metrics on errors, timeouts and retries"): an ASR, LLM or TTS error, bad audio or a numerics failure fails the run's step (exit 3), never a prereg FAIL; three errors in a row stop it (exit 4); every metric's behaviour on an error is as the spec says, and a test covers each path.
  - Owner readings: every reading the voice verdict needs is the owner's (`OWNER TO SET` until the owner's answers of 2026-12-09, D-19) in `vrag.voice_prereg`; a measured run (`--backend local`), the verdict and the notebook refuse while any is unset (a fake run is allowed and labelled simulated); the builder sets none of them.
  - Safety: the voice run and the landing check refuse a hosted LLM (D-2, D-3); the Kaggle zip is checked as untrusted input (no absolute or `..` paths, links, weights, audio, oversize, unexpected layout, secrets, hosted output) before anything lands.
  - Demo: `python -m vrag.demo` serves the push-to-talk page and answers a posted WAV with a transcript, a cited answer, the answer audio and the spans; with fakes it is labelled simulated.
  - Notebook (drafted, not run): follows N1.1's lessons (each step a process group with a budget, the session record and the zip always written, the last cell never raises, the stale-folder check, the clone under /tmp (L-18), the venv lock, pinned revisions); a test runs it end to end on CPU with stand-ins and checks its zip with `vrag.land_voice`.
  - Measured run (later, GPU turn, after the owner's readings and a pre-run review): WER and voice-to-voice p50 against the prereg ("under 8%", "under 2.5 seconds"), the per-stage p50 and p95, published pass or fail.
