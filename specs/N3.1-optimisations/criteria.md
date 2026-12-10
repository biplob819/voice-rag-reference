# N3.1 acceptance criteria

<!-- Name every capability id of this node; node_start.py checks they all appear. -->

- VR-03: Optimisations: at least 3 changes, each measured before → after.
  - Five changes, each behind a named flag in `vrag.optim` (D-28): shorter answers (prompt `short-v1`, `max_tokens` 128), vLLM ngram speculative decoding, rerank the top 10 of the 20 candidates in one batch, 3 passages in the prompt with prefix caching on, and per-sentence speaking with a citation check per sentence (the owner's choice, D-27).
  - Baseline (logical): the `baseline` config reproduces N2.1 exactly: the same request bodies, prompt, passages, sampling, token cap, rerank depth and batch, engine flags and speak mode as run n21-20261210T190959Z recorded, and on stand-ins the same turns as the N2.1 code path.
  - Per-sentence speaking (logical): a sentence is spoken only after its own claim passes the citation check (vrag.cite's rules, claim by claim); the first claim that fails stops the speech and says the fallback line; the spoken claims are always a prefix of the whole answer's claims, and the turn's pass or fail equals the whole-answer check (D-20 scoring unchanged). Latency runs to the first audio (D-27).
  - Measurement (contract): one Kaggle session runs the in-session baseline, each change alone and all five combined, three repeats each with two warm-ups, as N2.1; every repeat records the 20 search ids and rerank scores per turn, the engine's prefix-cache and speculative-decoding counters, and the per-stage spans; the verdict reports each change's voice-to-voice p50 before → after and its quality guard, and judges the combined p50 against the prereg's 2.5 s.
  - Readings: the 2.5 s bar and the 2-point guard are the owner's (prereg, D-27); every other reading the verdict needs is OWNER TO SET in `vrag.optim_prereg` (OD-1 to OD-5 in spec.md) and the verdict and the notebook refuse while any is unset. The builder sets none of them.
  - Safety: the runs are self-run on open weights (D-2, D-3): a hosted URL is refused, the prefix-cache reset goes only to the local engine, and the landing check (`vrag.land_opt`) treats the zip as untrusted input (layout, sizes, links, weights, audio, secrets, hosted output) before anything lands.
  - Independent check: `tools/n31_compare.py` recomputes every configuration's p50s, the stage breakdown and the before → after table from the committed spans and turns, with its own nearest-rank and no import from vrag.
  - Measured run (later, GPU turn, after the owner's readings and a pre-run review): published pass or fail.
