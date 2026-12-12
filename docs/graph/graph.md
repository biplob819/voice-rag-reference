# Build graph

Source of truth for build-node dependencies. A node may start only when every node in its `Depends on` cell is green (all its rows in `catalog.tsv` are green). No cycles.

| Node | Title | Depends on | Verified by | Deliverable |
| --- | --- | --- | --- | --- |
| **W0.1** | Repository, harness and prereg | — | node_converge + verifier | Repo, CI, harness self-tests, LICENSE, PRD, Tech Spec, docs/prereg.md, licences checked (documents, models, NIM and Riva terms) |
| **N1.1** | Text RAG with citation check | W0.1 | node_converge + verifier | NeMo Retriever embed + rerank (open weights), Qwen/Qwen3-4B-Instruct-2507 open weights through vLLM (D-3, D-8), citation check, EvalKit baseline |
| **N2.1** | Voice loop | N1.1 | node_converge + verifier | Parakeet ASR and TTS; voice-to-voice demo; WER; per-stage spans |
| **N3.1** | Optimisations | N2.1 | node_converge + verifier | At least 3 changes, each measured before → after |
| **N3.2** | Optimisations re-run on the same audio | N3.1 | node_converge + verifier | N3.1's changes re-measured with the quality guard judged on the same question audio (an in-session baseline or a reproducible audio set), proven by audio sha256 across configurations and repeats; a fresh prereg; published next to N3.1's FAIL |
| **N4.1** | Agent step | N1.1 | node_converge + verifier | One clarifying question or one tool call, bounded; no quality regression |
| **N4.2** | Agent step v2 | N4.1 | node_converge + verifier | The step redesigned after N4.1's FAIL (D-32): a separate router call with a constrained output decides answer, clarify or lookup; the answer call keeps N1.1's prompt byte-identical; a real-engine action smoke before the measured run (L-21); no quality regression |
| **N5.1** | Reference architecture and workshop kit | N3.1, N4.1 | node_converge + verifier | Reference architecture, deployment guide (docker compose), workshop deck |
| **N6.1** | Dashboard and docs | N5.1 | node_converge + verifier | Pages dashboard, README, walkthrough GIF, diagrams, portfolio.yml |

