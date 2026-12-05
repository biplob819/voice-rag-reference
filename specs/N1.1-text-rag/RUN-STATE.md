# N1.1 run state

**Now:** CPU part done; measured baseline waits for its GPU turn (queue order: inference-bench, train-to-serve, voice-rag-reference, gpu-cluster-scheduler). VR-01 stays `building`; a separate verifier flips it after the measured run.

**Blocked on the owner:** the choice of open LLM (D-7; candidates in DATA_CARD), the question-set size for the baseline (45 now, PRD target 100-200; tasks.md step 8), and confirmation of D-4 and D-5.

## History
- 2026-12-05: spec written; node started (GO, baseline 40a1324). Failing tests written first: 7 collection errors (no code).
- 2026-12-05: code in (corpus, ingest, retrieve, backends, llm, hosted, cite, rag, evaluate, trace). On the real snapshot (457 pages), `{{% heading %}}` shortcodes produced an empty heading and a duplicate chunk id. Fixed (i18n text, `section` fallback) and covered by a fixture test; the snapshot now gives 5,323 chunks with unique ids.
- 2026-12-05: `python -m vrag.corpus snapshot` run for real at the pin (457 pages, CC-BY-4.0); all 45 gold quotes verified against it (`verify-questions`: 45/45). A changed quote is rejected. Fake backend end to end on the real corpus in about 4 s (simulated; not committed).
- 2026-12-05: proof tests checked by breaking the code under them, then restoring it. Each break below made its proof fail:
  - logical (`test_citation_check_truth_table`), 8 breaks: number check removed; support bar 0.3; support bar 0.7; plural folding removed; uncited claims allowed; unretrieved labels ignored; index-existence check removed; abstention loosened. The first run missed the 0.3 bar and the loose abstention; cases were added at support 0.4, 0.5 and exactly 0.6, plus abstention variants.
  - contract (`test_text_rag_returns_checked_cited_answer_and_eval_scores`), 4 breaks: pipeline skips the check; citation accuracy ignores the gold page (caught after adding a fake that cites the wrong page faithfully); cite span dropped; a turn field removed.
  - safety (`test_hosted_outputs_never_land_in_committed_paths`), 5 breaks: hosted turns written to results/; guard disabled; guard on unresolved paths (`..` escape); `cache/hosted/` not gitignored; hosted client unlabelled.
  - key hygiene (`test_api_key_is_read_from_the_environment_and_never_logged`, not cited), 3 breaks: headers logged; error not redacted; key kept on the client.
- 2026-12-05: converge PASS; CPU part committed locally (not pushed).
