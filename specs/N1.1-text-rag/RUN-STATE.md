# N1.1 run state

**Now:** CPU part done, including the verifier FAIL follow-up (D-9) and the owner's answers (D-8). The measured baseline waits for its GPU turn (queue order: inference-bench, train-to-serve, voice-rag-reference, gpu-cluster-scheduler). VR-01 stays `building`; a separate verifier flips it after the measured run.

**Before the measured run:** a verifier pass on D-9; the owner's push and a tag on the commit that freezes the 100 questions (the notebook's `REPO_TAG`, `n11-measured-v1` drafted); the pre-run review (L-9).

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
- 2026-12-05: owner's answers recorded as D-8 (LLM Qwen/Qwen3-4B-Instruct-2507, Apache-2.0 checked on its LICENSE file; 100 questions). Nemotron Bolt moved to DATA_CARD's Excluded section.
- 2026-12-05: verifier FAIL on D-4/D-5, with engineering-manager direction; implemented as D-9 before the new questions:
  - structured gold (key facts, distractors, evidence spans);
  - per-passage citation judging, a cap of 3 citations, an echo check, and "no"/"not" kept as content words;
  - host-based hosted labelling, the in-repo root guard, `**/cache/hosted/`, and a CLI-level hosted test;
  - fp16-vs-fp32 parity and NaN fallback;
  - notebook on a tag, with a `--no-rerank` run.
- 2026-12-05: all 100 questions written in the D-9 format (the original 45 reworded so none copies its evidence), over 96 pages and 31 topic folders. `verify-questions` against the pinned snapshot: 100/100 evidence spans found, each inside one chunk. Every gold answer, cited to its evidence, scores correct and citation-accurate. Fake backend end to end on the real corpus works (simulated numbers, not committed).
- 2026-12-05: breaks re-run on the new code, 51 of 51 caught:
  - logical, 15 breaks: number check; irrelevance check; numbers or words judged on the union of passages; cap removed or raised; echo check; question words counted as support; "no"/"not" as stopwords; plural and -ies folding; uncited claims; unretrieved labels; index check; loose abstention.
  - contract, 7 breaks: check skipped; `known_ids` ignored; cite span; turn field; `answer_correct` always True; `evidence_retrieved` always True; evidence ignored in citation accuracy.
  - safety, 12 breaks: turns in results/; `write_run` ignoring the config label or turn labels; guard off; unresolved guard; root guard off; gitignore top-level only; label from the preset; unknown hosts or public IPs as local; client unlabelled; the CLI hosted branch building a plain client.
  - other tests, 17 breaks: key hygiene ×3; adversarial ×4 (per-passage evidence, distractors in correctness and in citations, bare yes/no); question-set checks ×5 (abstention, copy, leak, echo fact, chunk boundary); multi-label marker; think-strip; pinned commit; fp32 fallback; NaN check.
  - The first pass missed 6, closed with sharper cases: plural folding, -ies, per-passage evidence, echo fact, and both `write_run` label paths.
  - One mutant is equivalent and not counted: dropping "not abstained" from citation accuracy changes nothing, because an abstention cites no passage.
