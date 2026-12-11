# N4.2 run state

**Now:** the measured run n42-20261211T154853Z (Kaggle, 2 x T4, tag n42-measured-v1 at 0e5ddaf, 0.946 h, $0, every step passed) is landed complete and **published as PASS on the preregistered guard**: with the router step, N1.1's 100 keep correct 88, grounded-correct 68 and citation-check passes 81 (a drop of 0 on each, against at most 2), and the seeded rerun is 0 apart. What the step buys comes from clarification on the ambiguous trigger questions; lookup almost never fired, so the lookup path stays unproven (Results below). No push, no tag and no Kaggle session by the builder. VR-07 is `building`; only a fresh verifier flips it green.

## Results: run n42-20261211T154853Z (published as PASS)
Kaggle, 2 x Tesla T4, vllm 0.34.0, tag n42-measured-v1 (0e5ddaf), kernel biplob819/voice-rag-reference-n42-agent-step-v2 version 1, 0.946 session hours, $0, `failed_step` null. `python -m vrag.land_agent2 --tag n42-measured-v1`: complete, 20 files landed. The session's prereg sha256 is the file at the tag (f940936a…), checked by the landing tool. Step times (min): install 2.12, backend smoke 0.95, vLLM start 3.13, action smoke 3.41, eval-nostep-r0 12.19, eval-step-r0 17.20, eval-step-r1 17.25. `tools/n42_compare.py` (independent) agrees with every number below.

**The action smoke (L-21):** 7 of 8 smoke rows gave an executable action (every one a clarification; k8s-a07 was answered), against the owner's bar of 1. The run went on to the measured runs.

**The verdict** (the owner's readings, D-34), on N1.1's 100, without the step (nostep-r0) and with it (step-r0):

| metric | without the step (nostep-r0) | with it (step-r0) | drop | at most 2 |
| --- | --- | --- | --- | --- |
| correct | 88 | 88 | 0 | pass |
| grounded_correct | 68 | 68 | 0 | pass |
| citation_check_ok | 81 | 81 | 0 | pass |

- Seeded rerun (step-r1 against step-r0, N1.1's 100): 88 and 88, 68 and 68, 0 apart: pass.
- N1.1's published r0 (88, 68, 81), reported next to the in-session reference and not judged: the same counts.
- **N4.2 overall: PASS** (published either way, as preregistered).

### What the results show
- **No regression on N1.1's 100, by design and in fact.** 106 of 106 turns without an action (answers and fallbacks) gave the no-step answer word for word, so the guard measured the step and not prompt drift (N4.1's failure).
- **The step did act on the 100, without changing a count.** 9 of N1.1's 100 took an action: 6 clarifications (k8s-040, 056, 059, 066, 067, 069), 1 lookup (k8s-080, of tasks/extend-kubectl/kubectl-plugins), and 2 fallbacks because the clarifying question was over 30 words (k8s-048, 097). The scripted user answers an unexpected question with the fixed "Please answer the question as I asked it.", so these turns cost a round trip. Their answers changed on 7 turns, but no count flipped on any of the 100. Unneeded actions are reported, not judged (OD-8).
- **The gain is from clarification, on the trigger set (reported, not judged, OD-6).** The router asked a clarifying question on 11 of the 16 ambiguous trigger rows; it answered k8s-a07, a09, a10, a11 and a15 directly. Over the 24 trigger questions: `correct` 10 to 17, `grounded_correct` 8 to 15, `citation_check_ok` 19 to 22. Correctness and grounded-correct gained (k8s-a02, k8s-a03, k8s-a04, k8s-a05, k8s-a08, k8s-a13, k8s-a16) and lost none; the citation check also gained k8s-a12.
  - **The limits of that gain:**
    - The user is scripted, and on a trigger row the reply always picks the reading the gold answer is for, so these numbers show what a cooperative user's clarification buys, not what a real caller would give.
    - The 24 questions were authored for this repo.
- **Lookup is unproven.** The router chose lookup on 0 of 8 page-naming rows (clarify on 11 of 16 ambiguous trigger rows; lookup on 0 of 8 page-naming rows). On all 8, the named page was already among the passages, so by its own rule no lookup was due, and the answers were correct as in nostep-r0 (7 of 8 grounded-correct). There was 1 lookup in the whole run, on an original question (k8s-080), and it changed no count. That one lookup broke the router's own rule (added 2026-12-11 after the fresh verifier's PASS): all 5 of k8s-080's first passages already came from tasks/extend-kubectl/kubectl-plugins.md, so no lookup was due, yet the router asked for `tasks/extend-kubectl/kubectl-plugins.md#discovering-plugins`; the tool added 3 more chunks of the same page. The only lookup that fired was itself unneeded, which strengthens the limit. The lookup tool has run once on the real engine; whether it helps when a named page is missing from the passages is not measured.
- **The cost is latency.** The router call adds a second LLM call to every step turn.
  - Router call: router call p50 2,295 ms, p95 3,492 ms (step-r0). Every percentile in this file is nearest-rank (a measured value; D-18), not interpolated.
  - Tokens: prompt tokens p50 1,335 (nearest rank; 167,163 over the run), completion tokens p50 20, max 62 (under the 96-token cap). Every router call finished with `stop`.
  - Whole text turn: turn p50 4,377 ms without the step and 6,659 ms with it (nearest rank over 124 turns; the midpoint medians are 4,416 ms and 6,663 ms).
  - In the voice loop, a step on every turn would add about that much to a voice-to-voice p50 already at 4.9 s (N2.1). That was not measured (OD-9, text mode only).

## What is built (CPU part)
- **The router step** (`vrag.agent2`, D-33):
  - A separate call (`router-v1`, at most 96 tokens, greedy and seeded, log-probabilities asked) is held to a JSON schema by vLLM's structured outputs (`structured_outputs: {"json": ROUTER_SCHEMA}`, no serve flag): `action` in answer, clarify or lookup; `question`; `page`.
  - A reply that is not exactly the schema is `ROUTER_JSON`. A question or page that breaks N4.1's rules gets N4.1's reason, an unknown page is `UNKNOWN_PAGE`, and an action beyond the caps is `CAP`. Each falls back to N1.1's call.
  - The caps drive the logic: one action and two calls (the router and the answer).
- **No prompt drift:** on `answer` and every fallback the answer request is N1.1's, byte for byte.
  - tests/test_n42_router.py checks the messages against N1.1's.
  - tests/test_n42_eval.py checks the request bodies on the fake engine against the `--step off` run, turn by turn.
  - Clarify answers with `build_clarified_messages` and lookup with the added passages, both on N1.1's system prompt.
- **The action smoke** (L-21's control, `agent2_eval action-smoke`):
  - It runs the router alone on the first 8 clarify trigger rows on the real engine, before any measured run, and writes `<RUN>-action-smoke.json`.
  - It fails (exit 1) on a router error, or when fewer than the owner's `smoke_min_actions` rows give an executable action. It refuses while any reading is unset.
  - In the notebook a failed smoke is a failed setup step: no measured run starts, and the zip lands as partial (tests/test_n42_notebook.py, with a fake router that never acts).
- **The run, readings and verdict:** `agent2_eval run --step on|off` reuses N4.1's sets, turn record and summary; each turn adds `router_reply` and `router_action`. The verdict is N4.1's on the readings that carry over and refuses while any N4.2 reading is unset.
- **Voice:** `RouterAgentRAG` has the text pipeline's interface, so N2.1's `VoiceRAG` and N4.1's `VoiceUser` wire it into the voice loop. Tested with fakes, not measured (OD-9).
- **Landing** (`python -m vrag.land_agent2`): N4.1's checks, plus:
  - every step turn's action must be the one its router reply decides, with the router's own question on a clarify turn;
  - two calls per step turn (one when the router call errored);
  - the action smoke's counts, rows and bar against the owner's readings.
- **Notebook** `notebooks/kaggle/n42_agent_step_v2.ipynb` (drafted, not run): N4.1's pattern (tag-pinned clone into `/tmp`, owner-set before any install, N1.1's venv lock and engine flags word for word, the backend smoke with the D-25 headroom bar, step budgets, the session record and zip always written, saved output by design only, L-18), with the action smoke after the LLM smoke.
- **Tools:** `tools/n42_compare.py` is independent (no vrag import). It recomputes counts, deltas, the action table, the caps and the rerun against 2, and counts the no-action turns whose answer is the no-step answer word for word.
- **The memory plan:** `vrag.gpu_plan` reads the `agent2_eval` run and smoke commands; the notebook test checks every command against a T4 next to vLLM.

## Gates (2026-12-11, judged by exit status)
- `python3 harness/node_converge.py N4.2` at dcc95df (with this file's count correction): exit 0, RESULT PASS (the full suite in its tests gate; proofs and proofs-run SKIP, VR-07 not green).
- `python3 harness/node_converge.py N4.1`: exit 0, RESULT PASS, proofs PASS (1 green row) and proofs-run PASS (3 proof tests).
- `uv run ruff check .`: exit 0.
- Dry run with VR-07 treated as green in memory only: proofs PASS ("1 green rows, every dimension proven"); proofs-run PASS ("3 proof tests ran and passed, each checked by name").
- docs/prereg.md sha256 at dcc95df: 51de33163206b7c6c76177d8453b60d74d5a4cd2cce312cbca8b0c067807be0c; the notebook records the cloned file's sha256 and vrag.land_agent2 compares it with the file at the tag's commit.

- After D-34, at 664a4bd (judged by exit status): `uv run ruff check .` exit 0; `python3 harness/node_converge.py N4.2` exit 0, RESULT PASS (the full suite; proofs and proofs-run SKIP, VR-07 not green); `python3 harness/node_converge.py N4.1` exit 0, RESULT PASS (proofs and proofs-run PASS). docs/prereg.md sha256 at 664a4bd: f940936a9ff7520ce6f00c790fb3797443663be596096cec6e8d8fc329647147.

- After the pre-run review's minors, at f259daa (judged by exit status): `uv run ruff check .` exit 0; `python3 harness/node_converge.py N4.2` exit 0, RESULT PASS (the full suite; proofs and proofs-run SKIP, VR-07 not green); `python3 harness/node_converge.py N4.1` exit 0, RESULT PASS (proofs and proofs-run PASS). docs/prereg.md unchanged: f940936a9ff7520ce6f00c790fb3797443663be596096cec6e8d8fc329647147.

- After landing run n42-20261211T154853Z, at 650d59a (judged by exit status): `uv run ruff check .` exit 0; `python3 harness/node_converge.py N4.2` exit 0, RESULT PASS (the full suite, tests/test_n42_results.py included; proofs and proofs-run SKIP, VR-07 not green); the dry run with VR-07 green in memory only: proofs PASS, proofs-run PASS (3 proof tests).

## The pre-run review of a3b4efa (READY, no blockers; its five minors fixed)
- **Router records:** the router call's usage (prompt and completion tokens), finish reason and time are recorded on every step turn. The summary's `router` block and `tools/n42_compare.py` report its p50 and p95 time, token totals and finish reasons. All of it is reported, never judged.
- **Smoke tests:** the action smoke never counts a reply that does not act: not JSON, an unknown page, or a clarifying question that is not a question. The router body's sampling and seed are pinned in a test.
- **Router-failed turns:** `vrag.land_agent2` refuses a step turn whose router call errored and that claims an action (`t-clarify-q`, above).
- **Compare tool name:** the compare tool's errors name `n42_compare`.
- **N1.1's published r0** (88, 68, 81, run n11-20261209T131404Z) is reported next to the in-session reference in the verdict (`n11_published`, `judged: false`) and by the compare tool, as the amendment says. It is never judged.
- docs/prereg.md is unchanged: sha256 f940936a9ff7520ce6f00c790fb3797443663be596096cec6e8d8fc329647147.

## L-21's control for N4.2 (the orchestrator's reading, not the owner's)
- **How the control is met:** the in-notebook action smoke. It runs the router on the real engine before any measured run and stops the run, recorded, if fewer than `smoke_min_actions` (1) of its 8 rows act. The pre-run review could not run a GPU, so the smoke is the first time the router meets Qwen3-4B on vLLM 0.34.0.
- **Known limit:** the smoke uses clarify rows only, so the lookup path is not smoke-tested. On N4.1's run all 8 page-naming rows already had their page among the passages, so no lookup was due there either.

## The recommendation and its evidence (D-33)
Recommended: **(a) a router call**. Read on 2026-12-11:
- **(a) works on the installed engine without changing it.** vLLM v0.34.0 (commit 62d4bc3c) takes `structured_outputs` (json, regex or choice) and `response_format` `json_schema` on chat completions (`vllm/entrypoints/openai/chat_completion/protocol.py`) with no serve flag, so N1.1's engine is unchanged.
- **(b) brings N4.1's failure back.** Native tool calling for Qwen3 goes through the `hermes` parser (`qwen3_json` is an alias with a TODO, `vllm/tool_parsers/__init__.py`) and needs `--enable-auto-tool-choice --tool-call-parser hermes`. The model's chat template at cdbee75f writes a `# Tools` block with every signature into the system prompt whenever `tools` is sent, so it changes every answer's prompt, which is N4.1's failure.
- **(c) is untested and would move the baselines.** A different model would change every answer and every baseline (D-8). N4.1 showed only that Qwen3-4B writes no optional action line, not that it cannot choose when forced to. (c) stays the fallback if the action smoke fails.

## The OD list (answered 2026-12-11, "Accept all (Recommended)", D-34; each reading is the recommendation)
- **OD-1, `design`: which redesign is measured.** Choices: `router-call` (built), `tool-calling` (not built), `other-model` (not built). Recommended: `router-call` (D-33: it keeps N1.1's answer request byte for byte on turns without an action, needs no engine flag, and forces a decision each turn; tool calling puts the tools into every prompt through the chat template; another model changes the answers too).
- **OD-2, `max_drop`: the "no quality regression" bar.** How many of the 100 each guarded count may fall with the step against without it. Choices: `0`, `1`, `2`, `3`, `5`. Recommended: `2` (N4.1's reading, D-31).
- **OD-3, `guard_metrics`: which counts.** Choices: `correct+grounded`, `correct+grounded+citation-check`. Recommended: `correct+grounded+citation-check` (D-31).
- **OD-4, `guard_reference`: against what.** Choices: `in-session` (this session's `nostep-r0`), `n11-published` (88, 68, 81), `both`. Recommended: `in-session` (D-31).
- **OD-5, `guard_set`: on which questions.** Choices: `original-100`, `all`. Recommended: `original-100` (D-31).
- **OD-6, `trigger_reading`: what the trigger set must show.** Choices: `report`, `no-worse`. Recommended: `report` (D-31).
- **OD-7, `rerun_scope`: the prereg's seeded-rerun line.** Choices: `step`, `report`. Recommended: `step` (D-31).
- **OD-8, `unneeded_actions`: actions taken on the 100.** Choices: `report`, `at-most-5`. Recommended: `report` (D-31).
- **OD-9, `voice_measure`.** Choices: `text-only` (built), `text-and-voice` (not built). Recommended: `text-only` (D-31).
- **OD-10, `smoke_min_actions`: the action smoke's bar (L-21).** How many of the 8 smoke rows (ambiguous trigger questions) must produce an executable action before the measured runs start. Choices: `1`, `2`, `4`, `8`. Recommended: `1` (the control's purpose is to show that the action path fires on the real engine at all; a higher bar would judge the step's quality on the measured questions before the measured run, which the prereg's readings do).

## Prereg
docs/prereg.md ends with the dated N4.2 amendment, every reading filled with the owner's answer (D-34). N4.1's amendment and its published result are unchanged. tests/test_n41_eval.py now reads N4.1's amendment as its own section, from its heading to the next amendment heading, and checks that it follows N3.1's in date order; its assertions on N4.1's slots are unchanged.

## Mutation pass (L-11; one key per mutation, on copies of HEAD, never the working tree)
- **The 127 single-key mutations:**
  - 25 in `vrag.agent2`: the caps, the schema, every parse rule, the N1.1 request on no-action turns and fallbacks, the clarify retrieval and echo, the lookup exclusion, the call cap, the simulated label, the router action;
  - 16 in `vrag.agent2_eval` and `agent2_prereg`: the smoke's rows, bar, executable rule, readings refusal and error; the hosted refusal; the step-off path; the router request body; the router record; the verdict's refusal and names; the design check, the carried readings and the smoke choices;
  - 84 in `vrag.land_agent2`: N4.1's member, session, config, turn, summary and verdict rules on the copy, each audio suffix, each file a complete run needs, plus N4.2's router, call, action and smoke rules;
  - 2 in the notebook.
- **Pass 1** (one background command): 115 of 127 caught.
  - One survivor, the router's empty-question branch, was redundant: N4.1's rule already returns `EMPTY_CLARIFY`, so the branch was removed.
  - One was an equivalent mutation as written. It was rewritten and caught in pass 2.
  - The others got their own test cases (7259b17).
- **Pass 2** (one background command, the 11 survivors on fresh copies): 10 of 11 caught. The survivor, `t-clarify-q` (it disables the check that a clarify turn's question parses), was recorded here as equivalent. **That was wrong** (pre-run review of a3b4efa): a step turn whose router call errored skipped `router_problems`, so a crafted turn with no router reply could claim `clarify` or `lookup` and was accepted.
- **Pass 3** (one background command, after the review's fixes at 5bb1601): 9 mutations. The new rule, a turn whose router call errored takes no action, is caught, and so are each of the new router records (usage, finish reason, time, the summary's router block) and the unjudged N1.1 report. `t-clarify-q` still survives, and is now equivalent: a clarify turn is accepted only when its router reply parsed to `clarify`, and its question must equal the router's, which `parse_router` already held to N4.1's rules. The crafted turn above is refused by the new rule (tests/test_n42_land.py, `test_a_turn_whose_router_call_errored_takes_no_action`).
- **Result:** 127 mutations in passes 1 and 2 plus 9 in pass 3. The router's removed empty-question branch is not counted. One equivalent mutant remains, `t-clarify-q`, equivalent since 5bb1601. Every other mutation is caught.

## Run plan
- **The session:** one Kaggle session, 2 x T4, free tier, $0. Text mode: the action smoke, then nostep-r0, step-r0 and step-r1 over 124 questions.
- **Worst case: 3.1 session hours** (184 min of step budgets, under the 9 h deadline; about 6.1 T4 GPU-hours).
- **Expected: about 0.75 to 0.95 session hours** (1.5 to 1.9 T4 GPU-hours). This comes from N4.1's measured 0.714 h, plus the router call on 248 step turns, plus the smoke.
- **Tag:** `n42-measured-v1`, not created.

## History
- 2026-12-11: planned (4b99a15): graph row, VR-07, spec, criteria and tasks; D-32 (the owner's words) and D-33. `node_start.py N4.2` said DO NOT START while N4.1 was building; GO after the verifier turned VR-04 green (5a55327).
- 2026-12-11: tests first (b50efc1); the router step, readings, run, smoke and verdict, and the prereg amendment (6a0b90c); the landing check, the notebook and the compare tool (2cc843c); mutation pass 1 fixes (7259b17).
- 2026-12-11: the owner's "Accept all (Recommended)" recorded as D-34 (the expansion marked as the orchestrator's reading); tests first (b5c39cc); READINGS set, the amendment filled, the notebook intro names D-34.
- 2026-12-11: the pre-run review of a3b4efa (READY): tests first (7c65205), the five minors (5bb1601), mutation pass 3; RUN-STATE's "1 equivalent" corrected.
- 2026-12-11: run n42-20261211T154853Z (tag n42-measured-v1, 0e5ddaf) landed complete and published as PASS on the preregistered guard (drop 0 on all three counts; rerun 0 apart); compute log; tests/test_n42_results.py pins the published numbers.
- 2026-12-11: VR-07 green after the fresh verifier's PASS (e976088, not by the builder). Record-only notes: the one lookup (k8s-080) was not due by the router's own rule; every quoted percentile is nearest-rank (the turn's midpoint medians 4,416 and 6,663 ms).
