# N4.2: Agent step v2

## Problem
N4.1's agent step (D-30) put the actions in the answer prompt. In run n41-20261211T090649Z, Qwen3-4B-Instruct-2507 took no action on any of the 124 questions. The longer prompt still changed 83 of the 124 answers, and the guard on N1.1's 100 failed: grounded-correct fell from 68 to 63 and citation-check passes from 81 to 77, against at most 2. N4.1 is published as FAIL (specs/N4.1-agent-step/RUN-STATE.md; L-21). The owner chose "Redesign and re-run" (D-32). Two things have to change. Turns where the step takes no action must keep N1.1's answer request byte for byte, so that the guard measures the step and not prompt drift. And before any GPU hours are measured, a smoke on the real engine has to show that the step acts at all.

## Scope
CPU part (this build), up to a reviewed plan for one free Kaggle run:
- `vrag.agent2`: the router step. A separate, short LLM call with a constrained JSON output (`router-v1`) decides answer, clarify or lookup. The answer call is N1.1's, unchanged. The caps, the fallback, clarify and lookup reuse N4.1's rules and tool (`vrag.agent`).
- `vrag.agent2_prereg`: the readings the N4.2 verdict and the action smoke need, every one OWNER TO SET (OD-1 to OD-10 below). The verdict, the smoke and the notebook refuse while any is unset.
- `vrag.agent2_eval`: `run --step on|off`, the action smoke (L-21's control), the readings check, the verdict, and the backend smoke with the D-25 memory guard. The question sets, the per-turn record and the summary are N4.1's (`vrag.agent_eval`).
- `vrag.land_agent2`: the check (and landing) of the N4.2 Kaggle zip as untrusted input.
- `notebooks/kaggle/n42_agent_step_v2.ipynb`: the measured run's notebook. Drafted, not run.
- `tools/n42_compare.py`: an independent recomputation, with no import from vrag. It also counts how many no-action turns kept the no-step answer word for word.
- A dated prereg amendment for N4.2 with every slot OWNER TO SET.
- The question sets are unchanged: N1.1's 100 and N4.1's 24-question trigger set (16 clarify, 8 lookup), so the two runs compare.

Measured part (later, after OD-1 to OD-10 and a pre-run review): the notebook on Kaggle T4 x2, published pass or fail.

Does not deliver: a change to N4.1 or to its landed run (published as FAIL, unchanged); native tool calling or another model (OD-1, not built); a voice measurement (OD-9); the demo page's two-turn flow; any NIM or Riva container (D-3); any NVIDIA-hosted output (D-2).

## The options (D-33; the evidence read 2026-12-11)
- **(a) A router call (recommended, built).** First a separate short call whose only job is to decide. Its output is held to a JSON schema with `action` in `answer`, `clarify` or `lookup`, through vLLM's structured outputs. Then N1.1's answer call runs, unchanged.
  - **Evidence:** vLLM v0.34.0 (commit 62d4bc3c, the version the notebook installs, D-15) takes `structured_outputs: {"json": <schema>}` (or `choice`, or `regex`) on a chat completion, and `response_format` of type `json_schema`. See `vllm/entrypoints/openai/chat_completion/protocol.py`, `ChatCompletionRequest.structured_outputs` and `check_structured_outputs_count`. It needs no serve flag, so N1.1's engine flags stay word for word.
  - **Why it answers N4.1's failure:**
    - The decision is forced on every turn, instead of offered inside an answer the model may simply write.
    - A turn with no action sends N1.1's answer request, so it cannot drift.
  - **Cost:** one short extra call per turn (at most `ROUTER_MAX_TOKENS` 96 tokens out).
- **(b) Native tool calling.** Not built.
  - **Evidence:**
    - At v0.34.0, Qwen3's JSON tool calls are parsed by the `hermes` parser. `qwen3_json` is an alias of `Hermes2ProToolParser`, with a TODO that "a dedicated parser should treat the template's newline ... as framing" (`vllm/tool_parsers/__init__.py`). It needs `--enable-auto-tool-choice --tool-call-parser hermes` on the engine.
    - The model's chat template at the pinned commit (tokenizer_config.json at cdbee75f) puts a `# Tools` block with every function signature into the system prompt whenever `tools` is sent.
  - **Why not:** offering the tools on the answer call changes every answer's prompt, which is N4.1's failure again. Offering them only on a separate call with `tool_choice: required` is option (a), with engine flags added and a parser marked TODO.
- **(c) Another model.** Not built.
  - **Evidence:** N4.1 shows that Qwen3-4B did not write an optional action line inside an answer. It does not show whether the model can choose when made to choose.
  - **Why not now:** the answer model is the owner's (D-8), and every baseline (N1.1, N2.1, N3.1) is on it. A new model would change the answers too, so the guard could not isolate the step.
  - **When:** it stays the fallback if the action smoke shows the router cannot act on Qwen3-4B either.

## Design (D-33)
- **The router call.**
  - **Prompt:** the system prompt `vrag.agent2.ROUTER_PROMPT` (`router-v1`) asks for a decision, never an answer. The user message is N1.1's passage block and the question, ending `Decision:`.
  - **Request:** greedy, seeded and asking for log-probabilities as N1.1's, with `max_tokens` 96 and `structured_outputs: {"json": ROUTER_SCHEMA}`.
  - **Schema:** `action` (enum), `question` and `page` (strings, empty when unused), no other keys.
- **The decision.** The reply is parsed as JSON and checked against the schema.
  - A clarifying question must pass N4.1's rules: at most 30 words, ends with "?", no citation label, one line.
  - A page must resolve in the corpus.
  - Anything else falls back to N1.1's call, which is what an `answer` decision sends too, with its reason. The reasons are N4.1's, plus `ROUTER_JSON` (not JSON, or not the schema) and `CAP`.
- **The answer call.**
  - **On `answer` or a fallback:** `build_messages(question, passages, SYSTEM_PROMPT)` on the first passages: N1.1's request body, byte for byte.
  - **After a clarification:** retrieval runs again on the question and the reply, and the call is `build_clarified_messages`, which uses N1.1's system prompt.
  - **After a lookup:** the page's best 3 chunks not already given are appended as the next labels.
- **The caps.**
  - **What they are:** at most `MAX_ACTIONS` (1) action and `MAX_LLM_CALLS` (2) calls per turn: the router and the answer. The caps drive the logic: an action beyond them is not executed (reason `CAP`).
  - **No second action:** the answer call never offers an action. An answer that is itself an action line is scored as written and counted (`second_action`).
- **Spans.** `embed`, `search`, `rerank`, `route`, then `clarify` (with the `-2` retrieval spans) or `tool`, then `llm` and `cite`. `turn_ms` covers the whole step.
- **The action smoke (L-21's control).**
  - **Where:** `python -m vrag.agent2_eval action-smoke`, after the LLM smoke and before any measured run.
  - **What it does:** runs the router alone, on the real engine with the run's own retrieval, on the first 8 clarify rows of the trigger set (`SMOKE_ROWS`). It records each decision and how it parsed in `<RUN>-action-smoke.json`.
  - **The bar:** it fails, and the notebook stops before the measured runs (a failed setup step, recorded, landed as partial), when fewer than `smoke_min_actions` (OD-10, the owner's) of the 8 rows produce an executable action.
- **Voice.** `RouterAgentRAG` has the text pipeline's interface, so N2.1's `VoiceRAG` and N4.1's `VoiceUser` wire it into the voice loop unchanged. It is tested with fakes and not measured (OD-9).
- **The baseline is N1.1.** `--step off` is N1.1's code path, as in N4.1. On every turn without an action, `--step on` sends the same answer request as `--step off`. A test checks this byte for byte on stand-ins, and the compare tool counts the identical answers in the run.

## Owner decisions
Set already:
- the prereg's thresholds (correctness at least 80%, grounded-correct at least 90%, the seeded rerun within 2 points), unchanged;
- the LLM (D-8);
- open weights only (D-2, D-3);
- "Redesign and re-run" (D-32).

### Open decisions (OD): answered 2026-12-11, "Accept all (Recommended)" (D-34); `vrag.agent2_prereg.READINGS` holds each recommendation
They were OWNER TO SET until the owner's answer; the questions as put are kept below. The builder sets none of them. Where a reading carries over from N4.1, the recommendation is the owner's answer there (D-31). While any is unset, `agent2_eval readings` exits 1, and so do the notebook's `owner-set` step (before anything is installed), the action smoke and the verdict.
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

## Metrics on errors, timeouts and retries
As N4.1 ("Metrics on errors, timeouts and retries" in specs/N4.1-agent-step/spec.md), plus:
- **An LLM error on the router call:** the turn records `error` and makes no answer call. It counts in `n_llm_errors` (exit 3), and three errored turns in a row stop the run (exit 4), as D-13.
- **A router reply that is not JSON or not the schema:** a result, not an error. N1.1's call answers, `fallback_reason` is `ROUTER_JSON`, and `n_fallback` counts it.
- **A turn with no action:** two calls (the router and N1.1's answer), action `answer`.
- **The action smoke:** a router error on a smoke row fails the smoke. A smoke row whose decision does not parse, or parses to `answer`, is a row without an action.

## Run plan (one Kaggle session, 2 x T4, free tier, $0)
- **Setup as N4.1:** N1.1's venv lock and engine flags word for word, embed and rerank on GPU 0 (the backend smoke with 1 GiB of headroom, D-25), and vLLM on GPU 1. The action smoke runs after the LLM smoke.
- **Runs:** three runs over the 124 questions, in order: `nostep-r0`, `step-r0`, `step-r1`.
- **Steps and budgets (min):** gpu-check 2, clone 5, owner-set 1, install 20, venv-check 5, backend-smoke 10, prereg 1, snapshot 10, verify-questions 5, vllm-start 20, llm-smoke 5, action-smoke 5, eval-nostep-r0 30, eval-step-r0 30, eval-step-r1 30, verdict 5. Total 184 min.
- **Worst case: 3.1 session hours** (184 min), under the notebook's 9 h deadline and Kaggle's 12 h; about 6.1 T4 GPU-hours.
- **Expected: about 0.75 to 0.95 session hours** (1.5 to 1.9 T4 GPU-hours). This comes from N4.1's measured session, 0.714 h:
  - install 1.67 min, backend smoke 1.01, vLLM start 3.13;
  - the three runs took 12.05, 12.26 and 12.26 min.
  - On top of that, the router call adds about 0.3 to 0.8 s to each of the 248 step turns (a short constrained output over the same prompt), about 1.5 to 3.5 min, plus about 1 to 2 min for the action smoke (it loads embed and rerank).
- **One session;** no retry is planned. Saved output by design: only the zip and four small files stay in `/kaggle/working` (L-18).
- **Tag:** `n42-measured-v1` on the reviewed commit; not created by the builder.
