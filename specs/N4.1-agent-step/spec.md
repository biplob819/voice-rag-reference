# N4.1: Agent step

## Problem
The PRD's last pipeline goal is "a simple agent step: the assistant can ask a clarifying question or call one tool (for example a document lookup by ID)", and the Tech Spec's milestone M4 accepts it when "eval shows no quality regression". Two risks come with it. An agent that may act can loop, ask several questions or call tools without end, so it needs a hard cap and a fallback that is the plain pipeline. And the instructions that let the model act change the prompt every question sees, so the step can lower the quality of answers that never needed it. Before any GPU time, the step has to be built and bounded on CPU with fakes, both with and without the step have to run on the same questions in one session, and the bar for "no quality regression" has to be the owner's, committed in the prereg before the run.

## Scope
CPU part (this build), up to a reviewed plan for one free Kaggle run:
- `vrag.agent`: the bounded step. One extra prompt rule set (`agent-v1`), the action grammar, the hard caps, the fallback, the document lookup tool, the scripted (simulated) user, and the step inside the text pipeline (`AgentRAG`) and inside the voice loop (`AgentVoice`, after-check-pass speaking, D-20).
- `vrag.agent_prereg`: the readings the N4.1 verdict needs (OD-1 to OD-8 below; the owner's answers, D-31). The verdict and the notebook refuse while any is unset.
- `vrag.agent_eval`: the question sets (N1.1's 100 and the trigger set), `run --step on|off` (text mode, N1.1's engine and request format), the per-turn record, the summary, the verdict, the backend smoke with the D-25 memory guard.
- `data/questions/k8s_agent_v1.jsonl`: the trigger set, questions authored for this repo in N1.1's format (D-9) with what should trigger the step.
- `vrag.land_agent`: the check (and landing) of the N4.1 Kaggle zip as untrusted input.
- `notebooks/kaggle/n41_agent_step.ipynb`: the measured run's notebook. Drafted, not run.
- `tools/n41_compare.py`: an independent recomputation of the with and without counts, the action table and the caps from the committed turns, with no import from vrag.
- A dated prereg amendment for N4.1 (every threshold slot OWNER TO SET until D-31 filled them).

Measured part (later, after OD-1 to OD-8 and a pre-run review): the notebook on Kaggle T4 x2, published pass or fail.

Does not deliver: more than one action per turn, multi-turn dialogue beyond the one clarification, a tool other than the document lookup, a voice measurement of the step (OD-8), the demo page's two-turn flow, any NIM or Riva container (D-3), any NVIDIA-hosted output (D-2).

## Design (D-30)
- **One call, actions in the prompt.** The step's prompt is N1.1's system prompt with three rules added (`vrag.agent.AGENT_RULES`): if the question can mean two or more things in these passages with different answers, reply with one line `CLARIFY: <one short question>`; if the user names a documentation page by its path and no passage comes from that page, reply with one line `LOOKUP: <page path>`; otherwise answer as the rules above say. A question that needs neither costs the same single LLM call as N1.1. Rejected: a separate router call before the answer (a second LLM call on every question, about 1 to 2 s more per voice turn, which N2.1's 4.9 s p50 cannot afford); vLLM's tool-calling API (it needs `--enable-auto-tool-choice` and a parser flag, an engine change the baseline does not have, and its output is harder to cap).
- **The action grammar.** The whole reply, stripped, is one line starting `CLARIFY:` or `LOOKUP:`. Anything else is an answer and is checked as one. An action that does not parse is never executed: an empty or over-long clarifying question (`MAX_CLARIFY_WORDS` 30), one that does not end with "?", one carrying a citation label, a second line, or a page the corpus does not have goes to the fallback, with the reason recorded.
- **The hard cap.** At most one action per turn (`MAX_ACTIONS` 1) and at most two LLM calls per turn (`MAX_LLM_CALLS` 2). The second call always uses N1.1's plain prompt, which offers no action, so a second action cannot be taken; a second reply that is itself an action line is scored as written (it fails the citation check) and counted (`n_second_action`). Each LLM call keeps the 120 s client timeout, so a turn is bounded in time too. The lookup adds at most `MAX_LOOKUP_PASSAGES` 3 passages.
- **The fallback.** A turn whose action does not parse, or whose lookup names an unknown page, answers with N1.1's call on the same passages: the no-step path, recorded `action: fallback` with `fallback_reason`. Greedy decoding with the same seed makes it N1.1's answer to that prompt.
- **Clarify.** The clarifying question goes to the user; the reply comes back; retrieval runs again on the question and the reply together; the second call sees the new passages, the question, the clarifying question and the reply. In the measured run the user is scripted (simulated, `user_simulated: true` on the turn): a trigger-set question has its own `clarify_reply`, any other question gets the fixed `NO_CLARIFY_REPLY` ("Please answer the question as I asked it."). The citation check's echo rule reads the question and the reply together, so repeating the reply is not new content.
- **Lookup (the PRD's "document lookup by ID").** The id is a page path under concepts, tasks or tutorials, with or without `.md`, `/docs/` or the kubernetes.io prefix. The tool returns the page's chunks ranked by the run's reranker for the question (the overlap fake in tests), the top 3 not already given, appended as the next labels (P6 to P8), and the second call answers over all of them.
- **Spans.** As N1.1 for the first pass (`embed`, `search`, `rerank`, `llm`), then `tool` (lookup) or `clarify` (the reply), then the second pass with the suffix `-2` (`embed-2`, `search-2`, `rerank-2` after a clarification; `llm-2`), then `cite`. Each turn records `turn_ms`, the whole step on one `perf_counter` clock.
- **Voice (`AgentVoice`).** ASR, then the step. A clarifying question is said by TTS at once (`tts-clarify`, after-check-pass does not apply to it: it cites nothing); the reply audio goes through ASR (`asr-reply`); the second pass runs; the answer is spoken only if it passes the check, else the fallback line (D-20). Voice-to-first-audio is to the first sound of the clarifying question on a clarify turn, and `voice_to_answer_ms` runs to the first sound of the answer. Built and tested with fakes; the measured run is text mode (OD-8).
- **The baseline is N1.1.** `--step off` is the N1.1 code path: the same prompt, request body, engine flags, k values and scoring (`vrag-evalkit-3`). On stand-ins it gives the same turns as `vrag.evaluate run`.

## The trigger set (`data/questions/k8s_agent_v1.jsonl`)
Questions authored for this repo in N1.1's format (D-9: key facts, distractors, verbatim evidence spans from the pinned snapshot, CC-BY-4.0, `provenance: authored for this repo`), plus:
- `expected_action`: `clarify` (an ambiguous question) or `lookup` (a question that names a page by its path). N1.1's 100 questions are `answer`.
- Clarify rows: `clarify_reply` (what the scripted user says back, picking one reading), `alt_path` and `alt_evidence` (a verbatim span showing the other reading's different answer, so the ambiguity is auditable). The key facts are the picked reading's answer; a distractor matches the other reading's answer.
- Lookup rows: `lookup_page` (the gold page without `.md`), named verbatim in the question.
- Checks (tests/test_n41_questions.py): every N1.1 rule on each row and across the union with the 100 (no near-duplicate, no leak); no key fact in the reply; the question and reply together do not copy the evidence; the alt evidence is in the snapshot; a distractor matches it.
Without the step, an ambiguous question is answered as asked; with it, the model may ask first. The trigger set shows what the step buys; the 100 show what it costs.

## Owner decisions
Set already: the prereg's thresholds (correctness at least 80%, grounded-correct at least 90%, the seeded rerun within 2 points), which this node does not change; the LLM (D-8); open weights only (D-2, D-3).

### Open decisions (OD): answered 2026-12-11, "Accept all (Recommended)" (D-31); `vrag.agent_prereg.READINGS` holds each recommendation
They were OWNER TO SET until the owner's answer; the questions as put are kept below. The builder sets none of them. While any is unset, `agent_eval readings` exits 1, and so do the notebook's `owner-set` step (before anything is installed) and the verdict.
- **OD-1, `max_drop`: the "no quality regression" bar.** How many of the 100 each guarded count may fall with the step against without it. Choices: `0`, `1`, `2`, `3`, `5`. Recommended: `2` (the same 2 points as D-27's guard and the prereg's seeded-rerun bound, which is the run-to-run noise the prereg already accepts).
- **OD-2, `guard_metrics`: which counts.** Choices: `correct+grounded`, `correct+grounded+citation-check`. Recommended: `correct+grounded+citation-check` (each of the three may fall at most OD-1; as D-29 read the N3.1 guard).
- **OD-3, `guard_reference`: against what.** Choices: `in-session` (this session's `nostep-r0`, the same questions, engine and passages), `n11-published` (N1.1 r0: 88 correct, 68 grounded-correct, 81 citation-check passes), `both`. Recommended: `in-session` (the task's "with and without on the same questions"); N1.1's counts are reported next to it.
- **OD-4, `guard_set`: on which questions.** Choices: `original-100` (N1.1's 100, where the step should never be needed), `all` (the 100 and the trigger set). Recommended: `original-100`; the trigger set is reported.
- **OD-5, `trigger_reading`: what the trigger set must show.** Choices: `report` (with and without reported, not judged), `no-worse` (with the step, its correct and grounded-correct counts are at least those without). Recommended: `report`.
- **OD-6, `rerun_scope`: the prereg's seeded-rerun line.** Choices: `step` (step-r1 within 2 of step-r0 on correctness and grounded-correct over the guard set, judged, part of the pass), `report`. Recommended: `step`.
- **OD-7, `unneeded_actions`: actions taken on the 100.** Choices: `report`, `at-most-5` (at most 5 of the 100 take an action, judged). Recommended: `report` (the quality bar already counts any harm; a needless question costs a round trip, which the turn times show).
- **OD-8, `voice_measure`: is the step measured in the voice loop too.** Choices: `text-only` (built: the measured run is text mode, as N1.1), `text-and-voice` (needs a build change and a new review before the run: Piper audio for the replies, ASR and TTS in the run). Recommended: `text-only`; the voice integration is tested with fakes and the step's added time is reported from the text run's spans.

## Metrics on errors, timeouts and retries
As N1.1 ("Metrics on errors, timeouts and retries" in specs/N1.1-text-rag/spec.md), plus:
- **An LLM error on either call:** the turn records `error`, an empty answer, and counts in `n_llm_errors`; no second call follows an error on the first. Any error fails the step (exit 3), three errored turns in a row stop the run (exit 4), as D-13.
- **A malformed action:** a result, not an error: the fallback answers, `fallback_reason` names why, and `n_fallback` counts it.
- **A second action line:** a result: scored as written, counted in `n_second_action`.
- **An unknown page:** a fallback with reason `UNKNOWN_PAGE`.
- Every metric of N1.1 is computed on the final answer of the turn with the passages it cited from; an errored turn keeps its place in every denominator.
- **Counts per set and per action:** `by_set` (`original`, `trigger`) and `by_action` (`answer`, `clarify`, `lookup`, `fallback`) hold the same integer counts as `counts`; `actions` is the table of expected against taken action; `n_llm_calls` the calls made; `turn_ms` p50 and p95 per action are reported, never judged.

## Run plan (one Kaggle session, 2 x T4, free tier, $0)
- Text mode, as N1.1: N1.1's venv lock (`notebooks/kaggle/venv-cuda13.txt`) and engine flags (vllm 0.34.0, the same `vllm serve` arguments as run n11-20261209T131404Z), embed and rerank on GPU 0 in the eval process, vLLM on GPU 1. No speech package is installed.
- Three runs over the 124 questions (the 100 and the trigger set), in this order: `nostep-r0` (the step off), `step-r0` (on), `step-r1` (on, the seeded rerun).
- The D-25 memory guard: the backend smoke loads embed then rerank in the run's order and fails without 1 GiB of GPU 0 headroom; `vrag.gpu_plan` reads `agent_eval` commands, and a test checks every command the notebook runs against a T4 next to vLLM.
- Steps and budgets (min): gpu-check 2, clone 5, owner-set 1, install 20, venv-check 5, backend-smoke 10, prereg 1, snapshot 10, verify-questions 5, vllm-start 20, llm-smoke 5, eval-nostep-r0 30, eval-step-r0 30, eval-step-r1 30, verdict 5. Total 179 min.
- **Worst case: 3.0 session hours** (179 min), under the notebook's 9 h deadline and Kaggle's 12 h; about 6.0 T4 GPU-hours.
- **Expected: about 0.8 to 1.1 session hours** (1.6 to 2.2 T4 GPU-hours): setup about 10 min (N1.1: install 1.55, backend smoke 0.98, vLLM start 3.13), each run about 13 to 17 min (N1.1: 10.72 min per 100 questions, so 13.3 for 124 without the step, plus the second calls of the turns that act).
- One session; no retry is planned. Saved output by design: only the zip and four small files stay in `/kaggle/working` (L-18).
