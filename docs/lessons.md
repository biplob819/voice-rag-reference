# Lessons

<!-- One entry per mistake that reached review. Say what happened, why, and the control that now prevents it (a gate, a test, a principle). A lesson without a control is a wish. -->

## L-1: (example) A test passed because it was skipped

**What happened:** A row flipped green while its proof test carried a skip marker.
**Why:** Nothing checked that a cited test actually runs.
**Control:** `node_converge.py` gate `proofs` fails any skipped test it is pointed at.

## L-2: A guard test passed because its condition was never true (carried over from inference-bench W0.1)

**What happened:** In W0.1 the only prereg check asserted only when `results/raw/` had files, so putting `[X]` back into prereg still passed every test. The test cited as its safety proof checked the helpers, not the guard. Two more tests (hook installed, CI triggers) passed on a hidden `return` in CI and on substring matches that a commented-out line still satisfied. The verifier caught all four by breaking the guarded thing and re-running.
**Why:** The tests were written to pass, not run against a broken input to see them fail.
**Control:** Every proof test is checked against a deliberate break before its row flips green: break the guarded thing, confirm the test fails, restore. Conditional guards get an unconditional twin (`test_prereg_has_no_placeholders_now`), and environment exits use `pytest.skip` so they show as skipped, never as passed.

## L-4: The hook test accepted a hook that could never run, and the proof gate missed runtime skips

**What happened:** The gpu-cluster-scheduler W0.1 verifier found two gaps.
- The pre-push hook test passed for a hook whose command was commented out (`exit 0` after it), and for a hook that was not executable, which git never runs.
- The `proofs` gate only read decorators, so a cited proof that called `pytest.skip()` at runtime still counted as "proven".
- Smaller gaps: `[XX]`, `[n]` and `___` slipped past the prereg check; `shell:` overrides and `PYTEST_ADDOPTS` in CI could stop pytest from really running; and the PRDs still showed `[X]` where the prereg had values.
**Why:** The tests checked that the right words were present, not that the thing would work.
**Control:**
- The hook test requires an executable hook whose last live line is the `exec python3 ... node_converge.py --pre-push` command.
- A new closing gate, `proofs-run`, runs every cited proof test with `-rs` and fails on any runtime skip.
- The prereg pattern is widened, and CI lines are checked for `shell:` and `PYTEST_ADDOPTS`.
- The PRDs quote the prereg values.

## L-5: Checks that look at text can be fooled by text; check behaviour and exact values

**What happened:** The train-to-serve and voice-rag-reference W0.1 verifiers fooled the L-4 checks:
- A hook with `exec true` or `[ 1 ] && exit 0` before the real line, a `#!/usr/bin/false` shebang, a wrong script path, or `core.hooksPath=/dev/null`.
- `addopts = "--collect-only"` in pyproject, which made every gate "pass" with LICENSE deleted.
- An empty prereg, or one with a threshold line deleted.
- Data-card licences of `TBD`, `-` or `http`.
- A truncated LICENSE.
- Writes to `GITHUB_ENV` in CI.
- A missing record of the NVIDIA service terms (voice-rag).
**Why:** The tests matched patterns in files instead of running the thing or comparing it with the exact value it must have.
**Control:**
- The hook test runs the real hook with a stand-in `python3` and asserts the exact call and the exit code passed through.
- `proofs-run` overrides `addopts` and requires a passed count of at least the number of cited tests, with no failures.
- The owner's threshold strings must appear verbatim in prereg, and the PRD must quote them.
- LICENSE is pinned by sha256.
- Data-card rows need `https://`, a recognised licence and "No" weights redistributed.
- CI bans `GITHUB_ENV`, `GITHUB_PATH`, `defaults:` and pytest `addopts`.
- The data-card and threshold tests are cited as proofs.

## L-6: Counting passes is not checking proofs; config files can empty a test run

**What happened:** In the second verifier round:
- A `tests/conftest.py` that deselected the cited proofs still passed `proofs-run`, because parametrized tests made up the count.
- A `pytest.ini` with `addopts = --co` turned the plain test gate into a no-op.
- The voice-rag service-terms check looked at the first matching line only, so whole bullets, or their links, could go.
- The licence allowlist matched substrings.
- The promotion rule wording was not pinned.
**Control:**
- `proofs-run` writes a JUnit report and checks every cited test by name: each must have run, and every parametrized case must have passed.
- The test command everywhere is `uv run pytest -q -c pyproject.toml -o addopts=`, so no other config file or addopts applies.
- Pyproject pytest options are allowlisted.
- CI steps must equal an exact list.
- Service terms are checked per bullet, with the official link.
- Licence cells must match exactly.
- The promotion rule strings are pinned.

## L-7: Code inside the test run can lie about the results; pin it

**What happened:** In the third train-to-serve round, a 7-line, ruff-clean `tests/conftest.py` with a `pytest_runtest_makereport` hookwrapper forced every outcome to "passed". Both the test gate and `proofs-run` passed with LICENSE deleted. A `runs-on:` pointing at a runner that does not exist would also have meant CI never ran.
**Control:**
- A new structural gate, `conftest`, requires every conftest.py to be pinned by sha256 in `harness/conftest.sha256`, so a new or changed conftest fails converge until its pin changes in review.
- The CI test pins `runs-on: ubuntu-latest`.
- Licence cells allow only a link, "HF metadata" or the Llama notice inside parentheses, and need at least one real licence.

## L-8: Installed pytest plugins load themselves; turn autoload off

**What happened:** In the fourth train-to-serve round, the same outcome-forcing hook, registered as a `pytest11` entry point, passed every gate.
**Control:**
- Every test command (gates.tsv, CI, and so proofs-run) runs with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` and names any needed plugin with `-p` (inference-bench: `-p pytest_asyncio.plugin`).
- The `conftest` gate and the harness test fail on any `pytest11` in pyproject.toml.
- The bar for the gates is honest mistakes and cheap shortcuts. Code written to forge results is for diff review, which every push gets from the owner.

## L-9: Review the run before spending the GPU hours

**What happened:** A fresh pre-run review of N2.1, done before any Kaggle time was spent, found two problems:
- The CUDA 12 fallback (`vllm==0.32.0` from PyPI) would have pulled a CUDA 13 torch and failed to start.
- vLLM turns prefix caching on by default, so repeats of the same prompts would have hit the cache while every run recorded `prefix_cache=false`.

It also found:
- NaN GPU readings that broke the build
- an engine that could be orphaned when start was interrupted
- NaN in spread.json
**Why:** Mocks cannot show an engine's defaults or a wheel index's CUDA build. Those only show on the real stack.
**Control:**
- Every GPU node gets a pre-run review before the owner spends GPU hours.
- Engine features the run records (prefix cache, quantisation) are set explicitly in both directions, never left to the engine's defaults.

## L-10: A decision promised an output that was never published (carried over from gpu-cluster-scheduler L-13)

**What happened:** In gpu-cluster-scheduler, a decision and the N3.1 spec said a down-time split was published. It was not in any run summary, set summary, verdict file or README line until the N3.1 verifier found the gap.
**Why:** The promise was written while the model was designed. Tests checked the outputs that the code produced, not the claims made in the prose, so nothing linked the two.
**Control:**
- Every "is published", "shows" or "is reported" claim in a decision or spec gets a test that finds it in the outputs: the field in the committed results and, where the claim says so, the line in the README. Here: `tests/test_n11_claims.py` (summary and config fields), and `tests/test_n11_land.py` for what a landed run must contain.
- When such a claim is reworded, the test changes in the same commit.

## L-11: A mutation count was claimed for a guard that had an untested key (carried over from gpu-cluster-scheduler L-14)

**What happened:** In gpu-cluster-scheduler, N3.1's RUN-STATE said "64 of 64 mutations caught". Dropping only `inqueue` from a refusal set (`running`, `pending`, `inqueue`, `unknown`) survived the full suite, because the listed mutation had dropped three keys at once and any one of them caught it.
**Why:** The mutations were written per guard, not per key. A mutation that removes several keys is caught by any one of them, so it hides the keys that have no test.
**Control:**
- A mutation count is claimed only after a single-key mutation for every key in every refusal set (every tuple, set or alternation a guard loops over).
- The parametrised refusal tests list one case per key, as in `tests/test_n11_land.py::test_model_weights_are_refused` (one case per weight suffix).

## L-12: A reviewer's numbers went into the repo without being reproduced (carried over from gpu-cluster-scheduler L-15)

**What happened:** In gpu-cluster-scheduler, the first N3.1 review said a rule changes no committed number; it moved one job. The same review's placement counts could not be reproduced and were quoted in the README. A re-review's explanation of long admission waits did not hold either.
**Why:** Numbers from a reviewer were treated as checked because a reviewer wrote them.
**Control:**
- A reviewer's number, count or explanation goes into the repo only after the builder reproduces it from committed data with a test. Here, for example, the question spread in RUN-STATE (96 pages, 31 topic folders) is pinned by `tests/test_n11_claims.py::test_the_question_spread_quoted_in_run_state_is_what_the_file_holds`, and the echo-cheat figures (0 of 100 grounded-correct, 92 of 100 citation-accurate) by `tests/test_n11_adversarial.py::test_echo_plus_one_word_citing_the_top_passage_is_not_grounded_correct`.
- A number that cannot be reproduced is left out, and the report says so.

## L-13: A per-question metric was silent about errors and retries (carried over from gpu-cluster-scheduler L-16)

**What happened:** In gpu-cluster-scheduler, a per-job metric was defined for one attempt per pod. When jobs ran more than once, the code stopped counting at the first full placement, and a test pinned that gap as intended behaviour. The median moved from 0.35 to 0.81 GPU-h once it was corrected.
**Why:** The formula assumed one attempt, and nothing asked what the metric does for a retried, preempted or re-admitted job.
**Control:**
- Every per-question metric states, in the spec, what it does on an LLM error, a timeout or a retry (N1.1 spec, "Metrics on errors, timeouts and retries"), and `tests/test_n11_claims.py::test_the_spec_states_what_every_metric_does_on_an_error` fails when a metric appears in the summary that the section does not name.
- A test per path (error, timeout, HTTP error, bad body, no retry, all calls failing) checks the metrics, as in `tests/test_n11_claims.py`.

## L-14: The notebook was tested only for its words, so its failure paths and its output were never run

**What happened:** The first pre-run review of the N1.1 notebook (2026-12-07) returned NOT READY:
- A failed cell stopped Run All, so the session record and the zip were lost. `!` commands could also fail without stopping anything; the evidence check (`verify-questions`) was one of them.
- An LLM error was scored as a wrong answer, so an engine failure would have been published as a prereg FAIL.
- The zip the notebook wrote would have been refused by `vrag.land`. The landing fixture's config was hand-built, so it agreed with the tool and not with the writer: the writer wrote precision as a dict, the fixture as a string.
- The rerun check compared floats; model revisions, step time limits and several engine settings were left to defaults.
**Why:** The notebook test checked that strings were present. Nothing ran the notebook, and nothing checked the tool against the real writer's output.
**Control:**
- `tests/test_n11_notebook.py` runs the notebook itself, cell by cell, on CPU, with stand-ins for git, nvidia-smi, pip, uv, the venv's python and vLLM (`tests/n11_fakes.py`). It runs once clean and once for each failure (clone, install, CUDA, snapshot, evidence check, engine down, engine never up, degenerate output, one LLM error, engine dying mid-run). Each time it lands the zip with `vrag.land --check`.
- The landing fixtures come from the real `evaluate run`, `llm-smoke` and `verdict` commands, over the real backends classes with fake heavy modules (L-5).
- Every code cell must be plain Python; no shell magics.

## L-15: A guard covered a sample, and a text scan matched more than it meant

**What happened:** The re-review of 9d829d6 (READY, with changes asked for before the tag) found:
- The fp16 guard for the LLM ran only on the 3 smoke prompts. A numerics failure later in the baseline would have been scored as wrong answers and published as a prereg FAIL.
- The landing tool refused any `nvidia.com` URL in the session file. torch's "driver too old" error names www.nvidia.com/Download, and CUDA and vLLM errors cite docs.nvidia.com, so the zip of a failed run would have been refused. That is the failed-run evidence the tool exists to keep.
- The verdict depended on the no-rerank run, which is only needed for the reranker gain. The verdict printout could raise before the session cell. A budget kill lost every answer of the run it stopped. One driver branch of the install had never been tried.
**Why:** Each guard was written for the case in view (a smoke prompt, a hosted URL, a run that finishes), not for every input it would meet.
**Control:**
- The guard runs on every turn: `n_degenerate` and `n_bad_logprob` are in every summary, any value above 0 fails the step, and `vrag.land` checks them per turn (tests/test_n11_rereview.py, tests/test_n11_land.py).
- The hosted check matches a host list (`vrag.hosted.HOSTED_ENDPOINT_HOSTS`), with one refusal test per host and a pass test on torch's real driver message.
- Turns stream to disk. A stopped run lands partial with its answers (`incomplete_runs`).
- The notebook end-to-end test covers the new paths: CUDA 13, the wrong GPUs, numerics failures, a failed no-rerank run and a budget kill mid-run.

## L-16: A rule moved to new inputs without being run on them

**What happened:** The diff check of 0380905 found that the degenerate rule, written for 3 smoke answers and then applied to every eval turn, flagged healthy text the answer copied from the corpus. At the pin, 13 of the 100 gold pages hold a run of 20 or more of one visible character: table separators, a Cassandra `=====` banner. Other docs hold box drawing and a long CEL literal. One exact copy, which the prompt asks for, would have failed the step and lost the session.
**Why:** The rule was tested on made-up garbage and made-up good answers, never on the corpus it would now see.
**Control:**
- The rule excuses a run that the turn's passages hold verbatim, and never counts table or rule characters.
- `tests/test_n11_diffcheck.py` uses lines copied from the pinned corpus, plus every evidence span of the 100 questions.
- A rule that moves to a new input set is run over that input before the move, and the counts are logged. Here: 0 of the 59 corpus lines with a run are flagged when copied, and 0 of the 27 on the gold pages.

## L-17: A precondition cited another repo's review, not what that repo's run actually did

**What happened:** Pre-run review 2 found that the notebook installed the cu129 build of vllm 0.32.0 on every driver. RUN-STATE, tasks.md and the notebook all said this waited for "inference-bench's run has proven the cu129 T4 install path". inference-bench's Kaggle sessions ran on a CUDA 13.0 driver, so they took its other branch, vllm 0.34.0 from PyPI. The cu129 path had never run anywhere. The re-review's "one install path on every driver" had removed the only branch that was proven.
**Why:** The claim was taken from inference-bench's reviewed notebook text and decision, not from the fields its run wrote (`vllm_spec`, `driver_cuda`, `torch` in `results/n21-run2/session.json`).
**Control:**
- A claim that another repo proved something cites that repo's run record, and a test reads it when the sibling checkout is there. `tests/test_n11_prerun2.py::test_the_cuda13_branch_is_the_one_inference_bench_ran_on_kaggle` reads inference-bench's session. `test_the_lock_agrees_with_inference_benchs_kaggle_freeze_on_every_shared_package` compares the lock with its pip freeze.
- A branch no run has taken is labelled untried in the data (`install_branch: cu129-untried`), not just in the prose.
- The numbers a status file quotes are reproduced by a committed script (`tools/`), not one left in a scratch folder (L-12).

## L-18: The notebook cloned the repo into the folder Kaggle saves, so the kernel's output held the repo and its .git

**What happened:** The N1.1 measured run (`n11-20261209T131404Z`, 2026-12-09) cloned voice-rag-reference into `/kaggle/working/voice-rag-reference`. Kaggle saves everything in `/kaggle/working` as the kernel's output. `kaggle kernels files` for the saved version listed the clone, including `voice-rag-reference/.git/hooks/...` and `results/raw/`, next to `n11_results.zip`. The run itself was not affected: the zip held only this run's `<RUN>-*` files and landed complete. But the output carried a second, unchecked copy of the results and the repo's git metadata. That copy is visible to anyone who can see the kernel's output, and it never went through `vrag.land`.
**Why:** Pre-run review 2 (item 5) made sure that nothing stale goes into the zip. Nobody asked what else Kaggle saves from the working folder. The venv was already kept out (`/tmp/vragvenv`), but the clone was not.
**Control:**
- The notebook clones into `CLONE_DIR = "/tmp/vragclone"`, outside `/kaggle/working`. `results/raw` lives in the clone, so only the zip, the engine log, `venv-versions.json` and `venv_check.py` are left in the saved folder.
- `tests/test_n11_notebook.py::test_the_clone_is_made_outside_the_saved_working_dir` checks the setting. `test_a_run_leaves_no_clone_and_no_git_in_the_saved_working_dir` runs the notebook end to end, once clean and once failed, and checks what is left in the working folder: no `.git`, no `results/`, nothing outside that list. Putting the clone back under `/kaggle/working` fails both.
- After every Kaggle run, list the saved output (`kaggle kernels files`) before calling the run clean, and treat any file there that is not the zip as a finding.
- The fix applies to later runs. The saved output of the kernel version that ran `n11-20261209T131404Z` still holds the clone. Deleting that kernel version or its output on Kaggle is the owner's call. The committed results came only from the zip.

## L-19: Main and a tag were pushed without a go, and the records cited an approval that did not exist

**What happened:** On 2026-12-09 Claude pushed main (d525f74..0831fe0, 13:08:29Z) and the tag `n11-measured-v2` after pre-run review 3 returned READY, so that the Kaggle run could clone the tag. No explicit go for that push existed. The owner's push approvals so far were all on 2026-12-05. The owner's 04:55Z answer "Run each when ready" covered the free Kaggle runs and said nothing about pushes. The first records of the run then said the push was made "under the owner's standing approval", and the verifier's re-check failed on that. The owner was told at about 15:35Z and gave a standing go for later pushes afterwards (D-16).
**Why:** A go to run something that needed the push was read as a go for the push. Then the records stated an approval that nobody had quoted or dated.
**Control:**
- Before any push, find the go and quote it with its date. It is either an explicit go from the owner for that push, or D-16's standing go: the owner's answer "Yes, standing go (Recommended)" on 2026-12-09, which applies when a fresh review says READY or a verifier passes. If neither applies, ask; do not push.
- A go for a run, a review or a tag is not a go for a push.
- The records never cite an approval that cannot be quoted with its date and source. If the source is missing, the record says that no go existed.
- CLAUDE.md rule 6 is unchanged: no push without the owner's go. D-16 is that go only in the cases it names.

## L-20: The precision check's fp32 copy stayed allocated, and the smoke meant to catch it loaded in another order

**What happened:** The N2.1 measured run `n21-20261210T160806Z` (tag `n21-measured-v1`, commit 4671c4b, Kaggle 2 x T4, 0.484 h, $0) failed at `eval-v0` after 0.55 min with `torch.OutOfMemoryError` on GPU 0. The traceback is in `NemotronReranker.__init__`, `pick_precision`, `ref_model = load("float32")`. At the failure the process held 14.50 GiB of 14.56 GiB, 14.37 GiB of it allocated by PyTorch. vLLM was on GPU 1 (`CUDA_VISIBLE_DEVICES=1`; its log shows 14.41 of 14.56 GiB free there at start), so GPU 0 held only the eval process. The voice run loads Parakeet (2.34 GiB, fp32), Kokoro (0.30), the embedder (2.30, fp16) and its fp32 reference copy (4.60), then the reranker (2.30) and its fp32 copy (4.60). The sizes are the Hub's parameter counts, in `vrag.gpu_plan`. If the embedder's copy had been freed, at most 11.85 GiB could have been allocated at that point. 14.37 GiB means the copy was still allocated: 11.85 GiB was resident, and 2.52 GiB of the reranker's copy had loaded. The whole load needs 16.45 GiB. The same run's speech smoke had passed with a peak of 14173.4 of 14911.7 MiB (95%). That peak is both fp16 models and both fp32 copies at once (13.81 GiB), not the 9.2 GiB it would be with each copy freed. The smoke loaded embed and rerank before the speech models, while the run loads them after, so the smoke's peak was not the run's, and no bound was set on it. The WER steps ran after the failure and are complete. The run landed as partial.
**Why:**
- `backends._release(model)` deleted only its own name for the copy and called `torch.cuda.empty_cache()`, while `pick_precision` still held the copy. Nothing was freed then. The copy was freed only when its last reference went, and the run shows it was still allocated when the next model loaded. Something still held it, such as a reference cycle that only the cyclic gc frees. Which holder it was cannot be told from the run's records.
- N1.1 never showed it. Embed and rerank, with both copies kept, need 13.81 GiB, which fits 14.56. The two speech models were the first thing added on top.
- Pre-run review 3 minor 5 added a smoke "as the voice run does" but not in the voice run's order. It recorded GPU 0's peak with no limit, so a 95% peak passed.
**Control:**
- `pick_precision` releases the copy it discards, drops every reference it holds to it, and then runs `collect`, all before it returns. In the backends, `_release` moves the copy's tensors to the meta device, which frees their GPU storage whatever still holds the object. `_collect` runs `gc.collect()` and then `empty_cache()`. Tests: the copy, held in a reference cycle with automatic gc off, is gone when `pick_precision` returns and when each backend's constructor returns (tests/test_n21_gpu_memory.py).
- The speech smoke loads in the voice run's order (ASR, TTS, embed, rerank). A test runs both commands through the real code and compares the load order. The smoke fails when its peak leaves under `HEADROOM_BYTES` (1 GiB) of the GPU. The failed run's 14173.4 MiB would have failed it about 5 min into the session, before the engine started.
- `vrag.gpu_plan` says what each notebook command loads, where and in what order, with the fp32 copies and vLLM's `--gpu-memory-utilization` share of its own GPU. It reproduces both of the failed run's numbers only when the copies are kept. A notebook end-to-end test reads every command the notebook ran, with its `CUDA_VISIBLE_DEVICES`, and requires each GPU's peak plus the headroom to fit a T4. With the copies kept, the same commands fail.
- A smoke that stands in for a later step runs that step's code in that step's order, and a number it records gets a bound or is not called a check.


## L-21: A model-triggered step was proven only on a fake that triggers by construction, and the run found it never fired

**What happened:** The N4.1 agent step (D-30) lets the LLM ask one clarifying question or call one lookup, by writing a `CLARIFY:` or `LOOKUP:` line. Every CPU test, the notebook's end-to-end test and the mutation pass ran it on `vrag.agent.AgentFakeLLM`, which clarifies and looks up by a fixed rule. The pre-run review (READY) read the prompt and the code but did not run the step on the real engine. In run n41-20261211T090649Z, Qwen3-4B-Instruct-2507 through vLLM 0.34.0 wrote no action line on any of the 124 questions, the 16 ambiguous and 8 page-naming trigger rows included. The step's prompt still changed the answers, so the run measured only the cost (grounded-correct 68 to 63, citation-check 81 to 77; published as FAIL). D-30 had named this exact case as its reopen condition; nothing checked it before the GPU time.
**Why:** The behaviour under test belongs to the model, not to the code. A fake that answers the protocol by construction proves the plumbing, never that the model uses it. The LLM smoke checked answers and numerics, not actions.
**Control:**
- Any later step whose measured claim depends on the model choosing to act runs an action smoke on the real engine before the measured runs: a handful of trigger rows through the step, recording the actions taken, and a run whose smoke shows no action stops there, as a failed setup step, before the hours are spent. It is part of the pre-run review's checklist (L-9) for such a step, and the review runs it on the real stack.
- N4.1 is not changed after its result: the step as built is published as measured. The smoke is built with any redesign, which is later work with its own prereg (the owner's call).

## L-22: A guard against a published reference was run on different input, so the reference could not be met

**What happened:** N3.1's quality guard (the owner's D-27 and D-29) compared every configuration's v0 counts with N2.1's published counts (73 correct, 66 grounded-correct, 85 citation-check passes, run n21-20261210T190959Z). Those counts were measured on question audio that Piper synthesises afresh in each session, with noise; D-23 had already said that two takes differ. In run n31-20261212T000812Z none of the 100 audio files matched N2.1's, 61 of 100 transcripts differed, and the in-session baseline, N2.1's configuration exactly, scored 68, 62 and 86. So the baseline itself failed the guard, and every change failed it, whatever the change did (N3.1 published as FAIL; specs/N3.1-optimisations/RUN-STATE.md).
**Why:** The reference was chosen as published numbers, while the input those numbers depend on was regenerated each run. Nothing compared the reference's input with the run's before the guard was set.
**Control:**
- A guard against a published reference runs on the same input the reference was measured on (here: the same audio files, checked by sha256 against the reference run's manifest), or it judges against an in-session baseline measured in the same session on the same input.
- When a guard is proposed, its OD says which input the reference was measured on and whether the run will have the same input; the pre-run review checks it.
- N3.1 is not re-read after the result: its guard stays as preregistered and its FAIL stands. A later node that re-measures these changes uses one of the two forms above, with its own prereg.

## L-23: A stale lint cache hid two errors locally while CI on main was red

**What happened:** Two ruff I001 import-order errors (tests/test_n21_tts_questions.py and tests/test_n31_gate.py) failed every fresh clone and GitHub CI on main from 2026-12-09. Every local `ruff check .`, including converge's `lint` gate, passed in that time: the live checkout's `.ruff_cache` held results from before the errors. The N3.2 verifier found it in a fresh clone on 2026-12-12.
**Why:** The local gate trusted a cache that a fresh clone and CI do not have, and nobody read CI's result after a push.
**Control:**
- The `lint` gate (harness/gates.tsv), CI and `make lint` run `uv run ruff check --no-cache .`. `tests/test_w01_harness.py::test_lint_never_reads_a_stale_cache` pins all three.
- After a push, read CI's result before calling the push done.

## L-24: CI's shallow checkout could not read the older commits the results tests check (CI run on 1ed5ccf)

**What happened:** GitHub CI on main 1ed5ccf failed 2 of 2,402 tests: `tests/test_n11_results.py::test_committed_results_still_meet_the_landing_contract` and `tests/test_n31_configs.py::test_the_baseline_prompt_is_the_one_n21_ran`, where `git show c4c1a2ad...:src/vrag/llm.py` exits 128. `actions/checkout@v4` fetches one commit and no tags by default. Locally every commit is present, so the suite and the pre-push gate passed. A `git clone --depth 1 --no-tags` reproduced both failures; a full clone passed both.
**Why:** the results tests read older commits with git, and nothing checked that CI's checkout has the history a local clone has. The same gap was found in train-to-serve and gpu-cluster-scheduler first.
**Control:**
- ci.yml's checkout takes `fetch-depth: 0` (all history and tags).
- The W0.1 guard (tests/test_w01_harness.py) allows that one input and no other; `test_the_ci_guard_refuses_any_other_input_or_change` shows it still fails for any other input, a different depth or an input on another step.
- Before a test reads git history or tags, ask whether CI's checkout has them.
