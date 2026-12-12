# N5.1 run state

**Now:** the kit is built to the owner's answers. The owner chose "Accept all 9 (Recommended)" (D-37), so OD-1 to OD-9 take option A.
- **What it holds:** the reference architecture, the deployment guide, the compose file with the laptop and GPU profiles, the Dockerfile, the Marp deck with three exercises and pre-work, and 78 facts read from landed results. Every number traces.
- **N3.2:** it landed PASS (run n32-20261212T112024Z) and now shows as published in the results table, the speed table, the deck and the exercises. N3.1's FAIL stands beside it.
- **Done in review:** the laptop profile's start from scratch on a clean machine (OD-2) passed on 2026-12-12 (below), and the revised mutation pass caught 75 of 75 after one fix. What remains is a fresh verifier.
- **Status:** VR-05 is `green` after the fresh verifier's PASS (2026-12-12, on 77e3c4f), with its findings fixed tests first (below). Converge passes in a fresh clone. No push, no tag, no GPU session.

## The OD list, as it is put to the owner
The reference kit packages this project for a customer's technical team. It has three parts: a one-page reference architecture, a deployment guide built on docker compose, and a workshop deck with exercises. The requirements already fix three things:
- the deck runs 60 minutes and includes exercises;
- the guide must let a clean machine start the system with one docker compose command;
- every number in the kit must come from the published runs.

Two earlier answers also stand: nothing produced by NVIDIA's hosted endpoints is published, and no benchmark of NVIDIA's packaged containers is run or quoted. The published results so far:
- The text baseline failed its grounded-answer target (68 of 100 against 90).
- The voice loop failed the 2.5-second target (4,878 ms median) and passed on word error rate (5.54% against 8%).
- The speed changes together met the 2.5-second target (2,237 ms) but failed their quality check, because the spoken test questions differed between sessions.
- The first agent step failed, and its redesign passed.
- A re-run of the speed changes on identical audio is in progress, and its result is not known yet.

Each choice below is yours; the first option is recommended.

**OD-1. What the one-command deployment runs, and on what machine.**
- **A (recommended): two profiles in one compose file: a laptop profile that runs on any CPU with stand-in models and is labelled simulated everywhere, and a GPU profile that runs the same open models and versions as the published runs.** Every workshop attendee can start something, and the GPU profile is the exact stack the numbers describe. Trade-off: two paths to keep working, and the laptop profile shows the plumbing (push-to-talk, retrieval, the citation check, the timing of each stage), not real speech recognition or real answers.
- **B: the GPU profile only.** Trade-off: the guide matches the published stack exactly, but it needs an NVIDIA GPU machine comparable to the runs' two 16 GB cards, so most attendees could only watch.
- **C: the app and speech on the laptop's CPU, with the language model (and optionally retrieval) called on NVIDIA's hosted endpoints with each user's own API key.** This is closest to the original requirements' wording and gives real answers on a laptop. Trade-off: those hosted answers can never appear in the slides, exercises or recordings; its speed differs from the published stack; every attendee needs a key; and speech recognition on a CPU is slow.
- **D: the laptop profile only, simulated.** Trade-off: the simplest option and fully offline, but no real model runs anywhere in the kit's deployment.

**OD-2. How the deployment guide is proven to work.** The requirements ask that a clean machine starts the system from the guide. The free GPU notebooks every run has used so far (Kaggle and Colab) cannot run Docker. This choice is written for the recommended two profiles. If you choose the GPU profile only, option A proves nothing that starts.
- **A (recommended): the laptop profile is started from scratch on a clean machine as part of the review. The GPU profile is checked for valid, pinned configuration and is labelled "not yet run on a GPU" in the guide until it has run.** It costs nothing, and the guide says exactly what was proven. Trade-off: the GPU path ships unproven.
- **B: as A, plus one short run of the GPU profile on a rented cloud GPU, paid from the $5 reserve shared across the four projects, with your go at the time and a quote first.** Trade-off: the GPU path is proven end to end, but it costs real money and needs a cloud account set up.
- **C: configuration checks only, for both profiles.** Trade-off: nothing is ever started, so the clean-machine requirement is not met, and the guide has to say so.

**OD-3. Who the workshop is for and how the hour is spent.** The requirements fix 60 minutes with exercises, for a customer's technical team.
- **A (recommended): engineers with their own laptops: about 25 minutes of slides, then three hands-on exercises on the laptop profile.** The exercises are: follow one question through every stage and read its timings; break a citation and watch the check catch it; read the published before-and-after table and predict which speed change matters most. It teaches by doing, and no GPUs are needed. Trade-off: laptop setup can eat the hour unless attendees install Docker beforehand, so it needs a pre-work note.
- **B: a presenter-led session of about 45 minutes of slides and a live demo, with the exercises as take-home work.** Trade-off: no setup risk, but attendees don't touch the system during the hour.
- **C: architects and technical decision makers: design trade-offs and the published results, with paper exercises (for example, where would you spend the latency budget).** Trade-off: no install at all, but less for engineers to take away.

**OD-4. The deck's format.**
- **A (recommended): Markdown slides kept in the repository (Marp), with a PDF exported for presenting.** The same automatic checks run on the slides themselves: every number traces to a published result and every link works. Every change can also be reviewed line by line. Trade-off: plainer visuals than a designed deck, and exporting needs the Marp tool at a fixed version.
- **B: a PowerPoint or Google Slides deck.** Trade-off: more polished and familiar to present, but the automatic checks cannot read it, so every figure has to be checked by hand, and edits are not reviewable in the repository.
- **C: an HTML slide deck (reveal.js) published with the project's dashboard site.** Trade-off: it opens in any browser and can be checked as text, but it adds JavaScript and ties the deck to the dashboard work that comes after this kit.

**OD-5. Which software versions the guide pins.**
- **A (recommended): exactly the versions the published runs used (the same vLLM release, model snapshots and Python packages), with each container image pinned by both its version tag and its content digest.** The deployed system is then byte for byte the one the numbers describe. Trade-off: those versions age, and newer releases' fixes and speed-ups stay out until a new measured run.
- **B: the same versions, pinned by version tag only.** Trade-off: easier to read and update, but a publisher can re-push a tag, so an image could change underneath the guide.
- **C: the newest stable releases at the time the kit is written.** Trade-off: fresher software, but nothing in the kit was measured on it, so the guide and the numbers would describe different systems.

**OD-6. Whether the kit has a cost section.** Every measured run used free GPUs at no cost. The runs did not record token counts, so a cost per 1,000 questions at hosted prices cannot be computed from the published results. The companion benchmark project's price table is not finished yet.
- **A (recommended): no price figures. The kit states that every measured run used free GPUs, and gives the GPUs used and the measured time per question, so readers can price it on their own hardware.** Everything quoted traces to the published runs. Trade-off: customers usually ask about cost, and the kit leaves the arithmetic to them.
- **B: wait for the companion project's price table and quote it, with its date and source.** Trade-off: a real cost line, but this kit waits on another project, and that table measures a different workload (text serving), so it needs careful labelling.
- **C: a worked example at a dated public cloud GPU price, with the price snapshot saved next to the results.** Trade-off: a concrete number now, but the price is not something this project measured, and it goes stale.

**OD-7. How the published results are shown, including the failures and the re-run in progress.**
- **A (recommended): one results table on the architecture page and on a slide, showing each target with its measured value and pass or fail as published, plus a line marked "re-run in progress, result not yet known" for the same-audio re-run. The kit gets that result, pass or fail, when it lands.** It is honest, and the kit does not wait. Trade-off: the kit needs a follow-up change after the re-run.
- **B: finish the kit only after the re-run lands, then show both runs together.** Trade-off: one complete story, but the kit and the portfolio page after it wait on a run that could slip to the next free-quota week.
- **C: leave measured numbers out of the slides and link to the dashboard for them.** Trade-off: the deck cannot go stale, but the workshop loses its strongest material: the before and after, and what the failures taught.

**OD-8. Licence notes, and whether ready-built images are published.** The licences, as already recorded for the project: the speech recognition model is CC-BY-4.0; the language model and the speech output model are Apache-2.0; the retrieval models are under NVIDIA's open model licences together with the Llama community terms; the documents are CC-BY-4.0. The speech output software loads components under the GPL.
- **A (recommended): one licence table in the kit, copied from the project's data card with a link to each source, and linked from the guide and the deck. Images are built on the user's own machine from the pinned files, and the project publishes no image.** Nothing is redistributed, so no model weights and no GPL code leave their original sources. Trade-off: the first start is slower, because each user builds the images and downloads the models.
- **B: as A, plus ready-built images published to a public registry for a fast start.** Trade-off: much faster workshops, but publishing images redistributes what is inside them. Model weights must stay out, because the project never redistributes weights, and the GPL components bring source-offer duties that need a licence review before the first publish.
- **C: no licence table in the kit, only a link to the data card.** Trade-off: lighter, but someone reading only the deck or the guide does not see the terms.

**OD-9. How the kit treats NVIDIA's packaged model services.** Earlier answers keep NVIDIA's packaged containers out of every measurement and every quoted number, while allowing the architecture to name them as the production packaging.
- **A (recommended): one mapping table that puts each open model in the kit next to the NVIDIA packaged service it corresponds to, with a line saying these were not measured and no numbers are given for them.** It shows the production path without breaking the licence terms. Trade-off: readers may ask for numbers the kit cannot give.
- **B: leave them out entirely.** Trade-off: the simplest and safest option, but it loses the production story the project was framed around.
- **C: an optional compose profile that runs the packaged containers for users who accept NVIDIA's terms with their own account; the kit quotes no numbers from it.** Trade-off: the closest to a production deployment, but this project cannot include it in its own checks or show results from it, and each user needs an NVIDIA account and key.

## What is built (tests first)
- `tests/test_n51_kit.py` was committed first, failing (no `vrag.kit`, no kit files). `vrag.kit` and the skeletons followed.
- **The number trace:** the registry `docs/kit-facts.json`, its fact rules, and the line-and-context match.
  - The voice loop's published 4,878 ms is reproduced from its three repeats' stored values (nearest rank), and agrees with the optimisation run's recorded reference (4878.058).
  - Example facts from N1.1, N2.1 and N3.1 resolve.
  - One break is tested for each refusal: changed value, wrong rounding, pending run, no landing, not landed, partial unflagged, another run's file, outside `results/raw`, hosted label, each missing key, and the malformed cases.
- **The link check:** good and broken cases, every never-committed folder, and untracked files.
- **The compose check:** good and bad cases, every moving tag, every secret-shaped name, and the Dockerfile FROM lines.
- **The plain-words check**, and the OD list's form checked on this file.
- **Skeletons:** `docs/reference-architecture.md`, `docs/deployment-guide.md`, `docs/workshop/README.md`, an empty registry, and `docker-compose.yml` naming only `vllm/vllm-openai:v0.34.0` (the measured runs' vLLM, D-15; its tag exists on Docker Hub, checked 2026-12-12) with the model at its pinned commit. The compose skeleton is a placeholder for the checks, not a design choice; OD-1 and OD-5 decide its services and pinning.
- **PyYAML** was added to the dev group (6.0.4, already in the lock), so the compose check parses real YAML.
- **Mutation pass (L-2, L-11):** `python3 tools/n51_mutations.py` caught 71 of 71 single breaks. They cover:
  - the compose file, the kit files, the registry and the OD list, each broken one at a time;
  - one key at a time of every refusal set in `vrag.kit`: the never-linked folders, the secret-shaped names, the internal-id families, the job words, the not-a-number spans;
  - each guard switched off alone.
  The tests list the refused keys themselves and do not read them from the code, so dropping a key fails its case. Two parts of the first draft were found redundant by surviving mutations and removed:
  - a separate list of moving tags (a tag without a digit is already refused);
  - the run-id, version and commit patterns (a number joined to a letter, hyphen or dot is never read).

## Built after the owner's answers (D-37)
- **Tests first** (`tests/test_n51_content.py`, committed with D-37 in 997f187; 18 of 22 failing before the content):
  - the results table's verdict on every row equals each run's own prereg or verdict file;
  - the compose profiles, the tag-and-digest pins, the serve arguments and the lock, all read from run n21-20261210T190959Z's records (L-17);
  - GPU placement, loopback ports, and the cache volume for weights;
  - the guide's proof labels, the deck's form, the pinned Marp CLI and the uncommitted PDF;
  - no prices, the licence cells against the data card, the NVIDIA mapping not measured, and the one-page bound.
- **The one-page measure was corrected before the content passed it.** The first draft counted every whitespace-separated token, table pipes included (1,579). The test now counts words, without pipes or link targets: 1,263 when first written, against a bound of 1,500.
- **The content** (f67d679):
  - `docs/reference-architecture.md`, `docs/deployment-guide.md`;
  - `docker-compose.yml`, `Dockerfile`, `.dockerignore`, `.env.example`;
  - `docs/workshop/` (README, deck, exercises, pre-work);
  - `make deck-pdf` and `make kit-check`;
  - `docs/kit-facts.json`.
- **N3.2's result in the kit** (this commit), after the landing in e06edfd:
  - The tests changed first: the results test reads N3.2's verdict, and the pending test became "in progress until landed, never after". Both failed (4) before the text changed.
  - `PENDING_RUN_PREFIXES` is now empty. A test fails if a prefix stays there once its run has landed.
  - The pending refusal is still tested, with a pending prefix monkeypatched in.
  - The VR-05 safety proof is now `test_a_hosted_endpoints_output_is_refused` (D-2), since nothing is pending.
- **The deck renders** with the pinned Marp CLI 4.5.1 (PDF and PNG, made in the scratchpad, never committed). The results slide overflowed at the default size, so it and the speed slide use a denser class.
- **The mutation tool.** `tools/n51_mutations.py` as committed in d601bcf held a stray copy of its draft inside a string literal at the top. Python ignored it and the real code ran (71 of 71 caught), but its docstring was lost. It is rebuilt here with its docstring. Its list changes:
  - the n32 mutation is dropped;
  - "wrong fact" now changes a real registry value;
  - mutations are added for the pending-wording guard and the list-marker pattern.

  **The revised pass (2026-12-12, with the orchestrator's go, quiet tree):**
  - On 4643f27 it caught 70 of 72. The tree stayed clean and identical to 4643f27 afterwards (`git status` and `git diff --stat` empty).
  - The 2 survivors were "compose latest" and "compose no tag". With the vLLM image pinned by digest, those breaks became `vllm/vllm-openai:latest@sha256:…` and `vllm/vllm-openai@sha256:…`. The kit check accepted any digest-pinned reference, and the tool ran only the kit-check tests, not the content tests that hold the owner's tag-and-digest rule.
  - **Fixed tests first:**
    - A case for `latest@sha256:…` failed first. `image_problem` now refuses a tag without a digit even beside a digest.
    - The tool now runs both N5.1 test files.
    - The "digest form" mutation was retargeted to the changed line.
    - Three breaks were added: tagless digest, compose digest dropped, and the Dockerfile base on `latest`.
  - **Rerun:** 75 of 75 caught.

## The laptop profile's clean start (OD-2): PASS, 2026-12-12
This was done with the orchestrator's go, on a new colima profile, `vrag`. The default colima profile and `colima-gcs` were not touched; both were still running afterwards.

**Setup.**
- `colima start -p vrag --cpu 2 --memory 4 --disk 20` created the context `colima-vrag`. `docker --context colima-vrag images -q` listed 0 images before the build.
- `git clone` of this repo into the scratchpad, then `git checkout 20d7d61`, then `cp .env.example .env`. 20d7d61 is 4643f27 plus the mutation fix; neither the Dockerfile nor the compose file changed between them.

**Build and start.**
- `docker --context colima-vrag compose --profile laptop build --no-cache` ended with "Successfully tagged vrag-app:0.0.1-laptop". This was the classic builder; buildx is not installed.
- `docker --context colima-vrag compose --profile laptop up -d` showed `voice-rag-reference-app-laptop-1 ... Up 4 seconds ... 127.0.0.1:8765->8765/tcp`.

**Checks.**
- The guide's curl turn, `curl -s http://127.0.0.1:8765/api/turn-text -H 'Content-Type: application/json' -d '{"text": "What port range does a NodePort Service use?"}'`, returned:
  - `citation_check_ok` True;
  - `simulated` True, label "fake (simulated)";
  - 7 spans: asr, embed, search, rerank, llm, cite, tts;
  - the answer "For a NodePort Service, the fixture control plane picks a port from the range 31000-31999 unless you set one [P1].", with citation P1;
  - no errors.
- `curl http://127.0.0.1:8765/` returned HTTP 200, 6826 bytes, with the title "voice-rag-reference: voice demo".
- Exercise two, run as `docker --context colima-vrag compose --profile laptop run --rm -T app-laptop python -` with the exercise's code, printed `True []`, `False ['NUMBER_MISSING']` and `False ['UNKNOWN_ID']`, as the exercises say.

**Teardown.**
- `docker --context colima-vrag compose --profile laptop down` removed the container and the network.
- `colima delete -p vrag -f` reported "Deleted `colima-vrag`".
- `colima start` had made `colima-vrag` the CLI's current context. It was set back with `docker context use colima`, which changes only the CLI setting; the default VM was not touched.

**Limits.**
- The clean machine was an Apple Silicon Mac (arm64). The image is not tried on x86-64.
- The GPU profile is still not run on a GPU, as the guide says.

## The fresh verifier (2026-12-12, at 77e3c4f)
The verifier judged the kit correct by hand on every criterion:
- about 40 facts traced;
- the results table exactly as published;
- live Docker Hub digests matching, and the serve arguments and lock equal to the run's;
- the licence and NVIDIA rules holding;
- readability clean;
- the deck rendering at 16 slides;
- the clean-start record honest;
- the mutation pass at 75 of 75.

Its one blocker was the lint gate from a fresh clone, fixed in c690e40, with the gate made cache-free in 1536c1e (L-23). Its other findings, each fixed tests first:
- **Medium: numbers traced by line, not by cell.** Two breaks survived: the first-run and re-run columns swapped in a row, and two counts swapped inside a cell. Now, in a table, a number must match a fact that names the cell's column. When a cell holds several numbers, each fact must also name the text next to it. Both breaks are caught (0009605).
- **Low: unguarded prose.** "runs the measured stack on any CPU" and "Both runs passed" survived. Now:
  - every sentence that gives a run, a step or a baseline a verdict must hold a pinned claim checked against that run's verdict file;
  - every sentence about the laptop profile must claim nothing of the measured stack, and must say stand-in or simulated when it says what the profile runs.

  Both breaks are caught (ccea4af).
- **Low: a flaky N3.1 test.** It bounded wall-clock gaps between stages at 5 ms. It now checks exact arithmetic instead: on the notebook run the parts account for each turn exactly, and on constructed spans the tool reports the known gap exactly (43b59ed).
- **Low: the D-2 guard read only a file's own label.** Prereg and verdict files carry none. A fact's run must now show it was self-run, through labelled summaries or a self-served session, and none of it may be labelled hosted (0009605). Two tests for the session and file paths were added in ab2a584.
- **Low: wording** (ccea4af):
  - the Dockerfile now says the GPU image holds en_core_web_sm;
  - the guide's licence claim is narrowed, and en-core-web-sm is added to the licence table;
  - "including two warm-up turns and model loading".
- **Nits** (ccea4af): "A 60-minute workshop"; exercise two needs a POSIX shell; a bare `docker compose up` starts nothing.
- **Mutation pass:** 83 of 83 caught (ab2a584).

## Next
N6.1 (the dashboard and docs) builds on the kit.
