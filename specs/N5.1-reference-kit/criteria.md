# N5.1 acceptance criteria

<!-- Name every capability id of this node; node_start.py checks they all appear. -->

- VR-05: Reference architecture and workshop kit: a one-page reference architecture, a deployment guide with docker compose, and a 60-minute workshop deck with exercises, grounded only in the published runs.
  - **Numbers trace (logical).** Every number in a kit file is a fact in `docs/kit-facts.json` or a declared non-measured number on a line with its context. A fact resolves to its exact value in a committed `results/raw/` file of its own landed run (a partial run says so), and its shown form is that value rounded. Unused facts and stale declarations fail. `tests/test_n51_kit.py`.
  - **Pending and hosted results refused (safety).** No fact from a run marked pending, and no such run id in kit text; the same-audio re-run was pending until it landed, and a run that has landed may not stay marked (the test changed with the kit's text in the same commit). No fact from output labelled hosted (D-2). No NIM numbers (D-3).
  - **Links (contract).** Relative links point at tracked files and real heading anchors. External links are https. Nothing links into folders that are never committed.
  - **Compose (contract).** `docker-compose.yml` is valid YAML with at least one service. Every image, and every FROM of a Dockerfile a service builds, is pinned to a version tag or a digest, never a moving tag. Secrets come only from the environment.
  - **Plain words.** No internal decision, lesson, OD, node or capability ids in kit text, and no employer or job context.
  - **The owner's choices (D-37).** The owner answered "Accept all 9 (Recommended)": OD-1 to OD-9 take option A, and the kit follows them.
  - **Results (logical, L-10).**
    - The results table's verdict on every row equals the published verdict, read from the run's own prereg or verdict file.
    - Every row with a run id is checked.
    - The same-audio re-run was marked "in progress" until it landed; once landed, its row shows its published result and nothing about it says "in progress".
  - **Compose (contract, OD-1, OD-5).**
    - The profiles are exactly `laptop` and `gpu`, and each service is in one of them.
    - Every image, and every Dockerfile FROM, is pinned by tag and digest.
    - The LLM runs `vllm/vllm-openai:v0.34.0` with the measured run's serve arguments word for word (L-17: read from the run record).
    - The app installs with the measured lock as constraints, and that lock equals the run's pip freeze.
    - The model revisions equal the run's.
    - GPU devices are reserved only in the GPU profile.
    - Ports are bound to 127.0.0.1.
    - Weights live in a cache volume, never in an image.
  - **Guide (OD-2).**
    - It gives both start commands.
    - It labels the GPU profile "not yet run on a GPU".
    - It says the laptop profile is simulated.
    - It points to `.env.example`, which holds names with empty values only.
  - **Deck (OD-3, OD-4).**
    - The deck is Marp Markdown with front matter `marp: true`.
    - There are exactly three exercises.
    - A pre-work note covers installing Docker.
    - The Marp CLI version in the Makefile is the one the workshop page names.
    - The PDF is gitignored.
  - **No price figures (OD-6).**
  - **Licences (OD-8).** Every licence cell in the kit's table equals the data card's cell for that component.
  - **NVIDIA mapping (OD-9).** Every row says "Not measured", and the section holds no number.
  - **Size.** The reference architecture is one page: at most 1,500 words.
  - **Verifier.** A fresh verifier tries to refute every number, link and claim in the kit before VR-05 turns green.
