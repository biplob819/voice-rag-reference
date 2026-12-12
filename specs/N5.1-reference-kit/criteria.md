# N5.1 acceptance criteria

<!-- Name every capability id of this node; node_start.py checks they all appear. -->

- VR-05: Reference architecture and workshop kit: a one-page reference architecture, a deployment guide with docker compose, and a 60-minute workshop deck with exercises, grounded only in the published runs.
  - **Numbers trace (logical).** Every number in a kit file is a fact in `docs/kit-facts.json` or a declared non-measured number on a line with its context. A fact resolves to its exact value in a committed `results/raw/` file of its own landed run (a partial run says so), and its shown form is that value rounded. Unused facts and stale declarations fail. `tests/test_n51_kit.py`.
  - **Pending and hosted results refused (safety).** No fact from the pending same-audio re-run, and no n32 run id in kit text, until that run lands (the test changes with the kit's text in the same commit). No fact from output labelled hosted (D-2). No NIM numbers (D-3).
  - **Links (contract).** Relative links point at tracked files and real heading anchors. External links are https. Nothing links into folders that are never committed.
  - **Compose (contract).** `docker-compose.yml` is valid YAML with at least one service. Every image, and every FROM of a Dockerfile a service builds, is pinned to a version tag or a digest, never a moving tag. Secrets come only from the environment.
  - **Plain words.** No internal decision, lesson, OD, node or capability ids in kit text, and no employer or job context.
  - **The owner's choices.** OD-1 to OD-9 are answered by the owner before the kit's content is written. The kit follows the answers as recorded; the builder picks none of them.
  - **Content (after the answers).**
    - The reference architecture is one page.
    - The guide's stack starts from the guide on a clean machine, to the extent OD-2 sets, and says exactly what was and was not proven.
    - The deck runs 60 minutes with exercises.
    - Every published result the kit shows is shown as published, pass or fail. The same-audio re-run is shown as pending until it lands.
  - **Verifier.** A fresh verifier tries to refute every number, link and claim in the kit before VR-05 turns green.
