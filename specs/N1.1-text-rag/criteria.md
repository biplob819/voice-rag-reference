# N1.1 acceptance criteria

<!-- Name every capability id of this node; node_start.py checks they all appear. -->

- VR-01: Text RAG with citation check on open weights (D-2, D-3).
  - Corpus: `python -m vrag.corpus snapshot` fetches kubernetes/website `content/en/docs` (concepts, tasks, tutorials) at the pinned commit and writes a manifest with the commit, the licence CC-BY-4.0 and a sha256 per file; it fails if the checked-out commit is not the pinned one. Tests run offline on a fixture.
  - Chunking: deterministic; every chunk keeps its source path, heading path and the Hugo anchor of its section (custom `{#id}` anchors honoured), and resolves to a kubernetes.io URL.
  - Retrieval: embed, vector store and rerank sit behind interfaces with deterministic fakes; the real backends are the DATA_CARD open-weight models, loaded lazily.
  - Citation check (D-4): fails an answer with an unknown or unretrieved citation, an uncited claim, a number missing from the cited text, or a claim whose content words are under 60% present in the cited text; passes a supported answer and the exact abstention sentence. Hand-made pass and fail cases cover each rule.
  - Scorer (D-5): answer correctness (key facts), citation accuracy (check passes and a cited chunk is from the gold page) and retrieval hit at k over a question set with gold pages.
  - Question set: 30 to 50 questions with question, gold page path, gold answer, key facts and a verbatim supporting quote, provenance "authored for this repo"; every key fact appears in its quote.
  - Safety: hosted outputs never land in committed paths: hosted answer text is written only under gitignored `cache/hosted/`, and the API key never appears in logs, errors or reprs.
  - Measured baseline (later, GPU turn): answer correctness and citation accuracy on the question set with open weights on a Kaggle T4, compared with the prereg thresholds (correctness at least 80%, citation accuracy at least 90%), published pass or fail.
