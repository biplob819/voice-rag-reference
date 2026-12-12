# Workshop exercises

All three run on the laptop profile, with stand-in models labelled simulated (see [pre-work](pre-work.md)). Start it first:

```
docker compose --profile laptop up
```

The models are stand-ins, so every answer and timing on the page is labelled simulated. The measured numbers come from the [reference architecture](../reference-architecture.md).

## Exercise one: follow one question through every stage

1. Open http://127.0.0.1:8765/ and type "What port range does a NodePort Service use?".
2. Read the stage table under the answer: ASR, embed, search, rerank, LLM, citation check, TTS. Each row is one timing span.
3. Find the passage label the answer cites, and the citation link it resolves to.
4. **Question:** on the stand-ins every stage is fast. In the measured stack, which stage takes the most time, and why does the caller wait for all of it? Check your answer against the [latency table](../reference-architecture.md#where-the-time-goes).

**Answer:** the LLM's whole answer. The answer is checked against its citations before any of it is spoken, so the caller waits for the full answer, not just its first token.

## Exercise two: break a citation and watch the check catch it

Run the citation check on three answers about one passage, in the laptop container. The command uses a here-document, so it needs a POSIX shell: macOS or Linux, or Git Bash or WSL on Windows.

```
docker compose --profile laptop run --rm -T app-laptop python - <<'PY'
from vrag.cite import check_citations
passage = "For a NodePort Service, the fixture control plane picks a port from the range 31000-31999 unless you set one."
retrieved = {"P1": ("service-types#type-nodeport", passage)}
for answer in ("The control plane picks a NodePort port from the range 31000-31999 [P1].",
               "The control plane picks a NodePort port from the range 30000-32767 [P1].",
               "The control plane picks a NodePort port from the range 31000-31999 [P7]."):
    report = check_citations(answer, retrieved, {"service-types#type-nodeport"})
    print(report.ok, [p.code for p in report.problems])
PY
```

1. **Question:** before you run it, which of the three answers will pass, and why will each of the others fail?
2. Run it, then change the second answer's range back to the passage's range and run it again.
3. **Question:** what would the caller hear for an answer that fails the check?

**Answer:** only the first passes (`True []`). The second cites the right passage, but its range is not in that passage (`NUMBER_MISSING`). The third cites a passage it was never given (`UNKNOWN_ID`). A failed answer is never spoken; the caller hears one fixed line, "I couldn't find a supported answer in the docs."

## Exercise three: predict which speed change matters most

The voice loop as built missed its voice-to-voice target. Five changes were each measured alone, against a baseline measured in the same session:
- shorter answers;
- speculative decoding (n-gram);
- reranking fewer candidates, in one batch;
- fewer passages, with prefix caching;
- speaking each sentence once its citation passes.

1. **Question:** rank them from most to least time saved, before you look.
2. Compare your ranking with the [measured table](../reference-architecture.md#where-the-time-goes).
3. **Question:** all five together met the target in the first run, yet that run is published as a failure, while the re-run passed. Read [what was measured](../reference-architecture.md#what-was-measured-pass-and-fail) and explain why.

**Answer:** fewer passages with prefix caching saved the most (1,068 ms faster), then speaking each sentence once its citation passes (995 ms faster). All five together reached 2,237 ms. The run failed its quality check because the spoken test questions were synthesised afresh each session. The scores it was compared with were measured on different audio, so even the unchanged baseline failed. The re-run on identical audio, judged against a baseline in the same session, passed at 2,312 ms with no loss of quality.
