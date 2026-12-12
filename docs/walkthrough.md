# Walkthrough

![Walkthrough: a simulated turn on the laptop, then the dashboard and docs rebuilt from committed results](assets/walkthrough.gif)

The GIF was recorded on the laptop with no GPU and no paid call ($0); the only network use is the loopback address of
the simulated demo. Each command ran for real and its output was captured as it came; the frames were drawn from that
text with Pillow, pinned as `pillow==13.0.0` and run outside the project's environment:

```bash
make walkthrough    # uv run --no-project --with pillow==13.0.0 python scripts/walkthrough.py
```

Its three scenes:

1. A simulated turn: the demo runs with stand-in models (an ASR that reads typed text, word-hashing retrieval, an LLM
   that copies the best passage with its citation, and a TTS that writes simulated audio) over a few sample docs, and
   the deployment guide's typed-question command asks it one question. The response is shown with its audio and answer
   text left out. Its timings are simulated, not results.
2. `make -s site docs diagrams`: the dashboard, the README, the case study, portfolio.yml and the diagrams, rebuilt from
   the committed results.
3. `make -s check`: every generated file equals a fresh build, and the reference kit's numbers trace to the results.

Local paths are replaced before drawing: the repo by `.` and the home folder by `~`. Output lines are shown as they
came, wrapped at the frame's width.
