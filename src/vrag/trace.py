"""Per-stage timing spans (Tech Spec §3: trace_id, stage, start_ms, dur_ms, ok, config_id)."""
from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager


@contextmanager
def span(spans: list[dict] | None, stage: str) -> Iterator[dict]:
    """Time a stage and append its span to `spans` (if given). A raised exception records ok=False."""
    record = {"stage": stage, "start_ms": round(time.time() * 1000, 3), "dur_ms": 0.0, "ok": True}
    t0 = time.perf_counter()
    try:
        yield record
    except BaseException:
        record["ok"] = False
        raise
    finally:
        record["dur_ms"] = round((time.perf_counter() - t0) * 1000, 3)
        if spans is not None:
            spans.append(record)
