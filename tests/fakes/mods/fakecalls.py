"""Where the fake heavy modules record how they were called (one JSON object per line), for the tests to read.

In-process the records also go to CALLS; in a subprocess they go to the file named by FAKE_CALLS, if set.
"""
import json
import os

CALLS: list[dict] = []


def log(**record) -> None:
    CALLS.append(record)
    path = os.environ.get("FAKE_CALLS")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")
