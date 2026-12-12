"""The same-audio check (N3.2, L-22): every repeat of every configuration heard exactly the session manifest's question
audio, each file by sha256, once. A repeat that did not cannot be judged against a reference measured on that audio.

    problems(manifest_rows, {"<config>-<repeat>": [turn, ...]}) -> [why, ...]   # [] when every repeat heard the manifest

A manifest row is `{"id", "sha256", ...}` (vrag.voice_eval's audio manifest); a turn carries `question_id` and
`question_audio_sha256`, the sha256 of the question audio it was given.
"""
from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence

_SHA = re.compile(r"^[0-9a-f]{64}$")


def problems(manifest_rows: Sequence[Mapping], repeats: Mapping[str, Sequence[Mapping]]) -> list[str]:
    out: list[str] = []
    shas: dict[str, str] = {}
    for row in manifest_rows:
        qid, sha = row.get("id"), row.get("sha256")
        if qid in shas:
            out.append(f"manifest: {qid}: duplicate row")
        elif not isinstance(sha, str) or not _SHA.match(sha):
            out.append(f"manifest: {qid}: {sha!r} is not a 64-hex sha256")
        else:
            shas[qid] = sha
    if not manifest_rows:
        return ["manifest: no rows"]
    if out:
        return out
    for name, turns in repeats.items():
        heard = Counter(t.get("question_id") for t in turns)
        for qid in shas:
            if heard[qid] == 0:
                out.append(f"{name}: {qid}: not heard")
            elif heard[qid] > 1:
                out.append(f"{name}: {qid}: heard {heard[qid]} times")
        for t in turns:
            qid = t.get("question_id")
            if qid not in shas:
                out.append(f"{name}: {qid}: not in the manifest")
            elif "question_audio_sha256" not in t:
                out.append(f"{name}: {qid}: no question_audio_sha256")
            elif t["question_audio_sha256"] != shas[qid]:
                out.append(f"{name}: {qid}: question audio {str(t['question_audio_sha256'])[:8]}, the manifest's "
                           f"{shas[qid][:8]}")
    return out
