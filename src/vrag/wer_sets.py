"""N2.1 word error rate on public speech sets (D-22), kept apart from the voice loop's own audio.

    the judged set    HeySQuAD_human validation (yijingwu/HeySQuAD_human, CC BY 4.0): 4,158 SQuAD 2.0 questions read
                      aloud by people. Reference = each row's original `question` text. The dataset's `transcription`
                      field is another model's ASR output and is never read.
    the reported set  LibriSpeech test-clean (openslr/librispeech_asr, CC BY 4.0): 2,620 utterances, reference = `text`,
                      reported next to the 1.93% the Parakeet v3 model card states; not judged.

    python -m vrag.voice_eval wer-set --set heysquad-human-validation --asr parakeet --out <RUN>-wer-heysquad.json

Each set is fetched from the Hugging Face Hub at its pinned commit, and every file is checked against its pinned sha256
before a byte of it is read. Rows are read with pyarrow, the audio decoded (16-bit mono WAV in the standard library,
anything else with soundfile) and heard by the ASR one row at a time. WER uses vrag's normaliser and alignment (D-18).

The record holds ids, word-error counts and aggregates only: no audio, no transcript and no reference text, so nothing
of either dataset is redistributed (D-22). An ASR error scores the row as all deletions and is counted; any error means
the set is never judged (as D-13), and 3 in a row stop it. Nothing heavy is imported at module level.
"""
from __future__ import annotations

import hashlib
import io
import math
import time
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from vrag.asr import ASRError, normalise, word_errors
from vrag.audio import Audio, AudioError, read_wav

MAX_CONSECUTIVE_ERRORS = 3
NORMALISER = "vrag.asr.normalise and vrag.asr.align (D-18)"
CONTENTS = "ids and word-error counts per row, and aggregates; no audio, no transcripts, no reference text (D-22)"


class WerSetError(ValueError):
    """A set's files or rows are not what is pinned (a sha256, a row without audio or reference words)."""


@dataclass(frozen=True)
class WerSet:
    name: str
    short: str  # the record's file name: <RUN>-wer-<short>.json
    repo_id: str
    revision: str
    split: str
    files: tuple[str, ...]
    n_rows: int
    id_field: str
    reference_field: str
    licence: str
    attribution: str
    judged: bool
    published_wer_pct: float | None = None  # the model card's figure, for the reported set
    audio_field: str = "audio"


# Read from https://huggingface.co/api/datasets/<repo> ("sha", and the tree at that commit) on 2026-12-10.
HEYSQUAD = WerSet(
    name="heysquad-human-validation", short="heysquad", repo_id="yijingwu/HeySQuAD_human",
    revision="2a9aff6032a76185b98eff703144a2a896313e49", split="validation",
    files=("data/validation-00000-of-00002.parquet", "data/validation-00001-of-00002.parquet"), n_rows=4158,
    id_field="id", reference_field="question",
    licence="CC-BY-4.0 (the dataset, its card); the question text is from SQuAD 2.0, CC-BY-SA-4.0",
    attribution="HeySQuAD human-spoken validation split (Wu et al., 2023, arXiv:2304.13689), Hugging Face dataset "
                "yijingwu/HeySQuAD_human; questions from SQuAD 2.0 (Rajpurkar et al., 2018)",
    judged=True)
LIBRISPEECH = WerSet(
    name="librispeech-test-clean", short="librispeech", repo_id="openslr/librispeech_asr",
    revision="71cacbfb7e2354c4226d01e70d77d5fca3d04ba1", split="test", files=("clean/test/0000.parquet",),
    n_rows=2620, id_field="id", reference_field="text", licence="CC-BY-4.0",
    attribution="LibriSpeech ASR corpus, test-clean (Panayotov et al., 2015), Hugging Face dataset "
                "openslr/librispeech_asr",
    judged=False, published_wer_pct=1.93)
WER_SETS = {s.name: s for s in (HEYSQUAD, LIBRISPEECH)}

# The sha256 of each file at its pinned commit (the Hub tree API's LFS oid), "<repo_id>/<filename>": sha256.
FILE_SHA256 = {
    "yijingwu/HeySQuAD_human/data/validation-00000-of-00002.parquet":
        "c49d31ab316824d8bdb4ed377fbefc40fa8aa5038f60e57ad0ff0f0787f7466f",
    "yijingwu/HeySQuAD_human/data/validation-00001-of-00002.parquet":
        "23305f46f551cf0e27c5a90888d029634f0a48f8cf7158e2ca6f8d0dcc66c3ce",
    "openslr/librispeech_asr/clean/test/0000.parquet":
        "7113aa4c3cf963fb54697145719a7725f984c8836d1c494a554cbb9f1a017df0",
}

RECORD_FIELDS = ("set", "repo_id", "revision", "split", "files", "n_expected", "n_rows", "reference_field",
                 "normaliser", "judged", "licence", "attribution", "published_wer_pct", "asr_model", "asr_revision",
                 "asr_precision", "simulated", "n_asr_errors", "n_empty_transcripts", "stopped", "audio_s_total",
                 "asr_s_total", "rows", "wer_counts", "wer", "wer_mean", "contents")


def pins_for(ws: WerSet, file_pins: Mapping[str, str] | None = None) -> dict[str, str]:
    pins = FILE_SHA256 if file_pins is None else file_pins
    return {f: pins.get(f"{ws.repo_id}/{f}") for f in ws.files}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def fetch(ws: WerSet) -> list[Path]:
    """Every file of the set from the Hub at the pinned commit, each checked against its pinned sha256."""
    from vrag.backends import pinned

    revision = pinned(ws.revision)
    from huggingface_hub import hf_hub_download

    out = []
    for fn, want in pins_for(ws).items():
        path = Path(hf_hub_download(repo_id=ws.repo_id, filename=fn, repo_type="dataset", revision=revision))
        got = _sha256_file(path)
        if got != want:
            raise WerSetError(f"{ws.repo_id}/{fn} at {revision[:12]}: sha256 {got} is not the pinned {want}; "
                              "the file is not read")
        out.append(path)
    return out


def iter_rows(ws: WerSet, paths: Iterable[Path]) -> Iterator[tuple[str, str, bytes]]:
    """(id, reference, audio bytes) for every row of the files, in order. Reads only the id, the reference field and
    the audio column."""
    import pyarrow.parquet as pq

    for path in paths:
        pf = pq.ParquetFile(str(path))
        for batch in pf.iter_batches(batch_size=64, columns=[ws.id_field, ws.reference_field, ws.audio_field]):
            for row in batch.to_pylist():
                audio = row.get(ws.audio_field)
                data = audio.get("bytes") if isinstance(audio, dict) else None
                if not data:
                    raise WerSetError(f"{ws.name}: row {row.get(ws.id_field)!r} has no audio bytes")
                yield str(row[ws.id_field]), str(row.get(ws.reference_field) or ""), bytes(data)


def decode_audio(data: bytes) -> Audio:
    """16-bit mono WAV through the standard library; any other format (LibriSpeech's FLAC) through soundfile, as
    16-bit samples, averaged to mono if it has more than one channel. The ASR resamples to 16 kHz."""
    if data[:4] == b"RIFF":
        try:
            return read_wav(data)
        except AudioError:
            pass  # 24-bit, float or stereo WAV: soundfile reads it below
    import soundfile as sf

    pcm, rate = sf.read(io.BytesIO(data), dtype="int16")
    if getattr(pcm, "ndim", 1) > 1:
        pcm = pcm.mean(axis=1).astype("int16")
    return Audio(pcm.tobytes(), int(rate))


def summarize_rows(rows: list[list]) -> dict:
    counts = {k: sum(r[i] for r in rows) for k, i in (("sub", 1), ("dele", 2), ("ins", 3), ("ref_words", 4))}
    counts["errors"] = counts["sub"] + counts["dele"] + counts["ins"]
    return {"wer_counts": counts,
            "wer": counts["errors"] / counts["ref_words"] if counts["ref_words"] else None,
            "wer_mean": sum((r[1] + r[2] + r[3]) / r[4] for r in rows) / len(rows) if rows else None}


def make_record(ws: WerSet, rows: list[list], *, asr_model, asr_revision, asr_precision, simulated: bool,
                n_asr_errors: int = 0, n_empty_transcripts: int = 0, stopped: str | None = None,
                audio_s_total: float = 0.0, asr_s_total: float = 0.0) -> dict:
    return {"set": ws.name, "repo_id": ws.repo_id, "revision": ws.revision, "split": ws.split, "files": pins_for(ws),
            "n_expected": ws.n_rows, "n_rows": len(rows), "reference_field": ws.reference_field,
            "normaliser": NORMALISER, "judged": ws.judged, "licence": ws.licence, "attribution": ws.attribution,
            "published_wer_pct": ws.published_wer_pct, "asr_model": asr_model, "asr_revision": asr_revision,
            "asr_precision": asr_precision, "simulated": bool(simulated), "n_asr_errors": n_asr_errors,
            "n_empty_transcripts": n_empty_transcripts, "stopped": stopped,
            "audio_s_total": round(audio_s_total, 3), "asr_s_total": round(asr_s_total, 3), "rows": rows,
            **summarize_rows(rows), "contents": CONTENTS}


def evaluate_set(ws: WerSet, rows: Iterable[tuple[str, str, bytes]], asr,
                 max_consecutive_errors: int = MAX_CONSECUTIVE_ERRORS, clock=time.perf_counter) -> dict:
    """Every row through the ASR, scored against its reference. Returns the record (see make_record); a run of
    `max_consecutive_errors` ASR errors stops it early with `stopped` set."""
    out, n_err, n_empty, streak, stopped = [], 0, 0, 0, None
    audio_s = asr_s = 0.0
    for rid, ref, data in rows:
        if not normalise(ref):
            raise WerSetError(f"{ws.name}: row {rid!r} has no reference words after the normaliser")
        audio = decode_audio(data)
        audio_s += audio.duration_s
        t0 = clock()
        try:
            hyp, err = asr.transcribe(audio), None
        except ASRError as exc:
            hyp, err = "", str(exc)
        asr_s += clock() - t0
        c = word_errors(ref, hyp)
        out.append([rid, c["sub"], c["dele"], c["ins"], c["ref_words"]])
        if err:
            n_err, streak = n_err + 1, streak + 1
        else:
            streak = 0
            n_empty += not hyp.strip()
        if max_consecutive_errors and streak >= max_consecutive_errors:
            stopped = (f"{streak} consecutive ASR errors after {len(out)} rows (last: {err}); the ASR is down, so the "
                       "set stopped early")
            break
    return make_record(ws, out, asr_model=getattr(asr, "name", None), asr_revision=getattr(asr, "revision", None),
                       asr_precision=getattr(asr, "precision", None),
                       simulated=str(getattr(asr, "name", "")).startswith("fake"), n_asr_errors=n_err,
                       n_empty_transcripts=n_empty, stopped=stopped, audio_s_total=audio_s, asr_s_total=asr_s)


def _is_count(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool) and x >= 0


def record_problems(rec, ws: WerSet, complete: bool = True, file_pins: Mapping[str, str] | None = None) -> list[str]:
    """Why a record cannot be landed (`complete=False`: its shape, pins and arithmetic) or judged (`complete=True`:
    also every row, no ASR error, not stopped, real ASR at its pinned commit). [] when it can."""
    from vrag.asr import ASR_MODEL, ASR_REVISION

    w = f"WER record {ws.name}"
    if not isinstance(rec, dict):
        return [f"{w}: not an object"]
    out = []
    extra = sorted(set(rec) - set(RECORD_FIELDS))
    if extra:
        out.append(f"{w}: unexpected fields {extra} (the record holds ids and counts only)")
    missing = sorted(set(RECORD_FIELDS) - set(rec))
    if missing:
        out.append(f"{w}: missing fields {missing}")
    for key, want in (("set", ws.name), ("repo_id", ws.repo_id), ("revision", ws.revision), ("split", ws.split),
                      ("files", pins_for(ws, file_pins)), ("n_expected", ws.n_rows),
                      ("reference_field", ws.reference_field), ("judged", ws.judged)):
        if rec.get(key) != want:
            out.append(f"{w}: {key} is {rec.get(key)!r}, pinned {want!r}")
    rows = rec.get("rows")
    if not isinstance(rows, list):
        return [*out, f"{w}: rows is not a list"]
    ids = set()
    for n, r in enumerate(rows):
        if not (isinstance(r, list) and len(r) == 5 and isinstance(r[0], str) and all(_is_count(x) for x in r[1:])):
            out.append(f"{w}: row {n} is not [id, sub, dele, ins, ref_words] with non-negative integer counts")
            continue
        if r[4] == 0:
            out.append(f"{w}: row {r[0]!r} has no reference words")
        if r[0] in ids:
            out.append(f"{w}: row id {r[0]!r} appears twice")
        ids.add(r[0])
    if rec.get("n_rows") != len(rows):
        out.append(f"{w}: n_rows {rec.get('n_rows')!r} is not the {len(rows)} rows")
    if not out:
        again = summarize_rows(rows)
        for k, v in again.items():
            got = rec.get(k)
            same = got == v or (isinstance(got, float) and isinstance(v, float) and math.isclose(got, v, rel_tol=0,
                                                                                                    abs_tol=1e-12))
            if not same:
                out.append(f"{w}: {k} {got!r} is not the {v!r} recomputed from its rows")
    for k in ("n_asr_errors", "n_empty_transcripts"):
        if not _is_count(rec.get(k)):
            out.append(f"{w}: {k} is not a count")
    if complete:
        if len(rows) != ws.n_rows:
            out.append(f"{w}: {len(rows)} rows, not all {ws.n_rows} (D-22 reads every row)")
        if rec.get("n_asr_errors") != 0:
            out.append(f"{w}: n_asr_errors is {rec.get('n_asr_errors')!r}; a set with an ASR error is never judged")
        if rec.get("stopped") is not None:
            out.append(f"{w}: stopped early ({rec.get('stopped')}), so it is never judged")
        if rec.get("simulated") is not False:
            out.append(f"{w}: simulated, so it is never judged against the prereg")
        if rec.get("asr_model") != ASR_MODEL or rec.get("asr_revision") != ASR_REVISION:
            out.append(f"{w}: asr_model {rec.get('asr_model')!r} or asr_revision {rec.get('asr_revision')!r} is not "
                       f"the pinned {ASR_MODEL} at {ASR_REVISION}")
    return out


def aggregate(rec: Mapping, kind: str) -> Fraction:
    """The record's WER as an exact fraction: "corpus" (total errors over total reference words) or "mean" (the mean
    of per-row WERs)."""
    rows = rec["rows"]
    if kind == "corpus":
        return Fraction(sum(r[1] + r[2] + r[3] for r in rows), sum(r[4] for r in rows))
    if kind == "mean":
        return sum((Fraction(r[1] + r[2] + r[3], r[4]) for r in rows), Fraction(0)) / len(rows)
    raise ValueError(f"aggregate {kind!r} is not corpus or mean")
