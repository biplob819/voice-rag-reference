"""pyarrow.parquet.ParquetFile over a JSON-lines stand-in: iter_batches(batch_size, columns) yields batches whose
to_pylist() gives the asked columns, with an audio struct as {"bytes": ..., "path": ...}, as pyarrow does."""
import base64
import json
from types import SimpleNamespace

import fakecalls


class _Batch:
    def __init__(self, rows):
        self._rows = rows

    def to_pylist(self):
        return list(self._rows)


class ParquetFile:
    def __init__(self, path):
        with open(path, encoding="utf-8") as f:
            self._rows = [json.loads(ln) for ln in f if ln.strip()]
        self.metadata = SimpleNamespace(num_rows=len(self._rows))
        fakecalls.log(kind="ParquetFile", path=str(path), rows=len(self._rows))

    def iter_batches(self, batch_size=65536, columns=None):
        out = []
        for row in self._rows:
            keep = {k: row.get(k) for k in (columns or row)}
            for k, v in keep.items():
                if isinstance(v, dict) and "bytes_b64" in v:
                    keep[k] = {"bytes": base64.b64decode(v["bytes_b64"]), "path": v.get("path")}
            out.append(keep)
            if len(out) == batch_size:
                yield _Batch(out)
                out = []
        if out:
            yield _Batch(out)
