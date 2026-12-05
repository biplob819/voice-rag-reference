"""N1.1 T4 precision guard (D-9): float16 is kept only if it is finite and agrees with float32."""
import math

from vrag.backends import (
    EMBED_MIN_COSINE,
    RERANK_MIN_PEARSON,
    embed_agreement,
    finite,
    pick_precision,
    rerank_agreement,
)

REF_VECS = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]


def _loader(outputs):
    loaded, released = [], []

    def load(dtype):
        loaded.append(dtype)
        return dtype

    def run(model):
        return outputs[model]

    return load, run, loaded, released


def test_float16_kept_when_it_agrees_with_float32():
    load, run, _, released = _loader({"float16": [[0.999, 0.01, 0.0], [0.0, 1.0, 0.001]], "float32": REF_VECS})
    model, report = pick_precision(load, run, "float16", embed_agreement, EMBED_MIN_COSINE, released.append)
    assert model == "float16" and report["used"] == "float16" and report["fallback"] is False
    assert report["agreement"] >= EMBED_MIN_COSINE and released == ["float32"], "the reference copy is freed"


def test_falls_back_to_float32_on_nan_or_inf():
    for bad in (math.nan, math.inf):
        load, run, _, released = _loader({"float16": [[bad, 0.0, 0.0], [0.0, 1.0, 0.0]], "float32": REF_VECS})
        model, report = pick_precision(load, run, "float16", embed_agreement, EMBED_MIN_COSINE, released.append)
        assert model == "float32" and report["fallback"] is True and report["finite"] is False
        assert released == ["float16"]


def test_falls_back_to_float32_when_float16_disagrees():
    load, run, _, released = _loader({"float16": [[0.8, 0.6, 0.0], [0.0, 1.0, 0.0]], "float32": REF_VECS})
    model, report = pick_precision(load, run, "float16", embed_agreement, EMBED_MIN_COSINE, released.append)
    assert model == "float32" and report["agreement"] < EMBED_MIN_COSINE
    scores = {"float16": [0.1, 2.0, 1.9, -1.0], "float32": [0.1, 1.9, 2.0, -1.0]}  # top passage flips
    load, run, _, released = _loader(scores)
    model, report = pick_precision(load, run, "float16", rerank_agreement, RERANK_MIN_PEARSON, released.append)
    assert model == "float32" and report["agreement"] == 0.0


def test_float32_request_loads_once():
    load, run, loaded, _ = _loader({"float32": REF_VECS})
    model, report = pick_precision(load, run, "float32", embed_agreement, EMBED_MIN_COSINE)
    assert model == "float32" and loaded == ["float32"] and report["agreement"] is None


def test_agreement_helpers():
    assert finite([[1.0, 2.0], [3.0]]) and not finite([1.0, math.nan])
    assert rerank_agreement([0.0, 1.0, 2.0, 3.0], [0.1, 1.1, 2.1, 3.1]) > 0.999
