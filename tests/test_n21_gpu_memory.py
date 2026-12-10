"""N2.1 after run n21-20261210T160806Z (L-20): eval-v0 ran out of memory on GPU 0 while the reranker's fp32 reference
copy loaded, because the embedder's fp32 reference copy (D-9's precision check) was still allocated.

Here, on CPU: the precision check frees the copy it discards before it returns, the speech smoke loads the models in the
voice run's order, the smoke fails when GPU 0's peak leaves no headroom, and the memory plan (vrag.gpu_plan) agrees
with what the failed run recorded. The plan's sizes come from the Hub API; nothing here is a measurement.
"""
import gc
import json
import re
import weakref
from pathlib import Path

import pytest
from n11_fakes import LLMServer, fake_gpu_stack

from vrag import backends, gpu_plan, voice_eval
from vrag.asr import ASR_MODEL
from vrag.backends import EMBED_MIN_COSINE, embed_agreement, pick_precision
from vrag.tts import TTS_MODEL

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
RUN = "n21-20261210T160806Z"
FIXTURE = Path(__file__).parent / "fixtures"
GIB = 2**30
MIB = 2**20


class _Model:
    """A stand-in model in a reference cycle, as a loaded model object can be: only the cyclic gc frees it."""

    def __init__(self, dtype):
        self.dtype = dtype
        self.me = self
        self.emptied = None

    def to_empty(self, device):
        self.emptied = device
        return self


@pytest.fixture
def no_auto_gc():
    """Automatic collection off, so a copy is freed only if the code itself frees it."""
    gc.collect()
    gc.disable()
    yield
    gc.enable()


def _loader(outputs):
    made = {}

    def load(dtype):
        m = _Model(dtype)
        made[dtype] = weakref.ref(m)
        return m

    def run(m):
        return outputs[m.dtype]

    return load, run, made


GOOD = {"float16": [[0.999, 0.01, 0.0], [0.0, 1.0, 0.001]], "float32": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]}
BAD = {"float16": [[0.8, 0.6, 0.0], [0.0, 1.0, 0.0]], "float32": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]}


@pytest.mark.parametrize("outputs, kept, dropped", [(GOOD, "float16", "float32"), (BAD, "float32", "float16")])
def test_the_precision_check_frees_the_copy_it_discards_before_it_returns(no_auto_gc, outputs, kept, dropped):
    """The copy is released, every reference pick_precision holds to it is dropped, and then `collect` runs, so the
    next model loads into the memory it held. Before L-20 the release ran while pick_precision still held the copy."""
    load, run, made = _loader(outputs)
    at_collect = []
    model, report = pick_precision(load, run, "float16", embed_agreement, EMBED_MIN_COSINE, release=lambda m: None,
                                   collect=lambda: (gc.collect(), at_collect.append(made[dropped]() is None)))
    assert report["used"] == kept and model.dtype == kept
    assert at_collect == [True], "collect ran once, after the last reference to the discarded copy was gone"
    assert made[dropped]() is None and made[kept]() is model


def test_the_precision_check_releases_the_discarded_copy_once():
    load, run, _ = _loader(GOOD)
    released, collected = [], []
    pick_precision(load, run, "float16", embed_agreement, EMBED_MIN_COSINE, release=lambda m: released.append(m.dtype),
                   collect=lambda: collected.append(True))
    assert released == ["float32"] and collected == [True]
    load, run, _ = _loader(GOOD)
    released.clear(), collected.clear()
    pick_precision(load, run, "float32", embed_agreement, EMBED_MIN_COSINE, release=lambda m: released.append(m.dtype),
                   collect=lambda: collected.append(True))
    assert released == [] and collected == [], "a float32 request loads once and frees nothing"


def test_the_backends_release_empties_the_weights_off_the_gpu_and_collects(monkeypatch):
    """_release moves the discarded copy's tensors to the meta device, which frees their GPU storage whatever still
    holds the Python object; _collect runs the cyclic gc and then returns the cached blocks to the driver."""
    m = _Model("float32")
    backends._release(m)
    assert m.emptied == "meta"
    backends._release(object())  # an object with no to_empty is left alone
    order = []
    with fake_gpu_stack():
        import torch

        monkeypatch.setattr(gc, "collect", lambda *a: order.append("gc") or 0)
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda: order.append("empty_cache"))
        backends._collect()
    assert order == ["gc", "empty_cache"]


@pytest.mark.parametrize("cls", ["NemotronEmbedder", "NemotronReranker"])
def test_the_embedder_and_reranker_keep_only_the_copy_they_use(no_auto_gc, monkeypatch, cls):
    """Through the real constructors and the fake heavy modules: after the constructor, the fp32 reference copy is
    gone even when the model object sits in a reference cycle."""
    seen = []
    with fake_gpu_stack():
        import sentence_transformers
        import transformers

        target = sentence_transformers.SentenceTransformer if cls == "NemotronEmbedder" else transformers._Model
        init = target.__init__

        def tracked(self, *a, **k):
            init(self, *a, **k)
            self.me = self
            seen.append(weakref.ref(self))

        monkeypatch.setattr(target, "__init__", tracked)
        obj = getattr(backends, cls)(device="cpu", dtype="float16")
        alive = [r() for r in seen if r() is not None]
        assert obj.precision == "float16" and len(seen) == 2
        assert alive == [obj._model], "only the float16 copy in use is left"


# ---------- the memory plan against the failed run's own records ----------


def _eval_loads(order=("asr", "tts", "embed", "rerank")):
    by = {"asr": gpu_plan.Load(ASR_MODEL, "float32", "cuda:0"), "tts": gpu_plan.Load(TTS_MODEL, "float32", "cuda:0"),
          "embed": gpu_plan.Load(backends.EMBED_MODEL, "float16", "cuda:0", checked=True),
          "rerank": gpu_plan.Load(backends.RERANK_MODEL, "float16", "cuda:0", checked=True)}
    return [by[k] for k in order]


def test_the_plans_sizes_are_the_hub_parameter_counts():
    assert gpu_plan.PARAMS[backends.EMBED_MODEL] == 1_235_814_400
    assert gpu_plan.PARAMS[backends.RERANK_MODEL] == 1_235_816_448
    assert gpu_plan.PARAMS[ASR_MODEL] == 627_057_286
    assert gpu_plan.weight_bytes(TTS_MODEL, "float32") == 327_212_226
    assert gpu_plan.weight_bytes(backends.EMBED_MODEL, "float32") == 2 * gpu_plan.weight_bytes(backends.EMBED_MODEL,
                                                                                                "float16")
    assert gpu_plan.T4_TOTAL_BYTES == 15_636_037_632


def test_the_plan_explains_the_out_of_memory_of_eval_v0():
    """The run's error: 14.37 GiB allocated by PyTorch while the reranker's fp32 copy loaded. With the embedder's copy
    freed the process could hold at most 11.85 GiB there; with it kept, the copy being loaded is the rest, and the
    whole load needs 16.45 GiB of a 14.56 GiB T4."""
    s = json.loads((RAW / f"{RUN}-session.json").read_text())
    tail = "\n".join(s["error_tail"])
    m = re.search(r"Of the allocated memory ([\d.]+) GiB is allocated by PyTorch", tail)
    allocated = float(m.group(1)) * GIB
    assert s["failed_step"] == "eval-v0" and "NemotronReranker" in tail and 'ref_model = load("float32")' in tail
    freed = gpu_plan.trace(_eval_loads(), free_refs=True)
    kept = gpu_plan.trace(_eval_loads(), free_refs=False)
    assert freed[-1].peak < allocated, "with the copy freed, 14.37 GiB could never be allocated there"
    assert kept[-2].resident < allocated < kept[-1].peak, "the embedder's copy kept: the rerank copy was part loaded"
    assert kept[-1].peak > gpu_plan.T4_TOTAL_BYTES > freed[-1].peak + gpu_plan.HEADROOM_BYTES


def test_the_plan_matches_the_speech_smokes_recorded_peak_only_with_the_copies_kept():
    """The smoke of the same run loaded embed and rerank first: its recorded peak, 14173.4 MiB, is both fp16 models and
    both fp32 copies at once (13.81 GiB), not the 9.2 GiB it would be with each copy freed."""
    smoke = json.loads((RAW / f"{RUN}-speech-smoke.json").read_text())
    peak = smoke["gpu_memory"]["max_allocated_mib"] * MIB
    old_order = _eval_loads(("embed", "rerank", "asr", "tts"))
    kept = max(t.peak for t in gpu_plan.trace(old_order[:2], free_refs=False))
    freed = max(t.peak for t in gpu_plan.trace(old_order, free_refs=True))
    assert abs(peak - kept) < 64 * MIB and peak - freed > 4 * GIB


def test_the_fixed_plan_fits_gpu_0_with_headroom():
    peak = max(t.peak for t in gpu_plan.trace(_eval_loads()))
    assert round(peak / GIB, 2) == 11.85 and peak + gpu_plan.HEADROOM_BYTES < gpu_plan.T4_TOTAL_BYTES


@pytest.mark.parametrize("args, want", [
    (["-m", "vrag.voice_eval", "run", "--backend", "local", "--asr", "parakeet", "--tts", "kokoro", "--dtype", "float16"],
     [(ASR_MODEL, "float32", "cuda:0", False), (TTS_MODEL, "float32", "cuda:0", False),
      (backends.EMBED_MODEL, "float16", "cuda:0", True), (backends.RERANK_MODEL, "float16", "cuda:0", True)]),
    (["-m", "vrag.voice_eval", "speech-smoke", "--asr", "parakeet", "--tts", "kokoro", "--with-backends",
      "--embed-device", "cuda:1"],
     [(ASR_MODEL, "float32", "cuda:0", False), (TTS_MODEL, "float32", "cuda:0", False),
      (backends.EMBED_MODEL, "float16", "cuda:1", True), (backends.RERANK_MODEL, "float16", "cuda:0", True)]),
    (["-m", "vrag.voice_eval", "speech-smoke", "--asr", "parakeet", "--tts", "kokoro"],
     [(ASR_MODEL, "float32", "cuda:0", False), (TTS_MODEL, "float32", "cuda:0", False)]),
    (["-m", "vrag.voice_eval", "wer-set", "--set", "x", "--asr", "parakeet", "--asr-device", "cuda:0"],
     [(ASR_MODEL, "float32", "cuda:0", False)]),
    (["-m", "vrag.evaluate", "backend-smoke", "--dtype", "float32"],
     [(backends.EMBED_MODEL, "float32", "cuda:0", True), (backends.RERANK_MODEL, "float32", "cuda:0", True)]),
    (["-m", "vrag.voice_eval", "run", "--backend", "local", "--asr", "fake", "--tts", "fake", "--no-rerank"],
     [(backends.EMBED_MODEL, "float16", "cuda:0", True)]),
    (["-m", "vrag.voice_eval", "run", "--backend", "fake", "--asr", "fake", "--tts", "fake"], []),
    (["-m", "vrag.voice_eval", "make-audio", "--tts", "piper"], []),
    (["-m", "vrag.evaluate", "llm-smoke"], []),
    (["/tmp/venv_check.py", "out.json"], []),
])
def test_the_plan_reads_what_a_command_loads_and_where(args, want):
    assert [(x.model, x.dtype, x.device, x.checked) for x in gpu_plan.loads_for(args)] == want


def test_a_float32_load_has_no_reference_copy():
    loads = [gpu_plan.Load(backends.EMBED_MODEL, "float32", "cuda:0", checked=True)]
    assert gpu_plan.trace(loads)[0].peak == gpu_plan.weight_bytes(backends.EMBED_MODEL, "float32")


def test_the_notebook_check_refuses_vllm_next_to_the_eval_and_passes_it_on_its_own_gpu():
    ev = ["-m", "vrag.voice_eval", "run", "--backend", "local", "--asr", "parakeet", "--tts", "kokoro"]
    steps = [gpu_plan.Step("speech-smoke", ev, "0", vllm_up=False), gpu_plan.Step("eval-v0", ev, "0", vllm_up=True)]
    assert gpu_plan.notebook_problems(steps, vllm_visible="1", utilisation=0.85) == []
    bad = gpu_plan.notebook_problems(steps, vllm_visible="0", utilisation=0.85)
    assert len(bad) == 1 and "eval-v0" in bad[0] and "GPU 0" in bad[0]
    leaky = gpu_plan.notebook_problems(steps, vllm_visible="1", utilisation=0.85, free_refs=False)
    assert len(leaky) == 2 and all("GPU 0" in p for p in leaky)
    assert gpu_plan.physical("cuda:0", "1") == 1 and gpu_plan.physical("cuda:1", "0,1") == 1
    assert gpu_plan.physical("cuda", None) == 0


# ---------- the speech smoke: the run's order, and a peak with headroom ----------


KINDS = {"AutoModelForTDT": ASR_MODEL, "KModel": TTS_MODEL, "SentenceTransformer": backends.EMBED_MODEL,
         "AutoModelForSequenceClassification": backends.RERANK_MODEL}


def _order(calls):
    out = []
    for c in calls:
        m = KINDS.get(c["kind"])
        if m and (not out or out[-1] != m):
            out.append(m)
    return out


def _fixture_audio(tmp_path):
    spoken, audio = tmp_path / "spoken.jsonl", tmp_path / "audio"
    for cmd in (["spoken", "--questions", str(FIXTURE / "questions.jsonl"), "--out", str(spoken), "--write"],
                ["make-audio", "--spoken", str(spoken), "--questions", str(FIXTURE / "questions.jsonl"), "--tts", "fake",
                 "--out", str(audio)]):
        assert voice_eval.main(cmd) == 0
    return spoken, audio


def test_the_speech_smoke_loads_the_models_in_the_voice_runs_order(tmp_path, monkeypatch):
    """L-20: the smoke of the failed run loaded embed and rerank first, so its peak was not the run's. Both commands
    run here, through the real code and the fake heavy modules, and the plan's order is theirs."""
    spoken, audio = _fixture_audio(tmp_path)
    with fake_gpu_stack() as calls, LLMServer() as srv:
        code = voice_eval.main(["run", "--backend", "local", "--asr", "parakeet", "--tts", "kokoro",
                                "--asr-device", "cpu", "--tts-device", "cpu", "--embed-device", "cpu",
                                "--rerank-device", "cpu", "--llm-model", "m", "--llm-base-url", srv.url,
                                "--docs", str(FIXTURE / "k8s_docs"), "--questions", str(FIXTURE / "questions.jsonl"),
                                "--spoken", str(spoken), "--audio-dir", str(audio), "--out", str(tmp_path / "o"),
                                "--root", str(tmp_path), "--warmup", "0"])
        run_order = _order(calls)
        calls.clear()
        smoke = voice_eval.main(["speech-smoke", "--asr", "parakeet", "--tts", "kokoro", "--asr-device", "cpu",
                                 "--tts-device", "cpu", "--with-backends", "--embed-device", "cpu",
                                 "--rerank-device", "cpu", "--out", str(tmp_path / "smoke.json")])
        smoke_order = _order(calls)
    assert code in (0, 3) and smoke == 0
    planned = [x.model for x in gpu_plan.loads_for(["-m", "vrag.voice_eval", "run", "--backend", "local", "--asr",
                                                    "parakeet", "--tts", "kokoro"])]
    assert run_order == smoke_order == planned == [ASR_MODEL, TTS_MODEL, backends.EMBED_MODEL, backends.RERANK_MODEL]


@pytest.mark.parametrize("peak_mib, ok", [(14173.4, False), (13900.0, False), (12500.0, True)])
def test_the_speech_smoke_fails_when_gpu_0s_peak_leaves_no_headroom(tmp_path, monkeypatch, peak_mib, ok):
    """The failed run's smoke peaked at 14173.4 of 14911.7 MiB and passed. A peak within HEADROOM_BYTES of the GPU's
    size now fails the smoke, before the engine starts."""
    monkeypatch.setenv("FAKE_GPU_PEAK_MIB", str(peak_mib))
    monkeypatch.setenv("FAKE_GPU_TOTAL_MIB", "14911.7")
    out = tmp_path / "smoke.json"
    with fake_gpu_stack():
        code = voice_eval.main(["speech-smoke", "--asr", "parakeet", "--tts", "kokoro", "--asr-device", "cpu",
                                "--tts-device", "cpu", "--with-backends", "--embed-device", "cpu", "--rerank-device",
                                "cpu", "--out", str(out)])
    rec = json.loads(out.read_text())
    assert rec["ok"] is ok and code == (0 if ok else 1)
    assert rec["gpu_memory"]["total_mib"] == 14911.7 and rec["gpu_memory"]["headroom_mib"] == 1024.0
    if not ok:
        assert any("headroom" in p and "GPU 0" in p for p in rec["problems"]), rec["problems"]
