"""The N2.1 notebook's GPU memory plan, checkable on CPU (L-20).

Run n21-20261210T160806Z ran out of memory on GPU 0 at eval-v0: the voice run loads Parakeet and Kokoro, then the
embedder and the reranker, and each of those two also loads a float32 reference copy for the precision check (D-9).
The embedder's copy was still allocated when the reranker's loaded. This module says what each notebook command loads,
on which GPU, in which order, and what each GPU's peak is, so a test can check every command the notebook runs against
a 15 GiB T4 next to vLLM.

Sizes are weights only: the parameter counts from the Hugging Face API's safetensors metadata at the pinned commits
(read 2026-12-10), or the weight file's size where the Hub gives no count (Kokoro's `kokoro-v1_0.pth`, float32), times
the bytes per parameter. Activations, the CUDA context and allocator slack are not modelled; HEADROOM_BYTES is kept
free for them. This is a plan, not a measurement: the speech smoke records the real peak (`gpu_memory`).
"""
from __future__ import annotations

import shlex
from collections.abc import Sequence
from dataclasses import dataclass

from vrag.asr import ASR_MODEL
from vrag.backends import EMBED_MODEL, RERANK_MODEL
from vrag.tts import TTS_MODEL

GIB = 2**30
# torch's total_memory for a Kaggle T4, from the failed run's own out-of-memory line ("total: 15636037632", 14.56 GiB).
T4_TOTAL_BYTES = 15_636_037_632
# Kept free on every GPU for what the plan does not count: the CUDA context (about 0.13 GiB beside PyTorch's
# allocations in the failed run's error), activations of the probes and of indexing, and allocator slack.
HEADROOM_BYTES = 1 * GIB
PARAMS = {
    EMBED_MODEL: 1_235_814_400,   # nvidia/llama-nemotron-embed-1b-v2 @ 113abe4a, safetensors total (BF16 on the Hub)
    RERANK_MODEL: 1_235_816_448,  # nvidia/llama-nemotron-rerank-1b-v2 @ 82876565, safetensors total (BF16 on the Hub)
    ASR_MODEL: 627_057_286,       # nvidia/parakeet-tdt-0.6b-v3 @ 541d1f99, safetensors total (F32)
}
FILE_BYTES_FP32 = {TTS_MODEL: 327_212_226}  # hexgrad/Kokoro-82M @ f3ff3571, kokoro-v1_0.pth (no safetensors count)
DTYPE_BYTES = {"float16": 2, "float32": 4}


def weight_bytes(model: str, dtype: str) -> int:
    if model in FILE_BYTES_FP32:
        return FILE_BYTES_FP32[model] * DTYPE_BYTES[dtype] // 4
    return PARAMS[model] * DTYPE_BYTES[dtype]


@dataclass(frozen=True)
class Load:
    model: str
    dtype: str
    device: str
    checked: bool = False  # loaded through backends.pick_precision: a half-precision load adds a float32 copy


@dataclass(frozen=True)
class Point:
    """After one load: what stays allocated on its device, and the most allocated there while it loaded."""
    load: Load
    resident: int
    peak: int


@dataclass(frozen=True)
class Step:
    name: str
    args: Sequence[str]  # the venv python's arguments, e.g. ["-m", "vrag.voice_eval", "run", ...]
    visible: str | None  # CUDA_VISIBLE_DEVICES for the command
    vllm_up: bool = False  # the engine holds its share of its GPU while this runs


def _opts(args: Sequence[str]) -> tuple[dict[str, str], set[str]]:
    values, flags = {}, set()
    for i, a in enumerate(args):
        if a.startswith("--"):
            if i + 1 < len(args) and not args[i + 1].startswith("--"):
                values[a] = args[i + 1]
            else:
                flags.add(a)
    return values, flags


def loads_for(args: Sequence[str]) -> list[Load]:
    """What the command loads on a GPU, in load order, read the way the commands' own argparse defaults read it.
    The order is the code's: `voice_eval run` and `speech-smoke` load ASR, TTS, then embed and rerank (L-20; a test
    runs both through the real code and compares)."""
    if isinstance(args, str):
        args = shlex.split(args)
    if len(args) < 3 or args[0] != "-m":
        return []
    mod, cmd = args[1], args[2]
    v, flags = _opts(args[3:])
    dtype = v.get("--dtype", "float16")

    def backends_loads() -> list[Load]:
        out = [Load(EMBED_MODEL, dtype, v.get("--embed-device", "cuda:0"), checked=True)]
        if "--no-rerank" not in flags:
            out.append(Load(RERANK_MODEL, dtype, v.get("--rerank-device", "cuda:0"), checked=True))
        return out

    def speech_loads() -> list[Load]:
        out = []
        if v.get("--asr") == "parakeet":
            out.append(Load(ASR_MODEL, "float32", v.get("--asr-device", "cuda:0")))
        if v.get("--tts") == "kokoro":
            out.append(Load(TTS_MODEL, "float32", v.get("--tts-device", "cuda:0")))
        return out

    if mod in ("vrag.evaluate", "vrag.agent_eval") and cmd == "backend-smoke":  # N4.1: agent_eval's has the headroom bar
        return backends_loads()
    if mod == "vrag.agent2_eval" and cmd in ("run", "action-smoke"):  # N4.2: the run and its smoke load N1.1's retrieval
        fake = v.get("--backend") == "fake" or v.get("--retrieval") == "fake"
        return [] if fake else backends_loads()
    if mod in ("vrag.evaluate", "vrag.agent_eval") and cmd == "run":  # N4.1: the step's run loads what N1.1's does
        fake = v.get("--backend") == "fake" or v.get("--retrieval") == "fake"
        return [] if fake else backends_loads()
    if mod == "vrag.voice_eval" and cmd == "run":
        fake = v.get("--backend") == "fake" or v.get("--retrieval") == "fake"
        return speech_loads() + ([] if fake else backends_loads())
    if mod == "vrag.voice_eval" and cmd == "speech-smoke":
        return speech_loads() + (backends_loads() if "--with-backends" in flags else [])
    if mod == "vrag.voice_eval" and cmd == "wer-set":
        return [Load(ASR_MODEL, "float32", v.get("--asr-device", "cuda:0"))] if v.get("--asr") == "parakeet" else []
    return []


def trace(loads: Sequence[Load], free_refs: bool = True) -> list[Point]:
    """Allocated bytes per device through the loads. A checked half-precision load holds the float32 copy on top while
    it is compared; `free_refs` False keeps that copy allocated afterwards, as before L-20."""
    resident: dict[str, int] = {}
    out = []
    for x in loads:
        dev = x.device
        base = resident.get(dev, 0) + weight_bytes(x.model, x.dtype)
        peak = base
        if x.checked and x.dtype != "float32":
            ref = weight_bytes(x.model, "float32")
            peak = base + ref
            if not free_refs:
                base += ref
        resident[dev] = base
        out.append(Point(x, base, peak))
    return out


def physical(device: str, visible: str | None) -> int:
    """The physical GPU a `cuda:N` device is under CUDA_VISIBLE_DEVICES (`cuda` alone is `cuda:0`)."""
    index = int(device.split(":", 1)[1]) if ":" in device else 0
    if visible is None or visible == "":
        return index
    return int(visible.split(",")[index])


def step_peaks(step: Step, free_refs: bool = True) -> dict[int, int]:
    peaks: dict[int, int] = {}
    for p in trace(loads_for(step.args), free_refs):
        gpu = physical(p.load.device, step.visible)
        peaks[gpu] = max(peaks.get(gpu, 0), p.peak)
    return peaks


def notebook_problems(steps: Sequence[Step], vllm_visible: str, utilisation: float, total: int = T4_TOTAL_BYTES,
                      headroom: int = HEADROOM_BYTES, free_refs: bool = True) -> list[str]:
    """One line per step and GPU whose planned peak, plus vLLM's share while it is up, plus the headroom, does not fit
    the GPU. vLLM takes `utilisation` of its GPU's total (--gpu-memory-utilization)."""
    engine_gpu = physical("cuda:0", vllm_visible)
    engine = int(utilisation * total)
    problems = []
    for step in steps:
        for gpu, peak in sorted(step_peaks(step, free_refs).items()):
            used = peak + (engine if step.vllm_up and gpu == engine_gpu else 0)
            if used + headroom > total:
                problems.append(f"{step.name}: GPU {gpu} needs {used / GIB:.2f} GiB"
                                f"{' with vLLM' if step.vllm_up and gpu == engine_gpu else ''} plus "
                                f"{headroom / GIB:.2f} GiB headroom, of {total / GIB:.2f} GiB")
    return problems
