"""Stand-in for torch in tests: only what vrag.backends touches, on CPU, with no model. Never a real result.

FAKE_NO_CUDA=1 makes cuda.is_available() False; FAKE_GPUS sets the device count (default 2); FAKE_GPU_PEAK_MIB the
peak memory cuda.max_memory_allocated() reports; FAKE_GPU_TOTAL_MIB the GPU's size (default 15360).
"""
import contextlib
import os

__version__ = "2.14.0+fake"
float16 = "float16"
float32 = "float32"
bfloat16 = "bfloat16"


class version:
    cuda = "13.0"


class cuda:
    @staticmethod
    def is_available() -> bool:
        return os.environ.get("FAKE_NO_CUDA") != "1"

    @staticmethod
    def device_count() -> int:
        return int(os.environ.get("FAKE_GPUS", "2"))

    @staticmethod
    def empty_cache() -> None:
        pass

    # N2.1 (pre-run review 3, minor 5): the speech smoke records GPU 0's peak memory with all four models loaded.
    # FAKE_GPU_PEAK_MIB sets the stand-in peak (default 9000 MiB of a 15 GiB T4).
    @staticmethod
    def max_memory_allocated(device=None) -> int:
        return int(float(os.environ.get("FAKE_GPU_PEAK_MIB", "9000")) * 2**20)

    @staticmethod
    def reset_peak_memory_stats(device=None) -> None:
        pass

    @staticmethod
    def get_device_properties(device=0):
        import types

        return types.SimpleNamespace(name="Tesla T4",
                                     total_memory=int(float(os.environ.get("FAKE_GPU_TOTAL_MIB", "15360")) * 2**20))


def inference_mode():
    return contextlib.nullcontext()


class Tensor:
    """A list with the call chain the reranker uses: .to(device), .view(-1).float().cpu().tolist()."""

    def __init__(self, data):
        self.data = list(data)

    def to(self, device):
        return self

    def view(self, *shape):
        return self

    def float(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return list(self.data)
