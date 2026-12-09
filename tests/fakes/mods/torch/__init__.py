"""Stand-in for torch in tests: only what vrag.backends touches, on CPU, with no model. Never a real result.

FAKE_NO_CUDA=1 makes cuda.is_available() False; FAKE_GPUS sets the device count (default 2).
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
