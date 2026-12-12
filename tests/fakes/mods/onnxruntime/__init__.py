"""Stand-in for onnxruntime in tests (piper's runtime): its version, for the notebook's venv check, and `set_seed`
(N3.2), which the stand-in Piper reads when its voice loads, as the real random operators take the seed at load."""
import fakecalls

__version__ = "1.32.0+fake"
_SEED = None


def set_seed(seed: int) -> None:
    global _SEED
    _SEED = int(seed)
    fakecalls.log(kind="onnxruntime.set_seed", seed=int(seed))
