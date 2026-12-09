"""Stand-in for librosa in tests: resample records the rates and returns the samples unchanged (the fake ASR reads
the simulated text audio at any rate)."""
import fakecalls

__version__ = "0.11.0+fake"


def resample(y, orig_sr=None, target_sr=None, **kwargs):
    fakecalls.log(kind="resample", orig_sr=orig_sr, target_sr=target_sr)
    return list(y)
