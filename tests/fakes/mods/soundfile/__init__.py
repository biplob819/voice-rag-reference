"""Stand-in for soundfile in tests: read() decodes the fake FLAC tests/n21_fakes.py writes (b"fLaC" then a 16-bit
mono WAV) to int16 samples and the rate, as soundfile.read(file, dtype="int16") does for a mono file."""
import fakecalls

__version__ = "0.14.0+fake"


def read(file, dtype="float64", **kwargs):
    from vrag.audio import read_wav

    if hasattr(file, "read"):
        data = file.read()
    else:
        with open(file, "rb") as f:
            data = f.read()
    fakecalls.log(kind="soundfile.read", dtype=dtype)
    if data[:4] != b"fLaC":
        raise RuntimeError("Error opening <_io.BytesIO>: Format not recognised.")
    if dtype != "int16":
        raise AssertionError("vrag reads question audio as int16")
    audio = read_wav(data[4:])
    return audio.samples(), audio.sample_rate
