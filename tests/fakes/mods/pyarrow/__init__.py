"""Stand-in for pyarrow in tests: only pyarrow.parquet.ParquetFile, over the JSON-lines files tests/n21_fakes.py
writes in place of Parquet (one row per line; audio bytes in base64)."""
__version__ = "26.0.1+fake"
