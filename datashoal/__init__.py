# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

"""Low-level data ingestion and processing for LLM workloads."""

from sys import implementation as _implementation

if _implementation.name != "cpython":
    raise ImportError(
        f"DataShoal requires CPython 3.11 or newer for its C11 native extension, not {_implementation.name}"
    )

from . import hf_compat  # noqa: E402
from ._jit import NativeExtensionError  # noqa: E402
from .api import ArrowIPC, DownloadConfig, Parquet, SafeTensors, load, upload  # noqa: E402
from .dataset import Dataset  # noqa: E402

__all__ = [
    "ArrowIPC",
    "Dataset",
    "DownloadConfig",
    "NativeExtensionError",
    "Parquet",
    "SafeTensors",
    "hf_compat",
    "load",
    "upload",
]
