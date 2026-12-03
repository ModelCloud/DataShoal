"""Streaming datasets for model calibration."""

from . import hf_compat
from .dataset import Dataset, read
from .hub import download

__all__ = ["Dataset", "download", "read", "hf_compat"]
