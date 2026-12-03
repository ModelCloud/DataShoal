"""Streaming datasets for model calibration."""

from .dataset import Dataset, read
from .hub import download, hf_compat

__all__ = ["Dataset", "download", "read", "hf_compat"]
