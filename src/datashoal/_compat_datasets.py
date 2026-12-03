# SPDX-FileCopyrightText: 2026 ModelCloud.ai, qubitium@modelcloud.ai, and DataShoal contributors

"""Opt-in datasets import surface."""

from .hf_compat import Dataset, DatasetDict, IterableDataset, IterableDatasetDict, load_dataset

__all__ = ["Dataset", "DatasetDict", "IterableDataset", "IterableDatasetDict", "load_dataset"]
