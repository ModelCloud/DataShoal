# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

"""Opt-in datasets import surface."""

from .hf_compat import Dataset, DatasetDict, IterableDataset, IterableDatasetDict, load_dataset

__all__ = ["Dataset", "DatasetDict", "IterableDataset", "IterableDatasetDict", "load_dataset"]
