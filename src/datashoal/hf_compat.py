"""Hugging Face–style operations used by calibration loaders, implemented in Python."""

import random
from collections.abc import Mapping, Sequence
from copy import deepcopy
from itertools import islice
from pathlib import Path

from . import hub
from .dataset import Dataset as RowStream
from .dataset import _Cursor, read

__all__ = ["Dataset", "DatasetDict", "IterableDataset", "IterableDatasetDict", "load_dataset", "hf_hub_download", "snapshot_download", "upload_file", "install"]


def _columns(rows, names):
    return {name: [row.get(name) for row in rows] for name in names}


def _records(columns):
    if not isinstance(columns, Mapping):
        raise TypeError("expected a mapping of column names to sequences")
    if any(isinstance(v, (str, bytes, Mapping)) for v in columns.values()):
        raise TypeError("each column must contain a sequence of values")
    lengths = {len(v) for v in columns.values()}
    if len(lengths) > 1:
        raise ValueError("columns must have equal lengths")
    for values in zip(*columns.values()):
        yield dict(zip(columns, values))


def _map_rows(rows, function, batched, batch_size, remove_columns, fn_kwargs):
    removed = {remove_columns} if isinstance(remove_columns, str) else set(remove_columns or ())
    kwargs = fn_kwargs or {}
    rows = iter(rows)
    if not batched:
        for row in rows:
            output = function(row, **kwargs)
            yield {**{k: v for k, v in row.items() if k not in removed}, **output}
        return
    while True:
        batch = list(rows if batch_size is None or batch_size <= 0 else islice(rows, batch_size))
        if not batch:
            return
        names = dict.fromkeys(k for row in batch for k in row)
        inputs = _columns(batch, names)
        output = function(inputs, **kwargs)
        yield from _records({**{k: v for k, v in inputs.items() if k not in removed}, **output})


class Dataset(Sequence):
    """An in-memory dataset with row, slice, and column access."""

    def __init__(self, rows):
        self._rows = [deepcopy(dict(row)) for row in rows]
        self._names = list(dict.fromkeys(k for row in self._rows for k in row))

    @classmethod
    def from_list(cls, rows):
        return cls(rows)

    @classmethod
    def from_dict(cls, columns):
        result = cls(_records(columns))
        result._names = list(columns)
        return result

    @property
    def column_names(self):
        return self._names.copy()

    def __len__(self):
        return len(self._rows)

    def __iter__(self):
        return _Cursor(super().__iter__())

    def __reversed__(self):
        return _Cursor(super().__reversed__())

    def __getitem__(self, key):
        if isinstance(key, str):
            if key not in self._names:
                raise KeyError(key)
            return [deepcopy(row.get(key)) for row in self._rows]
        if isinstance(key, slice):
            return deepcopy(_columns(self._rows[key], self._names))
        row = self._rows[key]
        return {k: deepcopy(row.get(k)) for k in self._names}

    def select(self, indices, *, keep_in_memory=True):
        subset = Dataset(self._rows[i] for i in indices)
        subset._names = self.column_names
        return subset

    def shuffle(self, seed=None):
        indices = list(range(len(self)))
        random.Random(seed).shuffle(indices)
        return self.select(indices)

    def filter(self, function):
        return self.select(i for i, row in enumerate(self) if function(row))

    def map(self, function, *, batched=False, batch_size=1000, remove_columns=None, fn_kwargs=None,
            keep_in_memory=True, load_from_cache_file=False, num_proc=1):
        if num_proc not in (None, 1) or load_from_cache_file:
            raise ValueError("DataShoal transforms run in one process and in memory")
        return Dataset(_map_rows(self, function, batched, batch_size, remove_columns, fn_kwargs))


class IterableDataset(RowStream):
    """Repeatable streaming operations with Hugging Face map semantics."""

    def take(self, count):
        if count < 0:
            raise ValueError("count must be nonnegative")
        return IterableDataset(lambda: islice(self, count))

    def map(self, function, *, batched=False, batch_size=1000, remove_columns=None, fn_kwargs=None):
        columns = (remove_columns,) if isinstance(remove_columns, str) else tuple(remove_columns or ())
        kwargs = dict(fn_kwargs or {})
        return IterableDataset(lambda: _map_rows(self, function, batched, batch_size, columns, kwargs))

    def filter(self, function):
        return IterableDataset(lambda: filter(function, self))


class _SplitMap(dict):
    def map(self, function, **kwargs):
        return type(self)((key, ds.map(function, **kwargs)) for key, ds in self.copy().items())

    def filter(self, function):
        return type(self)((key, ds.filter(function)) for key, ds in self.copy().items())


class DatasetDict(_SplitMap):
    """Named materialized splits."""


class IterableDatasetDict(_SplitMap):
    """Named streaming splits."""


def load_dataset(path, name=None, *, split=None, streaming=False, data_files=None, revision="main",
                 local_only=True, token=None):
    """Load a Hub config or explicit local JSONL, text, or CSV files."""
    if data_files is None:
        offline = hub._offline(local_only)
        commit = hub._resolve_commit(path, revision, offline, token)
        config = name or "default"

        def source(key):
            from .api import load
            return load(path, type="dataset", config=config, split=key, revision=commit,
                        token=token, download=not offline)

        keys = [split] if split is not None else hub._splits(path, config, commit, token, offline)
    else:
        suffix = {"json": ".jsonl", "text": ".txt", "csv": ".csv"}.get(path)
        if suffix is None or name is not None:
            raise ValueError("local data_files require the json, text, or csv loader")
        files = data_files if isinstance(data_files, Mapping) else {"train": data_files}

        def source(key):
            paths = files[key]
            if isinstance(paths, (str, Path)):
                paths = [paths]
            paths = [Path(p) for p in paths]
            for file in paths:
                base = file.with_suffix("") if file.suffix.lower() in {".gz", ".zst"} else file
                if base.suffix.lower() != suffix:
                    raise ValueError(f"{file}: expected {suffix} data for {path} loader")
            return read(*paths)

        keys = [split] if split is not None else files

    def load(key):
        rows = source(key)
        return IterableDataset(lambda: iter(rows)) if streaming else Dataset(rows)

    if split is not None:
        return load(split)
    return (IterableDatasetDict if streaming else DatasetDict)((key, load(key)) for key in keys)


def hf_hub_download(repo_id, filename, *, repo_type="model", revision="main", local_files_only=True, token=None):
    """HF-style file resolver. Explicit local_files_only=False permits a download."""
    return str(hub._artifact(repo_id, repo_type or "model", filename, revision, token, not hub._offline(local_files_only)))


def snapshot_download(repo_id, *, repo_type="model", revision="main", local_files_only=True, token=None):
    """HF-style whole-repository resolver."""
    return str(hub._artifact(repo_id, repo_type or "model", None, revision, token, not hub._offline(local_files_only)))


def upload_file(*, path_or_fileobj, path_in_repo, repo_id, repo_type="model", revision="main", token=None,
                commit_message="Upload with DataShoal"):
    """File-path subset of the Hub upload API. Return the new commit ID."""
    from .api import upload
    return upload(path_or_fileobj, repo_id, type=repo_type or "model", file=path_in_repo,
                  revision=revision, message=commit_message, token=token)


def install(*packages):
    """Opt into import shims during application startup, before importing consumers."""
    import importlib
    import sys

    modules = {"datasets": "datashoal._compat_datasets", "huggingface_hub": "datashoal._compat_hub"}
    if not packages or any(name not in modules for name in packages):
        raise ValueError("choose datasets and/or huggingface_hub")
    shims = {name: importlib.import_module(modules[name]) for name in packages}
    for name, shim in shims.items():
        if name in sys.modules and sys.modules[name] is not shim:
            raise RuntimeError(f"{name} is already imported; install the DataShoal shim at startup")
    for name, shim in shims.items():
        existing = sys.modules.setdefault(name, shim)
        if existing is not shim:
            raise RuntimeError(f"{name} is already imported; install the DataShoal shim at startup")
