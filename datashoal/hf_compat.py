# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

"""Hugging Face–style operations used by calibration loaders, implemented in Python."""

import json
import random
from collections.abc import Mapping, Sequence
from contextlib import closing
from copy import deepcopy
from itertools import chain, islice
from pathlib import Path

import pcre

from . import hub
from .dataset import Dataset as RowStream
from .dataset import _Cursor, _read, _suffix

__all__ = ["Dataset", "DatasetDict", "IterableDataset", "IterableDatasetDict", "load_dataset", "hf_hub_download", "snapshot_download", "upload_file", "safe_open", "install"]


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


def _map_results(rows, function, batched, batch_size, kwargs):
    rows = iter(rows)
    if not batched:
        for row in rows:
            yield row, function(row, **kwargs)
        return
    while True:
        batch = list(rows if batch_size is None or batch_size <= 0 else islice(rows, batch_size))
        if not batch:
            return
        names = dict.fromkeys(k for row in batch for k in row)
        inputs = _columns(batch, names)
        yield inputs, function(inputs, **kwargs)


def _map_rows(results, batched, removed, columns=None):
    for inputs, output in results:
        if output is None and columns is not None:
            raise TypeError("Map callbacks must return a mapping or None consistently")
        # Like HF, a callback that updates and returns its input loses the
        # removed columns; a new output mapping may still restore one.
        kept = {key: value for key, value in inputs.items() if key not in removed}
        merged = kept if output is inputs else {**kept, **output}
        if batched:
            if columns is not None:
                columns.update(dict.fromkeys(merged))
            yield from _records(merged)
        else:
            yield merged


class Dataset(Sequence):
    """An in-memory dataset with row, slice, and column access."""

    def __init__(self, rows):
        self._rows = [deepcopy(dict(row)) for row in rows]
        self._names = list(dict.fromkeys(k for row in self._rows for k in row))

    @classmethod
    def _adopt(cls, rows):
        """Keep rows no caller can reach, such as rows a built-in reader just decoded.

        The dataset never mutates or exposes its stored rows, so copying them
        again would only duplicate data that no other owner holds.
        """
        dataset = cls(())
        dataset._rows = [row if type(row) is dict else dict(row) for row in rows]
        dataset._names = list(dict.fromkeys(k for row in dataset._rows for k in row))
        return dataset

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
        subset = Dataset(())
        subset._rows = [self._rows[i] for i in indices]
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
        removed = {remove_columns} if isinstance(remove_columns, str) else set(remove_columns or ())
        unknown = removed.difference(self._names)
        if unknown:
            raise ValueError(f"Unknown columns in remove_columns: {sorted(unknown, key=repr)}")
        if not self:
            return Dataset.from_dict({name: [] for name in self._names if name not in removed})

        results = _map_results(self, function, batched, batch_size, fn_kwargs or {})
        first = next(results)
        if first[1] is None:
            # A materialized map with no initial output runs for side effects only.
            for _, output in results:
                if output is not None:
                    raise TypeError("Map callbacks must return a mapping or None consistently")
            return self
        columns = {}
        mapped = Dataset(_map_rows(chain((first,), results), batched, removed, columns))
        if batched and not mapped:
            mapped._names = list(columns)
        return mapped


class IterableDataset(RowStream):
    """Repeatable streaming operations with Hugging Face map semantics."""

    def take(self, count):
        if count < 0:
            raise ValueError("count must be nonnegative")
        if count == 0:
            return IterableDataset(tuple)
        return IterableDataset(self._derive(lambda rows: islice(rows, count)))

    def map(self, function, *, batched=False, batch_size=1000, remove_columns=None, fn_kwargs=None):
        removed = {remove_columns} if isinstance(remove_columns, str) else set(remove_columns or ())
        kwargs = dict(fn_kwargs or {})
        return IterableDataset(
            self._derive(lambda rows: _map_rows(_map_results(rows, function, batched, batch_size, kwargs), batched, removed))
        )

    def filter(self, function):
        return IterableDataset(self._derive(lambda rows: filter(function, rows)))


class _SplitMap(dict):
    def map(self, function, **kwargs):
        return type(self)((key, ds.map(function, **kwargs)) for key, ds in self.copy().items())

    def filter(self, function):
        return type(self)((key, ds.filter(function)) for key, ds in self.copy().items())


class DatasetDict(_SplitMap):
    """Named materialized splits."""


class IterableDatasetDict(_SplitMap):
    """Named streaming splits."""


def _revision(revision):
    # HF APIs default revision to None, meaning the main branch.
    return "main" if revision is None else revision


def _directory_files(root, config, split, extensions):
    # A name from the API or a saved HF manifest must stay inside the dataset.
    directory = root / hub._relative(config) if config else root
    hub._relative(split)
    for candidate in (directory, directory / "data"):
        if candidate.is_dir():
            files = sorted(path for path in candidate.iterdir() if path.is_file()
                           and _suffix(path) in extensions and path.name.startswith((split + ".", split + "-")))
            if files:
                return files
    if config and split == "train":
        files = sorted(path for path in root.iterdir() if path.is_file()
                       and path.name.startswith(config.lower() + ".") and _suffix(path) in extensions)
        if files:
            return files
    saved = directory / split
    manifest = saved / "state.json"
    if manifest.is_file():
        state = json.loads(manifest.read_bytes())
        return [saved / hub._relative(item["filename"]) for item in state["_data_files"]]
    raise FileNotFoundError(f"No shards for {split!r} in {directory}")


_SPLIT = r"([^\[\]]+)(?:\[(-?\d+)?(%)?:(-?\d+)?(%)?\])?"


def _split_slice(split):
    """Parse an HF ``name[from:to]`` split. Either bound may be absolute or a percentage."""
    if "+" in split:
        raise ValueError(f"Split concatenation with '+' is not supported: {split!r}")
    match = pcre.fullmatch(_SPLIT, split)
    if match is None:
        raise ValueError(f"Unrecognized split format: {split!r}")
    if "[" not in split:
        return split, None
    percent = bool(match[3] or match[5])
    bounds = tuple(None if value is None else int(value) for value in (match[2], match[4]))
    if percent and any(value is not None and abs(value) > 100 for value in bounds):
        raise ValueError("Split percentage must be between -100 and 100")
    return match[1], (*bounds, percent)


def _slice_bound(value, percent, size):
    # HF ReadInstruction rounds percentages to the closest row, then counts
    # negative bounds from the end of the split.
    if percent:
        value = round(value * size / 100)
    if value < 0:
        value = max(size + value, 0)
    return min(value, size)


def _static_slice(start, stop, percent):
    """Return islice bounds that need no row count, or None when they depend on the split size.

    A start of None marks a range that begins at the end of the split.
    """
    def static(value, default):
        if value is None:
            return default, True
        if percent:
            if value in (0, -100):
                return 0, True
            return None, value == 100
        return value, value >= 0

    (first, known_first), (last, known_last) = static(start, 0), static(stop, None)
    return (first, last) if known_first and known_last else None


class _DataFiles(RowStream):
    """Shards named by data_files, resolved on the Hub when ``remote`` is set."""

    def __init__(self, paths, readers, remote):
        super().__init__(self._stream)
        self._paths = paths
        self._readers = readers
        self._remote = remote

    def _shards(self):
        for item in self._paths:
            if self._remote is not None:
                repo, commit, token, offline = self._remote
                item = hub._artifact(repo, "dataset", str(item), commit, token, not offline)
            yield _read(item, readers=self._readers)

    def _stream(self):
        for shard in self._shards():
            yield from shard._rows()

    def _row_count(self):
        return sum(shard._row_count() for shard in self._shards())


def load_dataset(path, name=None, *, split=None, streaming=False, data_files=None, revision="main",
                 local_only=True, token=None, readers=None):
    """Load local or pinned Hub rows, optionally using per-call readers for additional formats."""
    from .api import load

    revision = _revision(revision)
    offline = hub._datasets_offline(local_only)
    readers = dict(readers or {})
    formats = {"arrow": {".arrow"}, "parquet": {".parquet"}, "json": {".json", ".jsonl"}, "csv": {".csv"}, "text": {".txt"}}
    for extension in readers:
        formats.setdefault(extension.lstrip("."), set()).add(extension)
    selected, bounds = (None, None) if split is None else _split_slice(split)
    root = Path(path).expanduser().absolute()
    format_suffixes = formats.get(path)
    local_directory = not format_suffixes and root.is_dir()
    if local_directory and data_files is None:
        if selected is None:
            raise ValueError("Specify a split for a local dataset directory")
        data_files = {selected: _directory_files(root, name, selected, set().union(*formats.values()))}
    single_file = data_files is None and (root.is_file() or root.is_fifo())
    if single_file:
        data_files = root
    if data_files is None:
        commit = hub._resolve_commit(path, revision, offline, token)
        config = name or "default"

        def source(key):
            return load(path, type="dataset", config=config, split=key, revision=commit,
                        token=token, download=not offline), None, False

        keys = [selected] if selected is not None else hub._splits(path, config, commit, token, offline)
    else:
        remote = not (root.exists() or format_suffixes or isinstance(path, Path))
        if format_suffixes and name is not None:
            raise ValueError("A local file format takes no configuration name")
        # Like HF datasets, unnamed data_files form the train split.
        files = data_files if isinstance(data_files, Mapping) else {"train": data_files}
        if selected is not None and selected not in files:
            raise ValueError(f"Unknown split {selected!r}. Should be one of {list(files)}.")
        keys = [selected] if selected is not None else list(files)
        commit = hub._resolve_commit(path, revision, offline, token) if remote else None

        def source(key):
            paths = files[key]
            if isinstance(paths, (str, Path)):
                paths = [paths]
            paths = tuple(paths)
            if format_suffixes and any(_suffix(Path(item)) not in format_suffixes for item in paths):
                raise ValueError(f"Unexpected file extension for {path} data")

            if not remote:
                paths = tuple(Path(item).expanduser() for item in paths)
                if local_directory:
                    paths = tuple(
                        item if item.is_absolute() else root / hub._relative(item.as_posix())
                        for item in paths
                    )
                paths = tuple(item.absolute() for item in paths)

            # Custom readers may yield rows they keep; built-in readers decode fresh rows.
            custom = any(_suffix(Path(item)) in readers for item in paths)
            if remote:
                return _DataFiles(paths, readers, (path, commit, token, offline)), None, custom
            return _DataFiles(paths, readers, None), paths, custom

    def build(key):
        rows, paths, custom = source(key)
        materialize = Dataset if custom else Dataset._adopt
        if bounds is None:
            return IterableDataset(lambda: iter(rows)) if streaming else materialize(rows.collect())
        start, stop, percent = bounds
        static = _static_slice(start, stop, percent)
        if static is not None:
            first, last = static
            if first is None or (last is not None and last <= first):
                # An empty range reads no rows.
                return IterableDataset(tuple) if streaming else Dataset(())
            if first == 0 and last is None:
                return IterableDataset(lambda: iter(rows)) if streaming else materialize(rows.collect())

            def sliced_rows():
                with closing(iter(rows)) as cursor:
                    yield from islice(cursor, first, last)

            return IterableDataset(sliced_rows) if streaming else materialize(sliced_rows())

        def resolve(size):
            first = 0 if start is None else _slice_bound(start, percent, size)
            last = size if stop is None else _slice_bound(stop, percent, size)
            return first, last

        def counted_rows():
            first, last = resolve(rows._row_count())
            if first < last:
                with closing(iter(rows)) as cursor:
                    yield from islice(cursor, first, last)

        def one_pass_rows():
            # A named pipe or device yields its rows once: counting them first
            # would leave the slice to a second open that waits for another writer.
            materialized = rows.collect()
            first, last = resolve(len(materialized))
            return materialized[first:last]

        if streaming:
            # Custom readers open a fresh pass per call, so streaming still counts them lazily.
            if paths is not None and any(path.is_fifo() or path.is_char_device() for path in paths):
                def one_pass_stream():
                    yield from one_pass_rows()

                return IterableDataset(one_pass_stream)
            return IterableDataset(counted_rows)
        if paths is None or all(path.is_file() and _suffix(path) not in readers for path in paths):
            return materialize(counted_rows())
        # Special streams and custom readers can be single-pass sources.
        return materialize(one_pass_rows())

    if selected is not None or single_file:
        return build(selected or "train")
    return (IterableDatasetDict if streaming else DatasetDict)((key, build(key)) for key in keys)


def hf_hub_download(repo_id, filename, *, repo_type="model", revision="main", local_files_only=True, token=None):
    """HF-style file resolver. Explicit local_files_only=False permits a download."""
    return str(hub._artifact(repo_id, repo_type or "model", filename, _revision(revision), token,
                             not hub._offline(local_files_only)))


def snapshot_download(repo_id, *, repo_type="model", revision="main", local_files_only=True, token=None):
    """HF-style whole-repository resolver."""
    return str(hub._artifact(repo_id, repo_type or "model", None, _revision(revision), token,
                             not hub._offline(local_files_only)))


def upload_file(*, path_or_fileobj, path_in_repo, repo_id, repo_type="model", revision="main", token=None,
                commit_message="Upload with DataShoal"):
    """File-path subset of the Hub upload API. Return the new commit ID."""
    from .api import upload
    return upload(path_or_fileobj, repo_id, type=repo_type or "model", file=path_in_repo,
                  revision=revision, message=commit_message, token=token)


def safe_open(filename, framework="pt", device="cpu", *, limits=None):
    """``safetensors.safe_open`` over targeted mappings that never map a whole file.

    Requires PyTorch. ``limits`` overrides the archive resource budgets for this
    handle; pass a larger ``TensorLimits.max_materialized_bytes`` for trusted
    checkpoints whose single tensors exceed the default budget.
    """
    from ._compat_safetensors import SafeTensorsHandle
    return SafeTensorsHandle(filename, framework=framework, device=device, limits=limits)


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
