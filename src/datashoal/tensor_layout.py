# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

"""Immutable SafeTensors byte layouts for sharding and indexed reads."""

import os
from collections import OrderedDict
from dataclasses import dataclass
from threading import Lock
from types import MappingProxyType

from .safetensors import _load_archive, _DEFAULT_LIMITS


class UnsafeCheckpointError(ValueError):
    """The checkpoint cannot supply the validated tensor ranges."""


@dataclass(frozen=True, slots=True)
class TensorLayout:
    path: str
    wire_data_start: int
    wire_tensors: MappingProxyType
    wire_metadata: MappingProxyType | None
    identity: tuple

    def select(self, name, *, rows=None):
        """Select stored bytes for one tensor or a contiguous range of leading rows."""
        dtype, shape, begin, end = self.wire_tensors[name]
        if rows is not None:
            start, stop = rows
            if (
                not shape
                or type(start) is not int
                or type(stop) is not int
                or not 0 <= start <= stop <= shape[0]
            ):
                raise ValueError("Invalid leading-dimension row range")
            width, remainder = divmod(end - begin, shape[0] or 1)
            if remainder:
                raise ValueError("Packed rows must start on byte boundaries")
            begin, end = begin + start * width, begin + stop * width
            shape = (stop - start, *shape[1:])
        return StoredTensor(self.path, name, dtype, shape, begin, end, self.identity)

    def wire_header(self):
        """Return a detached wire-format header with relative byte offsets."""
        result = {"__metadata__": dict(self.wire_metadata)} if self.wire_metadata is not None else {}
        for name, (dtype, shape, begin, end) in self.wire_tensors.items():
            result[name] = dict(
                dtype=dtype, shape=list(shape), data_offsets=[begin - self.wire_data_start, end - self.wire_data_start]
            )
        return result


@dataclass(frozen=True, slots=True)
class StoredTensor:
    path: str
    name: str
    wire_dtype: str
    wire_shape: tuple
    wire_begin: int
    wire_end: int
    identity: tuple


def file_identity(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


_cache = OrderedDict()
_lock = Lock()
_cached_bytes = 0


def wire_layout(path, *, limits=_DEFAULT_LIMITS):
    """Inspect a local shard. Bound the cache by both entry count and encoded header bytes."""
    global _cached_bytes
    path = os.fspath(path)
    identity = file_identity(os.stat(path))
    key = (path, identity, limits)
    with _lock:
        cached = _cache.get(key)
        if cached is not None:
            _cache.move_to_end(key)
            return cached
    try:
        with _load_archive(path, limits=limits) as archive:
            opened_identity = file_identity(os.fstat(archive._file.fileno()))
            tensors = {}
            for name, info in archive.wire_tensors.items():
                begin = archive._offsets[name]
                tensors[name] = info.wire_dtype, info.wire_shape, begin, begin + info.wire_bytes
            result = TensorLayout(
                path,
                archive.wire_data_start,
                MappingProxyType(tensors),
                archive.wire_metadata if archive.wire_has_metadata else None,
                opened_identity,
            )
    except ValueError as exc:
        raise UnsafeCheckpointError(f"{path}: {exc}") from exc
    if identity != result.identity:
        raise UnsafeCheckpointError("Source changed during header validation")
    key = (path, identity, limits)
    with _lock:
        if key not in _cache and result.wire_data_start <= 16 << 20:
            _cache[key] = result
            _cached_bytes += result.wire_data_start
            while len(_cache) > 64 or _cached_bytes > 16 << 20:
                _cached_bytes -= _cache.popitem(last=False)[1].wire_data_start
    return result
