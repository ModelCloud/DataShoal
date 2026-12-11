# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

"""Immutable SafeTensors byte layouts for sharding and indexed reads."""

import os
import sys
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

from .hub import _file_identity as file_identity
from .safetensors import WireHeader, WireTensor, _load_archive, _DEFAULT_LIMITS


class UnsafeCheckpointError(ValueError):
    """The checkpoint cannot supply the validated tensor ranges."""


@dataclass(frozen=True, slots=True)
class TensorLayout:
    path: str
    wire: WireHeader
    identity: tuple

    def select(self, name, *, rows=None):
        """Select stored bytes for one tensor or a contiguous range of leading rows."""
        wire = self.wire.tensors[name]
        if rows is not None:
            dtype, shape, begin, end = wire
            start, stop = rows
            if (
                not shape
                or type(start) is not int
                or type(stop) is not int
                or not 0 <= start <= stop <= shape[0]
            ):
                raise ValueError("Invalid leading-dimension row range")
            payload_bytes = end - begin
            row_count = shape[0] or 1
            start_bytes, start_remainder = divmod(start * payload_bytes, row_count)
            stop_bytes, stop_remainder = divmod(stop * payload_bytes, row_count)
            if start_remainder or stop_remainder:
                raise ValueError("Packed row range endpoints must be on byte boundaries")
            begin, end = begin + start_bytes, begin + stop_bytes
            shape = (stop - start, *shape[1:])
            wire = WireTensor(dtype, shape, begin, end)
        return StoredTensor(self.path, name, wire, self.identity)


@dataclass(frozen=True, slots=True)
class StoredTensor:
    path: str
    name: str
    wire: WireTensor
    identity: tuple


_CACHE_MAX_ENTRIES = 64
_CACHE_MAX_BYTES = 32 << 20
_cache = OrderedDict()
_lock = Lock()
_cached_bytes = 0


def _string_bytes(text):
    return sys.getsizeof(text, 0) or 80 + 4 * len(text)


def _layout_bytes(layout):
    # Allow for the layout, cache key and entry, mappings and file identity.
    size = 1024 + _string_bytes(layout.path)
    for name, tensor in layout.wire.tensors.items():
        # Include the mapping entry, descriptor and shape tuples, and the
        # offsets. Each axis adds a tuple slot and a potentially distinct int.
        size += 256 + 48 * len(tensor.shape) + _string_bytes(name) + _string_bytes(tensor.dtype)
    if layout.wire.metadata is not None:
        for key, value in layout.wire.metadata.items():
            size += 64 + _string_bytes(key) + _string_bytes(value)
    return size


def layout(path, *, limits=_DEFAULT_LIMITS):
    """Inspect a local shard, caching layouts by identity and estimated retained size."""
    global _cached_bytes
    path = os.fspath(Path(path).absolute())
    identity = file_identity(os.stat(path))
    key = (path, identity, limits)
    with _lock:
        cached = _cache.get(key)
        if cached is not None:
            _cache.move_to_end(key)
            return cached[0]
    try:
        with _load_archive(path, limits=limits) as archive:
            opened_identity = file_identity(os.fstat(archive._file.fileno()))
            result = TensorLayout(path, archive.wire, opened_identity)
    except ValueError as exc:
        raise UnsafeCheckpointError(f"{path}: {exc}") from exc
    if identity != result.identity:
        raise UnsafeCheckpointError("Source changed during header validation")
    weight = _layout_bytes(result)
    if weight > _CACHE_MAX_BYTES:
        return result
    with _lock:
        cached = _cache.get(key)
        if cached is not None:
            _cache.move_to_end(key)
            return cached[0]
        _cache[key] = (result, weight)
        _cached_bytes += weight
        while len(_cache) > _CACHE_MAX_ENTRIES or _cached_bytes > _CACHE_MAX_BYTES:
            _, (_, evicted_weight) = _cache.popitem(last=False)
            _cached_bytes -= evicted_weight
    return result
