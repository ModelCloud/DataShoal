# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

"""Immutable SafeTensors byte layouts for sharding and indexed reads."""

import os
from collections import OrderedDict
from dataclasses import dataclass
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


_cache = OrderedDict()
_lock = Lock()
_cached_bytes = 0


def layout(path, *, limits=_DEFAULT_LIMITS):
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
            result = TensorLayout(path, archive.wire, opened_identity)
    except ValueError as exc:
        raise UnsafeCheckpointError(f"{path}: {exc}") from exc
    if identity != result.identity:
        raise UnsafeCheckpointError("Source changed during header validation")
    key = (path, identity, limits)
    with _lock:
        if key not in _cache and result.wire.data_start <= 16 << 20:
            _cache[key] = result
            _cached_bytes += result.wire.data_start
            while len(_cache) > 64 or _cached_bytes > 16 << 20:
                _cached_bytes -= _cache.popitem(last=False)[1].wire.data_start
    return result
