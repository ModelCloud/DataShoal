# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors
# SPDX-License-Identifier: Apache-2.0
"""Optional PyTorch operations on validated, immutable local SafeTensors shards."""

from __future__ import annotations

import mmap
import os
from pathlib import Path
import sys
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, Iterator, List, NamedTuple, Optional, Sequence, Tuple, Union

import torch

from ._jit import native
from ._torch_tensors import _DTYPES, supports_dtype
from .safetensors import _DEFAULT_LIMITS, _IO_CHUNK, WireTensor, _extent, _fill_at
from .tensor_layout import TensorLayout, UnsafeCheckpointError, file_identity, layout as parse_safetensors


def map_file_window(fd, length, *, offset, access):
    options = {"trackfd": False} if _UNTRACKED_MMAP else {}
    return mmap.mmap(fd, length, offset=offset, access=access, **options)


__all__ = [
    "supports_dtype",
    "DEFAULT_WINDOW_BYTES",
    "CheckpointIndex",
    "TensorRef",
    "mapped_bytes",
]

# Upper bound on bytes mapped at once by one reader.
DEFAULT_WINDOW_BYTES = 256 * 1024 * 1024
_PAGE = mmap.ALLOCATIONGRANULARITY
_UNTRACKED_MMAP = os.name == "posix" and sys.version_info >= (3, 13)

_FLOATING = frozenset(
    {
        "F16",
        "BF16",
        "F32",
        "F64",
        "F8_E5M2",
        "F8_E4M3",
        "F8_E8M0",
        "F8_E5M2FNUZ",
        "F8_E4M3FNUZ",
        "F4",
    }
)


@dataclass(frozen=True)
class TensorRef:
    """One tensor of a validated shard: where its bytes are and what they are."""

    name: str
    path: str
    wire: WireTensor
    identity: tuple
    limits: object = _DEFAULT_LIMITS
    # The validated layout this reference came from, reused while it matches the
    # opened shard so per-tensor reads do not parse the whole header again.
    layout: object = field(default=None, repr=False, compare=False)

    def load(self, *, rows=None, device="cpu", limits=None):
        """Materialize this tensor, optionally slicing consecutive leading rows."""
        return _load_one(self, device, rows=rows, limits=self.limits if limits is None else limits)

    @property
    def is_floating(self) -> bool:
        return self.wire.dtype in _FLOATING

    @property
    def dtype(self) -> torch.dtype:
        dtype = _DTYPES.get(self.wire.dtype)
        if dtype is None:
            raise UnsafeCheckpointError(
                f"{self.path}: tensor {self.name!r} dtype {self.wire.dtype} has no torch dtype."
            )
        return dtype

    @property
    def shape(self) -> Tuple[int, ...]:
        per_element = 2 if self.wire.dtype == "F4" else 1
        if per_element == 1 or not self.wire.shape:
            return self.wire.shape
        if self.wire.shape[-1] % per_element:
            raise UnsafeCheckpointError(
                f"{self.path}: packed tensor {self.name!r} has odd last dim {self.wire.shape}."
            )
        return (*self.wire.shape[:-1], self.wire.shape[-1] // per_element)


DeviceFor = Callable[[TensorRef], Union[str, torch.device]]
DtypeFor = Callable[[TensorRef], Optional[torch.dtype]]
GroupFor = Callable[[TensorRef], str]


class CheckpointIndex:
    """``source name -> TensorRef`` over validated safetensors shards (headers only)."""

    def __init__(self, files: Sequence[str], *, limits=_DEFAULT_LIMITS):
        if sys.byteorder != "little":
            raise RuntimeError("safetensors data is little-endian; big-endian hosts are not supported.")
        paths = [files] if isinstance(files, (str, os.PathLike)) else files
        self.files = [os.fspath(Path(path).absolute()) for path in paths]
        self.limits = limits
        self.refs: Dict[str, TensorRef] = {}
        for path in self.files:
            header = parse_safetensors(path, limits=limits)
            for name, wire in header.wire.tensors.items():
                if name in self.refs:
                    raise UnsafeCheckpointError(
                        f"tensor {name!r} appears in both {self.refs[name].path} and {path}."
                    )
                self.refs[name] = TensorRef(name, path, wire, header.identity, limits, header)

    def __contains__(self, name: str) -> bool:
        return name in self.refs

    def __getitem__(self, name: str) -> TensorRef:
        return self.refs[name]

    def __iter__(self):
        return iter(self.refs)

    def __len__(self) -> int:
        return len(self.refs)

    def keys(self):
        return self.refs.keys()

    def load(
        self,
        names: Optional[Iterable[str]] = None,
        *,
        device: Union[str, torch.device, DeviceFor] = "cpu",
        dtype: Union[None, torch.dtype, DtypeFor] = None,
        granularity: Union[str, GroupFor] = "module",
        zero_copy: bool = True,
        window_bytes: int = DEFAULT_WINDOW_BYTES,
        limits=None,
    ) -> Iterator[Tuple[TensorRef, torch.Tensor]]:
        """Yield ``(ref, tensor)`` for ``names`` (default: every tensor) through targeted mappings.

        ``limits=None`` uses the budgets this index was built with. Each shard
        has its own ``max_tensors`` budget for its header and selected references.
        Repeated selections count toward that shard's budget.

        ``device`` / ``dtype`` may be per-tensor callables (``dtype=None`` keeps
        the stored dtype). With ``zero_copy`` a CPU tensor at its stored dtype is a
        view of a mapping covering only its group; every other tensor is an owning
        copy. Windows cover adjacent tensors in a group up to ``window_bytes``.
        POSIX tensor views do not retain file descriptors. If descriptor-free
        mapping is unavailable on POSIX or a mapping fails, DataShoal returns
        owning copies subject to the materialization budget.
        """
        limits = self.limits if limits is None else limits
        selected = self.refs.values() if names is None else (self.refs[name] for name in names)
        counts_by_shard = {}
        refs = []
        for ref in selected:
            count = counts_by_shard.get(ref.path, 0)
            if count >= limits.max_tensors:
                raise ValueError(f"{ref.path}: selected tensor count exceeds max_tensors")
            counts_by_shard[ref.path] = count + 1
            refs.append(ref)
        return _load_refs(
            refs, device=device, dtype=dtype, granularity=granularity, zero_copy=zero_copy,
            window_bytes=window_bytes, limits=limits,
        )


class _Placement(NamedTuple):
    ref: TensorRef
    device: torch.device
    dtype: Optional[torch.dtype]


def _windows(
    placements: Sequence[_Placement], window_bytes: int, max_gap: int
) -> Iterator[Tuple[str, int, int, List[_Placement]]]:
    by_file: Dict[str, List[_Placement]] = {}
    for placement in placements:
        by_file.setdefault(placement.ref.path, []).append(placement)
    for path, members in by_file.items():
        members.sort(key=lambda placement: placement.ref.wire.begin)
        current: List[_Placement] = []
        start = end = 0
        for placement in members:
            wire = placement.ref.wire
            if current and (wire.begin - end <= max_gap) and (wire.end - start <= window_bytes):
                current.append(placement)
                end = max(end, wire.end)
                continue
            if current:
                yield path, start, end, current
            current, start, end = [placement], wire.begin, wire.end
        if current:
            yield path, start, end, current


def _materialize(view: torch.Tensor, device: torch.device, dtype: Optional[torch.dtype]) -> torch.Tensor:
    """Copy ``view`` (which aliases a mapping) to an owning tensor on ``device``."""

    return view.to(device=device, dtype=dtype or view.dtype, copy=True)


def _view(buffer, ref: TensorRef, offset: int) -> torch.Tensor:
    dtype = ref.dtype
    shape = ref.shape
    if ref.wire.nbytes == 0:
        return torch.empty(shape, dtype=dtype)
    raw = torch.frombuffer(buffer, dtype=torch.uint8, count=ref.wire.nbytes, offset=offset)
    itemsize = torch.empty((), dtype=dtype).element_size()
    if offset % itemsize:
        # safetensors does not align tensors to their element size; realign.
        raw = raw.clone()
    return raw.view(dtype).view(shape)


def _advise(mapping) -> None:
    advise = getattr(mapping, "madvise", None)
    flag = getattr(mmap, "MADV_SEQUENTIAL", None)
    if advise is not None and flag is not None:
        try:
            advise(flag)
        except OSError:
            # Read-ahead advice is only a hint: a kernel or filesystem that
            # rejects it still serves the mapping correctly, just without it.
            return


def _map_window(fd, length, *, offset, retain):
    if retain and os.name == "posix" and not _UNTRACKED_MMAP:
        # Older POSIX mmap objects pin one descriptor apiece; the native
        # exporter does not. Without it, use the owning path instead.
        map_private = getattr(native(), "wire_map_private", None)
        return map_private(fd, offset, length) if map_private is not None else None
    mapping = map_file_window(fd, length, offset=offset, access=mmap.ACCESS_COPY)
    _advise(mapping)
    return mapping


def _window_reader(fd, chunk_bytes):
    """Read windows from one validated descriptor, switching to reads after mmap fails."""
    can_map = True

    def read(start, stop, *, allow_read=False):
        nonlocal can_map
        if can_map:
            aligned = start - start % _PAGE
            try:
                mapping = _map_window(fd, stop - aligned, offset=aligned, retain=not allow_read)
            except OSError:
                can_map = False
            else:
                if mapping is not None:
                    return mapping, aligned
        if allow_read:
            buffer = bytearray(stop - start)
            with os.fdopen(fd, "rb", buffering=0, closefd=False) as file:
                _fill_at(file, start, memoryview(buffer), chunk_bytes)
            return buffer, start
        return None

    return read


def _stream_large(read_window, ref: TensorRef, device: torch.device, dtype, window_bytes: int) -> torch.Tensor:
    """Fill one oversized tensor in windows of at most ``window_bytes``."""

    target = torch.empty(ref.wire.nbytes, dtype=torch.uint8, device=device)
    position = ref.wire.begin
    while position < ref.wire.end:
        aligned = position - position % _PAGE
        stop = min(ref.wire.end, aligned + window_bytes)
        buffer, start = read_window(position, stop, allow_read=True)
        try:
            chunk = torch.frombuffer(
                buffer, dtype=torch.uint8, count=stop - position, offset=position - start
            )
            target[position - ref.wire.begin : stop - ref.wire.begin].copy_(chunk)
            del chunk
        finally:
            del buffer
        position = stop
    value = target.view(ref.dtype).view(ref.shape)
    if dtype is not None and value.dtype != dtype:
        value = value.to(dtype)
    return value



_GRANULARITY = {
    "tensor": lambda ref: ref.name,
    "module": lambda ref: ref.name.rpartition(".")[0],
}


def _group_key(granularity) -> GroupFor:
    if callable(granularity):
        return granularity
    try:
        return _GRANULARITY[granularity]
    except KeyError:
        raise ValueError(
            f"granularity must be 'tensor', 'module' or a callable, got {granularity!r}."
        ) from None


def _load_refs(
    refs: Iterable[TensorRef],
    *,
    device: Union[str, torch.device, DeviceFor] = "cpu",
    dtype: Union[None, torch.dtype, DtypeFor] = None,
    granularity: Union[str, GroupFor] = "module",
    zero_copy: bool = True,
    window_bytes: int = DEFAULT_WINDOW_BYTES,
    limits=_DEFAULT_LIMITS,
) -> Iterator[Tuple[TensorRef, torch.Tensor]]:
    """Implement :meth:`CheckpointIndex.load` for already selected refs."""

    if type(window_bytes) is not int or window_bytes < _PAGE:
        raise ValueError("window_bytes must cover at least one OS mapping page")
    device_for = device if callable(device) else (lambda _ref, _d=torch.device(device): _d)
    dtype_for = dtype if callable(dtype) else (lambda _ref, _t=dtype: _t)
    group_for = _group_key(granularity)

    groups: Dict[Tuple[str, str], List[TensorRef]] = {}
    layouts = {}
    for ref in refs:
        if not 0 <= ref.wire.begin <= ref.wire.end or _extent(ref.wire.dtype, ref.wire.shape, limits) != ref.wire.nbytes:
            raise UnsafeCheckpointError("Invalid tensor range or shape")
        groups.setdefault((group_for(ref), ref.path), []).append(ref)
        # A layout validated under these limits stands in for a fresh header read;
        # the opened descriptor's identity is still checked against it below.
        if (
            isinstance(ref.layout, TensorLayout)
            and ref.layout.path == ref.path
            and ref.layout.identity == ref.identity
            and ref.limits == limits
        ):
            layouts.setdefault(ref.path, ref.layout)

    groups_by_shard = Counter(path for _group, path in groups)
    for (_group, path), members in groups.items():
        members.sort(key=lambda ref: ref.wire.begin)
        mapped, copied = [], []
        for ref in members:
            target = torch.device(device_for(ref))
            cast = dtype_for(ref)
            keeps_view = (
                zero_copy
                and target.type == "cpu"
                and (cast is None or cast == ref.dtype)
                and ref.wire.begin % ref.dtype.itemsize == 0
                and ref.wire.nbytes > 0
            )
            (mapped if keeps_view else copied).append(_Placement(ref, target, cast))
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
        try:
            identity = file_identity(os.fstat(fd))
            if any(ref.identity != identity or ref.wire.end > identity[2] for ref in members):
                raise UnsafeCheckpointError(f"{path}: indexed shard changed before mapping")
            indexed = layouts.get(path)
            if indexed is None:
                indexed = parse_safetensors(path, limits=limits)
                layouts[path] = indexed
            groups_by_shard[path] -= 1
            if not groups_by_shard[path]:
                del layouts[path]
            if indexed.identity != identity:
                raise UnsafeCheckpointError(f"{path}: shard was replaced")
            for ref in members:
                entry = indexed.wire.tensors.get(ref.name)
                if entry is None or entry[0] != ref.wire.dtype or not entry[2] <= ref.wire.begin <= ref.wire.end <= entry[3]:
                    raise UnsafeCheckpointError("Tensor range outside indexed payload")
            chunk_bytes = min(_IO_CHUNK, limits.max_chunk_bytes, min(ref.limits.max_chunk_bytes for ref in members))
            read_window = _window_reader(fd, chunk_bytes)
            # Split distant tensors and bound every window; oversized tensors use streamed copies.
            for _, start, stop, batch in _windows(mapped, window_bytes, 0):
                aligned = start - start % _PAGE
                if stop - aligned <= window_bytes:
                    result = read_window(start, stop)
                    if result is not None:
                        window, aligned = result
                        del result
                        for ref, _, _ in batch:
                            yield ref, _view(window, ref, ref.wire.begin - aligned)
                        del window
                        continue
                copied.extend(batch)
            # A shared window only pays off for zero-copy views. Device copies
            # gain nothing from it, and a second copy out of one MAP_PRIVATE
            # window can take a pathological driver path (aarch64 GB10 with
            # CUDA 13.4: ~0.25 s/MiB, versus ~2 ms from a fresh mapping of the
            # same bytes). Map each accelerator copy exactly once instead.
            for ref, target, cast in copied:
                if target.type == "meta":
                    continue
                budget = min(limits.max_materialized_bytes, ref.limits.max_materialized_bytes)
                if ref.wire.nbytes > budget or (
                    cast is not None and torch.Size(ref.shape).numel() * cast.itemsize > budget
                ):
                    raise ValueError("Tensor copy exceeds max_materialized_bytes")
            accelerator_copies = any(target.type != "cpu" for _ref, target, _cast in copied)
            copy_chunks = (
                ((path, placement.ref.wire.begin, placement.ref.wire.end, [placement]) for placement in copied)
                if accelerator_copies
                else _windows(copied, window_bytes, 0)
            )
            for _path, start, end, chunk in copy_chunks:
                ref, target, cast = chunk[0]
                if target.type == "meta":
                    yield ref, torch.empty(ref.shape, dtype=cast or ref.dtype, device=target)
                    continue
                if end - (start - start % _PAGE) > window_bytes or end == start:
                    for ref, target, cast in chunk:
                        if ref.wire.nbytes == 0:
                            empty = torch.empty(ref.shape, dtype=ref.dtype)
                            yield ref, _materialize(empty, target, cast)
                        else:
                            yield ref, _stream_large(read_window, ref, target, cast, window_bytes)
                    continue
                window, aligned = read_window(start, end, allow_read=True)
                try:
                    for ref, target, cast in chunk:
                        view = _view(window, ref, ref.wire.begin - aligned)
                        value = _materialize(view, target, cast)
                        del view
                        yield ref, value
                finally:
                    # Copies never alias the window, so it can go right away.
                    del window
        finally:
            os.close(fd)


def mapped_bytes(path: str) -> int:
    """Bytes of ``path`` currently mapped into this process (Linux ``/proc/self/maps``)."""

    real = os.path.realpath(path)
    total = 0
    try:
        with open("/proc/self/maps", encoding="utf-8") as handle:
            for line in handle:
                parts = line.split(None, 5)
                if len(parts) == 6 and parts[5].strip() == real:
                    low, high = (int(value, 16) for value in parts[0].split("-"))
                    total += high - low
    except OSError:
        return -1
    return total


# Tensors below this size are copied instead of mapped: a mapping per tiny
# tensor buys nothing and would only spend ``vm.max_map_count``.
SMALL_TENSOR_BYTES = 1 << 20


def _load_one(
    ref: TensorRef, device="cpu", *, rows: Optional[Tuple[int, int]] = None, limits=_DEFAULT_LIMITS
) -> torch.Tensor:
    """One tensor (or a leading-dim row range of it) through its own targeted window."""

    if rows is not None:
        start, stop = rows
        shape = ref.shape
        if not shape or type(start) is not int or type(stop) is not int or not 0 <= start <= stop <= shape[0]:
            raise ValueError("Invalid leading-dimension tensor range")
        row_bytes = ref.wire.nbytes // shape[0] if shape and shape[0] else 0
        logical_rows = stop - start
        if len(shape) == 1 and ref.wire.dtype == "F4":
            logical_rows *= 2
        ref = TensorRef(
            ref.name,
            ref.path,
            WireTensor(ref.wire.dtype, (logical_rows, *ref.wire.shape[1:]),
                       ref.wire.begin + start * row_bytes, ref.wire.begin + stop * row_bytes),
            ref.identity,
            ref.limits,
            ref.layout,
        )
    zero_copy = ref.wire.nbytes >= SMALL_TENSOR_BYTES
    window_bytes = DEFAULT_WINDOW_BYTES
    if zero_copy and torch.device(device).type == "cpu":
        # The window bounds how many adjacent tensors share one mapping. A
        # single CPU view needs exactly its own pages; a smaller window would
        # turn it into a streamed, budgeted copy.
        window_bytes = max(window_bytes, ref.wire.end - (ref.wire.begin - ref.wire.begin % _PAGE))
    for _ref, tensor in _load_refs(
        [ref], device=device, granularity="tensor", zero_copy=zero_copy, window_bytes=window_bytes,
        limits=limits,
    ):
        return tensor
    raise AssertionError("unreachable")
