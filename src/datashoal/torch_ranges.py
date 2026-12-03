# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors
# SPDX-License-Identifier: Apache-2.0
"""Optional PyTorch operations on validated, immutable local SafeTensors shards."""

from __future__ import annotations

import mmap
import os
import sys
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

import torch

from ._torch_tensors import _DTYPES, supports_dtype
from .safetensors import _DEFAULT_LIMITS, _extent
from .tensor_layout import UnsafeCheckpointError, file_identity, wire_layout as parse_safetensors


def map_file_window(fd, length, *, offset, access):
    options = {"trackfd": False} if os.name == "posix" and sys.version_info >= (3, 13) else {}
    return mmap.mmap(fd, length, offset=offset, access=access, **options)


__all__ = [
    "supports_dtype",
    "DEFAULT_WINDOW_BYTES",
    "CheckpointIndex",
    "TensorRef",
    "mapped_bytes",
    "SafetensorsHandle",
    "read_tensors",
    "safe_open",
]

# Upper bound on bytes mapped at once by one reader.
DEFAULT_WINDOW_BYTES = 256 * 1024 * 1024
_PAGE = mmap.ALLOCATIONGRANULARITY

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
    wire_dtype: str
    wire_shape: Tuple[int, ...]
    wire_begin: int
    wire_end: int
    identity: tuple
    limits: object = _DEFAULT_LIMITS

    def read(self, *, rows=None, device="cpu", limits=_DEFAULT_LIMITS):
        """Materialize this tensor, optionally slicing consecutive leading rows."""
        return read_one(self, device, rows=rows, limits=limits)

    @property
    def wire_bytes(self) -> int:
        """Payload length in the checkpoint, excluding its header."""
        return self.wire_end - self.wire_begin

    @property
    def is_floating(self) -> bool:
        return self.wire_dtype in _FLOATING

    @property
    def dtype(self) -> torch.dtype:
        dtype = _DTYPES.get(self.wire_dtype)
        if dtype is None:
            raise UnsafeCheckpointError(
                f"{self.path}: tensor {self.name!r} dtype {self.wire_dtype} has no torch dtype."
            )
        return dtype

    @property
    def shape(self) -> Tuple[int, ...]:
        per_element = 2 if self.wire_dtype == "F4" else 1
        if per_element == 1 or not self.wire_shape:
            return self.wire_shape
        if self.wire_shape[-1] % per_element:
            raise UnsafeCheckpointError(
                f"{self.path}: packed tensor {self.name!r} has odd last dim {self.wire_shape}."
            )
        return (*self.wire_shape[:-1], self.wire_shape[-1] // per_element)


class CheckpointIndex:
    """``source name -> TensorRef`` over validated safetensors shards (headers only)."""

    def __init__(self, files: Sequence[str], *, limits=_DEFAULT_LIMITS):
        if sys.byteorder != "little":
            raise RuntimeError("safetensors data is little-endian; big-endian hosts are not supported.")
        self.files = [files] if isinstance(files, (str, os.PathLike)) else list(files)
        self.refs: Dict[str, TensorRef] = {}
        for path in self.files:
            header = parse_safetensors(path, limits=limits)
            for name, (dtype, shape, begin, end) in header.wire_tensors.items():
                if name in self.refs:
                    raise UnsafeCheckpointError(
                        f"tensor {name!r} appears in both {self.refs[name].path} and {path}."
                    )
                self.refs[name] = TensorRef(name, path, dtype, shape, begin, end, header.identity, limits)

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


def _windows(
    refs: Sequence[TensorRef], window_bytes: int, max_gap: int
) -> Iterator[Tuple[str, int, int, List[TensorRef]]]:
    by_file: Dict[str, List[TensorRef]] = {}
    for ref in refs:
        by_file.setdefault(ref.path, []).append(ref)
    for path, members in by_file.items():
        members.sort(key=lambda ref: ref.wire_begin)
        current: List[TensorRef] = []
        start = end = 0
        for ref in members:
            if current and (ref.wire_begin - end <= max_gap) and (ref.wire_end - start <= window_bytes):
                current.append(ref)
                end = max(end, ref.wire_end)
                continue
            if current:
                yield path, start, end, current
            current, start, end = [ref], ref.wire_begin, ref.wire_end
        if current:
            yield path, start, end, current


def _materialize(view: torch.Tensor, device: torch.device, dtype: Optional[torch.dtype]) -> torch.Tensor:
    """Copy ``view`` (which aliases a mapping) to an owning tensor on ``device``."""

    return view.to(device=device, dtype=dtype or view.dtype, copy=True)


def _view(buffer, ref: TensorRef, offset: int) -> torch.Tensor:
    dtype = ref.dtype
    shape = ref.shape
    if ref.wire_bytes == 0:
        return torch.empty(shape, dtype=dtype)
    raw = torch.frombuffer(buffer, dtype=torch.uint8, count=ref.wire_bytes, offset=offset)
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


def _stream_large(fd: int, ref: TensorRef, device: torch.device, dtype, window_bytes: int) -> torch.Tensor:
    """Fill one oversized tensor chunk by chunk; never maps more than ``window_bytes``."""

    target = torch.empty(ref.wire_bytes, dtype=torch.uint8, device=device)
    position = ref.wire_begin
    while position < ref.wire_end:
        aligned = position - position % _PAGE
        stop = min(ref.wire_end, aligned + window_bytes)
        mapping = map_file_window(fd, stop - aligned, offset=aligned, access=mmap.ACCESS_COPY)
        try:
            _advise(mapping)
            chunk = torch.frombuffer(
                mapping, dtype=torch.uint8, count=stop - position, offset=position - aligned
            )
            target[position - ref.wire_begin : stop - ref.wire_begin].copy_(chunk)
            del chunk
        finally:
            del mapping
        position = stop
    value = target.view(ref.dtype).view(ref.shape)
    if dtype is not None and value.dtype != dtype:
        value = value.to(dtype)
    return value


DeviceFor = Callable[[TensorRef], Union[str, torch.device]]
DtypeFor = Callable[[TensorRef], Optional[torch.dtype]]
GroupFor = Callable[[TensorRef], str]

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


def read_tensors(
    refs: Iterable[TensorRef],
    *,
    device: Union[str, torch.device, DeviceFor] = "cpu",
    dtype: Union[None, torch.dtype, DtypeFor] = None,
    granularity: Union[str, GroupFor] = "module",
    zero_copy: bool = True,
    window_bytes: int = DEFAULT_WINDOW_BYTES,
    limits=_DEFAULT_LIMITS,
) -> Iterator[Tuple[TensorRef, torch.Tensor]]:
    """Yield ``(ref, tensor)`` for ``refs`` through targeted mappings.

    ``device`` / ``dtype`` may be per-tensor callables (``dtype=None`` keeps
    the stored dtype). With ``zero_copy`` a CPU tensor at its stored dtype is a
    view of a mapping covering only its group; every other tensor is an owning
    copy. Mapped windows are capped at ``window_bytes`` for copies; zero-copy
    windows cover adjacent tensors in a group up to the same bound.
    """

    if type(window_bytes) is not int or window_bytes < _PAGE:
        raise ValueError("window_bytes must cover at least one OS mapping page")
    device_for = device if callable(device) else (lambda _ref, _d=torch.device(device): _d)
    dtype_for = dtype if callable(dtype) else (lambda _ref, _t=dtype: _t)
    group_for = _group_key(granularity)

    groups: Dict[Tuple[str, str], List[TensorRef]] = {}
    for count, ref in enumerate(refs):
        if count >= limits.max_tensors:
            raise ValueError("Too many tensor references in one read")
        if not 0 <= ref.wire_begin <= ref.wire_end or _extent(ref.wire_dtype, ref.wire_shape, limits) != ref.wire_bytes:
            raise UnsafeCheckpointError("Invalid tensor range or shape")
        groups.setdefault((group_for(ref), ref.path), []).append(ref)

    for (_group, path), members in groups.items():
        members.sort(key=lambda ref: ref.wire_begin)
        mapped, copied = [], []
        for ref in members:
            target = torch.device(device_for(ref))
            cast = dtype_for(ref)
            keeps_view = (
                zero_copy
                and target.type == "cpu"
                and (cast is None or cast == ref.dtype)
                and ref.wire_begin % ref.dtype.itemsize == 0
                and ref.wire_bytes > 0
            )
            (mapped if keeps_view else copied).append((ref, target, cast))
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
        try:
            identity = file_identity(os.fstat(fd))
            if any(ref.identity != identity or ref.wire_end > identity[2] for ref in members):
                raise UnsafeCheckpointError(f"{path}: indexed shard changed before mapping")
            indexed = parse_safetensors(path, limits=limits)
            if indexed.identity != identity:
                raise UnsafeCheckpointError(f"{path}: shard was replaced")
            for ref in members:
                entry = indexed.wire_tensors.get(ref.name)
                if entry is None or entry[0] != ref.wire_dtype or not entry[2] <= ref.wire_begin <= ref.wire_end <= entry[3]:
                    raise UnsafeCheckpointError("Tensor range outside indexed payload")
            # Split distant tensors and bound every window; oversized tensors use streamed copies.
            placements = {ref: (target, cast) for ref, target, cast in mapped}
            for _, start, stop, batch in _windows([ref for ref, _, _ in mapped], window_bytes, 0):
                aligned = start - start % _PAGE
                if stop - aligned <= window_bytes:
                    try:
                        window = map_file_window(fd, stop - aligned, offset=aligned, access=mmap.ACCESS_COPY)
                    except OSError:
                        pass
                    else:
                        _advise(window)
                        for ref in batch:
                            yield ref, _view(window, ref, ref.wire_begin - aligned)
                        del window
                        continue
                copied.extend((ref, *placements[ref]) for ref in batch)
            # A shared window only pays off for zero-copy views. Device copies
            # gain nothing from it, and a second copy out of one MAP_PRIVATE
            # window can take a pathological driver path (aarch64 GB10 with
            # CUDA 13.4: ~0.25 s/MiB, versus ~2 ms from a fresh mapping of the
            # same bytes). Map each accelerator copy exactly once instead.
            for ref, _, cast in copied:
                budget = min(limits.max_materialized_bytes, ref.limits.max_materialized_bytes)
                if ref.wire_bytes > budget or (
                    cast is not None and torch.Size(ref.shape).numel() * cast.itemsize > budget
                ):
                    raise ValueError("Tensor copy exceeds max_materialized_bytes")
            accelerator_copies = any(target.type != "cpu" for _ref, target, _cast in copied)
            copy_chunks = (
                ((path, ref.wire_begin, ref.wire_end, [ref]) for ref, _target, _cast in copied)
                if accelerator_copies
                else _windows([ref for ref, _, _ in copied], window_bytes, 0)
            )
            wanted = {ref: (target, cast) for ref, target, cast in copied}
            for _path, start, end, chunk in copy_chunks:
                if end - (start - start % _PAGE) > window_bytes or end == start:
                    for ref in chunk:
                        target, cast = wanted[ref]
                        if ref.wire_bytes == 0:
                            empty = torch.empty(ref.shape, dtype=ref.dtype)
                            yield ref, _materialize(empty, target, cast)
                        else:
                            yield ref, _stream_large(fd, ref, target, cast, window_bytes)
                    continue
                aligned = start - start % _PAGE
                window = map_file_window(fd, end - aligned, offset=aligned, access=mmap.ACCESS_COPY)
                try:
                    _advise(window)
                    for ref in chunk:
                        target, cast = wanted[ref]
                        view = _view(window, ref, ref.wire_begin - aligned)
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


# ---------------------------------------------------------------------------
# Drop-in ``safe_open`` over targeted mappings.
# ---------------------------------------------------------------------------

# Tensors below this size are copied instead of mapped: a mapping per tiny
# tensor buys nothing and would only spend ``vm.max_map_count``.
SMALL_TENSOR_BYTES = 1 << 20


def read_one(
    ref: TensorRef, device="cpu", *, rows: Optional[Tuple[int, int]] = None, limits=_DEFAULT_LIMITS
) -> torch.Tensor:
    """One tensor (or a leading-dim row range of it) through its own targeted window."""

    if rows is not None:
        start, stop = rows
        shape = ref.shape
        if not shape or type(start) is not int or type(stop) is not int or not 0 <= start <= stop <= shape[0]:
            raise ValueError("Invalid leading-dimension tensor range")
        row_bytes = ref.wire_bytes // shape[0] if shape and shape[0] else 0
        logical_rows = stop - start
        if len(shape) == 1 and ref.wire_dtype == "F4":
            logical_rows *= 2
        ref = TensorRef(
            ref.name,
            ref.path,
            ref.wire_dtype,
            (logical_rows, *ref.wire_shape[1:]),
            ref.wire_begin + start * row_bytes,
            ref.wire_begin + stop * row_bytes,
            ref.identity,
            ref.limits,
        )
    zero_copy = ref.wire_bytes >= SMALL_TENSOR_BYTES
    try:
        for _ref, tensor in read_tensors(
            [ref], device=device, granularity="tensor", zero_copy=zero_copy, limits=limits
        ):
            return tensor
    except OSError:
        if not zero_copy:
            raise
        # e.g. vm.max_map_count exhausted: an owning copy needs no lasting map.
        for _ref, tensor in read_tensors(
            [ref], device=device, granularity="tensor", zero_copy=False, limits=limits
        ):
            return tensor
    raise AssertionError("unreachable")


class _SafetensorsSlice:
    """``safe_open(...).get_slice(name)`` equivalent."""

    def __init__(self, ref: TensorRef, device: torch.device):
        self._ref = ref
        self._device = device

    def get_shape(self) -> List[int]:
        return list(self._ref.wire_shape)

    def get_dtype(self) -> str:
        return self._ref.wire_dtype

    def __getitem__(self, index) -> torch.Tensor:
        leading = index[0] if isinstance(index, tuple) and index else index
        rest = index[1:] if isinstance(index, tuple) else ()
        shape = self._ref.shape
        if (
            shape
            and isinstance(leading, slice)
            and leading.step in (None, 1)
            and all(isinstance(part, slice) and part == slice(None) for part in rest)
        ):
            start, stop, _ = leading.indices(shape[0])
            stop = max(start, stop)
            return read_one(self._ref, self._device, rows=(start, stop))
        return read_one(self._ref, self._device)[index]


class SafetensorsHandle:
    """``safetensors.safe_open`` replacement: validated, targeted, lifetime-bound.

    Every ``get_tensor`` maps only that tensor's bytes; a CPU tensor >= 1 MiB is
    a zero-copy view whose mapping is released when the tensor is freed, smaller
    tensors and non-CPU reads are owning copies. Closing the handle releases
    nothing that is still in use, because nothing whole-file is held.
    """

    def __init__(self, path, framework: str = "pt", device="cpu"):
        if framework not in ("pt", "torch", "pytorch"):
            raise ValueError(f"weight_loader.safe_open supports framework='pt' only, got {framework!r}.")
        if isinstance(device, int) and not isinstance(device, bool):
            device = torch.device("cuda", device)
        self._device = torch.device(device)
        self._index = CheckpointIndex([os.fspath(path)])

        self._metadata = parse_safetensors(os.fspath(path)).wire_metadata

    def __enter__(self) -> "SafetensorsHandle":
        return self

    def __exit__(self, *exc) -> None:
        return None

    def keys(self) -> List[str]:
        return list(self._index.keys())

    def metadata(self) -> Optional[Dict[str, str]]:
        return None if self._metadata is None else dict(self._metadata)

    def get_tensor(self, name: str) -> torch.Tensor:
        return read_one(self._index[name], self._device)

    def get_slice(self, name: str) -> _SafetensorsSlice:
        return _SafetensorsSlice(self._index[name], self._device)


def safe_open(path, framework: str = "pt", device="cpu") -> SafetensorsHandle:
    """Drop-in for ``safetensors.safe_open`` that never maps a whole file."""

    return SafetensorsHandle(path, framework=framework, device=device)
