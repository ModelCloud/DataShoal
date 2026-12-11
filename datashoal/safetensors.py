# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

"""Validated, local SafeTensors files with raw, little-endian payloads."""

import errno
import io
import json
import operator
import os
import stat
import sys
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, fields
from importlib.util import find_spec
from itertools import chain
from pathlib import Path
from threading import Lock
from types import MappingProxyType
from typing import NamedTuple

from ._jit import native, oracle
from .dataset import _Cursor
from .hub import _atomic

_MAX_HEADER = 100_000_000
_CHUNK = 8 << 20
_IO_CHUNK = 64 << 20
_BITS = {
    "F4": 4,
    "F6_E2M3": 6,
    "F6_E3M2": 6,
    "BOOL": 8,
    "U8": 8,
    "I8": 8,
    "F8_E4M3": 8,
    "F8_E5M2": 8,
    "F8_E4M3FNUZ": 8,
    "F8_E5M2FNUZ": 8,
    "F8_E8M0": 8,
    "F16": 16,
    "BF16": 16,
    "U16": 16,
    "I16": 16,
    "F32": 32,
    "U32": 32,
    "I32": 32,
    "F64": 64,
    "C64": 64,
    "U64": 64,
    "I64": 64,
}


@dataclass(frozen=True, slots=True)
class TensorLimits:
    """Per-archive resource budgets. Increase individual budgets for trusted workloads."""

    max_header_bytes: int = 16 << 20
    max_tensors: int = 65_536
    max_rank: int = 32
    max_metadata_entries: int = 4_096
    max_materialized_bytes: int = 1 << 30
    max_chunk_bytes: int = 64 << 20
    max_file_bytes: int = 1 << 40

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            ceiling = (1 << 63) - 1 if field.name == "max_file_bytes" else sys.maxsize
            if type(value) is not int or not 0 <= value <= ceiling:
                raise ValueError(f"Invalid SafeTensors limit {field.name}")
        if not 2 <= self.max_header_bytes <= _MAX_HEADER or not self.max_chunk_bytes:
            raise ValueError("Header budget must be 2 to 100,000,000 bytes and chunk budget must be positive")


_DEFAULT_LIMITS = TensorLimits()


@dataclass(frozen=True, slots=True)
class TensorData:
    """A dense row-major tensor as a wire dtype, shape, and contiguous little-endian buffer."""

    dtype: str
    shape: tuple[int, ...]
    data: object


class WireTensor(NamedTuple):
    """Immutable header descriptor with absolute file offsets."""

    dtype: str
    shape: tuple[int, ...]
    begin: int
    end: int

    @property
    def nbytes(self):
        return self.end - self.begin


@dataclass(frozen=True, slots=True)
class WireHeader:
    data_start: int
    tensors: MappingProxyType
    metadata: MappingProxyType | None

    @property
    def has_metadata(self):
        return self.metadata is not None

    def header(self):
        """Return a detached standard header with payload-relative offsets."""
        result = {"__metadata__": dict(self.metadata)} if self.has_metadata else {}
        for name, tensor in self.tensors.items():
            result[name] = dict(dtype=tensor.dtype, shape=list(tensor.shape),
                                data_offsets=[tensor.begin - self.data_start, tensor.end - self.data_start])
        return result


def _extent(dtype, shape, limits):
    if not isinstance(dtype, str) or dtype not in _BITS:
        raise ValueError("unknown dtype in SafeTensors descriptor")
    if (
        not isinstance(shape, (list, tuple))
        or len(shape) > limits.max_rank
        or any(type(d) is not int or not 0 <= d <= sys.maxsize for d in shape)
    ):
        raise ValueError("Invalid SafeTensors shape")
    if 0 in shape:
        return 0
    bits = _BITS[dtype]
    for dim in shape:
        bits *= dim
        if bits > sys.maxsize * 8:
            raise ValueError("SafeTensors shape exceeds addressable size")
    if bits % 8:
        raise ValueError("Packed tensor must end on a byte boundary")
    return bits // 8


def _object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate SafeTensors header key")
    return obj


def _integer(token):
    if len(token) > 19 or token[0] == "-":
        raise ValueError("Invalid SafeTensors integer")
    return int(token)


def _invalid_constant(token):
    raise ValueError("Unexpected non-integer JSON number")


def _metadata(data, limits):
    if (
        not isinstance(data, dict)
        or len(data) > limits.max_metadata_entries
        or any(not isinstance(k, str) or not isinstance(v, str) for k, v in data.items())
    ):
        raise ValueError("SafeTensors __metadata__ must map strings to strings")
    return data


def _preflight(raw, limits):
    # Check container sizes before json creates collections for untrusted wire data.
    native().wire_check_header(raw, limits.max_tensors, limits.max_rank, limits.max_metadata_entries)


@oracle("wire_check_header")
def _check_header(raw, max_tensors, max_rank, max_metadata_entries):
    """Python oracle for the native SafeTensors header container preflight."""
    # Match the native argument parser: exact bytes and C-sized integer limits.
    if not isinstance(raw, bytes):
        raise TypeError(f"wire_check_header() argument 1 must be bytes, not {type(raw).__name__}")
    max_tensors, max_rank, max_metadata_entries = map(
        operator.index, (max_tensors, max_rank, max_metadata_entries)
    )
    if any(not -sys.maxsize - 1 <= limit <= sys.maxsize for limit in (max_tensors, max_rank, max_metadata_entries)):
        raise OverflowError("Python int too large to convert to C ssize_t")
    if min(max_tensors, max_rank, max_metadata_entries) < 0:
        raise ValueError("Negative SafeTensors header limit")
    if len(raw) > _MAX_HEADER:
        raise ValueError("SafeTensors header exceeds 100 MB")
    stack = []
    quoted = escaped = wide_object = False
    for char in raw:
        if quoted:
            if escaped:
                escaped = False
            elif char == 92:
                escaped = True
            elif char == 34:
                quoted = False
        elif char == 34:
            quoted = True
        elif char in (123, 91):
            if len(stack) == 3 or (char == 91) != (len(stack) == 2):
                raise ValueError("Invalid SafeTensors header nesting")
            stack.append(0)
        elif char == 44:
            if not stack:
                raise ValueError("Invalid SafeTensors header separator")
            stack[-1] += 1
            depth = len(stack)
            if (
                depth == 1
                and stack[-1] > max_tensors
                or depth == 2
                and stack[-1] >= max(max_metadata_entries, 3)
                or depth == 3
                and stack[-1] >= max(max_rank, 2)
            ):
                raise ValueError("Excessive SafeTensors header container")
        elif char in (125, 93):
            if not stack or (char == 93) != (len(stack) == 3):
                raise ValueError("Invalid SafeTensors header structure")
            if len(stack) == 2 and stack[-1] >= 3:
                if wide_object:
                    raise ValueError("Excessive SafeTensors descriptor fields")
                wide_object = True
            stack.pop()
    if stack or quoted:
        raise ValueError("Incomplete SafeTensors header")


def _header(file, limits):
    if isinstance(file, io.BytesIO):
        size = file.seek(0, os.SEEK_END)
        file.seek(0)
    else:
        info = os.fstat(file.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("SafeTensors requires a regular local file")
        size = info.st_size
    if size > limits.max_file_bytes:
        raise ValueError("SafeTensors file exceeds max_file_bytes")
    prefix = file.read(8)
    length = int.from_bytes(prefix, "little")
    if len(prefix) != 8 or not 2 <= length <= min(size - 8, limits.max_header_bytes):
        raise ValueError("Invalid SafeTensors header length")
    raw = file.read(length)
    if len(raw) != length or not raw.startswith(b"{"):
        raise ValueError("Invalid SafeTensors JSON header")
    _preflight(raw, limits)
    try:
        text = raw.decode("utf-8")
        header, end = json.JSONDecoder(
            object_pairs_hook=_object,
            parse_int=_integer,
            parse_float=_invalid_constant,
            parse_constant=_invalid_constant,
        ).raw_decode(text)
        if text[end:].strip(" "):
            raise ValueError("Expected a single JSON object with space padding")
    except RecursionError as exc:
        raise ValueError("SafeTensors header is too deeply nested") from exc
    has_metadata = "__metadata__" in header
    metadata = _metadata(header.pop("__metadata__", {}), limits)
    if len(header) > limits.max_tensors:
        raise ValueError("SafeTensors tensor count exceeds max_tensors")
    # JSON escapes may encode unpaired UTF-16 surrogates that have no UTF-8 representation.
    if b"\\u" in raw:
        for key in header:
            key.encode("utf-8")
        for key, value in metadata.items():
            key.encode("utf-8")
            value.encode("utf-8")
    entries = {}
    spans = []
    for name, entry in header.items():
        if not isinstance(entry, dict) or entry.keys() != {"dtype", "shape", "data_offsets"}:
            raise ValueError("SafeTensors entry is not a tensor descriptor")
        dtype, shape, span = entry["dtype"], entry["shape"], entry["data_offsets"]
        nbytes = _extent(dtype, shape, limits)
        if not isinstance(span, list) or len(span) != 2 or any(type(v) is not int or v < 0 for v in span):
            raise ValueError("Invalid SafeTensors byte offsets")
        start, stop = span
        if stop - start != nbytes or stop > size - 8 - length:
            raise ValueError("SafeTensors tensor needs a matching in-file byte span")
        entries[name] = WireTensor(dtype, tuple(shape), 8 + length + start, 8 + length + stop)
        spans.append((start, stop))
    position = 0
    for start, stop in sorted(spans):
        if start != position:
            raise ValueError("SafeTensors tensor overlaps previous data or leaves unused bytes before it")
        position = stop
    if position != size - 8 - length:
        raise ValueError("SafeTensors has unused bytes after the final tensor")
    return WireHeader(8 + length, MappingProxyType(entries), MappingProxyType(metadata) if has_metadata else None)


def _fill_at(file, offset, dest, chunk, *, seek_lock=None):
    """Fill a bounded destination from an open file, including after short reads."""
    if hasattr(os, "preadv") and not isinstance(file, io.BytesIO):
        fd = file.fileno()
        pos = 0
        while pos < len(dest):
            count = os.preadv(fd, (dest[pos : pos + chunk],), offset + pos)
            if not count:
                raise ValueError("Truncated SafeTensors tensor")
            pos += count
        return
    with seek_lock if seek_lock is not None else nullcontext():
        file.seek(offset)
        pos = 0
        while pos < len(dest):
            if sys.implementation.name == "cpython":
                count = file.readinto(dest[pos : pos + chunk])
            else:
                # PyPy's readinto() rejects writable views created by cast().
                data = file.read(min(chunk, len(dest) - pos))
                count = len(data)
                dest[pos : pos + count] = data
            if not count:
                raise ValueError("Truncated SafeTensors tensor")
            pos += count


class _Archive:
    def __init__(self, file, limits):
        self._limits = limits
        self._wire = _header(file, limits)
        self._file = file
        self._state = Lock()
        self._seek = Lock()
        self._active = 0
        self._closed = False

    @property
    def wire(self):
        return self._wire

    @contextmanager
    def _lease(self):
        with self._state:
            if self._closed:
                raise ValueError("Closed SafeTensors archive")
            self._active += 1
        try:
            yield self._file
        finally:
            with self._state:
                self._active -= 1
                if self._closed and not self._active:
                    self._file.close()

    def close(self):
        with self._state:
            self._closed = True
            if not self._active:
                self._file.close()

    def _bytes(self, offset, size, mutable=False):
        with self._lease() as file:
            if isinstance(file, io.BytesIO):
                with self._seek:
                    file.seek(offset)
                    if not mutable:
                        return file.read(size)
                    result = bytearray(size)
                    file.readinto(result)
                    return result
            # Small byte reads already use CPython's single-allocation positional read.
            chunk = min(_IO_CHUNK, self._limits.max_chunk_bytes)
            if not mutable and size <= min(_CHUNK, chunk) and hasattr(os, "pread"):
                data = os.pread(file.fileno(), size, offset)
                if len(data) == size:
                    return data
                if not data:
                    raise ValueError("Truncated SafeTensors tensor")
                result = bytearray(size)
                result[:len(data)] = data
                self._fill(file, offset + len(data), memoryview(result)[len(data):])
                return bytes(result)
            module = native()
            # The native reader is POSIX-only; Windows reads through the file object below.
            if hasattr(module, "wire_read"):
                return module.wire_read(
                    file.fileno(),
                    offset,
                    size,
                    mutable,
                    chunk,
                    max(self._limits.max_materialized_bytes, self._limits.max_chunk_bytes),
                )
            if not mutable and size <= chunk:
                with self._seek:
                    file.seek(offset)
                    data = file.read(size)
                if len(data) == size:
                    return data
                # A short read can require additional calls on the same file.
                del data
            data = bytearray(size)
            self._fill(file, offset, memoryview(data))
            return data if mutable else bytes(data)

    def _fill(self, file, offset, dest):
        chunk = min(_IO_CHUNK, self._limits.max_chunk_bytes)
        _fill_at(file, offset, dest, chunk, seek_lock=self._seek)

    def read(self, name):
        """Return the selected tensor's owned, little-endian bytes."""
        size = self.wire.tensors[name].nbytes
        if size > self._limits.max_materialized_bytes:
            raise ValueError("Tensor exceeds max_materialized_bytes. Use chunks() or readinto().")
        return self._bytes(self.wire.tensors[name].begin, size)

    def readinto(self, name, buffer):
        """Fill an exactly sized, writable contiguous buffer and return its byte count."""
        with memoryview(buffer).cast("B") as dest:
            if dest.readonly or len(dest) != self.wire.tensors[name].nbytes:
                raise ValueError("Expected a writable buffer matching the tensor size")
            with self._lease() as file:
                self._fill(file, self.wire.tensors[name].begin, dest)
            return len(dest)

    def chunks(self, name, size=None):
        """Yield independent, owned byte chunks of a selected tensor."""
        if size is None:
            size = min(_CHUNK, self._limits.max_chunk_bytes)
        if type(size) is not int or not 1 <= size <= self._limits.max_chunk_bytes:
            raise ValueError("Chunk size must be positive and within max_chunk_bytes")
        start, length = self.wire.tensors[name].begin, self.wire.tensors[name].nbytes
        return _Cursor(self._bytes(start + pos, min(size, length - pos)) for pos in range(0, length, size))

    def __getattr__(self, name):
        if name == "torch" and find_spec("torch") is not None:
            return self._torch
        raise AttributeError(name)

    def __dir__(self):
        return sorted(set(super().__dir__()) | ({"torch"} if find_spec("torch") is not None else set()))

    def _torch(self, name, *, device="cpu"):
        """Materialize an independently writable PyTorch tensor on the requested device."""
        from ._torch_tensors import load_tensor

        return load_tensor(self, name, device)


def _open_shard(path):
    # Reject FIFOs via fstat without waiting for a writer during open.
    return open(
        path, "rb", buffering=0,
        opener=lambda name, flags: os.open(name, flags | getattr(os, "O_NONBLOCK", 0)),
    )


@contextmanager
def _load_archive(path, *, limits=_DEFAULT_LIMITS):
    """Open a local archive and validate its complete tensor index before exposing payloads."""
    if not isinstance(limits, TensorLimits):
        raise TypeError("limits must be a TensorLimits instance")
    # A FIFO can block during open, before fstat gets a chance to reject it.
    if isinstance(path, bytes):
        file = io.BytesIO(path)
    else:
        file = _open_shard(os.fspath(path))
    try:
        archive = _Archive(file, limits)
    except BaseException:
        file.close()
        raise
    try:
        yield archive
    finally:
        archive.close()


class _HeaderWriter:
    def __init__(self, limit):
        self.buffer = io.BytesIO()
        self.limit = limit

    def add(self, data):
        if len(data) > self.limit - self.buffer.tell():
            raise ValueError("SafeTensors header exceeds max_header_bytes")
        self.buffer.write(data)

    def string(self, text):
        if len(text) + 2 > self.limit - self.buffer.tell():
            raise ValueError("SafeTensors string exceeds max_header_bytes")
        self.add(b'"')
        for start in range(0, len(text), 16384):
            part = json.dumps(text[start : start + 16384], ensure_ascii=False)
            self.add(part[1:-1].encode("utf-8"))
        self.add(b'"')

    def finish(self):
        self.add(b"}")
        self.add(b" " * (-self.buffer.tell() % 8))
        return self.buffer.getvalue()


def encode_header(specs, *, metadata=None, limits=_DEFAULT_LIMITS):
    """Encode an ordered iterable of (name, wire dtype, shape, byte count) for streamed writers."""
    if not isinstance(limits, TensorLimits):
        raise TypeError("limits must be a TensorLimits instance")
    header = _HeaderWriter(min(limits.max_header_bytes, max(0, limits.max_file_bytes - 8)))
    header.add(b"{")
    comma = False
    if metadata is not None:
        _metadata(metadata, limits)
        header.add(b'"__metadata__":{')
        for i, (key, value) in enumerate(metadata.items()):
            if i:
                header.add(b",")
            header.string(key)
            header.add(b":")
            header.string(value)
        header.add(b"}")
        comma = True
    offset = 0
    seen = set()
    for name, dtype, shape, size in specs:
        if (
            len(seen) >= limits.max_tensors
            or not isinstance(name, str)
            or name in seen
            or name == "__metadata__"
        ):
            raise ValueError("Excessive, duplicate or reserved SafeTensors name")
        if type(size) is not int or size != _extent(dtype, shape, limits) or offset + size > limits.max_file_bytes:
            raise ValueError("Invalid SafeTensors payload size")
        seen.add(name)
        if comma:
            header.add(b",")
        comma = True
        header.string(name)
        header.add(b":")
        if len(shape) * 2 > header.limit - header.buffer.tell():
            raise ValueError("Tensor rank exceeds remaining header budget")
        entry = dict(dtype=dtype, shape=shape, data_offsets=[offset, offset + size])
        header.add(json.dumps(entry, separators=(",", ":")).encode("ascii"))
        offset += size
    encoded = header.finish()
    if 8 + len(encoded) + offset > limits.max_file_bytes:
        raise ValueError("SafeTensors archive exceeds max_file_bytes")
    return encoded, offset


def _writev_all(fd, chunks):
    """Write a bounded vector of buffer views, including after a short write."""
    while chunks:
        written = os.writev(fd, chunks)
        if written <= 0:
            raise OSError(errno.EIO, "Incomplete SafeTensors write")
        done = 0
        for part in chunks:
            if written < len(part):
                break
            written -= len(part)
            done += 1
        del chunks[:done]
        if written:
            chunks[0] = chunks[0][written:]


def _write_buffers(fd, buffers, chunk):
    """Combine small buffers in bounded writes without copying their contents."""
    pending = []
    room = chunk
    for buffer in buffers:
        part = memoryview(buffer)
        start = 0
        while start < len(part):
            size = min(room, len(part) - start)
            pending.append(part[start : start + size])
            start += size
            room -= size
            if not room or len(pending) == 16:
                _writev_all(fd, pending)
                room = chunk
    _writev_all(fd, pending)


def _save_archive(path, tensors, *, metadata=None, limits=_DEFAULT_LIMITS, durable=False):
    """Atomically write named TensorData buffers or PyTorch tensors to a local file."""
    from .tensor_layout import StoredTensor, file_identity, layout

    if path is not None:
        path = Path(path).absolute()
    if not isinstance(limits, TensorLimits):
        raise TypeError("limits must be a TensorLimits instance")
    if len(tensors) > limits.max_tensors:
        raise ValueError("SafeTensors tensor count exceeds max_tensors")
    # Validate stored ranges one source shard at a time. A layout too large for
    # the shared cache would otherwise be parsed again for every copied tensor.
    stored = {}
    for tensor in tensors.values():
        if isinstance(tensor, StoredTensor):
            stored.setdefault(tensor.path, []).append(tensor)
    for source_path, group in stored.items():
        indexed = layout(source_path, limits=limits)
        for tensor in group:
            entry = indexed.wire.tensors.get(tensor.name)
            if (
                indexed.identity != tensor.identity
                or entry is None
                or entry[0] != tensor.wire.dtype
                or not entry[2] <= tensor.wire.begin <= tensor.wire.end <= entry[3]
                or tensor.wire.end - tensor.wire.begin != _extent(tensor.wire.dtype, tensor.wire.shape, limits)
            ):
                raise ValueError("Invalid stored tensor range")
        del indexed
    del stored
    entries = []
    total = 0
    for name, tensor in tensors.items():
        if not isinstance(name, str) or name == "__metadata__":
            raise ValueError("Invalid or reserved SafeTensors tensor name")
        if isinstance(tensor, StoredTensor):
            dtype, shape, payload = tensor.wire.dtype, tensor.wire.shape, tensor
        elif isinstance(tensor, TensorData):
            dtype, shape = tensor.dtype, tensor.shape
            payload = memoryview(tensor.data).cast("B")
        else:
            # A PyTorch tensor cannot exist before torch is imported, so a raw
            # payload is rejected here without importing the framework.
            tensor_type = getattr(sys.modules.get("torch"), "Tensor", None)
            if not isinstance(tensor_type, type) or not isinstance(tensor, tensor_type):
                raise TypeError("Expected a TensorData buffer or a dense PyTorch tensor")
            from ._torch_tensors import describe_tensor

            dtype, shape = describe_tensor(tensor)
            payload = tensor
        size = _extent(dtype, shape, limits)
        if isinstance(payload, memoryview) and size != len(payload):
            raise ValueError("Tensor buffer size does not match dtype and shape")
        total += size
        if total > limits.max_file_bytes - 8:
            raise ValueError("SafeTensors payload exceeds max_file_bytes")
        entries.append((name, dtype, tuple(shape), payload, size))
    if all(isinstance(entry[3], StoredTensor) for entry in entries):
        entries.sort(key=lambda entry: (entry[3].path, entry[3].wire.begin))
    else:
        entries.sort(key=lambda entry: (-_BITS[entry[1]], entry[0]))
    encoded, total = encode_header(
        ((name, dtype, shape, size) for name, dtype, shape, _, size in entries),
        metadata=metadata,
        limits=limits,
    )
    if path is None and 8 + len(encoded) + total > limits.max_materialized_bytes:
        raise ValueError("Serialized archive exceeds max_materialized_bytes")
    length_prefix = len(encoded).to_bytes(8, "little")
    with io.BytesIO() if path is None else _atomic(path) as file, ExitStack() as sources:
        if path is not None and hasattr(os, "writev") and all(isinstance(entry[3], memoryview) for entry in entries):
            fd = file.fileno()
            buffers = chain((length_prefix, encoded), (entry[3] for entry in entries))
            _write_buffers(fd, buffers, min(_IO_CHUNK, limits.max_chunk_bytes))
            if durable:
                os.fsync(fd)
            return
        source = None
        scratch = None
        mapped = False
        if (
            path is not None
            and hasattr(os, "posix_fallocate")
            and any(not isinstance(payload, (memoryview, StoredTensor)) for _, _, _, payload, _ in entries)
        ):
            try:
                os.posix_fallocate(file.fileno(), 0, 8 + len(encoded) + total)
                mapped = True
            except OSError as exc:
                if exc.errno not in (errno.EOPNOTSUPP, errno.EINVAL, errno.ENOSYS):
                    raise
        file.write(length_prefix)
        file.write(encoded)
        for _, _, _, payload, size in entries:
            if isinstance(payload, StoredTensor):
                if source is None or source.name != payload.path:
                    sources.close()
                    source = sources.enter_context(_open_shard(payload.path))
                if file_identity(os.fstat(source.fileno())) != payload.identity:
                    raise ValueError("Source checkpoint changed before copying")
                if source.tell() != payload.wire.begin:
                    source.seek(payload.wire.begin)
                remaining = size
                capacity = min(remaining, _CHUNK, limits.max_chunk_bytes)
                if scratch is None or len(scratch) < capacity:
                    scratch = memoryview(bytearray(capacity))
                while remaining:
                    count = source.readinto(scratch[:remaining])
                    if not count:
                        raise ValueError("Truncated source tensor")
                    file.write(scratch[:count])
                    remaining -= count
            elif isinstance(payload, memoryview):
                for start in range(0, size, limits.max_chunk_bytes):
                    file.write(payload[start : start + limits.max_chunk_bytes])
            else:
                from ._torch_tensors import write_tensor

                if mapped:
                    file.flush()
                write_tensor(file, payload, size, limits, mapped=mapped)
        if durable:
            file.flush()
            os.fsync(file.fileno())
        if path is None:
            return file.getvalue()
