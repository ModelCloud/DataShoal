# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors
"""Read the dense tensor descriptors written by torch.save into a ZIP file.

The pickle bytes are a data format here. GLOBAL yields a symbolic name and
REDUCE is decoded by a closed grammar. No pickle loader, dynamic imports,
checkpoint-selected calls or user allowlists participate.
"""

from dataclasses import dataclass
import os
import stat
import zipfile
from pathlib import Path
from pickletools import genops
from ._jit import native
from .hub import _atomic, _file_identity
from .safetensors import TensorLimits, _BITS, _extent, _open_shard, encode_header


_STORAGE_DTYPES = {
    "torch BoolStorage": "BOOL",
    "torch ByteStorage": "U8",
    "torch CharStorage": "I8",
    "torch ShortStorage": "I16",
    "torch IntStorage": "I32",
    "torch LongStorage": "I64",
    "torch HalfStorage": "F16",
    "torch BFloat16Storage": "BF16",
    "torch FloatStorage": "F32",
    "torch DoubleStorage": "F64",
}
_ORDERED_DICT = "collections OrderedDict"
_REBUILD = "torch._utils _rebuild_tensor"
_REBUILD_V2 = "torch._utils _rebuild_tensor_v2"
_SYMBOLS = {*_STORAGE_DTYPES, _ORDERED_DICT, _REBUILD, _REBUILD_V2}
_INT_LIMIT = (1 << 63) - 1


class TensorArchiveError(ValueError):
    """The archive is malformed or outside the supported state-dict format."""


@dataclass(frozen=True, slots=True)
class Storage:
    key: str
    dtype: str
    count: int

    @property
    def itemsize(self):
        return _BITS[self.dtype] // 8

    @property
    def nbytes(self):
        return self.count * self.itemsize


@dataclass(frozen=True, slots=True)
class Tensor:
    storage: Storage
    offset: int
    shape: tuple[int, ...]
    nbytes: int


@dataclass(frozen=True, slots=True)
class Symbol:
    name: str

    def __post_init__(self):
        if self.name not in _SYMBOLS:
            raise TensorArchiveError("unsupported object in tensor metadata")


def _integer(value):
    return type(value) is int and 0 <= value <= _INT_LIMIT


def _storage(args):
    if type(args) is not tuple or len(args) != 5:
        raise TensorArchiveError("invalid storage descriptor")
    kind, symbol, key, location, count = args
    if (
        kind != "storage" or type(symbol) is not Symbol or symbol.name not in _STORAGE_DTYPES
        or type(key) is not str or len(key) > 32 or not key.isascii() or not key.isdecimal()
        or type(location) is not str or not _integer(count)
    ):
        raise TensorArchiveError("unsupported storage descriptor")
    return Storage(key, _STORAGE_DTYPES[symbol.name], count)


def _tensor(symbol, args, limits):
    if type(symbol) is not Symbol or type(args) is not tuple:
        raise TensorArchiveError("invalid tensor constructor")
    if symbol.name == _ORDERED_DICT and not args:
        return {}
    if symbol.name == _REBUILD and len(args) == 4:
        storage, offset, shape, strides = args
    elif symbol.name == _REBUILD_V2 and len(args) in (6, 7):
        storage, offset, shape, strides, requires_grad, hooks, *metadata = args
        if type(requires_grad) is not bool or type(hooks) is not dict or hooks or metadata not in ([], [None], [{}]):
            raise TensorArchiveError("unsupported tensor hooks or metadata")
    else:
        raise TensorArchiveError("unsupported tensor constructor")
    if (
        type(storage) is not Storage or not _integer(offset)
        or type(shape) is not tuple or type(strides) is not tuple
        or len(shape) != len(strides) or len(shape) > limits.max_rank
        or not all(_integer(value) for value in (*shape, *strides))
    ):
        raise TensorArchiveError("invalid tensor dimensions or strides")
    size = _extent(storage.dtype, shape, limits)
    if offset > storage.count or size > (storage.count - offset) * storage.itemsize:
        raise TensorArchiveError("tensor view exceeds its declared storage")
    if size:
        stride = 1
        for dimension, actual in zip(reversed(shape), reversed(strides)):
            if dimension > 1 and actual != stride:
                raise TensorArchiveError("only row-major dense tensors are supported")
            stride *= dimension
    return Tensor(storage, offset * storage.itemsize, shape, size)


def _set_items(target, items):
    if type(target) is not dict or len(items) % 2:
        raise TensorArchiveError("invalid tensor dictionary")
    for index in range(0, len(items), 2):
        key, value = items[index : index + 2]
        if type(key) is not str or key in target:
            raise TensorArchiveError("non-string or duplicate tensor dictionary key")
        target[key] = value


def _tensor_descriptors(data, limits):
    # A MARK starts an operand frame. Only the operations used by PyTorch's
    # protocol 2 through 5 dense state dictionaries are interpreted.
    frames = [[]]
    memo = {}
    if data[:1] != b"\x80":
        raise TensorArchiveError("missing tensor metadata protocol")
    operation_limit = min(2_000_000, 512 + (limits.max_rank + 80) * limits.max_tensors + 16 * limits.max_metadata_entries)
    for count, (op, arg, position) in enumerate(genops(data)):
        stack = frames[-1]
        if count >= operation_limit:
            raise TensorArchiveError("tensor metadata exceeds its operation budget")
        match op.name:
            case "PROTO":
                if position != 0 or arg not in (2, 3, 4, 5):
                    raise TensorArchiveError("unsupported tensor metadata protocol")
            case "FRAME":
                if arg > len(data) - position - 9:
                    raise TensorArchiveError("tensor metadata frame exceeds its bounds")
            case "GLOBAL":
                stack.append(Symbol(arg))
            case "STACK_GLOBAL":
                name = stack.pop()
                module = stack.pop()
                if type(name) is not str or type(module) is not str or len(name) > 64 or len(module) > 64:
                    raise TensorArchiveError("invalid symbolic tensor name")
                stack.append(Symbol(f"{module} {name}"))
            case "BINUNICODE" | "SHORT_BINUNICODE" | "BINUNICODE8" | "BININT" | "BININT1" | "BININT2" | "LONG1" | "LONG4":
                stack.append(arg)
            case "NONE" | "NEWTRUE" | "NEWFALSE":
                stack.append({"NONE": None, "NEWTRUE": True, "NEWFALSE": False}[op.name])
            case "MARK":
                if len(frames) >= limits.max_rank + 8:
                    raise TensorArchiveError("tensor metadata nesting exceeds its limit")
                frames.append([])
            case "EMPTY_DICT":
                stack.append({})
            case "EMPTY_TUPLE":
                stack.append(())
            case "TUPLE":
                frames.pop()
                frames[-1].append(tuple(stack))
            case "TUPLE1" | "TUPLE2" | "TUPLE3":
                count = int(op.name[-1])
                if len(stack) < count:
                    raise TensorArchiveError("incomplete tensor record")
                stack[-count:] = [tuple(stack[-count:])]
            case "BINPERSID":
                stack.append(_storage(stack.pop()))
            case "REDUCE":
                args = stack.pop()
                stack.append(_tensor(stack.pop(), args, limits))
            case "SETITEM":
                value = stack.pop()
                key = stack.pop()
                _set_items(stack[-1], [key, value])
            case "SETITEMS":
                frames.pop()
                _set_items(frames[-1][-1], stack)
            case "BINPUT" | "LONG_BINPUT" | "MEMOIZE":
                key = len(memo) if op.name == "MEMOIZE" else arg
                if key in memo:
                    raise TensorArchiveError("duplicate tensor metadata memo entry")
                memo[key] = stack[-1]
            case "BINGET" | "LONG_BINGET":
                stack.append(memo[arg])
            case "BUILD":
                # torch Module.state_dict attaches version metadata to its
                # OrderedDict. It never changes the tensors consumed here.
                state = stack.pop()
                if type(stack[-1]) is not dict or type(state) is not dict or state.keys() != {"_metadata"}:
                    raise TensorArchiveError("unsupported state-dict attributes")
            case "STOP":
                if (
                    len(frames) != 1 or len(stack) != 1 or position != len(data) - 1
                    or type(stack[0]) is not dict or not 0 < len(stack[0]) <= limits.max_tensors
                    or not all(name and name != "__metadata__" and type(tensor) is Tensor
                               for name, tensor in stack[0].items())
                ):
                    raise TensorArchiveError("expected a flat dictionary of dense tensors")
                return stack[0]
            case _:
                raise TensorArchiveError(f"unsupported tensor metadata opcode {op.name}")
    raise TensorArchiveError("incomplete tensor metadata")


def _open_zip(source, length, limits):
    # ZipFile reads the whole central directory at construction. Bound it first,
    # including ZIP64 directories used by large torch.save files. _EndRecData
    # only reads a fixed-size locator or the last 64 KiB of the input file.
    end = zipfile._EndRecData(source)
    if (
        end is None or end[zipfile._ECD_SIZE] > min(length, limits.max_header_bytes)
        or end[zipfile._ECD_ENTRIES_TOTAL] > limits.max_tensors + 8
    ):
        raise TensorArchiveError("invalid or oversized PyTorch ZIP directory")
    return zipfile.ZipFile(source)


def _archive_tensors(archive, length, limits):
    members = archive.infolist()
    entries = {entry.filename: entry for entry in members}
    offsets = {entry.header_offset for entry in members}
    if len(entries) != len(members) or len(offsets) != len(members) or len(members) > limits.max_tensors + 8:
        raise TensorArchiveError("duplicate, overlapping or excessive ZIP members")
    if any(
        entry.orig_filename != entry.filename or entry.compress_type != zipfile.ZIP_STORED
        or entry.flag_bits & ~0x808 or not 0 <= entry.header_offset < length
        or entry.compress_size != entry.file_size or entry.file_size > length - entry.header_offset
        for entry in members
    ):
        raise TensorArchiveError("invalid or unsupported PyTorch ZIP member")
    metadata_files = [
        name for name in entries if name.count("/") == 1 and name.endswith("/data.pkl")
    ]
    if len(metadata_files) != 1:
        raise TensorArchiveError("expected a PyTorch ZIP state dictionary")
    metadata_name, = metadata_files
    prefix = metadata_name.split("/")[0] + "/"
    fixed_members = {"data.pkl", "byteorder", "version", ".data/serialization_id", ".format_version", ".storage_alignment"}
    for name in entries:
        relative = name.removeprefix(prefix)
        if not name.startswith(prefix) or not (relative in fixed_members or relative.startswith("data/")):
            raise TensorArchiveError("unexpected members in the PyTorch ZIP")
    metadata = entries[metadata_name]
    if metadata.file_size > limits.max_header_bytes:
        raise TensorArchiveError("tensor metadata exceeds max_header_bytes")
    if prefix + "byteorder" in entries:
        order = entries[prefix + "byteorder"]
        if order.file_size != 6 or archive.read(order) != b"little":
            raise TensorArchiveError("only little-endian PyTorch archives are supported")
    tensors = _tensor_descriptors(archive.read(metadata), limits)
    storages = {}
    read_bytes = 0
    for tensor in tensors.values():
        storage = tensor.storage
        if storages.setdefault(storage.key, storage) != storage:
            raise TensorArchiveError("inconsistent declarations of one storage")
        entry = entries.get(prefix + "data/" + storage.key)
        if entry is None or entry.file_size != storage.nbytes:
            raise TensorArchiveError("tensor storage size does not match its declaration")
        read_bytes += entry.file_size
        if read_bytes > min(4 * length, 4 * limits.max_file_bytes):
            raise TensorArchiveError("storage aliases exceed the conversion read budget")
    return tensors, entries, prefix


def _copy_tensor(output, archive, entry, tensor, chunk_size):
    # Consume the whole entry so ZipExtFile verifies its CRC even for a view.
    offset = 0
    end = tensor.offset + tensor.nbytes
    with archive.open(entry) as data:
        if not entry.file_size:
            data.read(1)
        while offset < entry.file_size:
            chunk = data.read(min(chunk_size, entry.file_size - offset))
            if not chunk:
                raise TensorArchiveError("truncated tensor storage")
            stop = offset + len(chunk)
            left = max(tensor.offset, offset)
            right = min(end, stop)
            if left < right:
                output.write(memoryview(chunk)[left - offset : right - offset])
            offset = stop


def convert_pytorch_zip(src, dst, *, expected_keys, limits, durable):
    """Stream one ZIP state-dict shard into an atomically published SafeTensors file."""
    if not isinstance(limits, TensorLimits):
        raise TypeError("limits must be a TensorLimits instance")
    with _open_shard(src) as source:
        initial = os.fstat(source.fileno())
        if not stat.S_ISREG(initial.st_mode) or initial.st_size > limits.max_file_bytes:
            raise TensorArchiveError("expected a regular PyTorch ZIP within max_file_bytes")
        if Path(dst).exists() and os.path.samestat(initial, os.stat(dst)):
            raise TensorArchiveError("source and destination must be different files")
        if source.read(4) != b"PK\x03\x04":
            raise TensorArchiveError("expected a PyTorch ZIP state dictionary")
        module = native()
        try:
            with _open_zip(source, initial.st_size, limits) as archive:
                tensors, entries, prefix = _archive_tensors(archive, initial.st_size, limits)
                if expected_keys is not None and tensors.keys() != expected_keys:
                    raise TensorArchiveError("tensor names do not match the expected shard keys")
                ordered = sorted(
                    tensors.items(), key=lambda item: entries[prefix + "data/" + item[1].storage.key].header_offset
                )
                specs = ((name, tensor.storage.dtype, tensor.shape, tensor.nbytes) for name, tensor in ordered)
                header, _ = encode_header(specs, metadata={"format": "pt"}, limits=limits)
                module.wire_check_header(header, limits.max_tensors, limits.max_rank, limits.max_metadata_entries)
                with _atomic(Path(dst)) as output:
                    output.write(len(header).to_bytes(8, "little"))
                    output.write(header)
                    for _, tensor in ordered:
                        entry = entries[prefix + "data/" + tensor.storage.key]
                        _copy_tensor(output, archive, entry, tensor, min(8 << 20, limits.max_chunk_bytes))
                    if _file_identity(os.fstat(source.fileno())) != _file_identity(initial):
                        raise TensorArchiveError("source archive changed during conversion")
                    if durable:
                        output.flush()
                        os.fsync(output.fileno())
                return {name: tensor.nbytes for name, tensor in ordered}
        except TensorArchiveError:
            raise
        except (zipfile.BadZipFile, EOFError, IndexError, KeyError, OverflowError, RuntimeError, ValueError) as exc:
            raise TensorArchiveError("invalid PyTorch ZIP tensor metadata or storage") from exc
