# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

"""Parquet page codecs.

Runtime calls go to the required native extension. The pure-Python bodies stay as
reference oracles for differential tests (see ``datashoal._jit.oracles``).
"""

import io
import operator
import struct

from ._compact import Truncated, exact, fields, uint32, varint
from ._jit import native_call, oracle

# The native page decoders' argument limits; the oracles enforce the same ones.
_MAX_VALUES = 1 << 24
_MAX_SNAPPY_BYTES = 256 << 20
_MAX_LEVEL = (1 << 31) - 1


def _bytes(data):
    if not isinstance(data, bytes):
        raise TypeError(f"argument must be bytes, not {type(data).__name__}")
    return data


def _tuples(*values):
    for value in values:
        if not isinstance(value, tuple):
            raise TypeError(f"argument must be tuple, not {type(value).__name__}")


def _value_count(count, label):
    if not 0 <= count <= _MAX_VALUES:
        raise ValueError(f"Invalid {label} count")
    return count


def _level(value, limit, label):
    """Convert a level like the native PyLong_AsLong: integers only, within [0, limit]."""
    value = operator.index(value)
    if not 0 <= value <= limit:
        raise ValueError(f"Invalid {label} level")
    return value


def byte_arrays(data, count, text):
    if not 0 <= count <= len(_bytes(data)) // 4:
        raise ValueError("Invalid byte-array count")
    stream = io.BytesIO(data)
    result = []
    for _ in range(count):
        size = int.from_bytes(exact(stream, 4), "little")
        value = exact(stream, size)
        result.append(value.decode() if text else value)
    if stream.read(1):
        raise ValueError("Trailing byte-array payload")
    return result


def pack_arrays(values, text):
    out = bytearray()
    for value in values:
        if not isinstance(value, str if text else bytes):
            raise TypeError("Invalid Parquet byte-array value")
        data = value.encode() if text else value
        out.extend(struct.pack("<I", len(data)))
        out.extend(data)
    return bytes(out)


def pack_bools(values):
    _tuples(values)
    if len(values) > _MAX_VALUES:
        raise ValueError("Oversized Parquet run")
    if any(type(v) is not bool for v in values):
        raise TypeError("Expected booleans")
    return bytes(
        sum(v << i for i, v in enumerate(values[start : start + 8]))
        for start in range(0, len(values), 8)
    )


def unpack_bools(data, count):
    _bytes(data)
    if not 0 <= count <= _MAX_VALUES or len(data) != (count + 7) // 8:
        raise ValueError("Invalid PLAIN boolean page")
    return [bool(data[i // 8] & (1 << (i % 8))) for i in range(count)]


def unpack_bits(data, width, count):
    _bytes(data)
    if not 0 <= width <= 32 or not 0 <= count <= _MAX_VALUES or (width * count + 7) // 8 > len(data):
        raise ValueError("Invalid packed values")
    out = []
    bits = accumulator = pos = 0
    mask = (1 << width) - 1
    for _ in range(count):
        while bits < width:
            accumulator |= data[pos] << bits
            pos += 1
            bits += 8
        out.append(accumulator & mask)
        accumulator >>= width
        bits -= width
    return out


def snappy(data, size):
    # Every Snappy tag expands at most 64 times, so a page needs size / 64 input bytes.
    if not 0 <= size <= _MAX_SNAPPY_BYTES or not _bytes(data) or (size + 63) // 64 > len(data):
        raise ValueError("Invalid Snappy size")
    src = io.BytesIO(data)
    if uint32(src) != size:
        raise ValueError("Invalid Snappy size")
    out = bytearray()
    while tag := src.read(1):
        n, kind = divmod(tag[0], 4)
        if kind == 0:
            if n >= 60:
                n = int.from_bytes(exact(src, n - 59), "little")
            n += 1
            if n > size - len(out):
                raise ValueError("Oversized Snappy literal")
            out.extend(exact(src, n))
        else:
            if kind == 1:
                distance = ((n & 56) << 5) + exact(src, 1)[0]
                n = (n & 7) + 4
            else:
                distance = int.from_bytes(exact(src, 2 if kind == 2 else 4), "little")
                n += 1
            if not 0 < distance <= len(out) or n > size - len(out):
                raise ValueError("Invalid Snappy copy")
            pattern = out[len(out) - distance : len(out) - distance + min(n, distance)]
            out.extend((pattern * ((n + len(pattern) - 1) // len(pattern)))[:n])
    if len(out) != size:
        raise ValueError("Truncated Snappy block")
    return bytes(out)


def hybrid(data, width, count):
    if not 0 <= width <= 32:
        raise ValueError("Invalid Parquet bit width")
    stream = io.BytesIO(data)
    out = []
    while len(out) < count:
        header = uint32(stream)
        n = header >> 1
        if not n:
            raise ValueError("Empty Parquet run")
        remaining = count - len(out)
        if header & 1:
            size = n * width
            if n * 8 > 0x7fffffff or size > len(data) - stream.tell():
                raise ValueError("Oversized Parquet packed run")
            # Writers such as DuckDB leave stale bits in the padding after the
            # last logical value; only its length is part of the format.
            raw = exact(stream, size)
            out.extend(unpack_bits(raw, width, min(n * 8, remaining)))
        else:
            if n > remaining:
                raise ValueError("Oversized Parquet RLE run")
            value = int.from_bytes(exact(stream, (width + 7) // 8), "little")
            if value >= 1 << width:
                raise ValueError("Invalid Parquet RLE value")
            out.extend([value] * n)
    if stream.read(1):
        raise ValueError("Trailing Parquet run")
    return out


def encode_levels(values, width):
    # A single padded packed run is efficient for mixed null/list levels.
    if not 1 <= width <= 32:
        raise ValueError("Invalid Parquet bit width")
    values = tuple(values)
    if len(values) > 1 << 24:
        raise ValueError("Oversized Parquet run")
    for value in values:
        if not isinstance(value, int):
            raise TypeError("Parquet levels must be integers")
        if not 0 <= value < 1 << width:
            raise ValueError("Invalid level value")
    groups = (len(values) + 7) // 8
    out = bytearray(groups * width)
    bits = acc = offset = 0
    for value in values:
        acc |= value << bits
        bits += width
        while bits >= 8:
            out[offset] = acc & 255
            offset += 1
            acc >>= 8
            bits -= 8
    if bits:
        out[offset] = acc
    return varint(groups * 2 + 1) + out


def expand_nulls(defs, values):
    _bytes(defs)
    _tuples(values)
    if len(defs) > _MAX_VALUES or defs.count(1) != len(values) or defs.count(0) + len(values) != len(defs):
        raise ValueError("Invalid optional column")
    present = iter(values)
    return tuple(next(present) if level else None for level in defs)


def records(names, columns, start, count):
    _tuples(names, columns)
    if start < 0 or not 0 <= count <= _MAX_VALUES or len(names) != len(columns):
        raise ValueError("Invalid column slice")
    if any(type(column) is not tuple or start > len(column) or count > len(column) - start for column in columns):
        raise ValueError("Invalid column length")
    return [{name: column[i] for name, column in zip(names, columns)} for i in range(start, start+count)]


@oracle("compact_fields")
def compact_fields(raw):
    """Decode a compact struct from bytes; report truncation as EOFError like the native reader."""
    stream = io.BytesIO(raw)
    try:
        return fields(stream), stream.tell()
    except Truncated as exc:
        raise EOFError("Incomplete compact value") from exc


@oracle("binary_levels")
def binary_levels(data, count):
    _bytes(data)
    _value_count(count, "repetition level")
    levels = hybrid(data, 1, count)
    if max(levels, default=0) > 1:
        raise ValueError("Invalid Parquet level")
    return levels


@oracle("dictionary_values")
def dictionary_values(payload, dictionary, present):
    _bytes(payload)
    _tuples(dictionary)
    _value_count(present, "dictionary value")
    if not payload:
        raise ValueError("Missing Parquet dictionary bit width")
    indices = hybrid(payload[1:], payload[0], present)
    if max(indices, default=-1) >= len(dictionary):
        raise ValueError("Invalid Parquet dictionary index")
    return map(dictionary.__getitem__, indices)


@oracle("snappy_region")
def snappy_region(region, start, length, size):
    # Native decodes only read-only exporters such as a read-only mmap, never a memoryview.
    with memoryview(region) as view:
        if (
            not view.readonly
            or isinstance(region, memoryview)
            or start < 0
            or length <= 0
            or start > view.nbytes
            or length > view.nbytes - start
        ):
            raise ValueError("Invalid read-only Snappy region")
        with view.cast("B") as raw:
            data = bytes(raw[start : start + length])
    return snappy.oracle(data, size)


@oracle("split_list")
def split_list(values, reps, defs, depth):
    _tuples(values, reps, defs)
    if not -(1 << 31) <= operator.index(depth) < 1 << 31:
        raise OverflowError("depth does not fit a C int")
    if not 0 <= depth < _MAX_LEVEL or len(reps) != len(values) or len(defs) != len(values):
        raise ValueError("Invalid LIST levels")
    items, repetitions, definitions = [], [], []
    for value, rep, level in zip(values, reps, defs):
        # Each element adds up to two definition levels, so leave room for them.
        number = _level(level, _MAX_LEVEL - 2, "definition")
        if value is not None and not isinstance(value, (list, tuple)):
            raise TypeError("Expected a list")
        if value:
            for index, item in enumerate(value):
                items.append(item)
                repetitions.append(depth + 1 if index else rep)
                definitions.append(number + 1 + (item is not None))
        else:
            items.append(None)
            repetitions.append(rep)
            definitions.append(level)
    return items, repetitions, definitions


@oracle("split_struct")
def split_struct(values, defs, names, byte_levels=False):
    _tuples(values, names)
    flat = defs is None
    if byte_levels and not flat:
        raise ValueError("Byte levels require flat rows")
    if flat:
        if len(values) > _MAX_VALUES:
            raise ValueError("Parquet page too large, reduce row_group_size")
        if any(not isinstance(row, dict) for row in values):
            raise ValueError("Expected Parquet rows to be dictionaries")
        defs = (0,) * len(values)
    _tuples(defs)
    if len(defs) != len(values):
        raise ValueError("Invalid struct levels")
    known = set(names)
    split = [([], []) for _ in names]
    # Check each row in native order: its type, its level, then its fields.
    for value, level in zip(values, defs):
        if value is not None and not isinstance(value, dict):
            raise ValueError("Expected a struct mapping")
        # A field adds one level, which must stay below 2**31.
        number = _level(level, _MAX_LEVEL - 1, "struct")
        for name, (column, levels) in zip(names, split):
            item = value.get(name) if value is not None else None
            if not flat or item is not None:
                column.append(item)
            levels.append(number + (item is not None))
        if value is not None and not value.keys() <= known:
            raise ValueError("Unexpected struct field")
    if byte_levels:
        return [(column, bytes(levels)) for column, levels in split]
    return split


byte_arrays = native_call(byte_arrays)
encode_levels = native_call(encode_levels)
pack_arrays = native_call(pack_arrays)
pack_bools = native_call(pack_bools)
unpack_bools = native_call(unpack_bools)
expand_nulls = native_call(expand_nulls)
records = native_call(records)
snappy = native_call(snappy)
unpack_bits = native_call(unpack_bits)
