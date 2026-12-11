# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

"""Parquet page codecs.

Runtime calls go to the required native extension. The pure-Python bodies stay as
reference oracles for differential tests (see ``datashoal._jit.oracles``).
"""

import io
import struct

from ._compact import Truncated, exact, fields, uint32, varint
from ._jit import native_call, oracle


def byte_arrays(data, count, text):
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


def unpack_bits(data, width, count):
    if not 0 <= width <= 32 or count < 0 or (width * count + 7) // 8 > len(data):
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


def records(names, columns, start, count):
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
    levels = hybrid(data, 1, count)
    if max(levels, default=0) > 1:
        raise ValueError("Invalid Parquet level")
    return levels


@oracle("dictionary_values")
def dictionary_values(payload, dictionary, present):
    if not payload:
        raise ValueError("Missing Parquet dictionary bit width")
    indices = hybrid(payload[1:], payload[0], present)
    if max(indices, default=-1) >= len(dictionary):
        raise ValueError("Invalid Parquet dictionary index")
    return map(dictionary.__getitem__, indices)


@oracle("snappy_region")
def snappy_region(region, start, length, size):
    return snappy.oracle(bytes(region[start : start + length]), size)


@oracle("split_list")
def split_list(values, reps, defs, depth):
    items, repetitions, definitions = [], [], []
    for value, rep, level in zip(values, reps, defs):
        if value is not None and not isinstance(value, (list, tuple)):
            raise TypeError("Expected a list")
        if value:
            for index, item in enumerate(value):
                items.append(item)
                repetitions.append(depth + 1 if index else rep)
                definitions.append(level + 1 + (item is not None))
        else:
            items.append(None)
            repetitions.append(rep)
            definitions.append(level)
    return items, repetitions, definitions


@oracle("split_struct")
def split_struct(values, defs, names):
    known = set(names)
    for value in values:
        if value is not None and (not isinstance(value, dict) or not value.keys() <= known):
            raise ValueError("Unexpected struct field")
    split = []
    for name in names:
        column = [row.get(name) if row is not None else None for row in values]
        split.append((column, [d + (v is not None) for d, v in zip(defs, column)]))
    return split


byte_arrays = native_call(byte_arrays)
encode_levels = native_call(encode_levels)
pack_arrays = native_call(pack_arrays)
records = native_call(records)
snappy = native_call(snappy)
unpack_bits = native_call(unpack_bits)
