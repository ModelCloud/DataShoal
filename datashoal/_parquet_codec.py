# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

"""Portable page codecs. The JIT accelerator accelerates the byte loops."""

import io
import struct

from ._jit import accelerate
from ._compact import exact, uint, varint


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
    if uint(src) != size:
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
        header = uint(stream)
        n = header >> 1
        if not n:
            raise ValueError("Empty Parquet run")
        remaining = count - len(out)
        if header & 1:
            size = n * width
            if n * 8 > 0x7fffffff or size > len(data) - stream.tell():
                raise ValueError("Oversized Parquet packed run")
            raw = exact(stream, size)
            needed = (remaining + 7) // 8 * width
            if size > needed and any(memoryview(raw)[needed:]):
                raise ValueError("Nonzero padding in Parquet packed run")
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


byte_arrays = accelerate(byte_arrays)
encode_levels = accelerate(encode_levels)
pack_arrays = accelerate(pack_arrays)
records = accelerate(records)
snappy = accelerate(snappy)
unpack_bits = accelerate(unpack_bits)
