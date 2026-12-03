# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

"""Thrift compact protocol used by Parquet footers and page headers."""

import struct

BOOL, BYTE, I16, I32, I64, DOUBLE, BINARY, LIST, SET, MAP, STRUCT = 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12


def exact(stream, n):
    if n < 0:
        raise ValueError("Negative Parquet length")
    data = stream.read(n)
    if len(data) != n:
        raise ValueError("Truncated Parquet data")
    return data


def uint(stream):
    value = 0
    for shift in range(0, 70, 7):
        b = exact(stream, 1)[0]
        if shift == 63 and b > 1:
            raise ValueError("Invalid compact integer")
        value |= (b & 127) << shift
        if b < 128:
            return value
    raise ValueError("Invalid compact integer")


def varint(value):
    out = bytearray()
    while value >= 128:
        out.append(128 | (value & 127))
        value >>= 7
    out.append(value)
    return bytes(out)


def _value(stream, kind, depth, budget):
    if depth > 64:
        raise ValueError("Parquet metadata nested too deeply")
    if kind in (1, 2):
        return kind == 1
    if kind == BYTE:
        return int.from_bytes(exact(stream, 1), "little", signed=True)
    if kind in (I16, I32, I64):
        n = uint(stream)
        return (n >> 1) ^ -(n & 1)
    if kind == DOUBLE:
        return struct.unpack("<d", exact(stream, 8))[0]
    if kind == BINARY:
        size = uint(stream)
        if size > 64 << 20:
            raise ValueError("Oversized Parquet metadata string")
        return exact(stream, size)
    if kind in (LIST, SET):
        head = exact(stream, 1)[0]
        count = head >> 4
        if count == 15:
            count = uint(stream)
        budget[0] -= count
        if budget[0] < 0 or count > 1000000:
            raise ValueError("Oversized Parquet metadata list")
        if head & 15 in (1, 2):
            values = exact(stream, count)
            if any(v not in (1, 2) for v in values):
                raise ValueError("Invalid compact boolean")
            return [v == 1 for v in values]
        return [_value(stream, head & 15, depth + 1, budget) for _ in range(count)]
    if kind == STRUCT:
        return fields(stream, depth + 1, budget)
    raise ValueError(f"Unsupported Parquet compact type {kind}")


def fields(stream, depth=0, budget=None):
    if budget is None:
        budget = [1 << 20]
    out = {}
    last = 0
    while head := exact(stream, 1)[0]:
        budget[0] -= 1
        if budget[0] < 0:
            raise ValueError("Oversized compact metadata")
        delta, kind = divmod(head, 16)
        last = last + delta if delta else _value(stream, I16, depth, budget)
        if not -32768 <= last <= 32767:
            raise ValueError("Invalid compact field id")
        if last in out:
            raise ValueError("Duplicate compact field")
        out[last] = _value(stream, kind, depth, budget)
    return out


def _encode(kind, value):
    if kind in (I16, I32, I64):
        return varint(value * 2 if value >= 0 else -value * 2 - 1)
    if kind == BINARY:
        return varint(len(value)) + value
    if kind == STRUCT:
        return encode(value)
    if kind == LIST:
        item, values = value
        n = len(values)
        head = bytes([min(n, 15) * 16 + item])
        return head + (varint(n) if n >= 15 else b"") + b"".join(_encode(item, v) for v in values)
    raise ValueError(f"Unsupported compact type {kind}")


def encode(entries):
    out = bytearray()
    previous = 0
    for number, kind, value in entries:
        delta = number - previous
        if 0 < delta < 16:
            out.append(delta * 16 + kind)
        else:
            out.append(kind)
            out.extend(_encode(I16, number))
        out.extend(_encode(kind, value))
        previous = number
    out.append(0)
    return bytes(out)
