# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

"""Thrift compact protocol used by Parquet footers and page headers."""

import struct
import sys

BOOL, BYTE, I16, I32, I64, DOUBLE, BINARY, LIST, SET, MAP, STRUCT = 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12

PLAIN_RLE = (I32, (0, 3))
_INTEGER_TYPES = (I16, I32, I64)

# Match the budgets in native/compact.h.
MAX_METADATA_ITEMS = 1 << 20
_MAX_LIST_ITEMS = 1_000_000


class Truncated(ValueError):
    """Input ended before a complete value; the native reader raises EOFError here."""


def exact(stream, n):
    if n < 0:
        raise ValueError("Negative Parquet length")
    data = stream.read(n)
    if len(data) != n:
        raise Truncated("Truncated Parquet data")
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


def uint32(stream):
    """Read a ULEB128 run header or Snappy preamble: at most five bytes, as native, Arrow and Snappy."""
    value = 0
    for shift in range(0, 35, 7):
        b = exact(stream, 1)[0]
        value |= (b & 127) << shift
        if b < 128:
            return value
    raise ValueError("Invalid 32-bit varint")


def varint(value):
    out = bytearray()
    _append_varint(out, value)
    return bytes(out)


def _append_varint(out, value):
    while value >= 128:
        out.append(128 | (value & 127))
        value >>= 7
    out.append(value)


def _value(stream, kind, depth, budget):
    if depth > 64:
        raise ValueError("Parquet metadata nested too deeply")
    if kind in (1, 2):
        return kind == 1
    if kind == BYTE:
        return int.from_bytes(exact(stream, 1), "little", signed=True)
    if kind in _INTEGER_TYPES:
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
        if budget[0] < 0 or count > _MAX_LIST_ITEMS:
            raise ValueError("Oversized Parquet metadata list")
        if head & 15 in (1, 2):
            # Each element is a one-byte boolean value one level below the
            # list, as in native/compact.h, so it shares the nesting limit.
            values = []
            for v in exact(stream, count):
                if v not in (1, 2):
                    raise ValueError("Invalid compact boolean")
                values.append(_value(stream, v, depth + 1, budget))
            return values
        return [_value(stream, head & 15, depth + 1, budget) for _ in range(count)]
    if kind == STRUCT:
        return fields(stream, depth, budget)
    raise ValueError(f"Unsupported Parquet compact type {kind}")


def fields(stream, depth=0, budget=None):
    # A struct at `depth` stores its field values one level below it, as in
    # native/compact.h, so both readers share one nesting limit.
    if budget is None:
        budget = [MAX_METADATA_ITEMS]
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
        out[last] = _value(stream, kind, depth + 1, budget)
    return out


def remaining_items(entries, budget):
    """Charge compact struct fields and list members as the readers do."""
    budget -= len(entries)
    if budget < 0:
        raise ValueError("Oversized compact metadata")
    for _, kind, value in entries:
        # Scalar fields are fully charged by len(entries).
        if kind == STRUCT or kind == LIST:
            budget = _remaining_value_items(kind, value, budget)
    return budget


def _remaining_value_items(kind, value, budget):
    if kind == STRUCT:
        return remaining_items(value, budget)
    if kind == LIST:
        item, values = value
        count = len(values)
        budget -= count
        if budget < 0 or count > _MAX_LIST_ITEMS:
            raise ValueError("Oversized compact metadata")
        if item in (STRUCT, LIST):
            for entry in values:
                budget = _remaining_value_items(item, entry, budget)
    return budget


def _encode_value(kind, value, out, max_bytes):
    if kind in _INTEGER_TYPES:
        _append_varint(out, value * 2 if value >= 0 else -value * 2 - 1)
    elif kind == BINARY:
        _append_varint(out, len(value))
        if len(value) > max_bytes - len(out):
            raise ValueError("Oversized compact metadata bytes")
        out.extend(value)
    elif kind == STRUCT:
        _encode_fields(value, out, max_bytes)
    elif kind == LIST:
        if value is PLAIN_RLE:
            # Two I32 encoding IDs, PLAIN (0) and RLE (3), zigzag encoded.
            out.extend(b"\x25\x00\x06")
            if len(out) > max_bytes:
                raise ValueError("Oversized compact metadata bytes")
            return
        item, values = value
        n = len(values)
        if n < 15:
            out.append(n * 16 + item)
        else:
            out.append(0xF0 + item)
            _append_varint(out, n)
        if item == STRUCT:
            for entry in values:
                _encode_fields(entry, out, max_bytes)
        elif item == BINARY:
            # A Parquet column path is a list of usually short names.
            for entry in values:
                length = len(entry)
                if length < 128:
                    out.append(length)
                else:
                    _append_varint(out, length)
                if length > max_bytes - len(out):
                    raise ValueError("Oversized compact metadata bytes")
                out.extend(entry)
        else:
            for entry in values:
                _encode_value(item, entry, out, max_bytes)
    else:
        raise ValueError(f"Unsupported compact type {kind}")
    if len(out) > max_bytes:
        raise ValueError("Oversized compact metadata bytes")


def _encode_fields(entries, out, max_bytes):
    previous = 0
    for number, kind, value in entries:
        delta = number - previous
        if 0 < delta < 16:
            out.append(delta * 16 + kind)
        else:
            out.append(kind)
            _encode_value(I16, number, out, max_bytes)
        if kind in _INTEGER_TYPES:
            # Most counts and sizes in a small row group fit in two varint bytes.
            unsigned = value * 2 if value >= 0 else -value * 2 - 1
            if unsigned < 128:
                out.append(unsigned)
            elif unsigned < 16384:
                out.append(128 | (unsigned & 127))
                out.append(unsigned >> 7)
            else:
                _append_varint(out, unsigned)
            if len(out) > max_bytes:
                raise ValueError("Oversized compact metadata bytes")
        else:
            _encode_value(kind, value, out, max_bytes)
        previous = number
    out.append(0)
    if len(out) > max_bytes:
        raise ValueError("Oversized compact metadata bytes")


def encode(entries, *, max_bytes=sys.maxsize):
    out = bytearray()
    _encode_fields(entries, out, max_bytes)
    return bytes(out)
