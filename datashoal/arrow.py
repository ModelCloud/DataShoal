# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

"""Read uncompressed Arrow IPC stream fixtures with text and token columns."""

import os
import struct
from bisect import bisect_left
from contextlib import closing
from itertools import islice
from operator import index
from pathlib import Path

from ._compact import exact
from ._jit import native_call
from ._mapped import mapped_file
from .dataset import Dataset
from .hub import _file_identity


class _Table:
    def __init__(self, data, pos):
        self.data = data
        self.pos = pos
        self.vtable = pos - self.number("i", pos)
        self.size = self.number("H", self.vtable)

    def number(self, fmt, pos):
        if pos < 0 or pos + struct.calcsize("<" + fmt) > len(self.data):
            raise ValueError("Invalid Arrow metadata offset")
        return struct.unpack_from("<" + fmt, self.data, pos)[0]

    def field(self, slot):
        off = 4 + 2 * slot
        if off + 2 <= self.size:
            relative = self.number("H", self.vtable + off)
            if relative:
                return self.pos + relative
        return None

    def scalar(self, slot, fmt):
        pos = self.field(slot)
        return self.number(fmt, pos) if pos is not None else 0

    def target(self, slot):
        pos = self.field(slot)
        if pos is None:
            raise ValueError("Missing Arrow metadata field")
        return pos + self.number("I", pos)

    def child(self, slot):
        return _Table(self.data, self.target(slot))

    def vector(self, slot, width):
        pos = self.target(slot)
        count = self.number("I", pos)
        start = pos + 4
        if count * width > len(self.data) - start:
            raise ValueError("Invalid Arrow vector")
        return self.data[start : start + count * width]

    def children(self, slot, budget):
        if self.field(slot) is None:
            return []
        start = self.target(slot) + 4
        vector = self.vector(slot, 4)
        # Flatbuffer offsets may point several entries at one shared table, so
        # a schema DAG of a few hundred bytes could expand into billions of
        # fields. A tree spends 4 metadata bytes on each child reference, so
        # charging every reference against len(data) // 4 bounds the visits
        # without rejecting any unshared schema.
        budget[0] -= len(vector) // 4
        if budget[0] < 0:
            raise ValueError("Arrow schema has more field references than its metadata")
        return [
            _Table(self.data, start + i * 4 + off)
            for i, (off,) in enumerate(struct.iter_unpack("<I", vector))
        ]


def _field(table, decode, budget, depth=0):
    if depth > 32 or table.field(4) is not None:
        raise ValueError("Unsupported nested or dictionary Arrow schema")
    kind = table.scalar(2, "B")
    fmt = ""
    if kind == 2:
        integer = table.child(3)
        fmt = {8: "b", 16: "h", 32: "i", 64: "q"}.get(integer.scalar(0, "i"))
        if fmt is None:
            raise ValueError("Invalid Arrow integer width")
        if not integer.scalar(1, "B"):
            fmt = fmt.upper()
    elif kind == 3 and not decode:
        precision = table.child(3).scalar(0, "h")
        fmt = {0: "e", 1: "f", 2: "d"}.get(precision)
        if fmt is None:
            raise ValueError("Invalid Arrow floating-point precision")
    elif kind not in (4, 5, 12, 19, 20, 21) and (decode or kind not in (1, 6, 13)):
        raise ValueError(f"Unsupported Arrow IPC fixture field type {kind}")
    children = table.children(5, budget)
    if kind in (12, 21):
        if len(children) != 1:
            raise ValueError("Arrow list fields require one child")
    elif kind != 13 and children:
        raise ValueError("Arrow scalar fields cannot have children")
    return kind, fmt, [_field(child, decode, budget, depth + 1) for child in children]


def _offset_pairs(data, width, limit):
    offsets = [value for (value,) in struct.iter_unpack("<q" if width == 8 else "<i", data)]
    pairs = zip(offsets, islice(offsets, 1, None))
    if offsets[0] < 0 or offsets[-1] > limit or any(a > b for a, b in pairs):
        raise ValueError("Invalid Arrow offsets")
    return zip(offsets, islice(offsets, 1, None))


def _arrow_values(offsets, payload, width, text, validity=None):
    buffers = (offsets, payload) if validity is None else (offsets, payload, validity)
    for buffer in buffers:
        if type(buffer) is not bytes and (
            type(buffer) is not memoryview or type(buffer.obj) is not bytes or not buffer.c_contiguous
        ):
            raise TypeError("Arrow arrays require immutable byte buffers")
    offsets = memoryview(offsets).cast("B")
    payload = memoryview(payload).cast("B")
    if width not in (4, 8) or len(offsets) < width or len(offsets) % width or max(len(offsets), len(payload)) > 256 << 20:
        raise ValueError("Invalid Arrow offset buffer")
    if validity is None:
        pairs = _offset_pairs(offsets, width, len(payload))
        return [bytes(payload[a:b]).decode() if text else bytes(payload[a:b]) for a, b in pairs]
    count = len(offsets) // width - 1
    validity = memoryview(validity).cast("B")
    if len(validity) < (count + 7) // 8:
        raise ValueError("Missing Arrow validity bits")
    values = []
    for i, (a, b) in enumerate(_offset_pairs(offsets, width, len(payload))):
        if not validity[i // 8] & (1 << (i % 8)):
            values.append(None)
        else:
            value = bytes(payload[a:b])
            values.append(value.decode() if text else value)
    return values


_arrow_values = native_call(_arrow_values, "arrow_values")


def _array(field, nodes, buffers, body_length, read_body, decode, *, row_limit=None):
    kind, fmt, children = field
    node = next(nodes, None)
    if node is None:
        raise ValueError("Missing Arrow field node")
    count, nulls = node
    if not 0 <= nulls <= count <= (1 << 26):
        raise ValueError("Invalid Arrow field length")
    if kind == 1:
        if nulls != count:
            raise ValueError("Invalid Arrow null field length")
        return None, count
    used = count if row_limit is None else min(count, row_limit)

    def buffer_span():
        span = next(buffers, None)
        if span is None:
            raise ValueError("Missing Arrow buffer")
        offset, length = span
        if offset < 0 or length < 0 or offset > body_length or length > body_length - offset:
            raise ValueError("Invalid Arrow buffer")
        return offset, length

    valid = buffer_span()
    if nulls and valid[1] < (count + 7) // 8:
        raise ValueError("Missing Arrow validity bits")
    if kind == 13:
        # An unselected struct owns only its validity buffer. Its children
        # occupy the following field nodes and buffers in depth-first order.
        for child in children:
            _, child_count = _array(child, nodes, buffers, body_length, read_body, False)
            if child_count != count:
                raise ValueError("Arrow struct child length mismatch")
        return None, count
    validity = read_body(valid[0], (used + 7) // 8) if decode and nulls else None
    data = buffer_span()
    values = None
    if kind == 2:
        fmt = "<" + fmt
        width = struct.calcsize(fmt)
        if data[1] < width * count:
            raise ValueError("Invalid Arrow integer buffer")
        if decode:
            values = [v for (v,) in struct.iter_unpack(fmt, read_body(data[0], width * used))]
    elif kind == 3:
        if data[1] < struct.calcsize("<" + fmt) * count:
            raise ValueError("Invalid Arrow floating-point buffer")
    elif kind == 6:
        if data[1] < (count + 7) // 8:
            raise ValueError("Invalid Arrow boolean buffer")
    else:
        width = 8 if kind in (19, 20, 21) else 4
        if data[1] < width * (count + 1):
            raise ValueError("Invalid Arrow offset buffer")
        if decode:
            offsets = read_body(data[0], width * (used + 1))
        if decode and used < count:
            last = struct.unpack_from("<q" if width == 8 else "<i", offsets, used * width)[0]
            if last < 0:
                raise ValueError("Invalid Arrow offsets")
        else:
            last = None
        if kind in (12, 21):
            (child,) = children
            payload, limit = _array(child, nodes, buffers, body_length, read_body, decode, row_limit=last)
            if decode:
                values = [payload[a:b] for a, b in _offset_pairs(offsets, width, limit)]
        else:
            offset, length = buffer_span()
            if decode:
                if last is not None and last > length:
                    raise ValueError("Invalid Arrow offsets")
                payload = read_body(offset, length if last is None else last)
                values = _arrow_values(offsets, payload, width, kind in (5, 20), validity)
                return values, count
    if validity is not None:
        for i in range(used):
            if not validity[i // 8] & (1 << (i % 8)):
                values[i] = None
    return values, count


def _batches(path, columns, *, wanted=None, row_limit=None, expected_identity=None, record_identity=None):
    start = 0
    fields = None
    with mapped_file(path) as stream:
        if expected_identity is not None or record_identity is not None:
            identity = _file_identity(os.fstat(stream.fileno()))
            if expected_identity is not None and identity != expected_identity:
                raise ValueError(f"Arrow IPC shard changed during sampling: {path}")
            if record_identity is not None:
                record_identity(identity)
        end = stream.source.size
        while (row_limit is None or row_limit > 0) and (prefix := stream.read(4)):
            size = int.from_bytes(exact(stream, 4) if prefix == b"\xff" * 4 else prefix, "little")
            # A metadata frame begins with its 4-byte root table offset.
            if len(prefix) != 4 or size > 16 << 20 or 0 < size < 4:
                raise ValueError("Invalid Arrow stream frame")
            if size == 0:
                break
            data = exact(stream, size)
            message = _Table(data, struct.unpack_from("<I", data)[0])
            kind = message.scalar(1, "B")
            header = message.child(2)
            length = message.scalar(3, "q")
            if not 0 <= length <= 256 << 20:
                raise ValueError("Invalid Arrow batch size")
            if length > end - stream.tell():
                raise ValueError("Truncated Arrow batch body")
            if kind == 1 and fields is None:
                if header.scalar(0, "h") != 0:
                    raise ValueError("Arrow IPC requires a little-endian schema")
                stream.seek(length, 1)
                wanted_names = set(columns) if columns is not None else None
                fields = []
                names = set()
                budget = [len(data) // 4]
                for table in header.children(1, budget):
                    name = table.vector(0, 1).decode()
                    decode = wanted_names is None or name in wanted_names
                    if decode and name in names:
                        raise ValueError(f"Duplicate selected Arrow IPC column: {name!r}")
                    names.add(name)
                    fields.append((name, decode, _field(table, decode, budget)))
                read_all = all(decode for _, decode, _ in fields)
                if wanted_names is not None and wanted_names - names:
                    raise ValueError("Unknown Arrow IPC column")
            elif kind == 3 and fields is not None and header.field(3) is None:
                count = header.scalar(0, "q")
                if not 0 <= count <= (1 << 26):
                    raise ValueError("Invalid Arrow batch row count")
                used = count
                if row_limit is not None:
                    used = min(count, row_limit)
                    row_limit -= used
                first = bisect_left(wanted, start) if wanted is not None else None
                start += count
                if columns == () or (first is not None and (first == len(wanted) or wanted[first] >= start)):
                    stream.seek(length, 1)
                    yield used, {}
                    continue
                body_start = stream.tell()
                full_body = read_all and used == count
                if full_body:
                    body = memoryview(exact(stream, length))

                    def read_body(offset, size):
                        return body[offset : offset + size]
                else:
                    def read_body(offset, size):
                        stream.seek(body_start + offset)
                        return exact(stream, size)

                nodes = struct.iter_unpack("<qq", header.vector(1, 16))
                spans = header.vector(2, 16)
                # Writers lay buffers out disjointly. Overlapping spans would let
                # one body span decode once per column, so charge them all to
                # the body before decoding. Negative lengths cannot offset it.
                total = 0
                for _, size in struct.iter_unpack("<qq", spans):
                    total += max(size, 0)
                if total > length:
                    raise ValueError("Arrow buffers overlap or exceed the batch body")
                buffers = struct.iter_unpack("<qq", spans)
                selected = {}
                for name, decode, field in fields:
                    values, n = _array(
                        field, nodes, buffers, length, read_body, decode, row_limit=used
                    )
                    if n != count:
                        raise ValueError("Arrow record batch length mismatch")
                    if decode:
                        selected[name] = values
                if next(nodes, None) is not None or next(buffers, None) is not None:
                    raise ValueError("Unexpected Arrow field nodes or buffers")
                if full_body:
                    del body
                else:
                    stream.seek(body_start + length)
                yield used, selected
            else:
                raise ValueError("Expected an uncompressed Arrow IPC schema or record batch")
        if fields is None:
            raise ValueError("Missing Arrow IPC schema")


def _projection(columns):
    if isinstance(columns, str):
        raise TypeError("columns must be a sequence of column names")
    return None if columns is None else tuple(columns)


class _ArrowDataset(Dataset):
    def __init__(self, path, columns):
        super().__init__(self._stream)
        self._path = path
        self._columns = columns

    def _stream(self, row_limit=None):
        for count, batch in _batches(self._path, self._columns, row_limit=row_limit):
            for i in range(count):
                yield {k: v[i] for k, v in batch.items()}

    def _row_count(self):
        """Sum the record batch lengths without reading the batch bodies."""
        return sum(count for count, _ in _batches(self._path, ()))

    def take(self, count):
        if count < 0:
            raise ValueError("count must be nonnegative")
        if count == 0:
            return []
        count = index(count)
        with closing(self._stream(row_limit=count)) as rows:
            return list(islice(rows, count))


def _load(path, *, columns=None):
    """Read text, binary, integer and list columns from a saved HF stream."""
    return _ArrowDataset(path, _projection(columns))


def _sample(paths, count, *, rng, columns=None):
    """Sample rows in RNG order, reading bodies only for selected record batches."""
    if count < 0:
        raise ValueError("count must be nonnegative")
    if count == 0:
        return []
    columns = _projection(columns)
    files = []
    for path in paths:
        path = Path(path).absolute()
        identity = []
        length = sum(n for n, _ in _batches(path, (), record_identity=identity.append))
        files.append((path, length, identity[0]))
    total = sum(n for _, n, _ in files)
    order = rng.sample(range(total), min(count, total))
    wanted = sorted(order)
    found = {}
    offset = 0
    for path, length, identity in files:
        selected = wanted[bisect_left(wanted, offset) : bisect_left(wanted, offset + length)]
        if selected:
            local = [i - offset for i in selected]
            start = first = 0
            with closing(_batches(path, columns, wanted=local, expected_identity=identity)) as batches:
                for n, batch in batches:
                    end = start + n
                    stop = bisect_left(local, end, lo=first)
                    for i in local[first:stop]:
                        found[offset + i] = {name: values[i - start] for name, values in batch.items()}
                    if stop == len(local):
                        break
                    start, first = end, stop
        offset += length
    return [found[i] for i in order]
