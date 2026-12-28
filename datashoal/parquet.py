# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

"""Parquet row streams and atomic writers for calibration records."""

import gzip
import io
import os
import sys
from array import array
from concurrent.futures import ThreadPoolExecutor, wait
from collections import deque
from contextlib import closing, nullcontext
from functools import lru_cache
import struct
import zlib
from dataclasses import dataclass
from itertools import chain, groupby, islice
from pathlib import Path

from . import _compact as thrift
from ._compact import BINARY, I32, I64, LIST, STRUCT
from . import _parquet_codec as codec
from .dataset import Dataset, _Cursor
from .hub import _atomic

from ._jit import native
from ._mapped import mapped_file


_MAX_SCHEMA_DEPTH = 32
_MAX_FOOTER_BYTES = 64 << 20
_MAX_PAGE_BYTES = 256 << 20
_STREAM_ROW_CHUNK = 1024
_NESTED_WINDOW_ROWS = 8192


@dataclass
class Node:
    name: str
    repetition: int
    physical: int | None
    annotation: str
    children: tuple = ()
    width: int = 0


def _struct(value, label, ints=(), optional=()):
    """Check the compact fields a reader uses before indexing or comparing them."""
    if not isinstance(value, dict):
        raise ValueError(f"Invalid Parquet {label}")
    try:
        for key in ints:
            if type(value[key]) is not int:
                raise ValueError(f"Invalid Parquet {label}")
    except KeyError:
        raise ValueError(f"Invalid Parquet {label}") from None
    for key in optional:
        if key in value and type(value[key]) is not int:
            raise ValueError(f"Invalid Parquet {label}")
    return value


def _schema(entries):
    if not isinstance(entries, list):
        raise ValueError("Invalid Parquet schema")
    items = iter(entries)

    def branch(depth):
        if depth > _MAX_SCHEMA_DEPTH:
            raise ValueError("Parquet schema nested too deeply")
        entry = next(items, None)
        if entry is None:
            raise ValueError("Incomplete Parquet schema")
        _struct(entry, "schema", optional=(1, 2, 3, 5, 6))
        logical = entry.get(10, {})
        if not isinstance(entry.get(4), bytes) or not isinstance(logical, dict) or (
            10 in logical and not (isinstance(logical[10], dict) and isinstance(logical[10].get(2), bool))
        ):
            raise ValueError("Invalid Parquet schema")
        converted = entry.get(6)
        annotation = ""
        if 1 in logical or converted == 0:
            annotation = "string"
        elif 3 in logical or converted == 3:
            annotation = "list"
        elif 10 in logical:
            annotation = "" if logical[10][2] else "unsigned"
        elif converted in range(11, 15):
            annotation = "unsigned"
        elif 11 in logical:
            annotation = "null"
        elif logical or converted is not None and converted not in range(15, 19):
            annotation = f"unsupported:{list(logical)}/{converted}"
        children = tuple(branch(depth + 1) for _ in range(entry.get(5, 0)))
        node = Node(entry[4].decode(), entry.get(3, 0), entry.get(1), annotation, children, entry.get(2, 0))
        if node.repetition not in (0, 1, 2) or len({n.name for n in children}) != len(children):
            raise ValueError("Invalid Parquet schema")
        if (node.physical is None) != bool(children):
            raise ValueError("Invalid Parquet group or leaf")
        if annotation == "list" and (len(children) != 1 or children[0].repetition != 2):
            raise ValueError("Invalid Parquet LIST")
        return node

    root = branch(0)
    if next(items, None) is not None or not root.children:
        raise ValueError("Invalid Parquet schema root")
    return root


def _paths(node, prefix=()):
    for child in node.children:
        path = (*prefix, child)
        if child.children:
            yield from _paths(child, path)
        else:
            yield path


_NUMBERS = {1: "i", 2: "q", 4: "f", 5: "d"}
_NUMBER_WIDTHS = {kind: struct.calcsize("<" + fmt) for kind, fmt in _NUMBERS.items()}


def _number_format(node):
    fmt = _NUMBERS[node.physical]
    return fmt.upper() if node.annotation == "unsigned" else fmt


def _plain(data, count, node, *, buffers=False, padded=False):
    if padded and data.endswith(bytes(8)):
        try:
            return _plain(data[:-8], count, node, buffers=buffers)
        except ValueError:
            # A genuine PLAIN value can itself end in zero bytes.
            pass
    kind = node.physical
    if kind == 6:
        return codec.byte_arrays(data, count, node.annotation == "string")
    if kind == 0 and len(data) == (count + 7) // 8:
        return codec.unpack_bools(data, count)
    if kind in _NUMBERS and len(data) == count * _NUMBER_WIDTHS[kind]:
        fmt = _number_format(node)
        if buffers and sys.byteorder == "little":
            view = data if type(data) is memoryview else memoryview(data)
            return view.cast(fmt)
        return struct.unpack(f"<{count}{fmt}", data)
    if kind == 7 and node.width > 0 and len(data) == count * node.width:
        return [data[i : i + node.width] for i in range(0, len(data), node.width)]
    raise ValueError(f"Invalid or unsupported Parquet PLAIN type {kind}")


def _dictionary_values(payload, dictionary, present, module, *, padded=False):
    if padded and payload.endswith(bytes(8)):
        # fastparquet V1 pages end with eight zero bytes after their last run.
        try:
            return _dictionary_values(payload, dictionary, present, module)
        except ValueError:
            # A genuine run can itself end in zero bytes; at most one form parses.
            return _dictionary_values(payload[:-8], dictionary, present, module)
    if not payload and not present:
        return ()
    return module.dictionary_values(payload, dictionary, present)


def _decode_frames(data, size, decoder, open_tail, label, error):
    try:
        decoded = decoder.decompress(data, size + 1)
        if not decoder.eof or len(decoded) > size:
            raise ValueError(f"Invalid {label} page")
        tail = decoder.unused_data
        if tail:
            # Stream any remaining frames under the same aggregate page limit.
            with open_tail(io.BytesIO(tail)) as remaining:
                decoded += remaining.read(size - len(decoded) + 1)
    except (EOFError, OSError, error) as exc:
        # Corrupt codec streams raise zlib.error or ZstdError, not ValueError.
        raise ValueError(f"Invalid {label} page") from exc
    return decoded


def _decompress(data, compression, size):
    if not 0 <= size <= _MAX_PAGE_BYTES:
        raise ValueError("Invalid Parquet page size")
    if compression == 1:
        return codec.snappy(data, size)
    if compression == 2:
        data = _decode_frames(
            data, size, zlib.decompressobj(31), lambda source: gzip.GzipFile(fileobj=source),
            "gzip", zlib.error,
        )
    elif compression == 6:
        try:
            from compression import zstd
        except ImportError as exc:
            raise ValueError("Zstandard Parquet requires CPython 3.14+ with compression.zstd") from exc
        data = _decode_frames(data, size, zstd.ZstdDecompressor(), zstd.ZstdFile, "Zstandard", zstd.ZstdError)
    elif compression != 0:
        raise ValueError(f"Unsupported Parquet compression {compression}")
    if len(data) != size:
        raise ValueError("Parquet page size mismatch")
    return data


@lru_cache(maxsize=128)
def _dense_v1_prefix(count):
    # Length-prefixed RLE run of present values for a flat optional column.
    run = thrift.varint(count * 2) + b"\x01"
    return len(run).to_bytes(4, "little") + run


def _levels(stream, maximum, count, length, *, compact=False):
    if not maximum:
        if length:
            raise ValueError("Unexpected Parquet levels")
        return None if compact else bytes(count)
    if length is None:
        length = int.from_bytes(thrift.exact(stream, 4), "little")
    data = thrift.exact(stream, length)
    width = maximum.bit_length()
    if width <= 8 and len(data) <= 6 and data and not data[0] & 1:
        if data[:-1] == thrift.varint(count * 2) and data[-1] <= maximum:
            if compact and data[-1] == maximum:
                return None
            return data[-1:] * count
    if maximum == 1:
        return native().binary_levels(data, count)
    levels = codec.hybrid(data, width, count)
    if max(levels, default=0) > maximum:
        raise ValueError("Invalid Parquet level")
    return levels


class _HeaderReader:
    def __init__(self, file, end):
        self.file = file
        self.end = min(end, file.tell() + (64 << 20))

    def read(self, size):
        if size > self.end - self.file.tell():
            raise ValueError("Parquet header exceeds column extent")
        return self.file.read(size)


def _chunk_start(meta):
    """Return the offset of a column chunk's first page.

    parquet-mr before 1.12 (PARQUET-1850) wrote dictionary_page_offset 0 for
    chunks without a dictionary; parquet-mr and Arrow ignore an offset that is
    not positive. PyArrow writes data_page_offset 0 for a chunk that holds only
    a dictionary page, so a positive dictionary offset still starts the chunk.
    """
    dictionary = meta.get(11, 0)
    return dictionary if dictionary > 0 else meta[9]


# Page type to header field and required integer fields.
_PAGE_HEADERS = {0: (5, (1, 2, 3, 4)), 2: (7, (1, 2)), 3: (8, (1, 4, 5, 6))}


@lru_cache(maxsize=128)
def _dense_page_prefix(count, body_size):
    levels = _dense_v1_prefix(count)
    size = len(levels) + body_size
    return _plain_header(count, size, size) + levels


def _buffer_layout(node):
    # Flat numeric columns have no repetition levels and at most one definition level.
    return node.repetition, _NUMBER_WIDTHS[node.physical], _number_format(node)


def _pages(file, meta, path, footer, *, buffer_layout=None, padded_plain=False):
    buffers = buffer_layout is not None
    if not buffers:
        maxdef = maxrep = 0
        for node in path:
            maxdef += node.repetition != 0
            maxrep += node.repetition == 2
    else:
        maxdef, width, fmt = buffer_layout
        maxrep = 0
    if not meta[5] and not meta[7] and not meta.get(11):
        # PyArrow writes a chunk without values and pages at offset 0.
        return
    pos = _chunk_start(meta)
    chunk_size = meta[7]
    end = pos + chunk_size
    if pos < 4 or not pos <= end <= footer:
        raise ValueError("Invalid Parquet column extent")
    remaining = meta[5]
    decoded_budget = meta[6]
    dictionary = None
    dense = (
        buffers and not padded_plain and maxdef == 1 and not meta[4]
        and 0 < remaining <= 1 << 24 and chunk_size <= decoded_budget
        and chunk_size <= _MAX_PAGE_BYTES
    )
    # Read small chunks whole. Larger probes require a plausible dense extent.
    if buffers and (
        chunk_size <= 65536
        or (dense and chunk_size <= (256 << 10) + 64 and 0 < chunk_size - remaining * width <= 64)
    ):
        budgets = (chunk_size,)
    else:
        budgets = (1024, 8192, 65536)
    while pos < end:
        for budget in budgets:
            file.seek(pos)
            try:
                probe = file.read(chunk_size if dense and budget == chunk_size else min(budget, end - pos))
                # An exact numeric prefix can certify the header, levels
                # and payload extent by matching the canonical writer layout.
                if dense and type(probe) is bytes:
                    body_size = remaining * width
                    prefix = _dense_page_prefix(remaining, body_size)
                    if chunk_size == len(prefix) + body_size and probe.startswith(prefix):
                        if len(probe) == chunk_size:
                            payload = memoryview(probe)[len(prefix):]
                        else:
                            file.seek(pos + len(prefix))
                            payload = memoryview(thrift.exact(file, body_size))
                        if sys.byteorder == "little":
                            values = payload.cast(fmt)
                        else:
                            values = _plain(payload, remaining, path[-1], buffers=True)
                        yield None, None, values, maxdef
                        return
                if budget > 65536:
                    # A noncanonical chunk may contain many small pages.
                    # Restore the ordinary probe sizes for subsequent pages.
                    budgets = (1024, 8192, 65536)
                dense = False  # Only the first page can cover the entire chunk.
                module = native()
                head, used = module.compact_fields(probe)
            except EOFError:
                continue
            payload_start = pos + used
            break
        else:
            file.seek(pos)
            module = native()
            dense = False
            head = thrift.fields(_HeaderReader(file, end))
            payload_start = file.tell()
            probe, used = b"", 0
        _struct(head, "page header", (1, 2, 3), (4,))
        page, size, packed = head[1], head[2], head[3]
        if (header := _PAGE_HEADERS.get(page)) is not None:
            field, required = header
            info = _struct(head.get(field), "page header", required)
            if page == 3 and not isinstance(info.get(7, True), bool):
                raise ValueError("Invalid Parquet page header")
        if (
            not 0 <= packed <= _MAX_PAGE_BYTES or packed > end - payload_start
            or not 0 <= size <= _MAX_PAGE_BYTES or size > decoded_budget
        ):
            raise ValueError("Invalid Parquet page extent")
        decoded_budget -= size
        # Each header probe seeks to pos. Only reposition for a separate payload read.
        if packed <= len(probe) - used:
            data = probe[used : used + packed]
        else:
            file.seek(payload_start)
            data = thrift.exact(file, packed)
        if 4 in head and zlib.crc32(data) != head[4] & 0xFFFFFFFF:
            raise ValueError("Parquet page CRC mismatch")
        if page in (0, 2):
            data = _decompress(data, meta[4], size)
        pos = payload_start + packed
        if page == 1:  # INDEX_PAGE
            continue
        if page == 2:
            count = info[1]
            if dictionary is not None or info[2] not in (0, 2) or not 0 <= count <= 1 << 24:
                raise ValueError("Invalid Parquet dictionary")
            dictionary = tuple(_plain(data, count, path[-1]))
            continue
        if page not in (0, 3):
            raise ValueError(f"Unsupported Parquet page {page}")
        v2 = page == 3
        count = info[1]
        if not 0 <= count <= remaining or count > 1 << 24:
            raise ValueError("Invalid Parquet page value count")
        remaining -= count
        if not v2 and ((maxrep and info[4] != 3) or (maxdef and info[3] != 3)):
            raise ValueError("Unsupported Parquet level encoding")
        encoding = info[4 if v2 else 2]
        compression = meta[4] if v2 and info.get(7, True) else 0
        if buffers and not maxrep and not maxdef:
            # Required flat pages contain only values, even in V2.
            if v2 and (info[6] or info[5]):
                raise ValueError("Unexpected Parquet levels")
            reps = defs = None
            payload = data
        elif (
            buffers and not v2 and not maxrep and maxdef == 1 and encoding == 0
            and not padded_plain and type(data) is bytes
            and data.startswith(prefix := _dense_v1_prefix(count))
        ):
            reps = defs = None
            payload = memoryview(data)[len(prefix):]
        else:
            stream = io.BytesIO(data)
            reps = _levels(stream, maxrep, count, info[6] if v2 else None, compact=buffers)
            defs = _levels(stream, maxdef, count, info[5] if v2 else None, compact=buffers)
            # Borrow immutable PLAIN bytes unless the padding probe needs bytes.
            if buffers and encoding == 0 and not compression and not padded_plain and type(data) is bytes:
                payload = memoryview(data)[stream.tell():]
            else:
                payload = stream.read()
        if v2:
            payload = _decompress(payload, compression, size - info[5] - info[6])
        # Binary levels are validated by _levels. A missing zero certifies
        # a dense page without counting each one.
        present = count
        if defs is not None and (maxdef > 1 or (maxdef == 1 and 0 in defs)):
            present = defs.count(maxdef)
        if encoding == 0:
            values = _plain(payload, present, path[-1], buffers=buffers, padded=padded_plain and not v2)
        elif encoding in (2, 8) and dictionary is not None:
            values = _dictionary_values(
                payload, dictionary, present, module, padded=padded_plain and not v2
            )
        elif encoding == 3 and path[-1].physical == 0:
            if len(payload) < 4 or int.from_bytes(payload[:4], "little") != len(payload) - 4:
                raise ValueError("Invalid RLE boolean payload")
            # Boolean RLE is a one-bit hybrid stream. Replace its byte length
            # with the dictionary width and decode directly to bool singletons.
            values = module.dictionary_values(b"\x01" + memoryview(payload)[4:], (False, True), present)
        else:
            raise ValueError(f"Unsupported Parquet page encoding {encoding}")
        yield reps, defs, values, maxdef
    if remaining:
        raise ValueError("Incomplete Parquet column")


def _events_from_pages(pages, path):
    # Definition level at which each repeated node holds at least one entry.
    entered = []
    level = 0
    for node in path:
        level += node.repetition != 0
        if node.repetition == 2:
            entered.append(level)
    previous = 0
    for reps, defs, values, maximum in pages:
        values = iter(values)
        for rep, d in zip(reps, defs):
            # A repetition continues the list that the previous entry put an
            # element in; an empty or null list has nothing to continue.
            if rep and (previous < entered[rep - 1] or d < entered[rep - 1]):
                raise ValueError("Inconsistent Parquet repetition levels")
            previous = d
            yield rep, d, next(values) if d == maximum else None


def _element_is_wrapped(node):
    """Apply the LIST backward-compatibility rules (parquet-format LogicalTypes.md).

    The repeated child is itself the element when it is a primitive, has several
    fields, has one repeated field, or is named ``array`` or ``<list>_tuple``.
    Otherwise its only field is the element.
    """
    (child,) = node.children
    return (
        len(child.children) == 1
        and child.children[0].repetition != 2
        and child.name not in ("array", node.name + "_tuple")
    )


def _repeated(path):
    return any(node.repetition == 2 for node in path)


def _simple_path(path):
    if not _repeated(path):
        # A flat column, or a leaf below groups without lists: one level per row.
        return True
    if (
        len(path) not in (3, 4)
        or path[0].annotation != "list"
        or not _element_is_wrapped(path[0])
    ):
        return False
    return len(path) == 3 or (not path[2].annotation and path[3].repetition != 2)


def _struct_column(node, leaves, pages, count, row_limit):
    """Assemble a column of nested groups without repeated nodes, one level per row per leaf.

    Each optional group is null where its leaves' definition levels stop below it;
    every leaf below the group must agree on that, as the event assembler checks.
    """
    stop = count if row_limit is None else row_limit
    columns = {}
    for path, (_, defs, values, maximum) in zip(leaves, pages):
        if len(defs) != count:
            raise ValueError("Invalid flat Parquet column length")
        defs = bytes(defs[:stop])
        present = defs.count(maximum)
        values = tuple(islice(values, present))
        if present != stop:
            values = iter(values)
            values = tuple([next(values) if d == maximum else None for d in defs])
        columns[id(path[-1])] = defs, values

    def build(node, level):
        if node.repetition:
            level += 1
        if not node.children:
            return columns[id(node)][1]
        rows = codec.records(
            tuple(child.name for child in node.children),
            tuple(build(child, level) for child in node.children),
            0,
            stop,
        )
        if node.repetition:
            clamp = bytes(min(value, level) for value in range(256))
            shapes = {columns[id(path[-1])][0].translate(clamp) for path in _paths(node)}
            if len(shapes) != 1:
                raise ValueError("Inconsistent Parquet sibling levels")
            (shape,) = shapes
            if shape.count(level) != stop:
                rows = [row if d == level else None for d, row in zip(shape, rows)]
        return tuple(rows)

    return build(node, 0)


def _assemble(selected, leaves, pages, count, batch_size, row_limit):
    leaf_indices = {}
    for i, path in enumerate(leaves):
        leaf_indices.setdefault(path[0].name, []).append(i)
    columns = {}
    for name, indices in leaf_indices.items():
        first = indices[0]
        path = leaves[first]
        reps, defs, values, maximum = pages[first]
        if len(path) == 1:
            if len(defs) != count:
                raise ValueError("Invalid flat Parquet column length")
            columns[name] = _flat_values(defs, values, maximum)
        elif not _repeated(path):
            columns[name] = _struct_column(
                path[0], [leaves[i] for i in indices], [pages[i] for i in indices], count, row_limit
            )
        else:
            reps = bytes(reps)
            if any(bytes(pages[i][0]) != reps for i in indices[1:]):
                raise ValueError("Inconsistent Parquet list repetition levels")
            members = tuple(leaves[i][-1].name for i in indices) if len(path) == 4 else ()
            outer = int(path[0].repetition == 1)
            maxima = tuple(pages[i][3] for i in indices)
            definitions = None
            if row_limit is None:
                fields = tuple(tuple(pages[i][2]) for i in indices)
            else:
                # Every row begins at repetition level zero. Keep all of the
                # final selected row and no events from the following row.
                end = 0
                for _ in range(row_limit):
                    end = reps.find(b"\0", end + 1)
                    if end < 0:
                        raise ValueError("Invalid nested Parquet column length")
                reps = reps[:end]
                definitions = tuple(tuple(pages[i][1][:end]) for i in indices)
                fields = tuple(
                    tuple(islice(pages[i][2], levels.count(maximum)))
                    for i, levels, maximum in zip(indices, definitions, maxima)
                )
            if all(len(field) == len(reps) for field in fields):
                items = native().dense_lists(reps, members, fields)
            else:
                if definitions is None:
                    definitions = tuple(tuple(pages[i][1]) for i in indices)
                items = native().list_column(
                    tuple(reps), definitions, fields, members, maxima,
                    outer, outer + 1 + (path[2].repetition == 1),
                )
            if len(items) != (count if row_limit is None else row_limit):
                raise ValueError("Invalid nested Parquet column length")
            columns[name] = tuple(items)
    names = tuple(selected)
    values = tuple(columns[name] for name in names)
    stop = count if row_limit is None else row_limit
    size = batch_size or stop
    for start in range(0, stop, size):
        yield codec.records(names, values, start, min(size, stop - start))


def _flat_values(defs, values, maximum):
    values = tuple(values)
    if maximum == 1 and len(values) != len(defs):
        return codec.expand_nulls(defs, values)
    return values


def _flat_pages(pages):
    """Yield one tuple per page of a flat column, with None for null slots."""
    for _, defs, values, maximum in pages:
        yield _flat_values(defs, values, maximum)


def _flat_batches(selected, paths, columns, count, batch_size, row_limit):
    """Stream rows of flat columns page by page; column page boundaries may differ."""
    sources = {path[0].name: _flat_pages(column) for path, column in zip(paths, columns)}
    names = tuple(selected)
    current = dict.fromkeys(sources, ((), 0))
    stop = count if row_limit is None else row_limit
    done = 0
    while done < stop:
        size = stop - done if batch_size is None else min(batch_size, stop - done)
        for name, source in sources.items():
            page, offset = current[name]
            while offset == len(page):
                page = next(source, None)
                if page is None:
                    raise ValueError("Short Parquet column")
                offset = 0
            current[name] = page, offset
            size = min(size, len(page) - offset)
        offsets = {offset for _, offset in current.values()}
        if len(offsets) == 1:
            (start,) = offsets
            values = tuple(current[name][0] for name in names)
        else:
            start = 0
            values = tuple(current[name][0][current[name][1] : current[name][1] + size] for name in names)
        for name, (page, offset) in current.items():
            current[name] = page, offset + size
        yield codec.records(names, values, start, size)
        done += size
    if row_limit is None:
        for name, source in sources.items():
            page, offset = current[name]
            if offset != len(page) or any(page for page in source):
                raise ValueError("Long Parquet column")


class _RowWindows:
    """Cut one leaf's decoded pages at row starts so every leaf yields the same rows."""

    def __init__(self, pages, nested):
        self.pages = pages
        self.nested = nested
        self.reps = self.defs = b""
        self.values = ()
        self.level = self.value = self.maximum = 0

    def _advance(self):
        page = next(self.pages, None)
        if page is None:
            return False
        reps, defs, values, self.maximum = page
        self.reps, self.defs = bytes(reps), bytes(defs)
        self.values = values if type(values) is tuple else tuple(values)
        self.level = self.value = 0
        return True

    def take(self, rows):
        """Return the levels and values of the next ``rows`` rows, or of fewer at the end."""
        reps, defs, values = [], [], []
        started = 0
        while self.level < len(self.reps) or self._advance():
            start = self.level
            if self.nested:
                # A row starts at repetition level zero and runs until the next start,
                # which can lie on a later page.
                stop, complete = start, False
                while (found := self.reps.find(0, stop)) >= 0:
                    if started == rows:
                        stop, complete = found, True
                        break
                    started += 1
                    stop = found + 1
                else:
                    stop = len(self.reps)
            else:
                stop = start + min(rows - started, len(self.reps) - start)
                started += stop - start
                complete = started == rows
            present = self.defs.count(self.maximum, start, stop)
            reps.append(self.reps[start:stop])
            defs.append(self.defs[start:stop])
            values.append(self.values[self.value : self.value + present])
            self.level, self.value = stop, self.value + present
            if complete:
                break
        if len(reps) == 1:
            return reps[0], defs[0], values[0], self.maximum
        return b"".join(reps), b"".join(defs), tuple(chain.from_iterable(values)), self.maximum

    def exhausted(self):
        return self.level == len(self.reps) and not self._advance()


def _window_batches(selected, paths, columns, count, batch_size, row_limit):
    """Assemble simple columns whose pages split rows, a bounded window of rows at a time."""
    leaves = [_RowWindows(column, _repeated(path)) for path, column in zip(paths, columns)]
    stop = count if row_limit is None else row_limit
    window = batch_size or _NESTED_WINDOW_ROWS
    for start in range(0, stop, window):
        size = min(window, stop - start)
        yield from _assemble(selected, paths, [leaf.take(size) for leaf in leaves], size, batch_size, None)
    if row_limit is None and not all(leaf.exhausted() for leaf in leaves):
        raise ValueError("Long Parquet column")


def _shared_shape(events, depth, repeats):
    """Project one row of leaf events onto the groups and lists shared with a sibling leaf."""
    return [(rep, level if level < depth else depth) for rep, level, _ in events if rep <= repeats]


def _siblings_agree(events, previous, shared):
    depth, repeats = shared
    if not repeats:
        # Only the first event of a row lies outside every repeated node.
        return min(events[0][1], depth) == min(previous[0][1], depth)
    return _shared_shape(events, depth, repeats) == _shared_shape(previous, depth, repeats)


def _leaf_rows(events):
    """Group repetition events by row; indexes identify shared list elements across leaves."""
    row = []
    for rep, definition, value in events:
        if rep == 0 and row:
            yield row
            row = []
        if rep and not row:
            raise ValueError("Repeated value without a preceding row")
        row.append((rep, definition, value))
    if row:
        yield row


def _insert(row, path, events):
    indexes = [0] * sum(n.repetition == 2 for n in path)
    for rep, definition, value in events:
        if rep:
            indexes[rep - 1] += 1
            indexes[rep:] = [0] * (len(indexes) - rep)
        obj = row
        depth = 0
        for node in path:
            name = node.name
            if node.repetition == 2:
                items = obj.setdefault(name, [])
                if not definition:
                    break
                index = indexes[depth]
                depth += 1
                if index == len(items):
                    items.append({} if node.children else value)
                if not node.children:
                    break
                obj = items[index]
                definition -= 1
            else:
                if node.repetition == 1:
                    if not definition:
                        obj[name] = None
                        break
                    definition -= 1
                if not node.children:
                    obj[name] = value
                    break
                obj = obj.setdefault(name, {})


def _normalize(node, data):
    if data is None or not node.children:
        return data
    if node.annotation == "list":
        (child,) = node.children
        items = data[child.name]
        if _element_is_wrapped(node):
            (element,) = child.children
            return [_normalize(element, item[element.name]) for item in items]
        return [_normalize(child, item) for item in items]
    for child in node.children:
        if child.children:
            data[child.name] = _normalize_field(child, data[child.name])
    return data


def _normalize_field(node, value):
    """Normalize one field; an unannotated repeated field holds a list of its type."""
    if node.repetition == 2:
        return [_normalize(node, item) for item in value]
    return _normalize(node, value)


def _metadata(file, columns):
    if thrift.exact(file, 4) != b"PAR1":
        raise ValueError("Invalid Parquet magic")
    if file.seek(0, 2) < 12:
        raise ValueError("Truncated Parquet file")
    file.seek(-8, 2)
    size, magic = struct.unpack("<I4s", thrift.exact(file, 8))
    footer = file.tell() - 8 - size
    if magic != b"PAR1" or footer < 4 or size > _MAX_FOOTER_BYTES:
        raise ValueError("Invalid Parquet footer")
    file.seek(footer)
    raw = thrift.exact(file, size)
    try:
        metadata = native().compact_fields(raw)[0]
    except EOFError as exc:
        raise ValueError("Truncated Parquet metadata") from exc
    groups = _struct(metadata, "metadata", (3,)).get(4)
    if not isinstance(groups, list):
        raise ValueError("Invalid Parquet row groups")
    root = _schema(metadata.get(2))
    names = [n.name for n in root.children]
    selected = names if columns is None else columns
    if set(selected) - set(names):
        raise ValueError("Unknown projected Parquet column")
    leaves = list(_paths(root))
    total_rows = 0
    previous = 4
    ordered = True
    leaf_count = len(leaves)
    for group in groups:
        if not isinstance(group, dict):
            raise ValueError("Invalid Parquet row group")
        chunks = group.get(1)
        group_bytes = group.get(2)
        rows = group.get(3)
        if not isinstance(chunks, list) or type(group_bytes) is not int or type(rows) is not int:
            raise ValueError("Invalid Parquet row group")
        if rows < 0 or len(chunks) != leaf_count:
            raise ValueError("Invalid Parquet row group counts")
        total_rows += rows
        decoded_bytes = 0
        for chunk in chunks:
            if not isinstance(chunk, dict):
                raise ValueError("Invalid Parquet column chunk")
            meta = chunk.get(3)
            if not isinstance(meta, dict):
                raise ValueError("Invalid Parquet column metadata")
            try:
                count = meta[5]
                decoded = meta[6]
                size = meta[7]
                if (
                    type(meta[1]) is not int or not isinstance(meta[3], list)
                    or type(meta[4]) is not int or type(count) is not int
                    or type(decoded) is not int or type(size) is not int
                    or type(meta[9]) is not int or type(meta.get(11, 0)) is not int
                ):
                    raise ValueError("Invalid Parquet column metadata")
            except KeyError:
                raise ValueError("Invalid Parquet column metadata") from None
            if count < rows or decoded < 0:
                raise ValueError("Invalid Parquet row group counts")
            decoded_bytes += decoded
            if size and not chunk.get(1):
                start = _chunk_start(meta)
                if size < 0 or start < 4 or size > footer - start:
                    raise ValueError("Invalid Parquet column chunk extents")
                if start < previous:
                    ordered = False
                previous = start + size
        if decoded_bytes != group_bytes:
            raise ValueError("Invalid Parquet row group counts")
    if total_rows != metadata[3]:
        raise ValueError("Parquet row count mismatch")
    # In file order, each start already cleared the preceding end. Only
    # out-of-order chunks need a sorted overlap check across all groups.
    if not ordered:
        extents = sorted(
            (_chunk_start(chunk[3]), chunk[3][7])
            for group in groups for chunk in group[1]
            if chunk[3][7] and not chunk.get(1)
        )
        previous = 4
        for start, size in extents:
            if start < previous:
                raise ValueError("Invalid Parquet column chunk extents")
            previous = start + size
    writer = metadata.get(6)
    padded_plain = isinstance(writer, bytes) and writer.startswith(b"fastparquet-python version ")
    return root, selected, leaves, groups, footer, padded_plain


def _group_batches(file, group, root, selected, leaves, footer, padded_plain, *, batch_size=None, row_limit=None):
    paths = []
    columns = []
    totals = []
    selected_names = set(selected)
    for leaf, chunk in zip(leaves, group[1], strict=True):
        if leaf[0].name not in selected_names:
            continue
        for node in leaf:
            if node.annotation.startswith("unsupported:"):
                raise ValueError(f"Unsupported Parquet logical type in {node.name}: {node.annotation[12:]}")
        meta = chunk[3]
        if chunk.get(1) or meta[1] != leaf[-1].physical or meta[3] != [n.name.encode() for n in leaf]:
            raise ValueError("Invalid or external Parquet column")
        paths.append(leaf)
        columns.append(_pages(file, meta, leaf, footer, padded_plain=padded_plain))
        totals.append(meta[5])
    if columns and all(len(leaf) == 1 and leaf[0].repetition != 2 for leaf in paths) and all(
        map(_simple_path, paths)
    ):
        # Flat rows never span pages, so assemble one page window at a time.
        yield from _flat_batches(selected, paths, columns, group[3], batch_size, row_limit)
        return
    if columns and group[3] and all(map(_simple_path, paths)):
        first = [next(column, None) for column in columns]
        if any(page is None for page in first):
            raise ValueError("Missing Parquet data page")
        if all(len(page[0]) == total for page, total in zip(first, totals)):
            yield from _assemble(selected, paths, first, group[3], batch_size, row_limit)
            if any(next(column, None) is not None for column in columns):
                raise ValueError("Unexpected extra Parquet data page")
            return
        # Page boundaries can differ between leaves or split a repeated row.
        # Re-cut every leaf at the same row starts and assemble each window natively.
        columns = [chain((page,), column) for page, column in zip(first, columns)]
        yield from _window_batches(selected, paths, columns, group[3], batch_size, row_limit)
        return
    streams = []
    previous = None
    for leaf, column in zip(paths, columns):
        events = _events_from_pages(column, leaf)
        flat = len(leaf) == 1 and leaf[0].repetition != 2
        shared = None
        if previous is not None and previous[0] is leaf[0]:
            # Leaves come in schema order, so the preceding leaf of a column
            # shares the deepest ancestors with this one.
            prefix = []
            for a, b in zip(previous, leaf):
                if a is not b:
                    break
                prefix.append(a)
            shared = sum(n.repetition != 0 for n in prefix), sum(n.repetition == 2 for n in prefix)
        previous = leaf
        streams.append((leaf, flat, (e[2] for e in events) if flat else _leaf_rows(events), shared))
    nested = [n for n in root.children if n.name in selected_names and n.children]
    sentinel = object()
    count = group[3] if row_limit is None else row_limit
    for _ in range(count):
        row = {}
        events = None
        for leaf, flat, stream, shared in streams:
            value = next(stream, sentinel)
            if value is sentinel:
                raise ValueError("Short Parquet column")
            if flat:
                row[leaf[0].name] = value
                continue
            if shared is not None and not _siblings_agree(value, events, shared):
                raise ValueError("Inconsistent Parquet sibling levels")
            events = value
            _insert(row, leaf, value)
        for node in nested:
            row[node.name] = _normalize_field(node, row[node.name])
        yield [{name: row[name] for name in selected}]
    if row_limit is None and any(next(stream, sentinel) is not sentinel for _, _, stream, _ in streams):
        raise ValueError("Long Parquet column")


@lru_cache(maxsize=1)
def _reader_pool(pid):
    """Share bounded workers across scans; a forked child gets its own pool."""
    gil_enabled = not hasattr(sys, "_is_gil_enabled") or sys._is_gil_enabled()
    # Native pages decompress in parallel, but Python row materialization still
    # holds the GIL on regular CPython. Limit contention for that final step.
    workers = min(4 if gil_enabled else 16, os.cpu_count() or 1)
    return ThreadPoolExecutor(max_workers=workers, thread_name_prefix="datashoal")


class _ParquetDataset(Dataset):
    def __init__(self, path, columns):
        self.path = Path(path)
        self.columns = columns
        super().__init__(self._stream)

    def _row_count(self):
        """Read the row count from the footer; the reader checks it against every page."""
        with mapped_file(self.path) as file:
            groups = _metadata(file, self.columns)[3]
        return sum(group[3] for group in groups)

    def _stream(self):
        with closing(self._chunks(streaming=True)) as chunks:
            yield from chain.from_iterable(chunks)

    def _chunks(self, *, streaming, batch_size=1, prefix=None):
        with mapped_file(self.path) as file:
            root, selected, leaves, groups, footer, padded_plain = _metadata(file, self.columns)
            args = root, selected, leaves, footer, padded_plain
            partial = None
            if prefix is not None:
                for i, group in enumerate(groups):
                    if prefix <= group[3]:
                        groups = groups[: i + 1]
                        if prefix < group[3]:
                            partial = group
                        break
                    prefix -= group[3]

            row_chunk = _STREAM_ROW_CHUNK if streaming else None

            def read_group(handle, group, batch_size=None):
                return _group_batches(
                    handle, group, *args, batch_size=batch_size,
                    row_limit=prefix if group is partial else None,
                )

            def collect_group(group):
                with file.fork() as handle:
                    batches = read_group(handle, group)
                    rows = next(batches, [])
                    for batch in batches:
                        rows.extend(batch)
                    return rows

            projected_leaves = None
            if self.columns is not None:
                names = set(selected)
                indices = tuple(i for i, leaf in enumerate(leaves) if leaf[0].name in names)
                if len(indices) != len(leaves):
                    projected_leaves = indices

            def projected_bytes(group):
                if projected_leaves is None:
                    return group[2]
                return sum(group[1][i][3][6] for i in projected_leaves)

            def parallel(group):
                return projected_bytes(group) <= 4 << 20 and group[3] <= 4096

            if len(groups) < 2 or sum(map(projected_bytes, groups)) < 4 << 20:
                for group in groups:
                    yield from read_group(file, group, row_chunk)
                return
            remaining = iter(groups)
            if streaming and batch_size <= groups[0][3]:
                # A prefix confined to the first group opens no later groups.
                yield from read_group(file, next(remaining), row_chunk)
            pool = _reader_pool(os.getpid())
            for eligible, run in groupby(remaining, parallel):
                if not eligible:
                    for group in run:
                        yield from read_group(file, group, row_chunk)
                    continue
                pending = deque()
                try:
                    for group in islice(run, 8 if streaming else 16):
                        pending.append(pool.submit(collect_group, group))
                    for group in run:
                        yield pending.popleft().result()
                        pending.append(pool.submit(collect_group, group))
                    while pending:
                        yield pending.popleft().result()
                finally:
                    for future in pending:
                        future.cancel()
                    wait(pending)

    def take(self, count):
        """Read a prefix without assembling unused rows or scheduling later groups."""
        if count < 0:
            raise ValueError("count must be nonnegative")
        if count == 0:
            return []
        with closing(self._chunks(streaming=True, prefix=count)) as chunks:
            return list(islice(chain.from_iterable(chunks), count))

    def collect(self):
        rows = []
        for batch in self._chunks(streaming=False):
            rows.extend(batch)
        return rows

    def batches(self, size):
        if size < 1:
            raise ValueError("size must be positive")

        def groups():
            pending = []
            with closing(self._chunks(streaming=True, batch_size=size)) as chunks:
                for chunk in chunks:
                    start = 0
                    while start < len(chunk):
                        stop = min(len(chunk), start + size - len(pending))
                        pending.extend(chunk[start:stop])
                        start = stop
                        if len(pending) == size:
                            yield pending
                            pending = []
            if pending:
                yield pending

        return _Cursor(groups())


def _load(path, *, columns=None):
    """Return a repeatable row stream, optionally projecting top-level columns."""
    if isinstance(columns, str):
        raise TypeError("columns must be a sequence of column names")
    selected = tuple(columns) if columns is not None else None
    return _ParquetDataset(path, selected)


def _load_buffers(path, column):
    """Yield typed, read-only page buffers of one flat numeric column without null values."""
    with mapped_file(path) as file:
        root, _, leaves, groups, footer, padded_plain = _metadata(file, (column,))
        index = next(i for i, leaf in enumerate(leaves) if leaf[0].name == column)
        leaf = leaves[index]
        node = leaf[0]
        if (
            len(leaf) != 1
            or node.repetition == 2
            or node.physical not in _NUMBERS
            or node.annotation not in ("", "unsigned")
        ):
            raise ValueError("Expected a flat numeric Parquet column")
        column_path = [column.encode()]
        layout = _buffer_layout(node)
        # Consecutive tiny chunks can share positional reads. Restrict
        # read-ahead to single-column files to preserve projection. Even with
        # a larger I/O buffer, avoid extra copies for chunks of 16 KiB or more.
        buffered = (
            len(leaves) == 1 and len(groups) > 1
            and groups[0][1][index][3][7] < min(io.DEFAULT_BUFFER_SIZE, 16384)
        )
        # Older interpreters default to 8 KiB. Amortize positional reads
        # across more small groups when at least eight groups are available.
        buffer_size = io.DEFAULT_BUFFER_SIZE
        if len(groups) >= 8:
            buffer_size = max(buffer_size, 65536)
        with (io.BufferedReader(file, buffer_size) if buffered else nullcontext(file)) as reader:
            for group in groups:
                chunk = group[1][index]
                meta = chunk[3]
                if (
                    chunk.get(1)
                    or meta[1] != node.physical
                    or meta[3] != column_path
                    or meta[5] != group[3]
                ):
                    raise ValueError("Invalid numeric Parquet column")
                for _, defs, values, _ in _pages(
                    reader, meta, leaf, footer, buffer_layout=layout, padded_plain=padded_plain
                ):
                    if defs is not None and len(values) != len(defs):
                        raise ValueError("Numeric page buffers require non-null values")
                    if not isinstance(values, memoryview):
                        values = memoryview(array(layout[2], values)).toreadonly()
                    yield values


_TYPES = {"bool": 0, "int32": 1, "int64": 2, "float32": 4, "float64": 5, "binary": 6, "string": 6}


def _writer_node(name, spec, depth):
    if depth > _MAX_SCHEMA_DEPTH:
        raise ValueError("Parquet schema nested too deeply")
    if not isinstance(name, str) or not name:
        raise ValueError("Parquet field names must be nonempty strings")
    if isinstance(spec, list) and len(spec) == 1:
        # A LIST adds a repeated wrapper between the field and its element.
        element = _writer_node("element", spec[0], depth + 2)
        wrapper = Node("list", 2, None, "", (element,))
        return Node(name, 1, None, "list", (wrapper,))
    if isinstance(spec, dict) and spec:
        children = tuple(_writer_node(k, v, depth + 1) for k, v in spec.items())
        return Node(name, 1, None, "", children)
    if isinstance(spec, str) and spec in _TYPES:
        return Node(name, 1, _TYPES[spec], "string" if spec == "string" else "")
    raise ValueError(f"Unsupported Parquet field {name!r}: {spec!r}")


def _schema_entries(node, root=False):
    fields = []
    if node.physical is not None:
        fields.append((1, I32, node.physical))
    if not root:
        fields.append((3, I32, node.repetition))
    fields.append((4, BINARY, node.name.encode()))
    if node.children:
        fields.append((5, I32, len(node.children)))
    if node.annotation:
        fields.append((6, I32, {"string": 0, "list": 3}[node.annotation]))
    yield fields
    for child in node.children:
        yield from _schema_entries(child)


def _shred(node, values, reps, defs, depth, flat_names=None):
    """Walk each logical group once, sharing its repetition levels across its leaves."""
    if flat_names is not None:
        for present, levels in native().split_struct(values, None, flat_names, True):
            yield (), levels, present
        return
    if node.physical is not None:
        present = [value for value in values if value is not None]
        yield reps, defs, present
        return
    if node.annotation == "list":
        parts = native().split_list(tuple(values), tuple(reps), tuple(defs), depth)
        yield from _shred(node.children[0].children[0], *parts, depth + 1)
        return
    fields = tuple(child.name for child in node.children)
    for child, (column, levels) in zip(
        node.children, native().split_struct(tuple(values), tuple(defs), fields)
    ):
        yield from _shred(child, column, reps, levels, depth)


def _number_error(name, fmt, values):
    """Classify the first value struct.pack rejects: a non-number or an out-of-range number."""
    for value in values:
        try:
            struct.pack("<" + fmt, value)
        except (struct.error, OverflowError):
            # struct accepts __index__ for integer formats and also __float__ for floats.
            kind = type(value)
            if not hasattr(kind, "__index__") and (fmt in "iq" or not hasattr(kind, "__float__")):
                return TypeError(f"Expected {'integers' if fmt in 'iq' else 'numbers'} for {name}")
            return ValueError(f"Number out of range for {name}")
    return ValueError(f"Invalid numbers for {name}")


@lru_cache(maxsize=128)
def _plain_header(count, raw_size, packed_size):
    """Identical page shapes share immutable serialized V1 headers."""
    page = [(1, I32, count), (2, I32, 0), (3, I32, 3), (4, I32, 3)]
    return thrift.encode([(1, I32, 0), (2, I32, raw_size), (3, I32, packed_size), (5, STRUCT, page)])


def _column_layout(path, compression):
    """Prepare immutable schema fields once for every group in this file."""
    maxdef = maxrep = 0
    for node in path:
        maxdef += node.repetition != 0
        maxrep += node.repetition == 2
    fields = (
        (1, I32, path[-1].physical),
        (2, LIST, thrift.PLAIN_RLE),
        (3, LIST, (BINARY, tuple(node.name.encode() for node in path))),
        (4, I32, compression),
    )
    return path[-1], maxrep, maxdef, fields


def _column_levels(reps, defs, present, maxrep, maxdef):
    data = bytearray()
    for levels, maximum, at_maximum in (
        (reps, maxrep, None),
        (defs, maxdef, len(present)),
    ):
        if maximum:
            # Each maximum definition level contributes exactly one leaf
            # value. Repetition levels have no corresponding value count.
            if at_maximum is None:
                at_maximum = levels.count(maximum)
            if maximum == 1 and at_maximum == len(levels):
                data.extend(_dense_v1_prefix(len(levels)))
                continue
            if at_maximum == len(levels):
                encoded = thrift.varint(len(levels) * 2) + maximum.to_bytes(
                    (maximum.bit_length() + 7) // 8, "little"
                )
            else:
                encoded = codec.encode_levels(levels, maximum.bit_length())
            data.extend(struct.pack("<I", len(encoded)))
            data.extend(encoded)
    return data


@lru_cache(maxsize=128)
def _numeric_packer(count, fmt):
    return struct.Struct(f"<{count}{fmt}").pack


def _write_column(file, column, layout, compression, offset):
    reps, defs, present = column
    leaf, maxrep, maxdef, fields = layout
    # A dense flat column can write the cached level bytes directly.
    dense = not maxrep and maxdef == 1 and len(defs) == len(present)
    if dense:
        data = _dense_v1_prefix(len(defs))
    else:
        data = _column_levels(reps, defs, present, maxrep, maxdef)
    if leaf.physical == 6:
        body = codec.pack_arrays(present, leaf.annotation == "string")
    elif leaf.physical == 0:
        try:
            body = codec.pack_bools(tuple(present))
        except TypeError:
            raise TypeError(f"Expected booleans for {leaf.name}") from None
    else:
        fmt = _NUMBERS[leaf.physical]
        try:
            body = _numeric_packer(len(present), fmt)(*present)
        except (struct.error, OverflowError) as exc:
            raise _number_error(leaf.name, fmt, present) from exc
    raw_size = len(data) + len(body)
    if raw_size > _MAX_PAGE_BYTES or len(defs) > 16 << 20:
        raise ValueError("Parquet page too large, reduce row_group_size")
    if dense and not compression:
        # Reuse the serialized header and definition levels as one write.
        prefix = _dense_page_prefix(len(defs), len(body))
        file.write(prefix)
        size = packed_size = len(prefix) + len(body)
    else:
        if compression:
            body = gzip.compress(data + body, mtime=0)
            data = b""
        packed_size = len(data) + len(body)
        if packed_size > _MAX_PAGE_BYTES:
            raise ValueError("Parquet packed page too large, reduce row_group_size")
        header = _plain_header(len(defs), raw_size, packed_size)
        file.write(header)
        if data:
            file.write(data)
        packed_size += len(header)
        size = len(header) + raw_size
    file.write(body)
    meta = [
        *fields,
        (5, I64, len(defs)),
        (6, I64, size),
        (7, I64, packed_size),
        (9, I64, offset),
    ]
    return [(2, I64, offset), (3, STRUCT, meta)], size, packed_size


def _save(path, rows, *, schema, row_group_size=1024, compression="none"):
    """Atomically write row groups using an explicit mapping of names to types."""
    if (
        not isinstance(schema, dict)
        or not schema
        or row_group_size <= 0
        or compression not in ("none", "gzip")
    ):
        raise ValueError("Expected a nonempty schema, positive row_group_size and none/gzip compression")
    path = Path(path).absolute()
    root = _writer_node("schema", schema, 0)
    leaves = tuple(_paths(root))
    flat = all(len(path) == 1 for path in leaves)
    codec_id = 2 if compression == "gzip" else 0
    layouts = tuple(_column_layout(leaf, codec_id) for leaf in leaves)
    names = tuple(child.name for child in root.children) if flat else None
    groups = []
    footer_fields = [
        (1, I32, 1),
        (2, LIST, (STRUCT, list(_schema_entries(root, True)))),
        (3, I64, 0),
        (4, LIST, (STRUCT, groups)),
        (6, BINARY, b"DataShoal"),
    ]
    budget = thrift.remaining_items(footer_fields, thrift.MAX_METADATA_ITEMS)
    group_cost = None
    total = 0
    # Close a pass opened here before the error reaches the caller: a Dataset
    # source holds its file and mapping until then. A caller's iterator stays open.
    iterator = iter(rows)
    owned = closing(iterator) if iterator is not rows and hasattr(iterator, "close") else nullcontext()
    with owned, _atomic(path) as file:
        offset = file.write(b"PAR1")
        while batch := tuple(islice(iterator, row_group_size)):
            zeros = None
            if not flat:
                if any(not isinstance(row, dict) for row in batch):
                    raise ValueError("Expected Parquet rows to be dictionaries")
                zeros = [0] * len(batch)
            columns = _shred(root, batch, zeros, zeros, 0, names)
            chunks = []
            group_size = 0
            for layout, column in zip(layouts, columns, strict=True):
                chunk, size, packed = _write_column(file, column, layout, codec_id, offset)
                offset += packed
                chunks.append(chunk)
                group_size += size
            group = [(1, LIST, (STRUCT, chunks)), (2, I64, group_size), (3, I64, len(batch))]
            # Each group has the same leaves, paths and encodings. Only scalar
            # values vary, so charge the first group's item count for every group.
            if group_cost is None:
                group_cost = budget - thrift.remaining_items(group, budget - 1)
            budget -= group_cost
            if budget < 0:
                raise ValueError("Oversized compact metadata")
            groups.append(group)
            total += len(batch)
        footer_fields[2] = (3, I64, total)
        footer = thrift.encode(footer_fields, max_bytes=_MAX_FOOTER_BYTES)
        file.write(footer)
        file.write(struct.pack("<I4s", len(footer), b"PAR1"))
