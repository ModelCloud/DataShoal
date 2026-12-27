# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

"""Seeded, resource-limited differential tests for binary readers and writers (Linux/macOS)."""

import argparse
import base64
import io
import json
import os
import random
import resource
import secrets
import struct
import subprocess
import sys
import sysconfig
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch


def mutate(rng, payload):
    data = bytearray(payload)
    if not data:
        return rng.randbytes(1)
    pos = rng.randrange(len(data))
    operation = rng.randrange(4)
    if operation == 0:
        del data[pos:]
    elif operation == 1:
        data[pos:pos] = rng.randbytes(rng.randrange(1, 9))
    elif operation == 2:
        data[pos] ^= 1 << rng.randrange(8)
    else:
        data[pos : pos + 4] = rng.choice([bytes(4), b"\xff" * 4])
    return bytes(data)


def stretch(rng, data):
    """Re-encode the leading ULEB128 value of ``data`` in 1 to 6 bytes; return (data, valid)."""
    end = next(i for i, b in enumerate(data) if b < 128) + 1
    value = sum((b & 127) << (7 * i) for i, b in enumerate(data[:end]))
    length = max(end, rng.randrange(1, 7))
    groups = [(value >> (7 * i)) & 127 for i in range(length)]
    head = bytes(b | 128 for b in groups[:-1]) + bytes([groups[-1]])
    # Native, Arrow, parquet-java and Snappy read these 32-bit headers in at most five bytes.
    return head + data[end:], length <= 5


def outcome(fn):
    try:
        return True, fn()
    except (ValueError, EOFError):
        return False, None


def check_case(rng, root, native, pool):
    from datashoal import SafeTensors as st
    from datashoal import Parquet
    from datashoal import _compact, _jit, _parquet_codec
    from oracles import backends, python_oracles
    from test_torch_zip import zip_state_dict

    payload = rng.randbytes(rng.randrange(1, 97))
    offset = rng.randrange(len(payload))
    archive_bytes = zip_state_dict(payload, offset=offset, size=len(payload) - offset)
    src = root / "state_dict.bin"
    dst = root / "converted.safetensors"
    src.write_bytes(archive_bytes)
    assert st.convert_pytorch_zip(src, dst) == {"x": len(payload) - offset}
    with st.load(dst) as archive:
        assert archive.read("x") == payload[offset:]
    previous = dst.read_bytes()
    src.write_bytes(mutate(rng, archive_bytes))
    try:
        st.convert_pytorch_zip(src, dst)
    except ValueError:
        assert dst.read_bytes() == previous
    else:
        with st.load(dst) as archive:
            assert archive.read("x") == payload[offset:]

    count = rng.randrange(1, 129)
    bits = [rng.randrange(2) for _ in range(count)]
    encoded = native.encode_levels(bits, 1)
    assert native.binary_levels(encoded, count) == bytes(bits)
    # Writers such as DuckDB leave arbitrary bits after the last logical value,
    # including in whole trailing groups of the run. Only the length counts.
    groups = (count + 7) // 8 + rng.randrange(3)
    padded = native.encode_levels(bits + [rng.randrange(2) for _ in range(groups * 8 - count)], 1)
    assert native.binary_levels(padded, count) == bytes(bits)
    assert native.dictionary_values(b"\x01" + padded, ("a", "b"), count) == tuple("ab"[b] for b in bits)
    with python_oracles():
        assert _parquet_codec.hybrid(padded, 1, count) == bits
        assert _jit.oracles.binary_levels(padded, count) == bits
        assert tuple(_jit.oracles.dictionary_values(b"\x01" + padded, ("a", "b"), count)) == tuple(
            "ab"[b] for b in bits
        )
    mutated = mutate(rng, encoded)
    fast = outcome(lambda: native.binary_levels(mutated, count))
    with python_oracles():
        assert fast == outcome(lambda: bytes(_parquet_codec.hybrid(mutated, 1, count)))
        assert fast == outcome(lambda: bytes(_jit.oracles.binary_levels(mutated, count)))
    fast = outcome(lambda: native.dictionary_values(b"\x01" + mutated, ("a", "b"), count))
    with python_oracles():
        assert fast == outcome(lambda: tuple(_jit.oracles.dictionary_values(b"\x01" + mutated, ("a", "b"), count)))

    # The same run header in one to six bytes; every backend agrees on the five-byte limit.
    stretched, valid = stretch(rng, encoded)
    fast = outcome(lambda: native.binary_levels(stretched, count))
    assert fast == (valid, bytes(bits) if valid else None)
    with python_oracles():
        assert fast == outcome(lambda: bytes(_jit.oracles.binary_levels(stretched, count)))
        assert fast == outcome(lambda: bytes(_parquet_codec.hybrid(stretched, 1, count)))
    # Two-bit levels decode only in Python at runtime; they must reject the same headers.
    wide, valid = stretch(rng, native.encode_levels([3 * b for b in bits], 2))
    assert outcome(lambda: _parquet_codec.hybrid(wide, 2, count)) == (valid, [3 * b for b in bits] if valid else None)

    fields = _compact.encode([(1, _compact.BINARY, rng.randbytes(count)), (2, _compact.I64, count)])
    raw = mutate(rng, fields)

    def portable_fields():
        stream = io.BytesIO(raw)
        return _compact.fields(stream), stream.tell()

    assert outcome(lambda: native.compact_fields(raw)) == outcome(portable_fields)
    assert outcome(lambda: native.compact_fields(raw)) == outcome(lambda: _jit.oracles.compact_fields(raw))

    # A list<bool> or list<i32> below 60..66 structs straddles the nesting
    # limit: the list sits at depth levels + 1 and its elements one below it.
    levels = rng.randrange(60, 67)
    subtype = rng.choice((1, 2, 5))
    items = rng.randrange(3)
    markers = bytes(rng.choice((1, 2, 1, 2, 0, 7)) if subtype != 5 else 2 for _ in range(items))
    nested = b"\x1c" * levels + bytes([0x19, items << 4 | subtype]) + markers + b"\x00" * (levels + 1)
    valid = levels <= 63 and (not items or levels <= 62) and all(m in (1, 2) for m in markers)
    expected = outcome(lambda: native.compact_fields(nested))
    assert expected[0] == valid
    assert expected == outcome(lambda: _jit.oracles.compact_fields(nested))
    stream = io.BytesIO(nested)
    assert expected == outcome(lambda: (_compact.fields(stream), stream.tell()))

    # A complete literal gives both Snappy implementations a valid starting point.
    payload = rng.randbytes(rng.randrange(1, 60))
    snappy = bytes([len(payload), (len(payload) - 1) << 2]) + payload
    assert native.snappy(snappy, len(payload)) == payload
    block = mutate(rng, snappy)
    fast = outcome(lambda: native.snappy(block, len(payload)))
    with python_oracles():
        assert fast == outcome(lambda: _parquet_codec.snappy(block, len(payload)))
    block, valid = stretch(rng, snappy)
    fast = outcome(lambda: native.snappy(block, len(payload)))
    assert fast == (valid, payload if valid else None)
    with python_oracles():
        assert fast == outcome(lambda: _parquet_codec.snappy(block, len(payload)))

    from datashoal.xet import _lz4
    from test_native import lz4_program, snappy_program

    # Programs with near and overlapping copies reach the lane fast paths.
    block, expected = snappy_program(rng)
    assert native.snappy(block, len(expected)) == expected
    block = mutate(rng, block)
    fast = outcome(lambda: native.snappy(block, len(expected)))
    with python_oracles():
        assert fast == outcome(lambda: _parquet_codec.snappy(block, len(expected)))
    start = rng.randrange(4)
    region = rng.randbytes(start) + block + rng.randbytes(rng.randrange(4))
    fast = outcome(lambda: native.snappy_region(region, start, len(block), len(expected)))
    with python_oracles():
        assert fast == outcome(lambda: _jit.oracles.snappy_region(region, start, len(block), len(expected)))
    frame, expected = lz4_program(rng)
    assert native.lz4(frame, len(expected)) == expected
    frame = mutate(rng, frame)
    fast = outcome(lambda: native.lz4(frame, len(expected)))
    with python_oracles():
        assert fast == outcome(lambda: _lz4(frame, len(expected)))

    frame = (
        bytes.fromhex("04224d18604082")
        + ((1 << 31) + len(payload)).to_bytes(4, "little")
        + payload
        + bytes(4)
    )
    assert native.lz4(frame, len(payload)) == payload
    damaged_frame = mutate(rng, frame)
    fast = outcome(lambda: native.lz4(damaged_frame, len(payload)))
    with python_oracles():
        assert fast == outcome(lambda: _lz4(damaged_frame, len(payload)))

    # Both Xet entry points and their oracles share the chunk and start bounds.
    from datashoal._xet_upload import _boundary

    size = rng.choice([131072, 131073, rng.randrange(131075)])
    payload = rng.randbytes(size)
    frame = bytes.fromhex("04224d18604082") + ((1 << 31) | size).to_bytes(4, "little") + payload + bytes(4)
    # One-byte blocks with block checksums take 9 frame bytes each: 14676 fit
    # the 132096-byte frame cap and 14677 exceed it.
    blocks = rng.choice([14676, 14677, rng.randrange(14600, 14700)])
    checksummed = bytes.fromhex("04224d18504082") + b"\x01\x00\x00\x80\x07\x00\x00\x00\x00" * blocks + bytes(4)
    for frame, size, want in ((frame, size, payload), (checksummed, blocks, b"\x07" * blocks)):
        fast = outcome(lambda: native.lz4(frame, size))
        assert fast == ((True, want) if size <= 131072 and len(frame) <= 132096 else (False, None))
        with python_oracles():
            assert fast == outcome(lambda: _lz4(frame, size)), (size, len(frame))
    data = rng.randbytes(rng.randrange(20000))
    start = rng.randrange(-3, len(data) + 4)
    fast = outcome(lambda: native.chunk_boundary(data, start))
    with python_oracles():
        assert fast == outcome(lambda: _boundary(data, start)), (len(data), start)
    key = rng.randbytes(rng.choice([31, 32, 32, 33]))
    fast = outcome(lambda: native.blake3_keyed(data, key))
    with python_oracles():
        assert fast == outcome(lambda: _jit.oracles.blake3_keyed(data, key)), len(key)
    # BG4 regroups lanes of one decoded chunk; check against an independent grouping.
    size = rng.choice([0, 131072, 131073, rng.randrange(131074)])
    original = rng.randbytes(size)
    grouped = b"".join(original[lane::4] for lane in range(4))
    fast = outcome(lambda: native.bg4(grouped))
    assert fast == ((True, original) if size <= 131072 else (False, None)), size
    with python_oracles():
        assert fast == outcome(lambda: _jit.oracles.bg4(grouped)), size

    path = root / "weights.safetensors"
    limits = st.TensorLimits(
        max_header_bytes=2048,
        max_tensors=4,
        max_rank=4,
        max_materialized_bytes=512,
        max_chunk_bytes=64,
        max_file_bytes=4096,
    )
    weights = {f"w{i}": rng.randbytes(rng.randrange(120)) for i in range(rng.randrange(1, 5))}
    specs = {k: st.wire.TensorData("U8", (len(v),), v) for k, v in weights.items()}
    st.save(path, specs, limits=limits)
    with st.load(path, limits=limits) as archive:
        assert dict(zip(weights, pool.map(archive.read, weights))) == weights
        for key, value in weights.items():
            assert b"".join(archive.chunks(key, size=rng.randrange(1, 65))) == value
    layout = st.wire.layout(path, limits=limits)
    key = rng.choice(list(weights))
    left = rng.randrange(len(weights[key]) + 1)
    right = rng.randrange(left, len(weights[key]) + 1)
    with st.loads(
        st.dumps({"part": layout.select(key, rows=(left, right))}, limits=limits), limits=limits
    ) as archive:
        assert archive.read("part") == weights[key][left:right]
    data = path.read_bytes()
    if rng.randrange(2):
        path.write_bytes(mutate(rng, data))
    else:
        length = int.from_bytes(data[:8], "little")
        entries = json.loads(data[8 : 8 + length])
        entry = rng.choice(list(entries.values()))
        key = rng.choice(["shape", "data_offsets", "dtype"])
        entry[key] = rng.choice([[], {}, -1, [0, 1 << 63], [1] * 9, "F64", None])
        header = json.dumps(entries).encode()
        path.write_bytes(len(header).to_bytes(8, "little") + header + data[8 + length :])

    def read_weights():
        with st.load(path, limits=limits) as archive:
            return {k: archive.read(k) for k in archive.wire.tensors}

    fast = outcome(read_weights)
    with python_oracles():
        assert fast == outcome(read_weights)

    path = root / "rows.parquet"
    rows = [
        {"id": rng.randint(-100, 100), "labels": rng.choice([None, [], [None, "λ"], ["a", ""]])}
        for _ in range(rng.randrange(1, 15))
    ]
    Parquet.save(
        path,
        rows,
        schema={"id": "int32", "labels": ["string"]},
        compression=rng.choice(["none", "gzip"]),
        row_group_size=rng.randrange(1, 8),
    )
    count = rng.randrange(len(rows) + 2)
    assert Parquet.load(path).collect() == rows
    assert Parquet.load(path).take(count) == rows[:count]
    with python_oracles():
        assert list(Parquet.load(path)) == rows
        assert Parquet.load(path).take(count) == rows[:count]

    # Mix structs and lists up to the physical schema depth boundary.
    spec, value = "int32", rng.randrange(-100, 100)
    depth = 1
    while depth < 32:
        if depth < 31 and rng.randrange(2):
            spec, value = [spec], [value]
            depth += 2
        else:
            spec, value = {"field": spec}, {"field": value}
            depth += 1
    nested = [{"x": value}]
    for _, backend in backends():
        with backend:
            Parquet.save(path, nested, schema={"x": spec})
            assert Parquet.load(path).collect() == nested
            assert outcome(
                lambda: Parquet.save(path, [{"x": [value]}], schema={"x": [spec]})
            ) == (False, None)
            assert Parquet.load(path).collect() == nested

    # Spend the compact metadata budget across several rows of flat groups.
    group_count = rng.randrange(1, 8)
    rows = [{"id": rng.randrange(-1000, 1000)} for _ in range(group_count)]
    schema = {"id": "int64"}
    budget = 12 + 18 * group_count
    with patch.object(_compact, "MAX_METADATA_ITEMS", budget):
        Parquet.save(path, rows, schema=schema, row_group_size=1)
        saved = path.read_bytes()
        assert Parquet.load(path).collect() == rows
        with python_oracles():
            assert Parquet.load(path).collect() == rows
    with patch.object(_compact, "MAX_METADATA_ITEMS", budget - 1):
        assert outcome(lambda: Parquet.save(path, rows, schema=schema, row_group_size=1)) == (
            False, None
        )
        assert path.read_bytes() == saved

    # parquet-mr before 1.12 wrote dictionary_page_offset 0 without a dictionary.
    # Every backend ignores a dictionary offset that is not positive.
    from datashoal import parquet as parquet_module

    offset = rng.choice([0, -1, rng.randrange(-8, 0), -(1 << 40), rng.randrange(1, 4)])
    write_column = parquet_module._write_column

    def with_dictionary_offset(*args):
        chunk, size, packed = write_column(*args)
        chunk[1][2].append((11, _compact.I64, offset))
        return chunk, size, packed

    with patch.object(parquet_module, "_write_column", with_dictionary_offset):
        Parquet.save(path, rows, schema=schema, row_group_size=1)
    # Offsets 1..3 precede every data page and point into the file magic.
    want = (False, None) if 0 < offset < 4 else (True, rows)
    for _, backend in backends():
        with backend:
            assert outcome(lambda: Parquet.load(path).collect()) == want, offset

    # Point one group's chunk at another group's pages. Shared extents would
    # decode those pages once per footer reference, so both backends reject them.
    if group_count > 1:
        def entries(fields):
            def kind(value):
                if isinstance(value, int):
                    return _compact.I64, value
                if isinstance(value, bytes):
                    return _compact.BINARY, value
                if isinstance(value, dict):
                    return _compact.STRUCT, entries(value)
                return _compact.LIST, (kind(value[0])[0], [kind(v)[1] for v in value])
            return [(number, *kind(value)) for number, value in sorted(fields.items())]

        size = int.from_bytes(saved[-8:-4], "little")
        footer = _compact.fields(io.BytesIO(saved[-8 - size : -8]))
        source, target = rng.sample(range(group_count), 2)
        shared = footer[4][source][1][0][3]
        footer[4][target][1][0][3].update({7: shared[7], 9: shared[9]})
        raw = _compact.encode(entries(footer))
        path.write_bytes(saved[: -8 - size] + raw + struct.pack("<I4s", len(raw), b"PAR1"))
        for _, backend in backends():
            with backend:
                assert outcome(lambda: Parquet.load(path).collect()) == (False, None)
                assert outcome(lambda: Parquet.load(path).take(group_count)) == (False, None)

    from test_parquet import DUCKDB_PADDED_LEVELS, FASTPARQUET_PADDED_DICTIONARY, FASTPARQUET_PADDED_PLAIN

    for fixture, expected in (
        (DUCKDB_PADDED_LEVELS, [{"names": None}, {"names": ["a", "b"]}]),
        (FASTPARQUET_PADDED_PLAIN, [{"id": 1, "text": "a"}, {"id": 2, "text": "bb"}]),
        (FASTPARQUET_PADDED_DICTIONARY, [{"tag": t} for t in ("a", "bb", "a", None, "ccc")]),
    ):
        path.write_bytes(base64.b64decode(fixture))
        assert Parquet.load(path).collect() == expected
        with python_oracles():
            assert Parquet.load(path).collect() == expected

    # Random levels for x: [int64?] with an optional x. A repetition continues
    # a list only when both it and the previous entry define an element.
    from datashoal import parquet

    reps = [0] + [rng.randrange(2) for _ in range(rng.randrange(12))]
    defs = [rng.randrange(4) for _ in reps]
    present = [rng.randrange(100) for level in defs if level == 3]
    expected, items, previous = [], iter(present), 0
    for rep, level in zip(reps, defs):
        if rep and (previous < 2 or level < 2):
            expected = None
            break
        previous = level
        item = next(items) if level == 3 else None
        if rep:
            expected[-1]["x"].append(item)
        else:
            expected.append({"x": None if level == 0 else [] if level == 1 else [item]})
    with patch.object(parquet, "_shred", lambda *args: iter([(reps, defs, present)])):
        Parquet.save(path, [{}] * reps.count(0), schema={"x": ["int64"]})
    want = (False, None) if expected is None else (True, expected)
    for _, backend in backends():
        with backend:
            assert outcome(lambda: Parquet.load(path).collect()) == want
            assert outcome(lambda: list(Parquet.load(path))) == want

    # Alter a Parquet payload byte while preserving its index and page structure.
    from test_parquet import (
        ARROW,
        ARROW_LOGICAL_PREFIX,
        ARROW_SKIPPED_NULL,
        ARROW_WITH_BOOL_STRUCT,
        ARROW_WITH_FLOATS,
        ARROW_WITH_NULL_UTF8,
        ARROW_WITH_PADDED_INTEGERS,
        ARROW_UNDERFILLED_NESTED_BATCH,
        PARQUET,
        ROWS,
        int8_stream,
        shared_struct_schema,
        token_stream,
    )

    encoded = bytearray(base64.b64decode(PARQUET))
    encoded[28] ^= 1 << rng.randrange(8)
    path.write_bytes(encoded)
    fast = outcome(lambda: Parquet.load(path).collect())
    with python_oracles():
        assert fast == outcome(lambda: Parquet.load(path).collect())
    # Mutate any byte, including footer and page header structure; both
    # backends must reject malformed metadata with ValueError and agree.
    path.write_bytes(mutate(rng, base64.b64decode(PARQUET)))
    fast = outcome(lambda: Parquet.load(path).collect())
    with python_oracles():
        assert fast == outcome(lambda: Parquet.load(path).collect())

    from datashoal import ArrowIPC
    from datashoal.arrow import _arrow_values

    width, fmt = rng.choice([(4, "<i"), (8, "<q")])
    text = rng.choice([True, False])
    values = [rng.choice(["海", "", "one"]) if text else rng.randbytes(rng.randrange(5))
              for _ in range(rng.randrange(30))]
    payload = bytearray()
    offsets = bytearray(width)
    validity = bytearray((len(values) + 7) // 8) if rng.choice([True, False]) else None
    for i, value in enumerate(values):
        if validity is not None and rng.randrange(3) == 0:
            values[i] = None
            payload.extend(b"\xff")
        else:
            if validity is not None:
                validity[i // 8] |= 1 << (i % 8)
            payload.extend(value.encode() if text else value)
        offsets.extend(struct.pack(fmt, len(payload)))
    payload, offsets = bytes(payload), bytes(offsets)
    validity = bytes(validity) if validity is not None else None
    assert native.arrow_values(offsets, payload, width, text, validity) == values
    damaged = mutate(rng, offsets)
    fast = outcome(lambda: native.arrow_values(damaged, payload, width, text, validity))
    with python_oracles():
        assert _arrow_values(offsets, payload, width, text, validity) == values
        assert fast == outcome(lambda: _arrow_values(damaged, payload, width, text, validity))

    arrow = root / "rows.arrow"
    for fixture, columns, expected_rows in (
        (ARROW, None, ROWS),
        (ARROW, ["ids"], [{"ids": row["ids"]} for row in ROWS]),
        (ARROW_WITH_FLOATS, ["text"], [{"text": "a"}, {"text": "海"}]),
        (ARROW_WITH_NULL_UTF8, ["text"], [{"text": None}, {"text": "a"}]),
        (ARROW_WITH_BOOL_STRUCT, ["id"], [{"id": 41}, {"id": 42}, {"id": 43}]),
        (ARROW_WITH_PADDED_INTEGERS, None, [{"id": 41}, {"id": 42}, {"id": 43}]),
        (ARROW_UNDERFILLED_NESTED_BATCH, None, [{"x": [[1]]}, {"x": []}, {"x": [[2]]}]),
        (ARROW_SKIPPED_NULL, ["id"], [{"id": 42}]),
        (ARROW_LOGICAL_PREFIX, None, [
            {"id": 41, "text": "head", "ids": [[1], []]},
            {"id": 42, "text": "tail-text", "ids": [[2, 3]]},
            {"id": 43, "text": None, "ids": [[]]},
        ]),
    ):
        wire = base64.b64decode(fixture)
        arrow.write_bytes(wire)
        dataset = ArrowIPC.load(arrow, columns=columns)
        assert dataset.collect() == expected_rows
        count = rng.randrange(len(expected_rows) + 2)
        assert dataset.take(count) == expected_rows[:count]
        with python_oracles():
            assert dataset.take(count) == expected_rows[:count]
        # Sampling decodes only the selected rows of each batch.
        seed = rng.randrange(1 << 32)
        count = rng.randrange(len(expected_rows) + 1)
        want = random.Random(seed).sample(expected_rows, count)
        assert ArrowIPC.sample([arrow], count, rng=random.Random(seed), columns=columns) == want
        with python_oracles():
            assert ArrowIPC.sample([arrow], count, rng=random.Random(seed), columns=columns) == want
        # Vary all file truncation boundaries, including schema and batch frames.
        arrow.write_bytes(wire[: rng.randrange(len(wire))])
        ok, prefix = outcome(lambda: ArrowIPC.load(arrow, columns=columns).collect())
        if ok:
            assert prefix == expected_rows[: len(prefix)]

    # Row selections of a list<int32> and nullable utf8 batch, with intact and
    # mutated bodies: a valid sample matches the streamed rows, and native and
    # oracle agree on any mutation.
    wire, expected_rows = token_stream(rng.randrange(1, 64))
    seed, count = rng.randrange(1 << 32), rng.randrange(len(expected_rows) + 1)
    for data in (wire, mutate(rng, wire)):
        arrow.write_bytes(data)
        fast = outcome(lambda: ArrowIPC.sample([arrow], count, rng=random.Random(seed)))
        if data is wire:
            assert fast == (True, random.Random(seed).sample(expected_rows, count))
        with python_oracles():
            assert fast == outcome(lambda: ArrowIPC.sample([arrow], count, rng=random.Random(seed)))

    # Schemas whose struct levels share child tables. Every path through the
    # tree is one field visit, so a fanout above one must exhaust the
    # metadata-sized budget once the paths outnumber the 4-byte references.
    depth, fanout = rng.randrange(33), rng.randrange(1, 9)
    wire = shared_struct_schema(depth, fanout)
    references = sum(fanout**level for level in range(1, depth + 1)) + 1
    for data in (wire, mutate(rng, wire)):
        arrow.write_bytes(data)
        ok, rows = outcome(lambda: ArrowIPC.load(arrow, columns=[]).take(1))
        if data is wire:
            assert ok == (references <= (len(wire) - 16) // 4), (depth, fanout)
        if ok:
            assert rows == []

    # Batches whose data buffers may all name one body span. A shared body
    # stores one padded column, and decoding may not use more than that.
    rows, columns, shared = rng.randrange(20), rng.randrange(1, 6), rng.choice([True, False])
    wire = int8_stream(rows, columns=columns, shared=shared)
    for data in (wire, mutate(rng, wire)):
        arrow.write_bytes(data)
        ok, got = outcome(lambda: ArrowIPC.load(arrow).collect())
        if data is wire:
            assert ok == (not shared or rows * columns <= rows + -rows % 8), (rows, columns, shared)
            if ok:
                assert got == [{f"c{i}": (r if shared else i + r) % 100 for i in range(columns)} for r in range(rows)]


# CPython's pymalloc serves objects up to 512 bytes, which covers most fuzz inputs and
# outputs, from pooled arenas that AddressSanitizer sees as one allocation. Run the
# worker on the system allocator so ASan reports native overruns of those objects.
# Free-threaded CPython always allocates objects with mimalloc.
SYSTEM_MALLOC = not sysconfig.get_config_var("Py_GIL_DISABLED")


def worker(args):
    if SYSTEM_MALLOC and sys.getallocatedblocks():
        raise SystemExit("The fuzz worker must run with PYTHONMALLOC=malloc")
    resource.setrlimit(resource.RLIMIT_CPU, (args.timeout, args.timeout))
    resource.setrlimit(resource.RLIMIT_FSIZE, (8 << 20, 8 << 20))
    from datashoal._jit import native

    codec = native()
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(4) as pool:
        for i in range(args.cases):
            args.progress.write_text(str(args.seed + i))
            try:
                check_case(random.Random(args.seed + i), Path(tmp), codec, pool)
            except Exception as exc:
                raise RuntimeError(f"Replay with --seed {args.seed + i} --cases 1") from exc


def rss_kib(pid):
    if sys.platform.startswith("linux"):
        try:
            for line in Path(f"/proc/{pid}/status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    return int(line.split()[1])
        except FileNotFoundError:
            pass
        return 0
    result = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True)
    return int(result.stdout.strip() or 0)


def peak_kib(usage):
    """Peak RSS from a child's rusage; macOS reports bytes and Linux KiB."""
    return usage.ru_maxrss // 1024 if sys.platform == "darwin" else usage.ru_maxrss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--cases", type=int, default=100)
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--memory-mib", type=int, default=384)
    parser.add_argument("--progress", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.cases, args.timeout, args.memory_mib) < 1:
        parser.error("cases, timeout and memory must be positive")
    if args.worker:
        worker(args)
        return
    seed = args.seed if args.seed is not None else secrets.randbits(48)
    print(f"Fuzzing {args.cases} cases starting at seed {seed}", flush=True)
    # Warm the JIT outside the worker's resource budget, using the same interpreter.
    from datashoal._jit import native

    native()
    with tempfile.TemporaryDirectory() as tmp:
        progress = Path(tmp) / "seed"
        progress.write_text(str(seed))
        cmd = [
            sys.executable,
            "-X",
            "faulthandler",
            __file__,
            *sys.argv[1:],
            "--worker",
            "--seed",
            str(seed),
            "--progress",
            str(progress),
        ]
        env = {**os.environ, "PYTHONMALLOC": "malloc"} if SYSTEM_MALLOC else None
        with subprocess.Popen(cmd, env=env) as child:
            deadline = time.monotonic() + args.timeout
            reason = None
            try:
                while True:
                    # Reap the worker here: wait4 reports its peak RSS, which
                    # also covers allocations made and freed between samples.
                    pid, status, usage = os.wait4(child.pid, os.WNOHANG)
                    if pid:
                        child.returncode = os.waitstatus_to_exitcode(status)
                        if peak_kib(usage) > args.memory_mib * 1024:
                            reason = "exceeded RSS budget"
                        break
                    if time.monotonic() >= deadline or rss_kib(child.pid) > args.memory_mib * 1024:
                        reason = "exceeded time or RSS budget"
                        break
                    time.sleep(0.05)
            finally:
                if child.returncode is None:
                    child.kill()
                child.wait()
            if reason or child.returncode:
                current = progress.read_text() or seed
                raise SystemExit(
                    f"Fuzz worker {reason or f'exited with code {child.returncode}'}. "
                    f"Replay batch seed {seed}, or --seed {current} --cases 1"
                )


if __name__ == "__main__":
    main()
