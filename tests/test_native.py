# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

import concurrent.futures
import os
import random
import threading
import unittest

from datashoal import _blake3
from datashoal._gear import TABLE
from datashoal._jit import native

_native = native()


def _compact_varint(value):
    from datashoal._compact import varint

    return varint(value)


def json_header(rng):
    import json

    entries = {
        f"t{i}": {"dtype": "U8", "shape": [1] * rng.randrange(4), "data_offsets": [0, 1]}
        for i in range(rng.randrange(4))
    }
    if rng.randrange(2):
        entries["__metadata__"] = {str(i): "v" for i in range(rng.randrange(4))}
    return json.dumps(entries).encode()


def snappy_program(rng, size=None):
    """Return (raw block, expected bytes) using every tag kind, near and far copies."""
    out = bytearray()
    tags = bytearray()
    size = rng.randrange(1, 4000) if size is None else size
    while len(out) < size:
        room = size - len(out)
        if not out or rng.random() < 0.3:
            n = min(room, rng.choice([1, 2, 15, 16, 17, 60, 61, rng.randrange(1, 300)]))
            data = rng.randbytes(n)
            if n <= 60:
                tags.append((n - 1) << 2)
            else:
                width = (n - 1).bit_length() + 7 >> 3
                tags.append((59 + width) << 2)
                tags += (n - 1).to_bytes(width, "little")
            tags += data
            out += data
            continue
        offset = min(len(out), rng.choice([1, 2, 3, 7, 8, 9, 15, 16, 17, rng.randrange(1, 70000)]))
        kind = rng.choice([1, 2, 3]) if offset < 2048 else rng.choice([2, 3]) if offset < 65536 else 3
        n = min(room, rng.randrange(4, 12) if kind == 1 else rng.choice([1, 16, 17, 33, 64, rng.randrange(1, 65)]))
        if kind == 1 and n < 4:
            kind = 2
        if kind == 1:
            tags += bytes([(offset >> 8) << 5 | (n - 4) << 2 | 1, offset & 255])
        else:
            tags.append((n - 1) << 2 | kind)
            tags += offset.to_bytes(2 if kind == 2 else 4, "little")
        for _ in range(n):
            out.append(out[-offset])
    length = bytearray()
    value = len(out)
    while value >= 128:
        length.append(value & 127 | 128)
        value >>= 7
    length.append(value)
    return bytes(length + tags), bytes(out)


def lz4_program(rng, size=None):
    """Return (frame, expected bytes) of linked LZ4 blocks with overlapping matches."""
    out = bytearray()
    frame = bytearray.fromhex("04224d18404082")  # Linked blocks, 64 KiB maximum.
    size = rng.randrange(1, 20000) if size is None else size
    while len(out) < size:
        block = bytearray()
        target = min(size, len(out) + rng.randrange(1, 9000))
        while len(out) < target:
            literals = rng.randbytes(min(target - len(out), rng.choice([0, 1, 14, 15, 16, 40, 300])))
            if not out and not literals:
                literals = rng.randbytes(1)
            room = target - len(out) - len(literals)
            match = min(room, rng.choice([4, 5, 18, 19, 20, 33, 300])) if room >= 4 else 0
            token = min(len(literals), 15) << 4 | (min(match - 4, 15) if match else 0)
            block.append(token)
            if len(literals) >= 15:
                rest = len(literals) - 15
                while rest >= 255:
                    block.append(255)
                    rest -= 255
                block.append(rest)
            block += literals
            out += literals
            if not match:
                break
            offset = min(len(out), rng.choice([1, 2, 3, 7, 8, 15, 16, 17, rng.randrange(1, 65536)]))
            block += offset.to_bytes(2, "little")
            if match - 4 >= 15:
                rest = match - 4 - 15
                while rest >= 255:
                    block.append(255)
                    rest -= 255
                block.append(rest)
            for _ in range(match):
                out.append(out[-offset])
        frame += len(block).to_bytes(4, "little") + block
    frame += bytes(4)
    return bytes(frame), bytes(out)

class NativeTests(unittest.TestCase):
    def test_complete_dictionary_packed_runs(self):
        for width in (2, 4, 8):
            dictionary = tuple(object() for _ in range(1 << width))
            indices = [(i * 37 + 3) % len(dictionary) for i in range(16)]
            packed = sum(value << (i * width) for i, value in enumerate(indices))
            # One repeated index before the packed run offsets the output.
            data = bytes([width, 2, 0, 5]) + packed.to_bytes(2 * width, "little")
            for count in range(1, 17):
                expected = tuple(dictionary[i] for i in [0] + indices[:count])
                self.assertEqual(_native.dictionary_values(data, dictionary, count + 1), expected)
                with self.assertRaises(ValueError):
                    _native.dictionary_values(data[:-1], dictionary, count + 1)
            with self.assertRaises(ValueError):
                _native.dictionary_values(data, dictionary[:3], 17)

    def test_one_bit_dictionary_tail(self):
        dictionary = (object(), object())
        data = bytes([1, 5, 0x96, 0xff])
        for count in range(8, 17):
            expected = tuple(dictionary[(0xff96 >> i) & 1] for i in range(count))
            self.assertEqual(_native.dictionary_values(data, dictionary, count), expected)
            with self.assertRaises(ValueError):
                _native.dictionary_values(data[:-1], dictionary, count)
        with self.assertRaises(ValueError):
            _native.dictionary_values(data, dictionary[:1], 16)

    def test_binary_level_byte_input(self):
        from datashoal import _parquet_codec  # noqa: F401 - Register the level oracles.
        from datashoal._jit import oracles

        for count in (*range(18), 511, 512, 513):
            levels = bytes(i % 3 == 1 for i in range(count))
            self.assertEqual(_native.encode_levels(levels, 1), oracles.encode_levels(levels, 1))
        levels = bytes((byte >> bit) & 1 for byte in range(256) for bit in range(8))
        self.assertEqual(_native.encode_levels(levels, 1), oracles.encode_levels(levels, 1))
        for position in range(17):
            with self.assertRaises(ValueError):
                _native.encode_levels(bytes(position) + b"\xff" + bytes(16 - position), 1)

    def test_packed_level_byte_boundaries(self):
        from datashoal import _parquet_codec  # noqa: F401 - Register the level oracles.
        from datashoal._jit import oracles

        rng = random.Random(421)
        for width in range(1, 9):
            threshold = max(256, 16 << width)
            for count in range(threshold - 1, threshold + 17):
                levels = [rng.randrange(1 << width) for _ in range(count)]
                encoded = oracles.encode_levels(levels, width)
                self.assertEqual(_native.encode_levels(levels, width), encoded)
                # Strip the variable-length header and omit all padding bytes.
                payload = encoded[-((count + 7) // 8 * width):]
                raw = payload[:(count * width + 7) // 8]
                self.assertEqual(_native.unpack_bits(raw, width, count), levels)
                with self.assertRaises(ValueError):
                    _native.unpack_bits(raw[:-1], width, count)
            for pos in range(8, 16):
                values = [1] * 24
                values[pos] = False
                self.assertEqual(_native.encode_levels(values, width), oracles.encode_levels(values, width))
                for bad in (-1, 1 << width, 1 << 80):
                    values[pos] = bad
                    with self.assertRaises(ValueError):
                        _native.encode_levels(values, width)
        self.assertEqual(_native.unpack_bits(b"", 0, 257), [0] * 257)

    def test_shared_immutable_inputs(self):
        data = random.Random(73).randbytes(131072)
        key = bytes(range(32))
        expected = _blake3.keyed(data, key)
        start = threading.Barrier(4)
        def hash_it(_):
            start.wait(timeout=5)
            return _native.blake3_keyed(data, key)
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            self.assertEqual(list(pool.map(hash_it, range(4))), [expected]*4)
        with self.assertRaises(TypeError):
            _native.blake3_keyed(bytearray(data), key)

    def test_chunk_boundaries(self):
        data = random.Random(42).randbytes(300000)
        for start in (0, 400, 149325, len(data)-8192, len(data)-1, len(data)):
            end = min(start+131072, len(data))
            state = 0
            for i in range(start+8192-64, end):
                state = ((state << 1) + TABLE[data[i]]) & 0xffffffffffffffff
                if i+1 >= start+8192 and state >> 48 == 0:
                    end = i+1
                    break
            self.assertEqual(_native.chunk_boundary(data, start), end)

    def test_lz4_rejects_invalid_extents(self):
        hdr = bytes.fromhex("04224d18604082")
        for block in (b"\x00\x00\x00", b"\xf0\xff", b"\x10a\x02\x00", b"\x10a\x01\x00"):
            frame = hdr + len(block).to_bytes(4,"little") + block + bytes(4)
            with self.assertRaises(ValueError):
                _native.lz4(frame, 1)

    def test_binary_levels_full_groups_and_tail(self):
        packed = bytes(range(256))
        # Three repeated ones offset the packed output. Header 513 encodes 256 groups.
        data = bytes([6, 1, 129, 4]) + packed
        expected = bytes([1] * 3 + [(b >> j) & 1 for b in packed for j in range(8)])
        for trimmed in range(17):
            count = len(expected) - trimmed
            self.assertEqual(_native.binary_levels(data, count), expected[:count])
            with self.assertRaises(ValueError):
                _native.binary_levels(data[:-1], count)

    def test_binary_levels_and_snappy_bounds(self):
        self.assertEqual(_native.binary_levels(bytes([3, 5]), 3), bytes([1, 0, 1]))
        self.assertEqual(_native.binary_levels(bytes([4, 1, 2, 0]), 3), bytes([1, 1, 0]))
        for data, count in [(b"", -1), (b"", 1 << 25), (bytes([2, 3]), 1),
                            (bytes([7, 0]), 1), (bytes([0]), 2), (bytes([2, 1, 0]), 1)]:
            with self.assertRaises(ValueError):
                _native.binary_levels(data, count)
        for start, length in [(-1, 1), (1, 1), (0, 0), (0, 2)]:
            with self.assertRaises(ValueError):
                _native.snappy_region(bytes(1), start, length, 0)
        with self.assertRaises(ValueError):
            _native.snappy(bytes(1), 256 << 20)
        with self.assertRaises(ValueError):
            _native.records((), (), 0, 1 << 32)

    def test_run_and_snappy_headers_are_32_bit_varints(self):
        from datashoal import _parquet_codec
        from datashoal._jit import oracles

        def overlong(value, length):
            # Pad a ULEB128 value with zero continuation groups to ``length`` bytes.
            out = bytearray()
            for _ in range(length - 1):
                out.append(128 | (value & 127))
                value >>= 7
            return bytes(out + bytes([value]))

        # Parquet RLE headers and the Snappy preamble are 32-bit ULEB128 values:
        # Arrow, parquet-java and Snappy read at most five bytes, as the native code does.
        for length, valid in ((1, True), (5, True), (6, False), (10, False)):
            rle = overlong(2, length) + b"\x01"  # one RLE value of 1
            snappy = overlong(3, length) + b"\x08abc"
            calls = (
                (lambda: bytes(_native.binary_levels(rle, 1)), b"\x01"),
                (lambda: bytes(oracles.binary_levels(rle, 1)), b"\x01"),
                (lambda: _parquet_codec.hybrid(rle, 1, 1), [1]),
                (lambda: _parquet_codec.hybrid(rle, 2, 1), [1]),
                (lambda: tuple(_native.dictionary_values(b"\x01" + rle, ("a", "b"), 1)), ("b",)),
                (lambda: tuple(oracles.dictionary_values(b"\x01" + rle, ("a", "b"), 1)), ("b",)),
                (lambda: _native.snappy(snappy, 3), b"abc"),
                (lambda: _parquet_codec.snappy.oracle(snappy, 3), b"abc"),
                (lambda: oracles.snappy_region(snappy, 0, len(snappy), 3), b"abc"),
            )
            for index, (call, expected) in enumerate(calls):
                with self.subTest(length=length, call=index):
                    if valid:
                        self.assertEqual(call(), expected)
                    else:
                        with self.assertRaises(ValueError):
                            call()

    def test_copy_lanes_match_python_oracles(self):
        from datashoal import _parquet_codec
        from datashoal.xet import _lz4

        rng = random.Random(2026)
        for size in (1, 15, 16, 17, 79, 80, 81, 200, 4096, None, None, None):
            block, expected = snappy_program(rng, size)
            self.assertEqual(_native.snappy(block, len(expected)), expected)
            self.assertEqual(_parquet_codec.snappy.oracle(block, len(expected)), expected)
            frame, expected = lz4_program(rng, size)
            self.assertEqual(_native.lz4(frame, len(expected)), expected)
            self.assertEqual(_lz4.oracle(frame, len(expected)), expected)
            for cut in (1, 2, 17):
                with self.assertRaises(ValueError):
                    _native.snappy(block[:-cut], len(expected)) if len(block) > cut else _native.snappy(b"", 1)

    def test_every_python_oracle_names_a_native_method(self):
        import datashoal._xet_upload
        import datashoal.arrow
        import datashoal.parquet
        import datashoal.safetensors
        import datashoal.xet  # noqa: F401
        from datashoal._jit import oracles

        registered = set(dir(oracles))
        self.assertGreaterEqual(registered, {
            "arrow_values", "bg4", "binary_levels", "blake3_keyed", "byte_arrays", "chunk_boundary",
            "compact_fields", "dictionary_values", "encode_levels", "lz4", "pack_arrays", "records",
            "snappy", "snappy_region", "split_list", "split_struct", "unpack_bits", "wire_check_header",
        })
        for name in registered:
            self.assertTrue(callable(getattr(_native, name)), name)
        with self.assertRaisesRegex(AttributeError, "no Python oracle"):
            oracles.wire_read

    def test_python_oracles_match_native(self):
        import io

        from datashoal import _compact, safetensors
        from datashoal._jit import oracles
        from oracles import python_oracles

        def outcome(fn, normalize=lambda value: value):
            try:
                return True, normalize(fn())
            except (ValueError, EOFError, TypeError) as exc:
                # Compare error categories; EOFError is the native reader's truncation signal.
                kinds = (UnicodeDecodeError, ValueError, TypeError)
                return False, next((kind for kind in kinds if isinstance(exc, kind)), ValueError)

        def same(name, *args, normalize=lambda value: value):
            expected = outcome(lambda: getattr(_native, name)(*args), normalize)
            with python_oracles():
                actual = outcome(lambda: getattr(oracles, name)(*args), normalize)
            self.assertEqual(actual, expected, (name, args))
            return expected

        rng = random.Random(6620)
        for _ in range(200):
            text = rng.random() < 0.5
            values = ["", "α", "abc"] if text else [b"", b"\x00", bytes(range(9))]
            items = [rng.choice(values) for _ in range(rng.randrange(6))]
            packed = _native.pack_arrays(items, text)
            same("pack_arrays", items, text, normalize=bytes)
            same("byte_arrays", packed, len(items), text, normalize=list)
            same("byte_arrays", packed[: rng.randrange(len(packed) + 1)], len(items), text, normalize=list)
            if text:
                same("byte_arrays", b"\x01\x00\x00\x00\xff", 1, True, normalize=list)

            width = rng.randrange(1, 9)
            levels = [rng.randrange(1 << width) for _ in range(rng.randrange(40))]
            encoded = same("encode_levels", levels, width, normalize=bytes)[1]
            # Values outside [0, 2**width), widths outside 1..32 and non-integers are rejected.
            for bad, bad_width in (
                (levels + [1 << width], width), (levels + [-1], width), (levels + [1.0], width),
                (levels, 0), (levels, 33),
            ):
                same("encode_levels", bad, bad_width, normalize=bytes)
            same("unpack_bits", encoded[1:], width, len(levels), normalize=list)
            bits = [rng.randrange(2) for _ in range(rng.randrange(1, 40))]
            binary = _native.encode_levels(bits, 1)
            for data in (binary, binary[:-1], bytes([rng.randrange(256)]) + binary[1:]):
                same("binary_levels", data, len(bits), normalize=bytes)
                dictionary = ("a", "b", "c")[: rng.randrange(1, 4)]
                same("dictionary_values", b"\x01" + data, dictionary, len(bits), normalize=tuple)

            names = ("a", "b")
            columns = ([rng.randrange(9) for _ in range(5)], [rng.choice([None, "x"]) for _ in range(5)])
            start = rng.randrange(6)
            same("records", names, tuple(map(tuple, columns)), start, rng.randrange(6 - start))

            rows = tuple(rng.choice([None, [], [1, None], (2,), "bad"]) for _ in range(rng.randrange(6)))
            reps = tuple(rng.randrange(2) for _ in rows)
            defs = tuple(rng.randrange(1, 3) for _ in rows)
            same("split_list", rows, reps, defs, rng.randrange(3), normalize=lambda r: tuple(map(list, r)))
            structs = tuple(rng.choice([None, {}, {"a": 1}, {"a": None, "b": "x"}, {"c": 1}])
                            for _ in range(rng.randrange(6)))
            same("split_struct", structs, tuple(rng.randrange(3) for _ in structs), names,
                 normalize=lambda r: [(list(c), list(d)) for c, d in r])

            compact = _compact.encode([(1, _compact.BINARY, rng.randbytes(rng.randrange(9))),
                                       (2, _compact.I64, rng.randrange(-99, 99))])
            for data in (compact, compact[: rng.randrange(len(compact))]):
                same("compact_fields", data)
            payload = rng.randbytes(rng.randrange(1, 60))
            block = bytes([len(payload), (len(payload) - 1) << 2]) + payload
            region = rng.randbytes(3) + block + rng.randbytes(2)
            same("snappy_region", region, 3, len(block), len(payload))
            same("snappy_region", region, 3, len(block) - 1, len(payload))

            header = json_header(rng)
            limits = (rng.randrange(1, 4), rng.randrange(1, 4), rng.randrange(1, 4))
            for raw in (header, header[: rng.randrange(1, len(header))]):
                same("wire_check_header", raw, *limits)
        self.assertIs(oracles.wire_check_header, safetensors._check_header)
        self.assertEqual(oracles.compact_fields(compact), _native.compact_fields(compact))
        self.assertEqual(_compact.fields(io.BytesIO(compact)), _native.compact_fields(compact)[0])

    def test_header_oracle_enforces_native_argument_limits(self):
        import datashoal.safetensors  # noqa: F401
        from datashoal._jit import oracles

        def outcome(fn):
            try:
                return fn()
            except Exception as exc:
                return type(exc)

        # The JSON header format caps the encoded header at 100,000,000 bytes.
        at_cap = b"{" + b" " * (100_000_000 - 2) + b"}"
        cases = [
            (b"{}", 0, 0, 0),
            (b"{}", -1, 1, 1),
            (b"{}", 1, -1, 1),
            (b"{}", 1, 1, -1),
            (b"{}", True, 1, 1),
            (b"{}", 1.0, 1, 1),
            (b"{}", 1, "1", 1),
            (b"{}", 1, 1, 1 << 64),
            (b"{}", -(1 << 64), 1, 1),
            (bytearray(b"{}"), 1, 1, 1),
            (memoryview(b"{}"), 1, 1, 1),
            (at_cap, 1, 1, 1),
            (at_cap + b" ", 1, 1, 1),
        ]
        for raw, *limits in cases:
            with self.subTest(raw=type(raw).__name__, size=len(raw), limits=limits):
                fast = outcome(lambda: _native.wire_check_header(raw, *limits))
                self.assertEqual(outcome(lambda: oracles.wire_check_header(raw, *limits)), fast)
        # The comparisons above must not pass vacuously at the size limit.
        self.assertIsNone(_native.wire_check_header(at_cap, 1, 1, 1))
        self.assertIs(outcome(lambda: _native.wire_check_header(at_cap + b" ", 1, 1, 1)), ValueError)

    def test_parquet_oracles_enforce_native_argument_limits(self):
        import datashoal._parquet_codec  # noqa: F401
        from datashoal._jit import oracles

        def plain(value):
            # Compare structure, not container types: natives build tuples where oracles build lists.
            if isinstance(value, (list, tuple, map)):
                return [plain(item) for item in value]
            return value

        def outcome(fn):
            try:
                return plain(fn())
            except Exception as exc:
                # Truncated is the oracle's ValueError for a short stream.
                return ValueError if isinstance(exc, ValueError) else type(exc)

        cap = 1 << 24
        # One RLE run of zeros covering cap + 1 levels or indices.
        long_run = _compact_varint((cap + 1) * 2) + b"\x00"
        cases = [
            # Page decoders hold at most 2**24 values and require bytes.
            ("unpack_bits", bytes(cap // 8), 1, cap),
            ("unpack_bits", bytes(cap // 8 + 1), 1, cap + 1),
            ("unpack_bits", b"", 0, cap + 1),
            ("unpack_bits", bytearray(1), 1, 1),
            ("byte_arrays", b"", -1, False),
            ("byte_arrays", bytearray(4), 1, False),
            ("binary_levels", long_run, cap + 1),
            ("binary_levels", b"", -1),
            ("binary_levels", bytearray(b"\x02\x00"), 1),
            ("dictionary_values", b"\x01" + long_run, ("a",), cap + 1),
            ("dictionary_values", b"\x00", ("a",), -1),
            ("dictionary_values", bytearray(b"\x00\x02\x00"), ("a",), 1),
            # Snappy pages decode to at most 256 MiB from a nonempty read-only region.
            ("snappy", b"\x00", (256 << 20) + 1),
            ("snappy", b"\x00", -1),
            ("snappy", bytearray(b"\x00"), 0),
            ("snappy_region", b"\x00", 0, 1, 0),
            ("snappy_region", b"\x00", 0, 0, 0),
            ("snappy_region", b"\x00", -1, 1, 0),
            ("snappy_region", b"\x00", 0, 2, 0),
            ("snappy_region", bytearray(b"\x00"), 0, 1, 0),
            ("snappy_region", memoryview(b"\x00"), 0, 1, 0),
            # Records slice equal-length column tuples, at most 2**24 rows.
            ("records", ("a",), ((1, 2),), 0, 2),
            ("records", ("a",), ((1, 2),), 1, 2),
            ("records", ("a",), ((1, 2),), -1, 1),
            ("records", ("a",), ((1, 2),), 0, -1),
            ("records", ("a",), ([1, 2],), 0, 1),
            ("records", ("a", "b"), ((1,),), 0, 1),
            ("records", ["a"], ((1,),), 0, 1),
            ("records", (), (), 0, cap + 1),
            # Shredding takes parallel tuples of nonnegative integer levels.
            ("split_list", ([1],), (0,), (0,), 0),
            ("split_list", ([1],), (0,), (-1,), 0),
            ("split_list", ([1],), (0,), (2**31 - 2,), 0),
            ("split_list", ([1],), (0,), (1.0,), 0),
            ("split_list", ([1],), (0,), (1 << 70,), 0),
            ("split_list", ([1],), (0,), (0,), -1),
            ("split_list", ([1],), (0,), (0,), 2**31 - 1),
            ("split_list", ([1],), (0,), (0,), 2**31),
            ("split_list", ([1],), (0,), (0, 1), 0),
            ("split_list", ([1],), (0, 1), (0,), 0),
            ("split_list", [[1]], (0,), (0,), 0),
            ("split_struct", ({"a": 1},), (0,), ("a",)),
            ("split_struct", ({"a": 1},), (-1,), ("a",)),
            ("split_struct", ({"a": 1},), (2**31 - 1,), ("a",)),
            ("split_struct", ({"a": 1},), (1.0,), ("a",)),
            ("split_struct", ({"a": 1},), (1 << 70,), ("a",)),
            ("split_struct", ({"z": 1}, {"a": 1}), (0, 1.0), ("a",)),
            ("split_struct", ({"a": 1}, 7), (1.0, 0), ("a",)),
            ("split_struct", ({"a": 1},), (0, 1), ("a",)),
            ("split_struct", [{"a": 1}], (0,), ("a",)),
        ]
        for name, *args in cases:
            with self.subTest(name=name, args=[a if isinstance(a, int) else type(a).__name__ for a in args]):
                fast = outcome(lambda: getattr(_native, name)(*args))
                self.assertEqual(outcome(lambda: getattr(oracles, name)(*args)), fast)
        # The comparisons above must not pass vacuously at the count limits.
        self.assertEqual(len(_native.unpack_bits(bytes(cap // 8), 1, cap)), cap)
        self.assertEqual(_native.records((), (), 0, cap), [{}] * cap)
        self.assertEqual(_native.split_list(([1],), (0,), (2**31 - 3,), 0)[2], [2**31 - 1])

    def test_xet_oracles_enforce_native_argument_limits(self):
        import datashoal._xet_upload
        import datashoal.xet  # noqa: F401
        from datashoal._jit import oracles

        def outcome(fn):
            try:
                return fn()
            except Exception as exc:
                return type(exc)

        def frame(payload):
            # One uncompressed block in a linked-block, 64 KiB-maximum frame.
            return (
                bytes.fromhex("04224d18604082")
                + ((1 << 31) | len(payload)).to_bytes(4, "little")
                + payload
                + bytes(4)
            )

        def checksummed(tail):
            # 1-byte uncompressed blocks with block checksums: 9 frame bytes per
            # output byte, so the frame outgrows its 129 KiB cap before the output does.
            blocks = [b"\x01"] * 14675 + [b"\x02" * tail]
            body = b"".join(((1 << 31) | len(b)).to_bytes(4, "little") + b + bytes(4) for b in blocks)
            return bytes.fromhex("04224d18504082") + body + bytes(4), b"".join(blocks)

        small, large = checksummed(2), checksummed(3)
        data = random.Random(11).randbytes(20000)
        cases = [
            # Xet chunks decode to at most 128 KiB from at most 129 KiB.
            ("lz4", frame(bytes(131072)), 131072),
            ("lz4", frame(bytes(131073)), 131073),
            ("lz4", small[0], len(small[1])),
            ("lz4", large[0], len(large[1])),
            ("lz4", frame(b"a"), -1),
            ("lz4", bytearray(frame(b"a")), 1),
            # A chunk starts inside the buffer or at its end, never before or past it.
            ("chunk_boundary", data, 0),
            ("chunk_boundary", data, len(data)),
            ("chunk_boundary", data, len(data) + 1),
            ("chunk_boundary", data, -1),
            ("chunk_boundary", data, -5000),
            ("chunk_boundary", bytearray(data), 0),
            ("blake3_keyed", data, bytes(32)),
            ("blake3_keyed", data, bytes(31)),
            ("blake3_keyed", data, bytes(33)),
            ("blake3_keyed", bytearray(data), bytes(32)),
            ("blake3_keyed", data, bytearray(32)),
            # BG4 regroups one decoded Xet chunk of at most 128 KiB.
            ("bg4", bytes(131072)),
            ("bg4", bytes(131073)),
            ("bg4", b""),
            ("bg4", bytearray(16)),
        ]
        for name, *args in cases:
            with self.subTest(name=name, args=[a if isinstance(a, int) else len(a) for a in args]):
                fast = outcome(lambda: getattr(_native, name)(*args))
                self.assertEqual(outcome(lambda: getattr(oracles, name)(*args)), fast)
        # The comparisons above must not pass vacuously at the size limit.
        self.assertEqual(_native.lz4(frame(bytes(131072)), 131072), bytes(131072))
        self.assertIs(outcome(lambda: _native.lz4(frame(bytes(131073)), 131073)), ValueError)
        self.assertEqual((len(small[0]), len(large[0])), (132096, 132097))
        self.assertEqual(_native.lz4(small[0], len(small[1])), small[1])
        self.assertIs(outcome(lambda: _native.lz4(large[0], len(large[1]))), ValueError)
        self.assertEqual(_native.bg4(bytes(131072)), bytes(131072))
        self.assertIs(outcome(lambda: _native.bg4(bytes(131073))), ValueError)

    def test_bg4_restores_interleaved_lanes(self):
        from datashoal._jit import oracles

        data = random.Random(12).randbytes(131072)
        for size in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 4097, 65535, 131071, 131072):
            original = data[:size]
            # Lane k stores bytes k, k + 4, ... of the original chunk, lanes in order.
            grouped = b"".join(original[lane::4] for lane in range(4))
            with self.subTest(size=size):
                self.assertEqual(_native.bg4(grouped), original)
                self.assertEqual(oracles.bg4(grouped), original)

    def test_blake3_lane_boundaries(self):
        data = random.Random(5).randbytes(70000)
        key = bytes(range(32))
        for size in (0, 1, 64, 1023, 1024, 1025, 2048, 4095, 4096, 4097, 8191, 8192, 8193, 12288, 16384, 69999):
            self.assertEqual(_native.blake3_keyed(data[:size], key), _blake3.keyed(data[:size], key), size)

    def test_chunk_scan_lengths(self):
        rng = random.Random(8)
        for length in (8190, 8191, 8192, 8193, 70000, 131072, 140000):
            data = rng.randbytes(length)
            for start in (0, 3):
                end = min(start + 131072, len(data))
                state = 0
                for i in range(start + 8192 - 64, end):
                    state = ((state << 1) + TABLE[data[i]]) & 0xFFFFFFFFFFFFFFFF
                    if i + 1 >= start + 8192 and state >> 48 == 0:
                        end = i + 1
                        break
                self.assertEqual(_native.chunk_boundary(data, start), end)

    def test_pack_arrays_leaves_strings_unchanged(self):
        import sys

        values = ["ascii", "latin \xe9", "\u4e2d\u6587" * 100, "\U0001f600", ""]
        sizes = [sys.getsizeof(v) for v in values]
        packed = _native.pack_arrays(values, True)
        expected = b"".join(len(v.encode()).to_bytes(4, "little") + v.encode() for v in values)
        self.assertEqual(packed, expected)
        # Encoding must not attach CPython's cached UTF-8 copy to caller strings.
        self.assertEqual([sys.getsizeof(v) for v in values], sizes)
        # A UTF-8 copy CPython already attached is reused verbatim.
        import ctypes

        cached = ["".join(map(chr, range(0x4E00, 0x4E40))), "caf\xe9 " * 9]
        ctypes.pythonapi.PyUnicode_AsUTF8.argtypes = [ctypes.py_object]
        ctypes.pythonapi.PyUnicode_AsUTF8.restype = ctypes.c_void_p
        for value in cached:
            ctypes.pythonapi.PyUnicode_AsUTF8(value)
        expected = b"".join(len(v.encode()).to_bytes(4, "little") + v.encode() for v in cached)
        self.assertEqual(_native.pack_arrays(cached, True), expected)
        with self.assertRaises(UnicodeEncodeError):
            _native.pack_arrays(["ok", "\ud800"], True)
        with self.assertRaises(TypeError):
            _native.pack_arrays([b"x"], True)

    @unittest.skipIf(os.name == "nt", "POSIX reader unavailable")
    def test_wire_read_parallel_and_truncated(self):
        import tempfile

        data = random.Random(4).randbytes(1 << 20) * 40  # Crosses the parallel threshold.
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "t.bin")
            with open(path, "wb") as handle:
                handle.write(data)
            fd = os.open(path, os.O_RDONLY)
            try:
                for start, size in ((0, len(data)), (12345, len(data) - 12345 - 7), (1, 33 << 20)):
                    self.assertEqual(_native.wire_read(fd, start, size, False), data[start : start + size])
                    copy = _native.wire_read(fd, start, size, True, 1 << 20)
                    self.assertIsInstance(copy, bytearray)
                    self.assertEqual(copy, data[start : start + size])
                with self.assertRaises(ValueError):
                    _native.wire_read(fd, 1, len(data), False)
            finally:
                os.close(fd)

    def test_compact_boolean_collection(self):
        import io
        from datashoal import _compact

        # A list<bool> stores one compact boolean marker per element.
        data = bytes([0x19, 0x31, 1, 2, 1, 0])
        self.assertEqual(_native.compact_fields(data), ({1: [True, False, True]}, len(data)))
        self.assertEqual(_compact.fields(io.BytesIO(data)), {1: [True, False, True]})

    def test_compact_nesting_limit_matches_python_reader(self):
        import io
        from datashoal import _compact

        # Each value sits one level below its struct or list. Field 1 holds a
        # nested struct `levels` times, directly or below a list<struct>, so
        # 64 nested structs fit and a list costs one more level.
        def nested(levels, in_list):
            head = b"\x19\x1c" if in_list else b""
            return head + b"\x1c" * levels + b"\x00" * (levels + 1 + in_list)

        for in_list, deepest in ((False, 64), (True, 62)):
            for levels in (deepest - 1, deepest, deepest + 1, deepest + 2):
                data = nested(levels, in_list)
                with self.subTest(in_list=in_list, levels=levels):
                    if levels <= deepest:
                        fields, used = _native.compact_fields(data)
                        self.assertEqual(used, len(data))
                        self.assertEqual(_compact.fields(io.BytesIO(data)), fields)
                    else:
                        with self.assertRaisesRegex(ValueError, "nested too deeply"):
                            _native.compact_fields(data)
                        with self.assertRaisesRegex(ValueError, "nested too deeply"):
                            _compact.fields(io.BytesIO(data))

    def test_compact_boolean_list_elements_share_the_nesting_limit(self):
        import io
        from datashoal import _compact, _parquet_codec  # noqa: F401 - registers the oracle
        from datashoal._jit import oracles

        # Field 1 nests `levels` structs and the innermost holds a list<bool>
        # (or list<i32>) with one element. List elements sit one level below
        # the list whatever their type, so both element kinds share a limit:
        # 62 enclosing structs fit and 63 put the element at depth 65.
        for subtype, element in ((1, b"\x01"), (5, b"\x02")):
            for levels in (62, 63, 64):
                data = b"\x1c" * levels + b"\x19" + bytes([0x10 | subtype]) + element + b"\x00" * (levels + 1)
                with self.subTest(subtype=subtype, levels=levels):
                    if levels <= 62:
                        fields, used = _native.compact_fields(data)
                        self.assertEqual(used, len(data))
                        self.assertEqual(_compact.fields(io.BytesIO(data)), fields)
                        self.assertEqual(oracles.compact_fields(data), (fields, used))
                    else:
                        with self.assertRaisesRegex(ValueError, "nested too deeply"):
                            _native.compact_fields(data)
                        with self.assertRaisesRegex(ValueError, "nested too deeply"):
                            _compact.fields(io.BytesIO(data))
                        with self.assertRaisesRegex(ValueError, "nested too deeply"):
                            oracles.compact_fields(data)

        # An empty list has no elements to nest, and the first invalid marker
        # is reported before the depth of its element in both readers.
        empty = b"\x1c" * 63 + b"\x19\x01" + b"\x00" * 64
        self.assertEqual(_compact.fields(io.BytesIO(empty)), _native.compact_fields(empty)[0])
        invalid = b"\x1c" * 63 + b"\x19\x21\x07\x01" + b"\x00" * 64
        with self.assertRaisesRegex(ValueError, "Invalid compact boolean"):
            _native.compact_fields(invalid)
        with self.assertRaisesRegex(ValueError, "Invalid compact boolean"):
            _compact.fields(io.BytesIO(invalid))
