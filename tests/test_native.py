# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

import concurrent.futures
import random
import threading
import unittest

from datashoal import _blake3
from datashoal._gear import TABLE
from datashoal._jit import native

_native = native()

@unittest.skipIf(_native is None, "source checkout without compiled accelerator")
class NativeTests(unittest.TestCase):
    def test_shared_immutable_inputs(self):
        data = random.Random(73).randbytes(131072)
        key = bytes(range(32))
        expected = _blake3.keyed(data, key)
        start = threading.Barrier(4)
        def hash_it(_):
            start.wait(timeout=5)
            return _native.keyed(data, key)
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            self.assertEqual(list(pool.map(hash_it, range(4))), [expected]*4)
        with self.assertRaises(TypeError):
            _native.keyed(bytearray(data), key)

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
            self.assertEqual(_native.boundary(data, start), end)

    def test_lz4_rejects_invalid_extents(self):
        hdr = bytes.fromhex("04224d18604082")
        for block in (b"\x00\x00\x00", b"\xf0\xff", b"\x10a\x02\x00", b"\x10a\x01\x00"):
            frame = hdr + len(block).to_bytes(4,"little") + block + bytes(4)
            with self.assertRaises(ValueError):
                _native.lz4(frame, 1)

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

    def test_compact_boolean_collection(self):
        import io
        from datashoal import _compact

        # A list<bool> stores one compact boolean marker per element.
        data = bytes([0x19, 0x31, 1, 2, 1, 0])
        self.assertEqual(_native.fields(data), ({1: [True, False, True]}, len(data)))
        self.assertEqual(_compact.fields(io.BytesIO(data)), {1: [True, False, True]})
