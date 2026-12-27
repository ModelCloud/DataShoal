# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

import base64
import tempfile
import unittest
from pathlib import Path

from datashoal import Parquet
from oracles import backends, python_oracles


class BooleanPages(unittest.TestCase):
    def test_rle_boolean_data_page_v2(self):
        # PyArrow 27, uncompressed Data Page V2, store_schema=False. The
        # non-null payload mixes two packed groups and two repeated runs.
        data = base64.b64decode(
            "UEFSMRUGFSIVIlwVehUQFXoVBhUMFQASHBgBARgBABYQKAEBGAEAEREAAAAHtm3bSgEHAAAABVVVJAEm"
            "ABUEGSw1ABgGc2NoZW1hFQIAFQAlAhgEZmxhZwAWehkcGRwmABwVABkVBhkYBGZsYWcVABZ6FnIWciYI"
            "PBgBARgBABYQKAEBGAEAEREAGRwVABUGFQIAPCkGGSYQagAAABZyFnomCBZyACggcGFycXVldC1jcHAt"
            "YXJyb3cgdmVyc2lvbiAyNy4wLjAZHBwAAACRAAAAUEFSMQ=="
        )
        expected = [None, True, False] * 8 + [True] * 18 + [False] * 19
        stream = bytes.fromhex("07 00 00 00 05 55 55 24 01 26 00")
        self.assertEqual(data.count(stream), 1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rle.parquet"
            for label, backend in backends():
                with self.subTest(backend=label), backend:
                    path.write_bytes(data)
                    rows = Parquet.load(path).collect()
                    self.assertEqual(len(rows), len(expected))
                    for row, value in zip(rows, expected):
                        self.assertIs(row["flag"], value)
                    # Wrong byte count, impossible packed size, invalid RLE
                    # boolean, and a run longer than the remaining values.
                    for index, bad in ((0, 6), (4, 17), (8, 2), (9, 40)):
                        corrupt = bytearray(stream)
                        corrupt[index] = bad
                        path.write_bytes(data.replace(stream, corrupt))
                        with self.assertRaises(ValueError):
                            Parquet.load(path).collect()

    def test_nullable_plain_bits(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "flags.parquet"
            for count in (0, 1, 7, 8, 9, 504, 505, 512, 513):
                with self.subTest(count=count):
                    rows = [{"flag": None}] + [{"flag": i % 3 == 1} for i in range(count)]
                    Parquet.save(path, rows, schema={"flag": "bool"}, compression="none")
                    native = path.read_bytes()
                    self.assertEqual(Parquet.load(path).collect(), rows)
                    with python_oracles():
                        self.assertEqual(Parquet.load(path).collect(), rows)
                        Parquet.save(path, rows, schema={"flag": "bool"}, compression="none")
                    self.assertEqual(path.read_bytes(), native)

    def test_integer_is_not_boolean(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(TypeError):
                Parquet.save(Path(directory) / "flags.parquet", [{"flag": 1}], schema={"flag": "bool"})

    def test_plain_native_bools(self):
        from datashoal._jit import native, oracles

        codec = native()
        for count in (*range(18), 255, 256, 257, 65535):
            values = tuple(i % 3 == 1 for i in range(count))
            raw = codec.pack_bools(values)
            self.assertEqual(raw, oracles.pack_bools(values))
            # Nonzero padding bits must be ignored.
            if count % 8:
                raw = raw[:-1] + bytes([raw[-1] | (255 << (count % 8) & 255)])
            actual = codec.unpack_bools(raw, count)
            self.assertEqual(actual, oracles.unpack_bools(raw, count))
            self.assertTrue(all(x is y for x, y in zip(actual, values)))

    def test_plain_native_bounds(self):
        from datashoal._jit import native, oracles

        for codec in (native(), oracles):
            for position in range(17):
                values = (True,) * position + (1,) + (False,) * (16 - position)
                with self.assertRaises(TypeError):
                    codec.pack_bools(values)
            for values in ([True], (0,), (True,) * 8 + (1,), (False, None)):
                with self.assertRaises(TypeError):
                    codec.pack_bools(values)
            for raw, count in ((b"", -1), (b"", 1), (b"x", 9), (b"xx", 8), (b"", (1 << 24) + 1)):
                with self.assertRaises(ValueError):
                    codec.unpack_bools(raw, count)
            with self.assertRaises(TypeError):
                codec.unpack_bools(bytearray(1), 1)
