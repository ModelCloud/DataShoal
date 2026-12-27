# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

import tempfile
import unittest
from pathlib import Path

from datashoal import Parquet
from oracles import python_oracles


class BooleanPages(unittest.TestCase):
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
            for values in ([True], (0,), (True,) * 8 + (1,), (False, None)):
                with self.assertRaises(TypeError):
                    codec.pack_bools(values)
            for raw, count in ((b"", -1), (b"", 1), (b"x", 9), (b"xx", 8), (b"", (1 << 24) + 1)):
                with self.assertRaises(ValueError):
                    codec.unpack_bools(raw, count)
            with self.assertRaises(TypeError):
                codec.unpack_bools(bytearray(1), 1)
