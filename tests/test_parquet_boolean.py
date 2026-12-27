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
