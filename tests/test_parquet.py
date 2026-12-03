# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

import base64
import random
import tempfile
from threading import Barrier
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from datashoal.arrow import sample_arrow_ipc
from datashoal import hf_compat, load, read, read_arrow_ipc, read_parquet, write_parquet

# Independent PyArrow 26 fixtures. The Parquet has V2 pages, Snappy,
# dictionary indices and page CRCs; the IPC stream has two record batches.
PARQUET = "UEFSMRUEFRQVGBXzj8WuCzwVBBUAEgAACiQCAAAAzrEAAAAAFQYVChUKFc6U6asOTBUGFQIVBhUQFQQVABIcNgIoAs6xGAAREQAAAAMFAQMCFQQVIBUkFZ3k0aQHPBUEFQASAAAQPAEAAAAAAAAAAwAAAAAAAAAVBhUQFRAVsNjQwAhMFQoVBhUGFRAVBhUEEhwYCAMAAAAAAAAAGAgBAAAAAAAAABYGKAgDAAAAAAAAABgIAQAAAAAAAAAREQAAAAMGA3sAAQMCFQQZXDUAGAZzY2hlbWEVBAAVDCUCGAR0ZXh0JQBMHAAAADUCGANpZHMVAhUGTDwAAAA1BBgEbGlzdBUCABUEJQIYB2VsZW1lbnQAFgYZHBksJgAcFQwZNQAGEBkYBHRleHQVAhYGFpYBFpoBJkgmCBw2AigCzrEYABERABksFQQVABUCABUAFRAVAgA8FgQZBhkmAgQAAAAmABwVBBk1AAYQGTgDaWRzBGxpc3QHZWxlbWVudBUCFgoW7AEW8AEm7gEmogEcGAgDAAAAAAAAABgIAQAAAAAAAAAWBigIAwAAAAAAAAAYCAEAAAAAAAAAEREAGSwVBBUAFQIAFQAVEBUCADwpJgYEGUYCAgIEAAAAFoIDFgYmCBaKAwAoIHBhcnF1ZXQtY3BwLWFycm93IHZlcnNpb24gMjYuMC4xGSwcAAAcAAAARwEAAFBBUjE="
ARROW = "/////9gAAAAQAAAAAAAKAAwABgAFAAgACgAAAAABBAAMAAAACAAIAAAABAAIAAAABAAAAAIAAAB4AAAABAAAAKD///8AAAEMFAAAABgAAAAEAAAAAQAAABAAAAADAAAAaWRzAJD////I////AAABAhAAAAAgAAAABAAAAAAAAAAEAAAAaXRlbQAAAAAIAAwACAAHAAgAAAAAAAABQAAAABAAFAAIAAYABwAMAAAAEAAQAAAAAAABBRAAAAAcAAAABAAAAAAAAAAEAAAAdGV4dAAAAAAEAAQABAAAAAAAAAD/////+AAAABQAAAAAAAAADAAWAAYABQAIAAwADAAAAAADBAAYAAAAUAAAAAAAAAAAAAoAGAAMAAQACAAKAAAAjAAAABAAAAACAAAAAAAAAAAAAAAHAAAAAAAAAAAAAAABAAAAAAAAAAgAAAAAAAAADAAAAAAAAAAYAAAAAAAAAAIAAAAAAAAAIAAAAAAAAAAAAAAAAAAAACAAAAAAAAAADAAAAAAAAAAwAAAAAAAAAAEAAAAAAAAAOAAAAAAAAAAYAAAAAAAAAAAAAAADAAAAAgAAAAAAAAABAAAAAAAAAAIAAAAAAAAAAAAAAAAAAAADAAAAAAAAAAEAAAAAAAAABQAAAAAAAAAAAAAAAgAAAAIAAAAAAAAAzrEAAAAAAAAAAAAAAwAAAAMAAAAAAAAABQAAAAAAAAABAAAAAAAAAAAAAAAAAAAAAwAAAAAAAAD/////+AAAABQAAAAAAAAADAAWAAYABQAIAAwADAAAAAADBAAYAAAAGAAAAAAAAAAAAAoAGAAMAAQACAAKAAAAjAAAABAAAAABAAAAAAAAAAAAAAAHAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACAAAAAAAAAAIAAAAAAAAAAAAAAAAAAAACAAAAAAAAAABAAAAAAAAABAAAAAAAAAACAAAAAAAAAAYAAAAAAAAAAAAAAAAAAAAGAAAAAAAAAAAAAAAAAAAAAAAAAADAAAAAQAAAAAAAAAAAAAAAAAAAAEAAAAAAAAAAQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA/////wAAAAA="
ROWS = [{"text": "α", "ids": [1, None, 3]}, {"text": None, "ids": []}, {"text": "", "ids": None}]


class ParquetTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "train.parquet"

    def test_external_pages(self):
        self.path.write_bytes(base64.b64decode(PARQUET))
        self.assertEqual(list(load(self.path, type="dataset")), ROWS)
        self.assertEqual(list(read_parquet(self.path, columns=["ids"])), [{"ids": r["ids"]} for r in ROWS])
        rows = hf_compat.load_dataset("parquet", data_files=self.path, split="train[:2]", streaming=True)
        self.assertEqual(list(rows), ROWS[:2])

    def test_arrow_stream(self):
        path = self.path.with_suffix(".arrow")
        path.write_bytes(base64.b64decode(ARROW))
        self.assertEqual(list(read(path)), ROWS)
        self.assertEqual(list(read_arrow_ipc(path, columns=["text"])), [{"text": r["text"]} for r in ROWS])

        sampled = sample_arrow_ipc([path, path], 4, rng=random.Random(91))
        self.assertEqual(sampled, random.Random(91).sample(ROWS * 2, 4))

    def test_read_write(self):
        schema = {"turns": [{"content": "string", "ids": ["int32"]}], "done": "bool", "raw": "binary"}
        rows = [
            {"turns": v, "done": True, "raw": b"abc"}
            for v in (None, [], [None], [{"ids": [1, None], "content": "☃"}, {"ids": [], "content": None}])
        ]
        for compression in ("gzip", "none"):
            write_parquet(self.path, rows, schema=schema, row_group_size=2, compression=compression)
            dataset = read(self.path)
            start = Barrier(4)

            def read_together(_):
                start.wait(timeout=5)
                return list(dataset)

            with ThreadPoolExecutor(4) as pool:
                self.assertEqual(list(pool.map(read_together, range(4))), [rows] * 4)
            with self.assertRaises((TypeError, ValueError)):
                write_parquet(self.path, rows + [{"unknown": 1}], schema=schema, row_group_size=1)
            self.assertEqual(list(dataset), rows)
        write_parquet(self.path, [], schema=schema)
        self.assertEqual(list(read(self.path)), [])

    def test_crc(self):
        data = bytearray(base64.b64decode(PARQUET))
        # Flip a literal in the first dictionary payload.
        i = data.index("α".encode())
        data[i] ^= 1
        self.path.write_bytes(data)
        with self.assertRaisesRegex(ValueError, "CRC"):
            list(read(self.path))

    def test_parallel_collection_and_numeric_buffers(self):
        from datashoal import read_parquet_buffers

        rows = [{"id": i, "words": [str(i), None]} for i in range(33)]
        write_parquet(self.path, rows, schema={"id": "int32", "words": ["string"]}, row_group_size=8)
        self.assertEqual(read_parquet(self.path).collect(), rows)
        pages = list(read_parquet_buffers(self.path, "id"))
        self.assertTrue(all(page.readonly and page.format == "i" for page in pages))
        self.assertEqual([v for page in pages for v in page], list(range(33)))
        write_parquet(self.path, [{"id": None}], schema={"id": "int32"})
        with self.assertRaisesRegex(ValueError, "non-null"):
            list(read_parquet_buffers(self.path, "id"))
