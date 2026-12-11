# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

import mmap
import os
import sys
import tempfile
import unittest
from array import array
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from datashoal import Parquet, load
from datashoal import _mapped


@contextmanager
def small_windows():
    size = mmap.ALLOCATIONGRANULARITY
    mappings = []
    open_map = mmap.mmap

    def track(fd, length, *, access, offset, **options):
        assert 0 < length <= size and offset % size == 0
        region = open_map(fd, length, access=access, offset=offset, **options)
        mappings.append(region)
        return region

    with patch.object(_mapped, "_WINDOW", size), patch.object(_mapped.mmap, "mmap", track):
        yield mappings


class MappedTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_cross_window_reads_and_last_cursor_release(self):
        size = mmap.ALLOCATIONGRANULARITY
        path = self.root / "data"
        with path.open("wb") as out:
            out.seek(size - 2)
            out.write(b"abcdef")
        with small_windows() as regions, _mapped.mapped_file(path) as a, a.fork() as b:
            a.seek(size - 2)
            b.seek(size - 2)
            self.assertEqual(a.read(1), b"a")
            self.assertEqual(b.read(1), b"a")
            self.assertEqual(len(regions), 1)
            self.assertEqual(a.read(4), b"bcde")
            self.assertFalse(regions[0].closed)
            b.close()
            self.assertTrue(regions[0].closed)
            self.assertEqual(a.read(3), b"f")
            self.assertTrue(all(r.closed for r in regions))
            self.assertEqual(a.seek(-3, os.SEEK_END), size + 1)
            self.assertEqual(a.read(), b"def")

    @unittest.skipUnless(
        os.name == "posix" and sys.implementation.name == "cpython" and sys.version_info >= (3, 13),
        "descriptor-free CPython mmap",
    )
    def test_mapping_window_does_not_retain_a_descriptor(self):
        path = self.root / "data"
        path.write_bytes(b"hello")
        with small_windows() as regions, _mapped.mapped_file(path) as reader:
            self.assertEqual(reader.read(1), b"h")
            self.assertEqual(len(regions[0]), 5)
            # A descriptor-free mapping cannot report its file size: CPython 3.13
            # and 3.14 raise OSError (EBADF), and 3.15 raises ValueError.
            with self.assertRaises((OSError, ValueError)):
                regions[0].size()

    def test_readinto_validates_and_fills_typed_destination(self):
        size = mmap.ALLOCATIONGRANULARITY
        path = self.root / "data"
        with path.open("wb") as stream:
            stream.seek(size - 2)
            stream.write(b"abcdefgh")
        with small_windows(), _mapped.mapped_file(path) as reader:
            reader.seek(size - 2)
            for bad in (b"123", memoryview(bytearray(8))[::2]):
                with self.assertRaises(TypeError):
                    reader.readinto(bad)
                self.assertEqual(reader.tell(), size - 2)
            words = array("I", [0, 0])
            self.assertEqual(reader.readinto(words), 8)
            self.assertEqual(words.tobytes(), b"abcdefgh")
            self.assertEqual(reader.readinto(words), 0)

    def test_text_shards_close_files_on_prefix_error_and_explicit_close(self):
        # Text shards are read, never mapped, so a truncating writer cannot fault them.
        size = mmap.ALLOCATIONGRANULARITY
        first = self.root / "a.txt"
        second = self.root / "b.txt"
        first.write_text("one\n")
        second.write_text("two\n" + "x" * size + "\n")
        opened = []

        def track(path):
            opened.append(open(path, "rb"))
            return opened[-1]

        with small_windows() as regions, patch("datashoal.dataset._open_shard", track):
            self.assertEqual(load([first, second], type="dataset").take(1), [{"text": "one"}])
            self.assertEqual(len(opened), 1)
            self.assertTrue(all(f.closed for f in opened))
            rows = iter(load([first, second], type="dataset"))
            self.assertEqual(next(rows)["text"], "one")
            self.assertEqual(next(rows)["text"], "two")
            self.assertTrue(opened[1].closed)
            self.assertFalse(opened[2].closed)
            rows.close()
            self.assertTrue(all(f.closed for f in opened))
            invalid = self.root / "bad.jsonl"
            invalid.write_text("broken\n" + "x" * size)
            with self.assertRaises(ValueError):
                load(invalid, type="dataset").collect()
            self.assertEqual(len(opened), 4)
            self.assertTrue(all(f.closed for f in opened))
        self.assertEqual(regions, [])

    def test_parquet_output_lives_independently_of_mappings(self):
        p = self.root / "ids.parquet"
        n = mmap.ALLOCATIONGRANULARITY // 2
        Parquet.save(p, ({"id": i} for i in range(n)), schema={"id": "int32"}, row_group_size=n // 2)
        with small_windows() as regions:
            pages = Parquet.load_buffers(p, "id")
            first = next(pages)
            pages.close()
            self.assertTrue(all(r.closed for r in regions))
            self.assertEqual(list(first), list(range(n // 2)))
            self.assertEqual(load(p, type="dataset").take(2), [{"id": 0}, {"id": 1}])
            self.assertTrue(all(r.closed for r in regions))

    def test_parallel_batches_release_all_mappings_on_close(self):
        path = self.root / "parallel.parquet"
        # Eight independent groups exceed the parallel threshold together.
        rows = ({"text": "x" * 8192} for _ in range(1024))
        Parquet.save(path, rows, schema={"text": "string"}, row_group_size=128)
        with small_windows() as regions:
            batches = load(path, type="dataset").batches(128)
            self.assertEqual(len(next(batches)), 128)
            batches.close()
            self.assertGreater(len(regions), 1)
            self.assertTrue(all(region.closed for region in regions))

    def test_empty_text_shard_opens_no_window(self):
        p = self.root / "empty.txt"
        p.touch()
        with small_windows() as regions:
            self.assertEqual(load(p, type="dataset").collect(), [])
            self.assertEqual(regions, [])
