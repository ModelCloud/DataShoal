# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

import mmap
import os
import subprocess
import sys
import tempfile
import unittest
from array import array
from contextlib import contextmanager
from pathlib import Path
from threading import Lock
from unittest.mock import patch

import datashoal
from datashoal import Parquet, load
from datashoal import _mapped


@contextmanager
def no_mappings():
    """Record any memory mapping; binary shard cursors must only read."""
    mappings = []
    open_map = mmap.mmap

    def track(*args, **options):
        mappings.append(open_map(*args, **options))
        return mappings[-1]

    with patch.object(mmap, "mmap", track):
        yield mappings


class MappedTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_forked_cursors_read_independently_without_mapping(self):
        size = mmap.ALLOCATIONGRANULARITY
        path = self.root / "data"
        with path.open("wb") as out:
            out.seek(size - 2)
            out.write(b"abcdef")
        with no_mappings() as regions, _mapped.mapped_file(path) as a, a.fork() as b:
            a.seek(size - 2)
            b.seek(size - 2)
            self.assertEqual(a.read(1), b"a")
            self.assertEqual(b.read(1), b"a")
            self.assertEqual(a.read(4), b"bcde")
            b.close()
            self.assertEqual(a.read(3), b"f")
            self.assertEqual(a.seek(-3, os.SEEK_END), size + 1)
            self.assertEqual(a.read(), b"def")
            self.assertEqual(a.read(), b"")
        self.assertEqual(regions, [])

    def test_read_bounds_do_not_advance_past_end(self):
        path = self.root / "data"
        path.write_bytes(b"abc")
        with _mapped.mapped_file(path) as reader:
            self.assertEqual(reader.read(0), b"")
            self.assertEqual(reader.read(1 << 80), b"abc")
            reader.seek(10)
            for size in (0, 1, -1):
                self.assertEqual(reader.read(size), b"")
                self.assertEqual(reader.tell(), 10)
            reader.seek(1)
            self.assertEqual(reader.read(-2), b"bc")

    def test_read_past_a_truncation_raises_instead_of_ending_early(self):
        path = self.root / "data"
        path.write_bytes(bytes(range(200)))
        with _mapped.mapped_file(path) as reader:
            self.assertEqual(reader.read(10), bytes(range(10)))
            os.truncate(path, 50)
            self.assertEqual(reader.read(40), bytes(range(10, 50)))
            for size in (1, -1):
                with self.assertRaisesRegex(ValueError, "truncated"):
                    reader.read(size)
            self.assertEqual(reader.tell(), 50)
            reader.seek(200)
            self.assertEqual(reader.read(), b"")

    def test_partial_read_before_truncation_leaves_position_unchanged(self):
        path = self.root / "data"
        for locked in (False, True):
            path.write_bytes(b"abcdef")
            with self.subTest(locked=locked), _mapped.mapped_file(path) as reader:
                if locked:
                    reader.source.lock = Lock()
                reader.seek(1)
                os.truncate(path, 4)
                with self.assertRaisesRegex(ValueError, "truncated"):
                    reader.read(5)
                self.assertEqual(reader.tell(), 1)
                self.assertEqual(reader.read(3), b"bcd")

    def test_partial_and_locked_positional_reads_join_pieces(self):
        path = self.root / "data"
        payload = bytes(range(256)) * 4
        path.write_bytes(payload)
        with _mapped.mapped_file(path) as reader:
            # The seek-and-read path used where os.pread is unavailable.
            reader.source.lock = Lock()
            reader.seek(7)
            self.assertEqual(reader.read(300), payload[7:307])
            reader.source.lock = None
            if hasattr(os, "pread"):
                pread = os.pread
                with patch.object(_mapped.os, "pread", lambda fd, n, at: pread(fd, min(n, 3), at)):
                    self.assertEqual(reader.read(10), payload[307:317])
                    self.assertEqual(reader.read(), payload[317:])

    def test_readinto_flat_bytes_preserves_tail_and_releases_view(self):
        path = self.root / "data"
        path.write_bytes(b"abc")
        target = bytearray(b"______")
        with _mapped.mapped_file(path) as reader:
            with memoryview(target)[1:] as window:
                self.assertEqual(reader.readinto(window), 3)
                self.assertEqual(target, b"_abc__")
            self.assertEqual(reader.readinto(target), 0)
            self.assertEqual(target, b"_abc__")
            target.extend(b"x")
            reader.seek(0)
            with memoryview(target)[:6].cast("B", (2, 3)) as matrix:
                self.assertEqual(reader.readinto(matrix), 3)
            self.assertEqual(target, b"abcc__x")

    def test_readinto_validates_and_fills_typed_destination(self):
        size = mmap.ALLOCATIONGRANULARITY
        path = self.root / "data"
        with path.open("wb") as stream:
            stream.seek(size - 2)
            stream.write(b"abcdefgh")
        with _mapped.mapped_file(path) as reader:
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

        with no_mappings() as regions, patch("datashoal.dataset._open_shard", track):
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

    def test_parquet_output_lives_independently_of_the_file(self):
        p = self.root / "ids.parquet"
        n = mmap.ALLOCATIONGRANULARITY // 2
        Parquet.save(p, ({"id": i} for i in range(n)), schema={"id": "int32"}, row_group_size=n // 2)
        with no_mappings() as regions:
            pages = Parquet.load_buffers(p, "id")
            first = next(pages)
            pages.close()
            self.assertEqual(list(first), list(range(n // 2)))
            self.assertEqual(load(p, type="dataset").take(2), [{"id": 0}, {"id": 1}])
        self.assertEqual(regions, [])

    def test_parquet_truncated_while_streaming_raises_without_killing_the_reader(self):
        # A writer that rewrites a shard in place truncates it under the reader.
        # A mapped window then faults (SIGBUS) on the next copy and kills the
        # interpreter; a positional read just sees the shorter file. Run the
        # reader in a child so a fault fails the test instead of the suite.
        script = (
            "import os, sys\n"
            "from datashoal import Parquet\n"
            "path, mode = sys.argv[1], sys.argv[2]\n"
            "Parquet.save(path, ({'id': i, 'text': 'x' * 100} for i in range(3000)),\n"
            "             schema={'id': 'int64', 'text': 'string'}, row_group_size=1000)\n"
            "if mode == 'rows':\n"
            "    items = iter(Parquet.load(path))\n"
            "else:\n"
            "    items = Parquet.load_buffers(path, 'id')\n"
            "next(items)\n"
            "os.truncate(path, 4096)\n"
            "try:\n"
            "    for _ in items:\n"
            "        pass\n"
            "except ValueError:\n"
            "    print('ValueError')\n"
        )
        for mode in ("rows", "buffers"):
            with self.subTest(mode=mode):
                path = self.root / f"{mode}.parquet"
                result = subprocess.run(
                    [sys.executable, "-c", script, str(path), mode],
                    capture_output=True, text=True, timeout=120,
                    env={**os.environ, "PYTHONPATH": str(Path(datashoal.__file__).resolve().parents[1])},
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.strip(), "ValueError")

    def test_parallel_batches_read_without_mapping_and_close_the_file(self):
        path = self.root / "parallel.parquet"
        # Eight independent groups exceed the parallel threshold together.
        rows = ({"text": "x" * 8192} for _ in range(1024))
        Parquet.save(path, rows, schema={"text": "string"}, row_group_size=128)
        opened = []
        mapped_file = _mapped.mapped_file

        @contextmanager
        def track(path):
            with mapped_file(path) as cursor:
                opened.append(cursor.source.file)
                yield cursor

        with no_mappings() as regions, patch("datashoal.parquet.mapped_file", track):
            batches = load(path, type="dataset").batches(128)
            self.assertEqual(len(next(batches)), 128)
            self.assertFalse(opened[0].closed)
            batches.close()
            self.assertTrue(opened[0].closed)
        self.assertEqual(regions, [])

    def test_empty_text_shard_opens_no_window(self):
        p = self.root / "empty.txt"
        p.touch()
        with no_mappings() as regions:
            self.assertEqual(load(p, type="dataset").collect(), [])
        self.assertEqual(regions, [])
