# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

import base64
import csv
import gzip
import hashlib
import json
import os
import socket
import subprocess
import subprocess
import sys
import tempfile
import time
import unittest
import zlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from io import BytesIO, StringIO
from pathlib import Path
from threading import Barrier
from unittest.mock import Mock, patch

import datashoal
from datashoal import hf_compat, load
from test_hub import COMMIT, Response
from test_parquet import ARROW, ARROW_WITH_PADDED_INTEGERS, ROWS


class ShardTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_csv_accepts_utf8_signature_and_leading_blank_records(self):
        for suffix in (".csv", ".csv.gz"):
            for prefix in (b"\xef\xbb\xbf", b"\r\n\n", b"\xef\xbb\xbf\r\n"):
                with self.subTest(suffix=suffix, prefix=prefix):
                    path = self.root / ("train" + suffix)
                    data = prefix + "text\n\ufeffhello\n".encode()
                    path.write_bytes(gzip.compress(data) if suffix.endswith(".gz") else data)
                    self.assertEqual(load(path, type="dataset").collect(), [{"text": "\ufeffhello"}])

    @unittest.skipUnless(sys.implementation.name == "cpython", "independent CPython CSV reader")
    def test_csv_long_fields_have_a_private_limit(self):
        path = self.root / "train.csv"
        text = "海" * 150000
        path.write_bytes(f'text,id\n"{text}\ncontinued",1\n'.encode("utf-8"))
        previous_limit = csv.field_size_limit(16)
        self.addCleanup(csv.field_size_limit, previous_limit)
        start = Barrier(2)

        def read(_):
            start.wait(timeout=5)
            return load(path, type="dataset").take(1)

        wanted = [{"text": text + "\ncontinued", "id": "1"}]
        with ThreadPoolExecutor(2) as pool:
            self.assertEqual(list(pool.map(read, range(2))), [wanted, wanted])
        self.assertEqual(csv.field_size_limit(), 16)
        with self.assertRaises(csv.Error):
            next(csv.reader(["a" * 17]))

    def test_gzip_json_array_streams_and_replays_large_unicode_rows(self):
        path = self.root / "train.json.gz"
        rows = [{"text": "🐋" * 80000}, {"id": 2}]
        with gzip.open(path, "wt", encoding="utf-8") as stream:
            stream.write(json.dumps(rows, ensure_ascii=False, indent=2)[:-1] + ",bad]")
        data = load(path, type="dataset")
        self.assertEqual(data.take(2), rows)
        self.assertEqual(data.take(2), rows)
        with self.assertRaises(ValueError):
            list(data)
        for bad in ("[{},]", "[{}]x", "[1]", "[{}", "[{}, {", "["):
            path.write_bytes(gzip.compress(bad.encode()))
            with self.assertRaises(ValueError, msg=bad):
                list(load(path, type="dataset"))

    def test_json_whitespace_padding_is_skipped_in_blocks(self):
        # A character loop took 3-5 s (12-40x the time to gunzip the shard)
        # for 50-100 MB of padding that gzip packs into 48-100 KB.
        padding = 50_000_000
        cases = {
            "leading": b" " * padding + b'{"id":1}\n',
            "leading newlines": b"\n" * padding + b'{"id":1}\n',
            "leading array": b" " * padding + b'[{"id":1}]',
            "between rows": b'[{"id":0},' + b"\r\n\t " * (padding // 2) + b'{"id":1}' + b" " * 17 + b"]",
        }
        path = self.root / "rows.json.gz"
        for name, data in cases.items():
            with self.subTest(name):
                wire = gzip.compress(data, 1)
                path.write_bytes(wire)
                started = time.perf_counter()
                gzip.decompress(wire)
                inflate = time.perf_counter() - started
                expected = [{"id": 0}, {"id": 1}] if name == "between rows" else [{"id": 1}]
                started = time.perf_counter()
                self.assertEqual(load(path, type="dataset").collect(), expected)
                # The character loop this guards against took 12-40x the inflate time
                # (3-5 s); leave CI runners room for scheduling noise.
                self.assertLess(time.perf_counter() - started, 6 * inflate + 1.0)

    def test_json_rows_after_leading_whitespace_keep_lines_and_block_boundaries(self):
        path = self.root / "rows.json"
        rows = [{"id": i, "text": "海" * 3000} for i in range(60)]
        body = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        path.write_text(" \n\t\n" + body + "{bad\n", encoding="utf-8")
        dataset = load(path, type="dataset")
        self.assertEqual(dataset.take(60), rows)
        with self.assertRaisesRegex(ValueError, r"rows\.json:63: "):
            dataset.collect()
        path.write_text("\n" * 70000 + "[\n" + " " * 70000 + json.dumps(rows[0]) + "\n]", encoding="utf-8")
        self.assertEqual(load(path, type="dataset").collect(), rows[:1])
        path.write_text(" \n" * 3, encoding="utf-8")
        self.assertEqual(load(path, type="dataset").collect(), [])

    def test_json_array_stops_reading_at_definite_syntax_error(self):
        path = self.root / "rows.json"
        for bad_row, message in (
            ("{!", "Expecting property name"),
            ('{"x"!}', "Expecting ':' delimiter"),
            ('{"x":truX}', "Expecting value"),
            ('{"x":1eX}', "Expecting ',' delimiter"),
            (r'{"x":"\u00G0"}', r"Invalid \uXXXX escape"),
        ):
            with self.subTest(bad_row=bad_row):
                source = StringIO("[" + bad_row + ",{}" * 65536 + "]")
                with patch("datashoal.dataset._shard_text", return_value=nullcontext(source)):
                    with self.assertRaises(ValueError) as failure:
                        load([path], type="dataset").take(1)
                self.assertIn(message, str(failure.exception))
                self.assertLessEqual(source.tell(), 1 + 65536)

    def test_json_array_resumes_valid_tokens_split_across_chunks(self):
        path = self.root / "rows.json"
        for token in ('true', 'false', 'null', 'Infinity', '-Infinity', 'NaN',
                      '-1.25e+03', r'"\uD834\uDD1E\t\\\""'):
            for boundary in range(len(token) + 1):
                with self.subTest(token=token, boundary=boundary):
                    prefix, field = '{"padding":"', '","value":'
                    padding = "x" * (65536 - len(prefix) - len(field) - boundary)
                    row = prefix + padding + field + token + "}"
                    path.write_text("[" + row + ',{"id":2}]', encoding="utf-8")
                    records = load(path, type="dataset").collect()
                    self.assertEqual(json.dumps(records), json.dumps([json.loads(row), {"id": 2}]))

    def test_object_per_line_json_reads_nonseekable_stream(self):
        path = self.root / "rows.json"
        read_fd, write_fd = os.pipe()
        with os.fdopen(read_fd, "rb") as reader:
            with os.fdopen(write_fd, "wb") as writer:
                writer.write(b' \r\n\n  {"id": 1}\n{"id": 2}\ninvalid\n')
            with patch("datashoal.dataset._open_shard", return_value=nullcontext(reader)):
                rows = iter(hf_compat.load_dataset("json", data_files=path, split="train", streaming=True))
                self.assertEqual(next(rows), {"id": 1})
                self.assertEqual(next(rows), {"id": 2})
                with self.assertRaisesRegex(ValueError, r"rows\.json:5: Expecting value"):
                    next(rows)

    def test_text_shard_truncated_while_streaming_ends_without_killing_the_reader(self):
        # A writer that rewrites a shard in place truncates it under the reader.
        # A mapped shard faults (SIGBUS) on the next copy and kills the
        # interpreter; an ordinary read just sees the shorter file. Run the
        # reader in a child so a fault fails the test instead of the suite.
        script = (
            "import os, sys\n"
            "from datashoal import load\n"
            "path, kind = sys.argv[1], sys.argv[2]\n"
            "with open(path, 'w', encoding='utf-8') as out:\n"
            "    if kind == '.csv':\n"
            "        out.write('id,text\\n')\n"
            "    for i in range(4096):\n"
            "        text = 'x' * 40\n"
            "        out.write({'.csv': f'{i},{text}\\n', '.txt': f'{i} {text}\\n'}.get(kind,"
            " f'{{\"id\": {i}, \"text\": \"{text}\"}}\\n'))\n"
            "rows = iter(load(path, type='dataset'))\n"
            "next(rows)\n"
            "os.truncate(path, 0)\n"
            "count = 1\n"
            "try:\n"
            "    for _ in rows:\n"
            "        count += 1\n"
            "except ValueError:\n"
            "    pass\n"
            "print(count)\n"
        )
        for kind in (".jsonl", ".json", ".csv", ".txt"):
            with self.subTest(kind=kind):
                path = self.root / ("rows" + kind)
                result = subprocess.run(
                    [sys.executable, "-c", script, str(path), kind],
                    capture_output=True, text=True, timeout=120,
                    env={**os.environ, "PYTHONPATH": str(Path(datashoal.__file__).resolve().parents[1])},
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertLess(int(result.stdout), 4096)

    def test_json_short_reads_decode_split_utf8_and_line_endings(self):
        from datashoal.dataset import _AvailableJSONText

        wire = '{"text":"海"}\r\n{"text":"次"}\r'.encode("utf-8")
        reader = Mock()
        reader.read1.side_effect = [wire[i:i + 1] for i in range(len(wire))] + [b""]
        text = _AvailableJSONText(reader, "utf-8")
        self.assertEqual(list(text), ['{"text":"海"}\n', '{"text":"次"}\n'])

    def test_json_stream_releases_complete_row_before_the_writer_closes(self):
        path = self.root / "rows.json"
        reader_socket, writer_socket = socket.socketpair()
        with reader_socket, writer_socket, reader_socket.makefile("rb") as reader, ThreadPoolExecutor(1) as pool:
            with patch("datashoal.dataset._open_shard", return_value=nullcontext(reader)):
                rows = iter(hf_compat.load_dataset("json", data_files=path, split="train", streaming=True))
                first = pool.submit(next, rows)
                try:
                    writer_socket.sendall('[{"text":"海"},'.encode("utf-8"))
                    # The writer won't send the next row until the first has been consumed.
                    self.assertEqual(first.result(timeout=5), {"text": "海"})
                    writer_socket.sendall('{"text":"次"}]'.encode("utf-8"))
                finally:
                    writer_socket.shutdown(socket.SHUT_WR)
                self.assertEqual(list(rows), [{"text": "次"}])

    @unittest.skipUnless(hasattr(os, "mkfifo"), "named pipes")
    def test_gzip_json_pipe_releases_complete_row_before_the_writer_closes(self):
        path = self.root / "rows.json.gz"
        os.mkfifo(path)
        rows = iter(load(path, type="dataset"))
        with ThreadPoolExecutor(1) as pool:
            first = pool.submit(next, rows)
            with gzip.open(path, "wb") as writer:
                writer.write(b'[{"id":1},')
                writer.flush()
                self.assertEqual(first.result(timeout=2), {"id": 1})
                writer.write(b'{"id":2}]')
            self.assertEqual(list(rows), [{"id": 2}])

    @unittest.skipUnless(hasattr(os, "mkfifo"), "named pipes")
    def test_compressed_pipes_release_complete_rows_before_the_writer_closes(self):
        def gzip_parts(first, rest):
            encoder = zlib.compressobj(wbits=31)
            return encoder.compress(first) + encoder.flush(zlib.Z_SYNC_FLUSH), encoder.compress(rest) + encoder.flush()

        codecs = {".gz": gzip_parts}
        try:
            from compression import zstd
        except ImportError:
            pass
        else:
            def zstd_parts(first, rest):
                encoder = zstd.ZstdCompressor()
                return (encoder.compress(first, zstd.ZstdCompressor.FLUSH_BLOCK),
                        encoder.compress(rest, zstd.ZstdCompressor.FLUSH_FRAME))

            codecs[".zst"] = zstd_parts
        cases = [
            (".json", b'[{"id":1},', b'{"id":2}]', [{"id": 1}, {"id": 2}]),
            (".jsonl", b'{"id":1}\n', b'{"id":2}\n', [{"id": 1}, {"id": 2}]),
            (".txt", "海\n".encode(), "次\n".encode(), [{"text": "海"}, {"text": "次"}]),
            (".csv", b"id\r\n1\r\n", b"2\r\n", [{"id": "1"}, {"id": "2"}]),
        ]
        for codec, encode in codecs.items():
            for kind, first, rest, expected in cases:
                with self.subTest(suffix=kind + codec):
                    path = self.root / f"rows{kind}{codec}"
                    os.mkfifo(path)
                    head_bytes, tail_bytes = encode(first, rest)
                    rows = iter(load(path, type="dataset"))
                    with ThreadPoolExecutor(1) as pool:
                        head = pool.submit(next, rows)
                        with open(path, "wb", buffering=0) as writer:
                            # Short writes split the compressed header across pipe reads.
                            for index in range(3):
                                writer.write(head_bytes[index:index + 1])
                                time.sleep(0.01)
                            writer.write(head_bytes[3:])
                            # A producer may wait for this row before it writes more.
                            self.assertEqual(head.result(timeout=5), expected[0])
                            writer.write(tail_bytes)
                        self.assertEqual(list(rows), expected[1:])
                    path.unlink()

    def test_json_shards_accept_utf8_signature(self):
        # Windows tools often prefix UTF-8 JSON with a signature; HF datasets reads these files.
        compressors = {"": lambda data: data, ".gz": gzip.compress}
        try:
            from compression import zstd
        except ImportError:
            pass
        else:
            compressors[".zst"] = zstd.compress
        bodies = {".jsonl": b'{"id":1}\n{"id":2}\n', ".json": b'\r\n[{"id":1}, {"id":2}]'}
        expected = [{"id": 1}, {"id": 2}]
        for codec, compress in compressors.items():
            for kind, body in bodies.items():
                with self.subTest(suffix=kind + codec):
                    path = self.root / f"rows{kind}{codec}"
                    path.write_bytes(compress(b"\xef\xbb\xbf" + body))
                    self.assertEqual(load(path, type="dataset").collect(), expected)
                    data = hf_compat.load_dataset("json", data_files=path, split="train")
                    self.assertEqual(data["id"], [1, 2])
        # A signature is only stripped at the start of a shard.
        inner = self.root / "inner.jsonl"
        inner.write_bytes('{"text":"﻿kept"}\n'.encode())
        self.assertEqual(load(inner, type="dataset").collect(), [{"text": "﻿kept"}])

    @unittest.skipUnless(hasattr(os, "mkfifo"), "named pipes")
    def test_json_pipes_accept_utf8_signature(self):
        cases = {
            ".json": b'\xef\xbb\xbf[{"id":1}]',
            ".jsonl": b'\xef\xbb\xbf{"id":1}\n',
            ".json.gz": gzip.compress(b'\xef\xbb\xbf[{"id":1}]'),
            ".jsonl.gz": gzip.compress(b'\xef\xbb\xbf{"id":1}\n'),
        }
        for suffix, wire in cases.items():
            with self.subTest(suffix=suffix):
                path = self.root / f"rows{suffix}"
                os.mkfifo(path)
                rows = load(path, type="dataset")
                with ThreadPoolExecutor(1) as pool:
                    result = pool.submit(rows.collect)
                    with open(path, "wb") as writer:
                        writer.write(wire)
                    self.assertEqual(result.result(timeout=5), [{"id": 1}])
                path.unlink()

    def test_json_pipe_gzip_decoder_handles_members_and_reports_truncation(self):
        from datashoal.dataset import _GzipBlocks

        first = b'[{"id":1},'
        second = b'{"id":2}]'
        wire = gzip.compress(first) + b"\0" * 3 + gzip.compress(second)
        decoder = _GzipBlocks(BytesIO(wire))
        self.assertEqual(b"".join(iter(lambda: decoder.read1(2), b"")), first + second)
        truncated = _GzipBlocks(BytesIO(wire[:-1]))
        with self.assertRaises(EOFError):
            b"".join(iter(lambda: truncated.read1(2), b""))

    def test_gzip_shard_of_many_empty_members_decodes_in_linear_time(self):
        # gzip.GzipFile copied the rest of its input block for every member,
        # so 4 MB of empty members took 4 to 14 seconds to yield one row.
        rows = [{"id": 1}, {"id": 2}]
        wire = gzip.compress(b"", mtime=0) * 200000 + gzip.compress(b'{"id":1}\n', mtime=0) + b"\0" * 3
        wire += gzip.compress(b'{"id":2}\n', mtime=0)
        for suffix in (".jsonl.gz", ".json.gz", ".txt.gz"):
            with self.subTest(suffix=suffix):
                path = self.root / ("train" + suffix)
                path.write_bytes(wire)
                started = time.perf_counter()
                actual = load(path, type="dataset").collect()
                elapsed = time.perf_counter() - started
                expected = [{"text": json.dumps(row, separators=(",", ":"))} for row in rows] if suffix == ".txt.gz" else rows
                self.assertEqual(actual, expected)
                self.assertLess(elapsed, 2.0)

    def test_gzip_shard_rejects_corrupt_trailing_and_truncated_members(self):
        payload = gzip.compress(b'{"id":1}\n', mtime=0)
        corrupt = bytearray(payload)
        corrupt[-8] ^= 1
        for name, wire, error in (
            ("trailing", payload + b"junk", gzip.BadGzipFile),
            ("crc", bytes(corrupt), gzip.BadGzipFile),
            ("truncated", payload[:-1], EOFError),
        ):
            with self.subTest(name):
                path = self.root / "train.jsonl.gz"
                path.write_bytes(wire)
                with self.assertRaises(error):
                    load(path, type="dataset").collect()

    def test_long_json_pipe_rows_do_not_restart_decoding_for_every_block(self):
        from datashoal.dataset import _AvailableJSONText

        value = ('海 {"label":"literal"} ' + chr(92)) * 50000
        expected = [{"text": value}, {"id": 2}]
        wire = json.dumps(expected, ensure_ascii=False).encode()
        reader = Mock()
        reader.read1.side_effect = [wire[i:i + 1535] for i in range(0, len(wire), 1535)] + [b""]
        text = _AvailableJSONText(reader, "utf-8")
        attempts = []
        original = json.JSONDecoder

        class CountedDecoder(original):
            def raw_decode(self, source, idx=0):
                attempts.append(len(source))
                return super().raw_decode(source, idx)

        with patch("datashoal.dataset._shard_text", return_value=nullcontext(text)), \
             patch("datashoal.dataset.json.JSONDecoder", CountedDecoder):
            actual = load([self.root / "rows.json"], type="dataset").collect()
        self.assertTrue(actual == expected)
        self.assertLess(len(attempts), 20)

    def test_csv_rejects_unfinished_quotes_after_a_valid_multiline_record(self):
        path = self.root / "rows.csv"
        path.write_bytes(b'text\r\n"one\r\ntwo"\r\n\r\n"unfinished\r\nlast')
        dataset = load(path, type="dataset")
        self.assertEqual(dataset.take(1), [{"text": "one\r\ntwo"}])
        with self.assertRaisesRegex(ValueError, r"rows\.csv:6: unexpected end of data"):
            dataset.collect()

    def test_csv_rejects_unfinished_quotes_in_header(self):
        path = self.root / "rows.csv.gz"
        path.write_bytes(gzip.compress(b'"unfinished\nheader'))
        with self.assertRaisesRegex(ValueError, r"rows\.csv\.gz:2: unexpected end of data"):
            load(path, type="dataset").collect()

    def test_ordered_files_and_percentage_prefix(self):
        one = self.root / "b.json.gz"
        two = self.root / "a.jsonl"
        one.write_bytes(gzip.compress(b'{"id":0}\n{"id":1}\n'))
        two.write_text('{"id":2}\n{"id":3}\n')
        data = hf_compat.load_dataset("json", data_files={"train": [one, two]}, split="train[:75%]")
        self.assertEqual(data["id"], [0, 1, 2])
        streams = hf_compat.load_dataset(self.root, data_files={"train": [two.name, one.name]}, streaming=True)
        self.assertEqual(list(streams["train"].take(2)), [{"id": 2}, {"id": 3}])

    def test_zero_percentage_prefix_does_not_read_rows(self):
        path = self.root / "rows.jsonl"
        path.write_bytes(b'{"id": 1}\nBAD\n')
        for streaming in (False, True):
            with self.subTest(streaming=streaming):
                dataset = hf_compat.load_dataset("json", data_files=path, split="train[:0%]", streaming=streaming)
                self.assertEqual(list(dataset), [])

    def test_streaming_percentage_prefix_counts_lazily_and_replays(self):
        path = self.root / "rows.test"
        visits = []

        def read(_):
            for i in range(5):
                visits.append(i)
                yield {"id": i}

        dataset = hf_compat.load_dataset(
            "test", data_files=path, split="train[:50%]", streaming=True, readers={".test": read}
        )
        self.assertEqual(visits, [])
        for _ in range(2):
            visits.clear()
            self.assertEqual(list(dataset), [{"id": 0}, {"id": 1}])
            self.assertEqual(visits, [0, 1, 2, 3, 4, 0, 1])

    def test_materialized_percentage_prefix_replays_regular_shard(self):
        from datashoal import Dataset

        path = self.root / "rows.jsonl"
        path.write_text("fixture")
        visits = []

        def factory():
            for i in range(4):
                visits.append(i)
                yield {"id": i}

        with patch("datashoal.hf_compat._read", return_value=Dataset(factory)):
            dataset = hf_compat.load_dataset("json", data_files=path, split="train[:50%]")
        self.assertEqual(list(dataset), [{"id": 0}, {"id": 1}])
        self.assertEqual(visits, [0, 1, 2, 3, 0, 1])

    def test_materialized_percentage_prefix_keeps_one_pass_for_custom_readers(self):
        source = self.root / "rows.custom"
        source.touch()
        reads = []

        def reader(path):
            reads.append(path)
            yield from ({"id": i} for i in range(4))

        result = hf_compat.load_dataset(
            "custom", data_files=source, split="train[:50%]", readers={".custom": reader},
        )
        self.assertEqual(list(result), [{"id": 0}, {"id": 1}])
        self.assertEqual(reads, [source])

    def test_percentage_slices_count_parquet_and_arrow_rows_from_metadata(self):
        import datashoal.arrow
        import datashoal.parquet
        from datashoal import Parquet

        parquet = self.root / "rows.parquet"
        Parquet.save(parquet, ({"id": i} for i in range(8)), schema={"id": "int64"}, row_group_size=2)
        arrow = self.root / "rows.arrow"
        arrow.write_bytes(base64.b64decode(ARROW_WITH_PADDED_INTEGERS))
        decode_groups = datashoal.parquet._group_batches
        read_batches = datashoal.arrow._batches
        decoded = []

        def group_batches(file, group, *args, **kwargs):
            decoded.append(("parquet", group[3]))
            return decode_groups(file, group, *args, **kwargs)

        def batches(*args, **kwargs):
            for count, columns in read_batches(*args, **kwargs):
                if columns:
                    decoded.append(("arrow", count))
                yield count, columns

        cases = (
            ("parquet", parquet, "train[:25%]", [0, 1], [("parquet", 2)]),
            ("parquet", parquet, "train[:-75%]", [0, 1], [("parquet", 2)]),
            ("parquet", [parquet, parquet], "train[:-75%]", [0, 1, 2, 3], [("parquet", 2)] * 2),
            ("arrow", arrow, "train[:34%]", [41], [("arrow", 2)]),
            ("arrow", arrow, "train[:-2]", [41], [("arrow", 2)]),
        )
        with patch("datashoal.parquet._group_batches", group_batches), patch("datashoal.arrow._batches", batches):
            for builder, files, split, expected, reads in cases:
                for streaming in (False, True):
                    with self.subTest(builder=builder, split=split, files=files, streaming=streaming):
                        decoded.clear()
                        dataset = hf_compat.load_dataset(builder, data_files=files, split=split, streaming=streaming)
                        self.assertEqual([row["id"] for row in dataset], expected)
                        # Only the row groups or batches inside the range are decoded;
                        # the split size comes from the footer or batch headers.
                        self.assertEqual(decoded, reads)

    def test_percentage_slices_count_mixed_shards(self):
        from datashoal import Parquet

        parquet = self.root / "rows.parquet"
        Parquet.save(parquet, ({"id": i} for i in range(4)), schema={"id": "int64"}, row_group_size=3)
        arrow = self.root / "rows.arrow"
        arrow.write_bytes(base64.b64decode(ARROW_WITH_PADDED_INTEGERS))
        text = self.root / "rows.jsonl.gz"
        text.write_bytes(gzip.compress(b'{"id": 4}\n\n{"id": 5}\n'))
        custom = self.root / "rows.custom"
        custom.touch()

        def reader(_):
            yield from ({"id": i} for i in (6, 7))

        files = {"train": [parquet, arrow, text, custom]}
        everything = [0, 1, 2, 3, 41, 42, 43, 4, 5, 6, 7]
        for split, expected in {
            "train[:50%]": everything[:6],
            "train[-30%:]": everything[-3:],
            "train[10%:-10%]": everything[1:-1],
            "train[-3:-1]": everything[-3:-1],
        }.items():
            for streaming in (False, True):
                with self.subTest(split=split, streaming=streaming):
                    dataset = hf_compat.load_dataset(
                        self.root, data_files=files, split=split, streaming=streaming, readers={".custom": reader},
                    )
                    self.assertEqual([row["id"] for row in dataset], expected)

    def test_split_slices_select_hf_ranges(self):
        path = self.root / "rows.jsonl"
        path.write_text("".join(f'{{"id": {i}}}\n' for i in range(7)))
        # Expected ranges follow HF ReadInstruction: percentages round to the
        # closest row (ties to even), then negative bounds count from the end.
        cases = {
            "train[2:]": [2, 3, 4, 5, 6],
            "train[-2:]": [5, 6],
            "train[1:3]": [1, 2],
            "train[:-1]": [0, 1, 2, 3, 4, 5],
            "train[3:1]": [],
            "train[:]": [0, 1, 2, 3, 4, 5, 6],
            "train[-100:2]": [0, 1],
            "train[25%:75%]": [2, 3, 4],
            "train[-50%:]": [3, 4, 5, 6],
            "train[10%:]": [1, 2, 3, 4, 5, 6],
        }
        for split, expected in cases.items():
            for streaming in (False, True):
                with self.subTest(split=split, streaming=streaming):
                    dataset = hf_compat.load_dataset("json", data_files=path, split=split, streaming=streaming)
                    self.assertEqual([row["id"] for row in dataset], expected)
                    self.assertEqual([row["id"] for row in dataset], expected)
        for split in ("train[5]", "train[:150%]", "train[-101%:]", "train[1:2]x"):
            with self.subTest(split=split), self.assertRaises(ValueError):
                hf_compat.load_dataset("json", data_files=path, split=split)

    def test_split_names_must_exist_and_concatenation_is_rejected(self):
        path = self.root / "rows.jsonl"
        path.write_text("".join(f'{{"id": {i}}}\n' for i in range(4)))
        named = {"train": path, "test": path}
        # Like HF datasets, unnamed data_files and a single file path form the
        # "train" split; a split the files do not provide raises instead of
        # silently returning the train rows.
        cases = [
            ("json", path, "validation"),
            ("json", path, "test[:2]"),
            ("json", [path, path], "validation"),
            ("json", named, "validation"),
            (path, None, "validation"),
        ]
        for source, data_files, split in cases:
            for streaming in (False, True):
                with self.subTest(source=source, data_files=data_files, split=split, streaming=streaming):
                    with self.assertRaisesRegex(ValueError, "Unknown split"):
                        hf_compat.load_dataset(source, data_files=data_files, split=split, streaming=streaming)
        # "+" concatenation is not supported; it must not be read as a split name.
        for data_files in (path, named):
            for split in ("train+test", "train + test", "train[:2]+train[-1:]"):
                for streaming in (False, True):
                    with self.subTest(data_files=data_files, split=split, streaming=streaming):
                        with self.assertRaisesRegex(ValueError, "concatenation"):
                            hf_compat.load_dataset("json", data_files=data_files, split=split, streaming=streaming)
        self.assertEqual([row["id"] for row in hf_compat.load_dataset(path, split="train[1:3]")], [1, 2])
        self.assertEqual(
            [row["id"] for row in hf_compat.load_dataset("json", data_files=named, split="test[-1:]")], [3],
        )

    def test_streaming_absolute_split_slice_stops_early(self):
        path = self.root / "rows.jsonl"
        path.write_bytes(b'{"id": 0}\n{"id": 1}\n{"id": 2}\nBAD\n')
        dataset = hf_compat.load_dataset("json", data_files=path, split="train[1:3]", streaming=True)
        self.assertEqual(list(dataset), [{"id": 1}, {"id": 2}])
        self.assertEqual(hf_compat.load_dataset("json", data_files=path, split="train[1:3]")["id"], [1, 2])

    def test_streaming_full_percentage_prefix_stops_early(self):
        path = self.root / "rows.jsonl"
        path.write_bytes(b'{"id": 1}\nBAD\n')
        dataset = hf_compat.load_dataset("json", data_files=path, split="train[:100%]", streaming=True)
        self.assertEqual(list(dataset.take(1)), [{"id": 1}])

    def test_compat_discovers_shards_in_local_data_directory(self):
        directory = self.root / "dataset"
        data = directory / "data"
        data.mkdir(parents=True)
        (data / "train-00001.jsonl").write_bytes(b'{"id": 2}\n')
        (data / "train-00000.jsonl").write_bytes(b'{"id": 1}\n')
        self.assertEqual(
            list(hf_compat.load_dataset(directory, split="train")),
            [{"id": 1}, {"id": 2}],
        )

    def test_explicit_format_and_local_directory_resolve_relative_files_distinctly(self):
        directory = self.root / "json"
        directory.mkdir()
        (self.root / "rows.jsonl").write_bytes(b'{"id": 1}\n')
        (directory / "rows.jsonl").write_bytes(b'{"id": 2}\n')
        previous = Path.cwd()
        try:
            os.chdir(self.root)
            self.assertEqual(list(hf_compat.load_dataset("json", data_files="rows.jsonl", split="train")), [{"id": 1}])
            self.assertEqual(list(hf_compat.load_dataset(Path("json"), data_files="rows.jsonl", split="train")), [{"id": 2}])
        finally:
            os.chdir(previous)

    def test_relative_local_shard_paths_are_bound_on_construction(self):
        other = self.root / "other"
        other.mkdir()
        (self.root / "train.jsonl").write_bytes(b'{"id": 1}\n')
        (other / "train.jsonl").write_bytes(b'{"id": 2}\n')
        previous = Path.cwd()
        try:
            os.chdir(self.root)
            native = load("train.jsonl", type="dataset")
            compatible = hf_compat.load_dataset("json", data_files="train.jsonl", split="train", streaming=True)
            os.chdir(other)
            self.assertEqual(native.collect(), [{"id": 1}])
            self.assertEqual(list(compatible), [{"id": 1}])
        finally:
            os.chdir(previous)

    @unittest.skipUnless(hasattr(os, "mkfifo"), "named pipes")
    def test_single_fifo_uses_the_shard_reader(self):
        path = self.root / "train.txt"
        os.mkfifo(path)
        self.assertTrue(callable(load(path, type="dataset").collect))
        self.assertTrue(callable(hf_compat.load_dataset(path, streaming=True).collect))

    @unittest.skipUnless(hasattr(os, "mkfifo"), "named pipes")
    def test_streaming_size_dependent_slice_reads_a_pipe_once(self):
        # Counting a pipe consumes it; a second pass would reopen the pipe and
        # wait for another writer instead of returning the slice.
        cases = {"train[-2:]": [2, 3], "train[:50%]": [0, 1], "train[1:-1]": [1, 2]}
        for split, expected in cases.items():
            with self.subTest(split=split):
                path = self.root / "rows.jsonl"
                os.mkfifo(path)
                dataset = hf_compat.load_dataset("json", data_files=path, split=split, streaming=True)
                pool = ThreadPoolExecutor(1)
                try:
                    result = pool.submit(list, dataset)
                    with open(path, "w", encoding="utf-8") as writer:
                        writer.write("".join(json.dumps({"id": i}) + "\n" for i in range(4)))
                    try:
                        rows = result.result(timeout=5)
                    except TimeoutError:
                        # Release a reader blocked on a second open of the pipe.
                        try:
                            os.close(os.open(path, os.O_WRONLY | os.O_NONBLOCK))
                        except OSError:
                            pass
                        self.fail("the slice reopened the pipe for a second pass")
                    self.assertEqual([row["id"] for row in rows], expected)
                    # Each pass reads one writer's rows.
                    replay = pool.submit(list, dataset)
                    with open(path, "w", encoding="utf-8") as writer:
                        writer.write("".join(json.dumps({"id": i}) + "\n" for i in range(4)))
                    self.assertEqual([row["id"] for row in replay.result(timeout=5)], expected)
                finally:
                    pool.shutdown()
                    path.unlink()

    def test_reader_scope_manifest_order_and_shared_cursor(self):
        split = self.root / "train"
        split.mkdir()
        names = ["b.bin", "a.bin"]
        (split / "state.json").write_text(json.dumps({"_data_files": [{"filename": n} for n in names]}))
        calls = []
        def decoder(path):
            calls.append(path.name)
            yield {"name": path.name}
        readers = {".bin": decoder}
        ds = hf_compat.load_dataset(self.root, readers=readers, streaming=True, split="train")
        readers.clear()
        self.assertEqual(list(ds.take(1)), [{"name": names[0]}])
        self.assertEqual(calls, names[:1])
        barrier = Barrier(2)
        cursor = iter(ds)
        def advance(_):
            barrier.wait(5)
            return next(cursor)["name"]
        with ThreadPoolExecutor(2) as pool:
            self.assertCountEqual(pool.map(advance, range(2)), names)
        self.assertEqual(list(cursor), [])
        (split / "state.json").write_text('{"_data_files":[{"filename":"../escape.bin"}]}')
        with self.assertRaises(ValueError):
            hf_compat.load_dataset(self.root, readers={".bin": decoder}, split="train")

    def test_pinned_cached_arrow_split_loads_offline(self):
        repo = self.root / "hub/datasets--demo--shoal"
        snapshot = repo / "snapshots" / COMMIT
        snapshot.mkdir(parents=True)
        entry = base64.b64decode(ARROW)
        (snapshot / "train.arrow").write_bytes(entry)
        compressed = gzip.compress(entry)
        (snapshot / "train.arrow.gz").write_bytes(compressed)
        (repo / "trees").mkdir()
        (repo / "trees" / f"{COMMIT}.json").write_text(json.dumps({
            "format_version": 1,
            "files": {"train.arrow": {"size": len(entry)}, "train.arrow.gz": {"size": len(compressed)}},
        }))
        with (
            patch.dict(os.environ, {"HF_HOME": str(self.root)}, clear=True),
            patch("datashoal.hub._open", side_effect=AssertionError("unexpected network request")),
        ):
            data = load("demo/shoal", type="dataset", revision=COMMIT, split="train")
            self.assertEqual(data.collect(), ROWS)

    def test_offline_named_split_from_standard_hf_cache(self):
        repo = self.root / "hub/datasets--demo--shoal"
        blob = repo / "blobs" / ("b" * 40)
        blob.parent.mkdir(parents=True)
        blob.write_bytes(b'{"id":7}\n')
        shard = repo / "snapshots" / COMMIT / "data/train.jsonl"
        shard.parent.mkdir(parents=True)
        if os.name == "nt":
            shard.write_bytes(blob.read_bytes())
        else:
            shard.symlink_to(os.path.relpath(blob, shard.parent))
        refs = repo / "refs"
        refs.mkdir()
        (refs / "main").write_text(COMMIT)

        with (
            patch.dict(os.environ, {"HF_HOME": str(self.root)}, clear=True),
            patch("datashoal.hub._open", side_effect=AssertionError("unexpected network request")),
        ):
            self.assertEqual(load("demo/shoal", type="dataset", file="data/train.jsonl").collect(), [{"id": 7}])
            for download in (False, True):
                self.assertEqual(
                    load("demo/shoal", type="dataset", split="train", download=download).collect(),
                    [{"id": 7}],
                )
            self.assertEqual(
                list(hf_compat.load_dataset("demo/shoal", split="train[:1]", streaming=True)),
                [{"id": 7}],
            )
            with patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}):
                self.assertEqual(
                    load("demo/shoal", type="dataset", split="train", download=True).collect(),
                    [{"id": 7}],
                )

    def test_offline_named_split_requires_all_numbered_shards_and_one_layout(self):
        repo = self.root / "hub/datasets--demo--shoal"
        folder = repo / "snapshots" / COMMIT / "calibration/data"
        folder.mkdir(parents=True)
        (folder / "train-00001-of-00002.jsonl").write_bytes(b'{"id": 1}\n')
        with (
            patch.dict(os.environ, {"HF_HOME": str(self.root)}, clear=True),
            patch("datashoal.hub._open", side_effect=AssertionError("unexpected network request")),
        ):
            def read_split():
                return load("demo/shoal", type="dataset", revision=COMMIT, split="train", config="calibration").collect()

            with self.assertRaisesRegex(FileNotFoundError, "Missing cached Viewer"):
                read_split()
            (folder / "train-00000-of-00002.jsonl").write_bytes(b'{"id": 0}\n')
            start = Barrier(2)

            def concurrent_read(_):
                start.wait(timeout=5)
                return read_split()

            expected = [{"id": 0}, {"id": 1}]
            with ThreadPoolExecutor(2) as pool:
                self.assertEqual(list(pool.map(concurrent_read, range(2))), [expected, expected])
            (folder / "train.jsonl").write_bytes(b'{"id": 9}\n')
            with self.assertRaisesRegex(FileNotFoundError, "Missing cached Viewer"):
                read_split()

    def test_offline_named_split_reads_fingerprinted_push_to_hub_shards(self):
        # datasets push_to_hub named shards data/<split>-NNNNN-of-NNNNN-<fingerprint>.<ext>
        # (for example tatsu-lab/alpaca and HuggingFaceH4/ultrachat_200k); HF's sharded
        # split pattern data/{split}-[0-9]{5}-of-[0-9]{5}*.* reads them as one split.
        repo = self.root / "hub/datasets--demo--shoal"
        folder = repo / "snapshots" / COMMIT / "data"
        folder.mkdir(parents=True)
        (folder / "train_sft-00001-of-00002-0a1804bcb6ae68c6.jsonl").write_bytes(b'{"id": 1}\n')
        (folder / "test_sft-00000-of-00001-f7dfac4afe5b93f4.jsonl").write_bytes(b'{"id": 9}\n')
        with (
            patch.dict(os.environ, {"HF_HOME": str(self.root)}, clear=True),
            patch("datashoal.hub._open", side_effect=AssertionError("unexpected network request")),
        ):
            def read_split():
                return load("demo/shoal", type="dataset", revision=COMMIT, split="train_sft").collect()

            # Every advertised index is still required.
            with self.assertRaisesRegex(FileNotFoundError, "Missing cached Viewer"):
                read_split()
            (folder / "train_sft-00000-of-00002-a3ecf92756993583.jsonl").write_bytes(b'{"id": 0}\n')
            self.assertEqual(read_split(), [{"id": 0}, {"id": 1}])
            self.assertEqual(
                load("demo/shoal", type="dataset", revision=COMMIT, split="test_sft").collect(), [{"id": 9}],
            )
            # A stale shard from another push with the same index is ambiguous.
            (folder / "train_sft-00000-of-00002-ffffffffffffffff.jsonl").write_bytes(b'{"id": 5}\n')
            with self.assertRaisesRegex(FileNotFoundError, "Missing cached Viewer"):
                read_split()

    def test_offline_named_split_with_inventory_reads_fingerprinted_shards(self):
        repo = self.root / "hub/datasets--demo--shoal"
        folder = repo / "snapshots" / COMMIT / "data"
        folder.mkdir(parents=True)
        shard = folder / "train-00000-of-00001-a09b74b3ef9c3b56.jsonl"
        shard.write_bytes(b'{"id": 3}\n')
        (repo / "trees").mkdir()
        (repo / "trees" / f"{COMMIT}.json").write_text(json.dumps({
            "format_version": 1,
            "files": {"data/train-00000-of-00001-a09b74b3ef9c3b56.jsonl": {"size": shard.stat().st_size}},
        }))
        with (
            patch.dict(os.environ, {"HF_HOME": str(self.root)}, clear=True),
            patch("datashoal.hub._open", side_effect=AssertionError("unexpected network request")),
        ):
            self.assertEqual(load("demo/shoal", type="dataset", split="train", revision=COMMIT).collect(),
                             [{"id": 3}])

    def test_offline_named_split_declines_layouts_where_hf_assigns_more_files(self):
        # Expected HF assignments come from datasets.data_files.get_data_patterns
        # (datasets 5.2.0) on the same file lists.
        cases = [
            # HF train: data/train.jsonl and data/train-extra.jsonl
            ({"data/train.jsonl": b'{"id": 0}\n', "data/train-extra.jsonl": b'{"id": 1}\n'}, False),
            # HF train: train.jsonl and train_v2.jsonl
            ({"train.jsonl": b'{"id": 0}\n', "train_v2.jsonl": b'{"id": 1}\n'}, False),
            # HF train: training.jsonl is a train keyword file too
            ({"train.jsonl": b'{"id": 0}\n', "training.jsonl": b'{"id": 1}\n'}, False),
            # HF train: train/a.jsonl only, the split directory takes precedence
            ({"data/train.jsonl": b'{"id": 0}\n', "data/train/a.jsonl": b'{"id": 1}\n'}, False),
            # HF train: data/train.jsonl and extra/train.jsonl
            ({"data/train.jsonl": b'{"id": 0}\n', "extra/train.jsonl": b'{"id": 1}\n'}, True),
            # HF sharded mode has no train split here, only test
            ({"train.jsonl": b'{"id": 0}\n', "data/test-00000-of-00001.jsonl": b'{"id": 1}\n'}, False),
        ]
        for index, (files, tree_only) in enumerate(cases):
            for with_tree in (True,) if tree_only else (False, True):
                with self.subTest(files=sorted(files), tree=with_tree):
                    repo = self.root / f"hub{index}{int(with_tree)}/datasets--demo--shoal"
                    snapshot = repo / "snapshots" / COMMIT
                    for name, data in files.items():
                        (snapshot / name).parent.mkdir(parents=True, exist_ok=True)
                        (snapshot / name).write_bytes(data)
                    if with_tree:
                        (repo / "trees").mkdir()
                        (repo / "trees" / f"{COMMIT}.json").write_text(json.dumps({
                            "format_version": 1,
                            "files": {name: {"size": len(data)} for name, data in files.items()},
                        }))
                    with (
                        # HF_HOME keeps the Viewer cache lookup inside the test root; with the
                        # environment cleared, Windows cannot resolve "~".
                        patch.dict(os.environ, {"HF_HOME": str(self.root / "hf-home"),
                                                "HF_HUB_CACHE": str(repo.parent)}, clear=True),
                        patch("datashoal.hub._open", side_effect=AssertionError("unexpected network request")),
                        self.assertRaisesRegex(FileNotFoundError, "Missing cached Viewer"),
                    ):
                        load("demo/shoal", type="dataset", revision=COMMIT, split="train").collect()

    def test_offline_named_split_keeps_hf_sharded_split_next_to_prefixed_split(self):
        # HF sharded mode: train = data/train-00000-of-00001.jsonl only, train_sft is its own split.
        repo = self.root / "hub/datasets--demo--shoal"
        folder = repo / "snapshots" / COMMIT / "data"
        folder.mkdir(parents=True)
        (folder / "train-00000-of-00001.jsonl").write_bytes(b'{"id": 0}\n')
        (folder / "train_sft-00000-of-00001.jsonl").write_bytes(b'{"id": 1}\n')
        with (
            patch.dict(os.environ, {"HF_HOME": str(self.root)}, clear=True),
            patch("datashoal.hub._open", side_effect=AssertionError("unexpected network request")),
        ):
            for split, rows in (("train", [{"id": 0}]), ("train_sft", [{"id": 1}])):
                self.assertEqual(load("demo/shoal", type="dataset", revision=COMMIT, split=split).collect(), rows)

    def test_offline_split_prefers_tree_inventory_over_partial_snapshot(self):
        repo = self.root / "hub/datasets--demo--shoal"
        shard = repo / "snapshots" / COMMIT / "data/train.jsonl"
        shard.parent.mkdir(parents=True)
        shard.write_bytes(b'{"id": 1}\n')
        (repo / "trees").mkdir()
        (repo / "trees" / f"{COMMIT}.json").write_text(json.dumps({
            "format_version": 1,
            "files": {
                "data/train.jsonl": {"size": shard.stat().st_size},
                "data/train.csv": {"size": 9},
            },
        }))
        with (
            patch.dict(os.environ, {"HF_HOME": str(self.root)}, clear=True),
            patch("datashoal.hub._open", side_effect=AssertionError("unexpected network request")),
            self.assertRaisesRegex(FileNotFoundError, "Missing cached Viewer"),
        ):
            load("demo/shoal", type="dataset", revision=COMMIT, split="train").collect()

    def test_pinned_remote_json_shard_and_offline_replay(self):
        entry = b'{"id":7}\ninvalid unread row'
        oid = hashlib.sha1(b"blob %d\0" % len(entry) + entry).hexdigest()
        listing = {"sha": COMMIT, "siblings": [{"rfilename": "data/shard.json", "size": len(entry), "blobId": oid}]}
        args = dict(data_files="data/shard.json", split="train[:1]", streaming=True, revision=COMMIT)
        with patch.dict(os.environ, {"HF_HOME": str(self.root)}, clear=True):
            with patch("datashoal.hub._open", side_effect=[Response(json.dumps(listing).encode()), Response(entry)]):
                self.assertEqual(list(hf_compat.load_dataset("demo/shoal", local_only=False, **args)), [{"id": 7}])
            with patch("datashoal.hub._open", side_effect=AssertionError):
                self.assertEqual(list(hf_compat.load_dataset("demo/shoal", **args)), [{"id": 7}])
