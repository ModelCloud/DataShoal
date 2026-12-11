# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

import io
import json
import struct
import unittest
from unittest.mock import patch

from datashoal import xet
from datashoal.xet import _ranges


def pack(payload):
    return (b"\0" + len(payload).to_bytes(3, "little")) * 2 + payload


def lz4_zeros(size):
    # One zero literal followed by one overlapping match expands a ~530-byte frame to `size` bytes.
    extension = size - 20
    block = b"\x1f\x00\x01\x00" + b"\xff" * (extension // 255) + bytes([extension % 255])
    frame = b"\x04\x22\x4d\x18\x60\x70\x00" + struct.pack("<I", len(block)) + block + bytes(4)
    return b"\0" + len(frame).to_bytes(3, "little") + b"\x01" + size.to_bytes(3, "little") + frame


class Response(io.BytesIO):
    status = 206

    def __init__(self, data, headers):
        super().__init__(data)
        self.headers = headers

    def read(self, size):
        if not 0 <= size <= 132096:
            raise AssertionError(f"Unbounded payload read of {size} bytes")
        return super().read(size)


class XetRangesTests(unittest.TestCase):
    def setUp(self):
        self.url = "https://example.invalid/file"
        self.first = b"a" * 131072
        self.last = b"z" * 65536
        left = pack(self.first) * 2
        skipped = pack(b"ordinary bytes in the gap")
        right = pack(self.last) * 3
        self.wire = left + skipped + right
        self.spans = [(0, len(left) - 1), (len(left) + len(skipped), len(self.wire) - 1)]
        self.entry = {"url": self.url, "ranges": [
            {"bytes": {"start": start, "end": end}, "chunks": {"start": first, "end": last}}
            for (start, end), (first, last) in zip(self.spans, ((0, 2), (3, 6)))
        ]}

    def test_coalesced_response_discards_gap_in_order(self):
        response = Response(self.wire, {"Content-Range": f"bytes 0-{len(self.wire)-1}/{len(self.wire)}"})
        with patch("datashoal.xet._request", return_value=response):
            self.assertEqual(list(_ranges(self.entry)),
                             [(0, self.first), (1, self.first), (3, self.last), (4, self.last), (5, self.last)])

    def test_multipart_stream_uses_content_range_to_match_out_of_order_parts(self):
        boundary = b"range-boundary"
        parts = []
        for start, end in reversed(self.spans):
            headers = f"Content-Range: bytes {start}-{end}/{len(self.wire)}\r\n\r\n".encode()
            parts.append(b"--" + boundary + b"\r\n" + headers + self.wire[start:end+1] + b"\r\n")
        for ending in (b"", b"\r\n"):
            with self.subTest(ending=ending):
                response = Response(
                    b"\r\n" + b"".join(parts) + b"--" + boundary + b"--" + ending,
                    {"Content-Type": 'multipart/byteranges; boundary="range-boundary"'},
                )
                with patch("datashoal.xet._request", return_value=response):
                    results = dict(_ranges(self.entry))
                self.assertEqual(results, {0: self.first, 1: self.first, 3: self.last, 4: self.last, 5: self.last})

    def test_single_response_retains_direct_range_support(self):
        start, end = self.spans[0]
        response = Response(self.wire[start:end + 1], {"Content-Range": f"bytes {start}-{end}/{len(self.wire)}"})
        entry = {"url": self.url, "ranges": self.entry["ranges"][:1]}
        with patch("datashoal.xet._request", return_value=response):
            self.assertEqual(list(_ranges(entry)), [(0, self.first), (1, self.first)])


class XetReconstructionWindowTests(unittest.TestCase):
    file_id = "ab" * 32

    def reconstruct(self, entries, *, size=131072, terms=None, padding=0):
        plan = {
            "offset_into_first_range": 0,
            "terms": terms or [{"hash": "x0", "range": {"start": 0, "end": 1}, "unpacked_length": size}],
            "xorbs": {f"x{i}": [entry] for i, (entry, _) in enumerate(entries)},
        }
        body = json.dumps(plan).encode() + b" " * padding
        self.plan_reads = []

        class Plan(io.BytesIO):
            def read(inner, count=-1):
                self.plan_reads.append(count)
                return super().read(count)
        wires = {entry["url"]: wire for entry, wire in entries}
        decoded = []
        lz4 = xet._lz4

        def counted(frame, expected):
            data = lz4(frame, expected)
            decoded.append(len(data))
            return data

        def transfer(url, *, headers):
            wire = wires[url]
            return Response(wire, {"Content-Range": f"bytes 0-{len(wire) - 1}/{len(wire)}"})

        with (
            patch.object(xet._Session, "request", return_value=Plan(body)),
            patch.object(xet, "_request", side_effect=transfer),
            patch.object(xet, "_lz4", side_effect=counted),
            patch.object(xet, "_RANGE_BYTES", 1 << 20),
            patch.object(xet, "_PLAN_BYTES", 1 << 16, create=True),
        ):
            try:
                return b"".join(xet.reconstruct("org/demo", "model", "a" * 40, "w.bin", size, self.file_id, None))
            finally:
                self.decoded = sum(decoded)

    @staticmethod
    def entry(url, chunks):
        wire = b"".join(chunks)
        spec = {"bytes": {"start": 0, "end": len(wire) - 1}, "chunks": {"start": 0, "end": len(chunks)}}
        return {"url": url, "ranges": [spec]}, wire

    def test_window_within_budget_reconstructs_referenced_chunk(self):
        entry = self.entry("https://example.invalid/0", [lz4_zeros(131072)])
        self.assertEqual(self.reconstruct([entry]), bytes(131072))

    def test_compressed_expansion_is_charged_before_decoding(self):
        # 64 frames fit well inside the 1 MiB transfer budget but expand to 8 MiB.
        entry = self.entry("https://example.invalid/0", [lz4_zeros(131072)] * 64)
        self.assertLess(len(entry[1]), 1 << 16)
        with self.assertRaisesRegex(ValueError, "Oversized Xet reconstruction window"):
            self.reconstruct([entry])
        self.assertLessEqual(self.decoded, 1 << 20)

    def test_transfer_budget_is_shared_by_every_fetch_entry(self):
        # Each entry is within the per-request budget; together they exceed it.
        raw = b"\0" + (100000).to_bytes(3, "little") + b"\0" + (100000).to_bytes(3, "little") + bytes(100000)
        entries = [self.entry(f"https://example.invalid/{i}", [raw] * 4) for i in range(4)]
        entries[0] = self.entry("https://example.invalid/0", [lz4_zeros(131072)] + [raw] * 3)
        with self.assertRaisesRegex(ValueError, "Oversized Xet byte ranges"):
            self.reconstruct(entries)

    def test_plan_body_is_read_within_its_limit(self):
        entry = self.entry("https://example.invalid/0", [lz4_zeros(131072)])
        self.assertEqual(self.reconstruct([entry], padding=(1 << 16) - 1024), bytes(131072))
        with self.assertRaisesRegex(ValueError, "Oversized Xet reconstruction plan"):
            self.reconstruct([entry], padding=1 << 16)
        # The plan is never read without a bound, so an endless body cannot fill memory.
        self.assertTrue(self.plan_reads)
        self.assertTrue(all(0 <= count <= (1 << 16) + 1 for count in self.plan_reads), self.plan_reads)

    def test_repeated_term_chunks_are_charged_per_visit(self):
        # 64 empty chunks cost 512 KiB of the 1 MiB decode budget once, but every
        # term may walk all of them again without producing output.
        empty = self.entry("https://example.invalid/1", [pack(b"")] * 64)
        data = self.entry("https://example.invalid/0", [lz4_zeros(131072)])
        terms = [{"hash": "x1", "range": {"start": 0, "end": 64}, "unpacked_length": 0}] * 200
        terms.append({"hash": "x0", "range": {"start": 0, "end": 1}, "unpacked_length": 131072})
        with self.assertRaisesRegex(ValueError, "Oversized Xet reconstruction terms"):
            self.reconstruct([data, empty], terms=terms)

    def test_repeated_content_within_budget_reconstructs(self):
        payload = b"r" * 65536
        entry = self.entry("https://example.invalid/0", [pack(payload)])
        terms = [{"hash": "x0", "range": {"start": 0, "end": 1}, "unpacked_length": len(payload)}] * 4
        self.assertEqual(self.reconstruct([entry], size=4 * len(payload), terms=terms), payload * 4)


class BoundedBody(io.BytesIO):
    def __init__(self, data, limit):
        super().__init__(data)
        self.limit = limit
        self.reads = []

    def read(self, size=-1):
        self.reads.append(size)
        if size is None or not 0 <= size <= self.limit:
            raise AssertionError(f"Unbounded response read of {size} bytes")
        return super().read(size)


class XetControlResponseTests(unittest.TestCase):
    file_id = "b" * 64

    def token(self, body):
        response = BoundedBody(body, (64 << 10) + 1)
        session = xet._Session("org/demo", "model", "main", "read", None)
        with patch.object(xet.hub, "_open", return_value=response), \
                patch.object(xet, "_request", return_value=io.BytesIO()) as request:
            session.request("/v1/demo")
        return response, request

    def test_access_token_within_limit_is_used(self):
        auth = {"casUrl": "https://cas.invalid/", "accessToken": "t" * ((64 << 10) - 128), "exp": 2 ** 40}
        response, request = self.token(json.dumps(auth).encode())
        request.assert_called_once_with("https://cas.invalid/v1/demo", token=auth["accessToken"])
        self.assertTrue(response.reads)

    def test_access_token_is_read_within_its_limit(self):
        with self.assertRaisesRegex(ValueError, "Oversized Xet access token"):
            self.token(b'{"casUrl":"' + b"x" * (1 << 20) + b'"}')

    def paths_info(self, body):
        response = BoundedBody(body, (1 << 20) + 1)
        with patch.object(xet, "_request", return_value=response):
            return list(xet.reconstruct("org/demo", "model", "a" * 40, "w.bin", 0, None, None))

    def test_paths_info_within_limit_resolves_file_id(self):
        entries = [{"path": "w.bin", "xetHash": self.file_id, "pad": "p" * ((1 << 20) - 256)}]
        self.assertEqual(self.paths_info(json.dumps(entries).encode()), [])

    def test_paths_info_is_read_within_its_limit(self):
        entries = [{"path": "w.bin", "xetHash": self.file_id, "pad": "p" * (2 << 20)}]
        with self.assertRaisesRegex(ValueError, "Oversized Hub paths-info response"):
            self.paths_info(json.dumps(entries).encode())
class XetPlanValueTests(unittest.TestCase):
    @staticmethod
    def items(unit, count):
        return b"[" + b",".join([unit] * count) + b"]"

    def parse(self, body):
        import tracemalloc
        tracemalloc.start()
        try:
            return xet._plan(io.BytesIO(body))
        finally:
            self.peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()

    def test_plan_value_count_is_charged_before_parsing(self):
        # Well under the 16 MiB byte limit, but each "{}" becomes a 64-byte dict.
        body = self.items(b"{}", 1 << 20)
        self.assertLess(len(body), xet._PLAN_BYTES // 4)
        with self.assertRaisesRegex(ValueError, "Oversized Xet reconstruction plan"):
            self.parse(body)
        self.assertLess(self.peak, 4 << 20)

    def test_plan_values_at_limit_are_parsed(self):
        # One opening bracket and (count - 1) commas stay below the value limit.
        count = (1 << 18) - 1
        self.assertEqual(self.parse(self.items(b"0", count)), [0] * count)
        with self.assertRaisesRegex(ValueError, "Oversized Xet reconstruction plan"):
            self.parse(self.items(b"0", count + 1))

    def test_legitimate_dense_plan_is_parsed(self):
        # One term and one signed fetch entry per minimum-size chunk of an 8 MiB window.
        url = "https://transfer.invalid/xorbs/default/" + "c" * 64 + "?X-Amz-Signature=" + "d" * 512
        plan = {"offset_into_first_range": 0, "terms": [], "xorbs": {}}
        for i in range(1024):
            key = f"{i:064x}"
            plan["terms"].append({"hash": key, "unpacked_length": 8192, "range": {"start": 0, "end": 1}})
            plan["xorbs"][key] = [{"url": url, "url_range": {"start": 0, "end": 8199}, "ranges": [
                {"chunks": {"start": 0, "end": 1}, "bytes": {"start": 0, "end": 8199}}]}]
        self.assertEqual(self.parse(json.dumps(plan).encode()), plan)

    def test_deep_plan_nesting_raises_value_error(self):
        depth = 200000
        with self.assertRaisesRegex(ValueError, "Invalid Xet reconstruction plan nesting"):
            self.parse(b"[" * depth + b"]" * depth)
