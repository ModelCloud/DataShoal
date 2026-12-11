# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

import io
import unittest
from unittest.mock import patch

from datashoal.xet import _ranges


def pack(payload):
    return (b"\0" + len(payload).to_bytes(3, "little")) * 2 + payload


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
