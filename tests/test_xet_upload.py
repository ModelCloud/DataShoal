# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

import hashlib
import io
import random
import struct
import unittest
from unittest.mock import patch

from datashoal import _xet_upload as upload


class XetUploadTests(unittest.TestCase):
    def test_incremental_file_tree_matches_eager_grouping(self):
        rng = random.Random(7352)
        nodes = [(rng.randbytes(32), rng.randrange(1, 131073)) for _ in range(8192)]
        for count in (0, 1, 2, 3, 8, 9, 10, 37, 128, 257, len(nodes)):
            with self.subTest(count=count):
                tree = upload._FileRoot()
                for node in nodes[:count]:
                    tree.add(node)
                self.assertTrue(all(len(level) < 9 for level in tree.levels))
                self.assertEqual(tree.digest(), upload._root(nodes[:count]))

    def test_upload_reuses_xorb_request_without_dropping_file_terms(self):
        payload = b"ordinary chunk"
        data = payload * 6
        xorbs, shards = [], []

        class Session:
            def request(self, url, *, body, headers):
                if url == "/v2/shards":
                    shards.append(body)
                    return io.BytesIO(b'{"type":"result"}\n')
                xorbs.append((url, bytes(body)))
                return io.BytesIO()

        with patch.object(upload, "_XORB_BYTES", 2 * (len(payload) + 8)), patch.object(
            upload, "_chunks", return_value=iter([payload] * 6)
        ):
            self.assertEqual(upload.store(io.BytesIO(data), Session()), (hashlib.sha256(data).hexdigest(), len(data)))
        self.assertEqual(len(xorbs), 1)
        self.assertEqual(len(shards), 1)
        offset = len(upload._HEADER)
        self.assertEqual(struct.unpack_from("<I", shards[0], offset + 36)[0], 3)
        start = offset + 48
        first = shards[0][start : start + 48]
        self.assertEqual(shards[0][start : start + 144], first * 3)


class BoundedResponse(io.BytesIO):
    """A response that fails the test when the client reads it without a bound."""

    def __init__(self, data, limit):
        super().__init__(data)
        self.limit = limit
        self.reads = []

    def read(self, size=-1):
        self.reads.append(size)
        if size is None or not 0 <= size <= self.limit:
            raise AssertionError(f"Unbounded response read of {size} bytes")
        return super().read(size)

    def readline(self, size=-1):
        self.reads.append(size)
        if size is None or not 0 <= size <= self.limit:
            raise AssertionError(f"Unbounded response line read of {size} bytes")
        return super().readline(size)

    def __iter__(self):
        # Like http.client.HTTPResponse, line iteration calls readline() without a limit.
        return iter(lambda: self.readline(-1), b"")

    def __enter__(self):
        return self


class XetControlResponseTests(unittest.TestCase):
    def shard(self, data):
        response = BoundedResponse(data, (64 << 10) + 1)

        class Session:
            def request(self, url, *, body, headers):
                return response

        return response, Session()

    def test_shard_events_within_limit_confirm_registration(self):
        message = b'{"type":"progress","message":"' + b"p" * ((64 << 10) - 64) + b'"}\n'
        response, session = self.shard(message * 3 + b'{"type":"result"}')
        upload._send_shard(session, b"", [])
        self.assertTrue(response.reads)

    def test_shard_event_line_is_read_within_its_limit(self):
        # A transfer server that never ends its event line cannot fill memory.
        response, session = self.shard(b'{"type":"result","pad":"' + b"x" * (1 << 20))
        with self.assertRaisesRegex(ValueError, "Oversized Xet shard registration event"):
            upload._send_shard(session, b"", [])
        self.assertTrue(all(0 <= size <= (64 << 10) + 1 for size in response.reads), response.reads)
