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
