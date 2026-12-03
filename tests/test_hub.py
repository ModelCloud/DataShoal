import hashlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from datashoal import download, read, hf_compat

COMMIT = "a" * 40


class Response(io.BytesIO):
    headers = {"X-Revision": COMMIT}


class HubTests(unittest.TestCase):
    def setUp(self):
        self.home = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {"HF_HOME": self.home}, clear=True))

    def test_raw_file_and_shared_snapshot(self):
        data = b'id,text\n1,"hello, whale"\n'
        blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        info = {"sha": COMMIT, "siblings": [{"rfilename": "data/train.csv", "blobId": blob, "size": len(data)}]}
        with patch("datashoal.hub._open", side_effect=[Response(json.dumps(info).encode()), Response(data)]):
            path = download("demo/fish", "data/train.csv")
        repo = Path(self.home) / "hub/datasets--demo--fish"
        self.assertTrue(path.samefile(repo / "blobs" / blob))
        self.assertEqual((repo / "refs/main").read_text(), COMMIT)
        self.assertEqual(read(path).take(1), [{"id": "1", "text": "hello, whale"}])
        with patch("datashoal.hub._open", side_effect=AssertionError):
            self.assertEqual(download("demo/fish", "data/train.csv", local_only=True), path)
            self.assertEqual(download("demo/fish", "data/train.csv", revision=COMMIT, local_only=False), path)

    def test_corrupt_lfs_download_never_published(self):
        entry = {"rfilename": "bad.txt", "size": 1, "blobId": "a" * 40, "lfs": {"sha256": "0" * 64}}
        with patch("datashoal.hub._open", side_effect=[
            Response(json.dumps({"sha": COMMIT, "siblings": [entry]}).encode()), Response(b"x")
        ]), patch("datashoal.xet.reconstruct", return_value=[b"x"]), self.assertRaisesRegex(ValueError, "do not match"):
            download("demo/fish", "bad.txt")
        repo = Path(self.home) / "hub/datasets--demo--fish"
        self.assertEqual(list((repo / "blobs").iterdir()), [])
        self.assertFalse((repo / "refs/main").exists())

    def test_pages_are_lazy_and_cached_by_revision(self):
        def page(index):
            return Response(json.dumps({"rows": [{"row_idx": index, "row": {"id": index}, "truncated_cells": []}],
                                        "num_rows_total": 2}).encode())
        with patch("datashoal.hub._open", side_effect=[page(0), page(1)]) as get:
            ds = hf_compat.load_dataset("demo/fish", streaming=True, split="train", revision=COMMIT, local_only=False)
            self.assertEqual(list(ds.take(1)), [{"id": 0}])
            self.assertEqual(get.call_count, 1)
            self.assertEqual(list(ds), [{"id": 0}, {"id": 1}])
            self.assertEqual(get.call_count, 2)
        self.assertEqual(list(hf_compat.load_dataset("demo/fish", streaming=True, split="train", revision=COMMIT, local_only=True)), list(ds))
        directory = Path(self.home) / "datasets/downloads"
        for sidecar in directory.glob("*.json"):
            url = json.loads(sidecar.read_text())["url"]
            self.assertEqual(sidecar.stem, hashlib.sha256(url.encode()).hexdigest())

    def test_rejects_truncation_and_revision_drift(self):
        bad = Response(b'{"rows":[{"truncated_cells":["text"]}],"num_rows_total":1}')
        with patch("datashoal.hub._open", return_value=bad), self.assertRaisesRegex(ValueError, "partial"):
            list(hf_compat.load_dataset("demo/fish", streaming=True, split="train", revision=COMMIT, local_only=False).take(1))
        drift = Response(b"{}")
        drift.headers = {"X-Revision": "b" * 40}
        with patch("datashoal.hub._open", return_value=drift), self.assertRaisesRegex(ValueError, "cannot serve"):
            list(hf_compat.load_dataset("demo/fish", streaming=True, split="train", revision=COMMIT, local_only=False).take(1))

    def test_rejects_unsafe_paths_before_io(self):
        for repo, name, revision in [("../demo", "x", "main"), ("demo", "../x", "main"), ("demo", "x", "/ref")]:
            with self.assertRaises(ValueError):
                download(repo, name, revision=revision)
