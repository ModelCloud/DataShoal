# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

from concurrent.futures import ThreadPoolExecutor
from threading import Event
import hashlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from datashoal import DownloadConfig, hf_compat, load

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
            rows = load("demo/fish", type="dataset", file="data/train.csv", download=True)
        path = Path(hf_compat.hf_hub_download("demo/fish", "data/train.csv", repo_type="dataset"))
        repo = Path(self.home) / "hub/datasets--demo--fish"
        self.assertTrue(path.samefile(repo / "blobs" / blob))
        self.assertEqual((repo / "refs/main").read_text(), COMMIT)
        self.assertEqual(rows.take(1), [{"id": "1", "text": "hello, whale"}])
        with patch("datashoal.hub._open", side_effect=AssertionError):
            self.assertEqual(load("demo/fish", type="dataset", file="data/train.csv").collect(), rows.collect())
            self.assertEqual(
                load("demo/fish", type="dataset", file="data/train.csv", revision=COMMIT, download=True).collect(),
                rows.collect(),
            )

    def test_force_refresh_and_offline_read_during_transfer(self):
        data = b"checkpoint"
        name = "weights.bin"
        oid = hashlib.sha256(data).hexdigest()
        info = {"sha": COMMIT, "siblings": [{"rfilename": name, "size": len(data),
                                              "blobId": "b" * 40, "lfs": {"sha256": oid}}]}
        def metadata(*_):
            return Response(json.dumps(info).encode())
        def fetch(config):
            return load("demo/model", type="model", file=name, download=config)
        with patch("datashoal.hub._open", side_effect=metadata), patch("datashoal.xet.reconstruct", return_value=[data]):
            path = fetch(DownloadConfig())
        with patch("datashoal.hub._open", side_effect=AssertionError):
            self.assertEqual(fetch(DownloadConfig()), path)
            with patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}), self.assertRaises(PermissionError):
                fetch(DownloadConfig(force=True))
        started, release = Event(), Event()
        def broken(*_):
            yield b"bad"
            started.set()
            self.assertTrue(release.wait(5))
        with patch("datashoal.hub._open", side_effect=metadata), patch("datashoal.xet.reconstruct", broken):
            with ThreadPoolExecutor(1) as pool:
                pending = pool.submit(fetch, DownloadConfig(force=True))
                try:
                    self.assertTrue(started.wait(5))
                    self.assertEqual(fetch(False).read_bytes(), data)
                finally:
                    release.set()
                with self.assertRaises(ValueError):
                    pending.result(timeout=5)
        self.assertEqual(path.read_bytes(), data)
        # A snapshot made by another client can contain ordinary files.
        path.unlink()
        path.write_bytes(b"x" * len(data))
        with patch("datashoal.hub._open", side_effect=metadata), patch("datashoal.xet.reconstruct", return_value=[data]):
            self.assertEqual(fetch(DownloadConfig(force=True)).read_bytes(), data)

    def test_force_refreshes_viewer_page(self):
        def page(value):
            return Response(json.dumps({"rows": [{"row_idx": 0, "row": {"id": value}}],
                                        "num_rows_total": 1}).encode())
        def rows(config):
            return list(load("demo/rows", type="dataset", split="train", revision=COMMIT, download=config))
        with patch("datashoal.hub._open", side_effect=[page(1), page(2)]) as get:
            self.assertEqual(rows(True), [{"id": 1}])
            self.assertEqual(rows(DownloadConfig(force=True)), [{"id": 2}])
            self.assertEqual(rows(False), [{"id": 2}])
            self.assertEqual(get.call_count, 2)

    def test_corrupt_lfs_download_never_published(self):
        entry = {"rfilename": "bad.txt", "size": 1, "blobId": "a" * 40, "lfs": {"sha256": "0" * 64}}
        with patch("datashoal.hub._open", side_effect=[
            Response(json.dumps({"sha": COMMIT, "siblings": [entry]}).encode()), Response(b"x")
        ]), patch("datashoal.xet.reconstruct", return_value=[b"x"]), self.assertRaisesRegex(ValueError, "do not match"):
            load("demo/fish", type="dataset", file="bad.txt", download=True)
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
                load(repo, type="dataset", file=name, revision=revision, download=True)
