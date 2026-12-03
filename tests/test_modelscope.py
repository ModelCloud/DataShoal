# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

from concurrent.futures import ThreadPoolExecutor
import threading
import hashlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from datashoal import DownloadConfig, load, modelscope, modelscope_compat


class ModelScopeTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {"MODELSCOPE_CACHE": tmp, "HF_TOKEN": "hf-only"}, clear=True))
        self.body = b'{"id":1}\n'
        self.entry = dict(Type="blob", Path="train.jsonl", Size=len(self.body),
                          Sha256=hashlib.sha256(self.body).hexdigest(), Revision="a"*40)

    def response(self, url, token):
        self.assertIsNone(token)
        if "repo?" in url:
            self.assertIn("Revision=" + "a"*40, url)
            return io.BytesIO(self.body)
        return io.BytesIO(json.dumps({"Code": 200, "Data": {"Files": [self.entry]}}).encode())

    def test_public_entry_points(self):
        for kind in ("model", "dataset"):
            fetch = getattr(modelscope_compat, kind + "_file_download")
            with patch.object(modelscope, "_get", side_effect=AssertionError), self.assertRaises(FileNotFoundError):
                load("demo/shoal", type=kind, provider="modelscope")
            with patch.object(modelscope, "_get", side_effect=self.response) as calls:
                path = Path(fetch("demo/shoal", "train.jsonl", local_files_only=False))
                self.assertEqual(calls.call_count, 2)
                suffix = "/tree?" if kind == "dataset" else "/files?"
                self.assertIn(suffix, calls.call_args_list[0].args[0])
            with patch.object(modelscope, "_get", side_effect=AssertionError):
                self.assertEqual(load("demo/shoal", type=kind, provider="modelscope", download=True), path.parent)
                if kind == "dataset":
                    self.assertEqual(list(load("demo/shoal", type=kind, provider="modelscope", file=path.name)), [{"id": 1}])
                path.write_bytes(b"X"*len(self.body))
                with self.assertRaises(FileNotFoundError):
                    fetch("demo/shoal", path.name)

    def test_force_refreshes_complete_snapshot(self):
        def fetch(download):
            return load("demo/shoal", type="dataset", provider="modelscope", download=download)
        with patch.object(modelscope, "_get", side_effect=self.response) as calls:
            old = fetch(DownloadConfig())
            self.assertEqual(fetch(DownloadConfig()), old)
            self.assertEqual(calls.call_count, 2)
            self.assertEqual(fetch(DownloadConfig(force=True)), old)
            self.assertEqual(calls.call_count, 4)
            self.body = b'{"id":2}\n'
            self.entry["Sha256"] = hashlib.sha256(self.body).hexdigest()
            self.assertEqual((fetch(DownloadConfig(force=True)) / "train.jsonl").read_bytes(), self.body)
            self.assertEqual(fetch(False), old)

    def test_never_publish_invalid_payload(self):
        replies = [self.response("listing", None), io.BytesIO(b"?" * len(self.body))]
        with patch.object(modelscope, "_get", side_effect=replies), self.assertRaisesRegex(ValueError, "Invalid"):
            modelscope_compat.snapshot_download("demo/shoal", local_files_only=False)
        with self.assertRaises(FileNotFoundError):
            modelscope_compat.model_file_download("demo/shoal", "train.jsonl")

    def test_concurrent_cache_fill(self):
        overlap = threading.Barrier(2)
        def respond(url, token):
            if "repo?" in url:
                overlap.wait(timeout=5)
            return self.response(url, token)
        def fetch(_):
            return modelscope_compat.model_file_download("demo/shoal", "train.jsonl", local_files_only=False)
        with patch.object(modelscope, "_get", side_effect=respond), ThreadPoolExecutor(2) as pool:
            paths = list(pool.map(fetch, range(2)))
        self.assertEqual(paths[0], paths[1])
        self.assertEqual(Path(paths[0]).read_bytes(), self.body)
        with patch.object(modelscope, "_get", side_effect=AssertionError):
            self.assertEqual(modelscope_compat.snapshot_download("demo/shoal"), str(Path(paths[0]).parent))

    def test_duplicate_page_rejected(self):
        with patch.object(modelscope, "_entries", return_value=[self.entry, self.entry]), self.assertRaises(ValueError):
            modelscope_compat.dataset_snapshot_download("demo/shoal", local_files_only=False)
