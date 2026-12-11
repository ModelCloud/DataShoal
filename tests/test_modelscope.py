# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import threading
import hashlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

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
            refreshed = fetch(DownloadConfig(force=True))
            self.assertEqual((refreshed / "train.jsonl").read_bytes(), self.body)
            self.assertEqual(calls.call_count, 4)
            previous_body = self.body
            self.body = b'{"id":2}\n'
            self.entry["Sha256"] = hashlib.sha256(self.body).hexdigest()
            self.entry["Path"] = "new.jsonl"
            current = fetch(DownloadConfig(force=True))
            self.assertEqual({p.name for p in current.iterdir()}, {"new.jsonl"})
            self.assertEqual((current / "new.jsonl").read_bytes(), self.body)
            self.assertEqual(fetch(False), current)
            self.assertEqual((old / "train.jsonl").read_bytes(), previous_body)

    def test_failed_force_refresh_preserves_snapshot_during_concurrent_offline_read(self):
        old_bodies = {"a": b"old a", "b": b"old b"}
        new_bodies = {"a": b"new a", "b": b"new b"}
        phase = old_bodies
        replacement_ready = threading.Event()
        finish_failed_download = threading.Event()

        def respond(url, token):
            params = parse_qs(urlsplit(url).query)
            if "FilePath" not in params:
                files = [dict(self.entry, Path=name, Size=len(body), Sha256=hashlib.sha256(body).hexdigest())
                         for name, body in phase.items()]
                return io.BytesIO(json.dumps({"Code": 200, "Data": {"Files": files}}).encode())
            name, = params["FilePath"]
            if phase is new_bodies and name == "b":
                self.assertTrue(replacement_ready.wait(timeout=5))
                self.assertTrue(finish_failed_download.wait(timeout=5))
                return io.BytesIO(b"wrong")
            return io.BytesIO(phase[name])

        def fetch(download=False):
            return load("demo/shoal", type="model", provider="modelscope", download=download)

        atomic = modelscope.hub._atomic

        @contextmanager
        def monitor(path):
            with atomic(path) as output:
                yield output
            if phase is new_bodies and path.name == "a":
                replacement_ready.set()

        with patch.object(modelscope, "_get", side_effect=respond), patch.object(modelscope.hub, "_atomic", monitor):
            old = fetch(DownloadConfig())
            phase = new_bodies
            with ThreadPoolExecutor(1) as pool:
                failed = pool.submit(fetch, DownloadConfig(force=True))
                try:
                    self.assertTrue(replacement_ready.wait(timeout=5))
                    self.assertEqual(fetch(), old)
                    self.assertEqual({p.name: p.read_bytes() for p in old.iterdir()}, old_bodies)
                finally:
                    finish_failed_download.set()
                with self.assertRaisesRegex(ValueError, "Invalid ModelScope download for b"):
                    failed.result(timeout=5)
            self.assertEqual(fetch(), old)
            self.assertEqual({p.name: p.read_bytes() for p in old.iterdir()}, old_bodies)

    def test_forced_file_refresh_preserves_prior_complete_snapshot(self):
        def fetch(download=False, **kwargs):
            return load("demo/shoal", type="model", provider="modelscope", download=download, **kwargs)

        with patch.object(modelscope, "_get", side_effect=self.response):
            old = fetch(DownloadConfig())
            original = self.body
            self.body = b'{"id":2}\n'
            self.entry["Sha256"] = hashlib.sha256(self.body).hexdigest()
            current_file = fetch(DownloadConfig(force=True), file="train.jsonl")
            self.assertEqual(current_file.read_bytes(), self.body)
            self.assertEqual(fetch(file="train.jsonl"), current_file)
            self.assertEqual(fetch(), old)
            self.assertEqual((old / "train.jsonl").read_bytes(), original)

            current = fetch(DownloadConfig(force=True))
            self.assertEqual(fetch(file="train.jsonl"), current / "train.jsonl")
            self.assertEqual(current_file.read_bytes(), self.body)

    def test_named_cache_miss_preserves_complete_legacy_snapshot(self):
        old = {"weights.bin": b"old weights"}
        latest = {**old}
        new_file_requested = threading.Event()
        resume_download = threading.Event()

        def respond(url, token):
            params = parse_qs(urlsplit(url).query)
            if "FilePath" not in params:
                files = [dict(self.entry, Path=name, Size=len(body), Sha256=hashlib.sha256(body).hexdigest())
                         for name, body in latest.items()]
                return io.BytesIO(json.dumps({"Code": 200, "Data": {"Files": files}}).encode())
            name, = params["FilePath"]
            if name == "config.json":
                new_file_requested.set()
                self.assertTrue(resume_download.wait(timeout=5))
            return io.BytesIO(latest[name])

        def fetch(**kwargs):
            return load("demo/shoal", type="model", provider="modelscope", **kwargs)

        with patch.object(modelscope, "_get", side_effect=respond):
            snapshot = fetch(download=True)
            latest.update({"weights.bin": b"new weights", "config.json": b"{}"})
            with ThreadPoolExecutor(1) as pool:
                pending = pool.submit(fetch, file="config.json", download=True)
                try:
                    self.assertTrue(new_file_requested.wait(timeout=5))
                    self.assertEqual(fetch(), snapshot)
                finally:
                    resume_download.set()
                config = pending.result(timeout=5)

        with patch.object(modelscope, "_get", side_effect=AssertionError("unexpected network")):
            self.assertEqual(fetch(), snapshot)
            self.assertEqual({p.name: p.read_bytes() for p in snapshot.iterdir()}, old)
            self.assertEqual(fetch(file="config.json"), config)
            self.assertEqual(config.read_bytes(), b"{}")
            self.assertEqual(fetch(file="weights.bin").read_bytes(), old["weights.bin"])

    def test_concurrent_forced_refreshes_publish_separate_complete_generations(self):
        beginning = threading.Barrier(2)

        def respond(url, token):
            params = parse_qs(urlsplit(url).query)
            if "FilePath" not in params:
                body = token.encode()
                files = [dict(self.entry, Path=name, Size=len(body), Sha256=hashlib.sha256(body).hexdigest())
                         for name in ("a", "b")]
                beginning.wait(timeout=5)
                return io.BytesIO(json.dumps({"Code": 200, "Data": {"Files": files}}).encode())
            return io.BytesIO(token.encode())

        def refresh(token):
            return load("demo/shoal", type="model", provider="modelscope", token=token,
                        download=DownloadConfig(force=True))

        with patch.object(modelscope, "_get", side_effect=respond), ThreadPoolExecutor(2) as pool:
            first, second = pool.map(refresh, ("first", "second"))
        self.assertNotEqual(first, second)
        for folder, expected in ((first, b"first"), (second, b"second")):
            self.assertEqual({p.name: p.read_bytes() for p in folder.iterdir()}, {"a": expected, "b": expected})
        offline = load("demo/shoal", type="model", provider="modelscope")
        self.assertIn(offline, (first, second))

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
