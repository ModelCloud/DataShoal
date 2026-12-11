# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import threading
import hashlib
import errno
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

    def test_token_argument_follows_the_shared_load_semantics(self):
        # load(token=...) is shared with the HF provider: False is anonymous, True
        # requires the configured credential and is never sent as the string "True".
        sent = []

        def opened(request, **kwargs):
            sent.append((request.get_header("Authorization"), request.get_header("Cookie")))
            return self.response(request.full_url, None)

        def fetch(repo, token):
            return load(repo, type="model", file="train.jsonl", provider="modelscope", download=True, token=token)

        with patch.object(modelscope, "urlopen", side_effect=opened):
            with patch.dict(os.environ, {"MODELSCOPE_API_TOKEN": "env-token"}):
                fetch("demo/anonymous", False)
                fetch("demo/required", True)
                fetch("demo/implicit", None)
                fetch("demo/explicit", "given")
        self.assertEqual(sent, [(None, None)] * 2 + [("Bearer env-token", "m_session_id=env-token")] * 4
                         + [("Bearer given", "m_session_id=given")] * 2)
        with patch.object(modelscope, "urlopen", side_effect=AssertionError("unexpected network")):
            with self.assertRaisesRegex(ValueError, "MODELSCOPE_API_TOKEN"):
                fetch("demo/missing", True)
            for token in (1, b"given"):
                with self.subTest(token=token), self.assertRaises(TypeError):
                    fetch("demo/invalid", token)

    def test_usable_offline_cache_does_not_require_marker_writes(self):
        with patch.object(modelscope, "_get", side_effect=self.response):
            cached = load("demo/shoal", type="model", provider="modelscope", download=True)
        for marker in cached.parent.parent.joinpath("datashoal-verified").glob("*"):
            marker.unlink()
        with (
            patch.object(modelscope, "_get", side_effect=AssertionError("unexpected network")),
            patch.object(modelscope.hub, "_write", side_effect=OSError(errno.EROFS, "read-only cache")),
        ):
            self.assertEqual(load("demo/shoal", type="model", provider="modelscope"), cached)
            self.assertEqual(load("demo/shoal", type="model", file="train.jsonl", provider="modelscope"),
                             cached / "train.jsonl")

    def test_downloaded_files_are_not_rehashed_on_the_next_cached_read(self):
        # A download already verifies each file's SHA-256 while writing it. The next
        # cached read must not read and hash every published byte again.
        cases = (
            ("named file", "train.jsonl", True),
            ("whole snapshot", None, True),
            ("forced named refresh", "train.jsonl", DownloadConfig(force=True)),
            ("forced whole refresh", None, DownloadConfig(force=True)),
        )
        for index, (label, file, download) in enumerate(cases):
            with self.subTest(label):
                repo = f"demo/rehash{index}"
                with patch.object(modelscope, "_get", side_effect=self.response):
                    fetched = load(repo, type="model", file=file, provider="modelscope", download=download)
                with (
                    patch.object(modelscope, "_get", side_effect=AssertionError("unexpected network")),
                    patch("hashlib.file_digest", side_effect=AssertionError("re-hashed a verified download")),
                ):
                    self.assertEqual(load(repo, type="model", file=file, provider="modelscope"), fetched)
                # The recorded check names the published file only: a rewrite is hashed again.
                published = fetched if file is not None else fetched / "train.jsonl"
                os.utime(published, ns=(0, 0))
                with patch.object(modelscope, "_get", side_effect=AssertionError("unexpected network")), \
                        patch("hashlib.file_digest", wraps=hashlib.file_digest) as digests:
                    self.assertEqual(load(repo, type="model", file=file, provider="modelscope"), fetched)
                self.assertEqual(digests.call_count, 1)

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

    def test_identical_force_refreshes_verify_remote_without_rewriting_payload(self):
        def fetch():
            return load("demo/shoal", type="model", provider="modelscope",
                        download=DownloadConfig(force=True))

        with patch.object(modelscope, "_get", side_effect=self.response) as requests:
            first = fetch()
            inode = (first / "train.jsonl").stat().st_ino
            atomic = modelscope.hub._atomic

            def metadata_only(path):
                self.assertNotEqual(path.name, "train.jsonl")
                return atomic(path)

            with patch.object(modelscope.hub, "_atomic", side_effect=metadata_only):
                self.assertEqual(fetch(), first)
                self.assertEqual(fetch(), first)
            self.assertEqual(requests.call_count, 6)
            self.assertEqual((first / "train.jsonl").stat().st_ino, inode)
            self.assertEqual(list(first.parent.iterdir()), [first])

            # A force refresh must validate server bytes even when the cache is healthy.
            healthy = self.body
            self.body = b"!" * len(healthy)
            with self.assertRaisesRegex(ValueError, "Invalid ModelScope download"):
                fetch()
            self.body = healthy
            self.assertEqual((first / "train.jsonl").read_bytes(), healthy)

            # An invalid cached payload must be replaced by a verified generation.
            (first / "train.jsonl").write_bytes(b"?" * len(healthy))
            repaired = fetch()
            self.assertNotEqual(repaired, first)
            self.assertEqual((repaired / "train.jsonl").read_bytes(), healthy)

    def test_concurrent_identical_force_refreshes_share_one_generation(self):
        overlap = threading.Barrier(2)

        def respond(url, token):
            if "repo?" in url:
                overlap.wait(timeout=5)
            return self.response(url, token)

        def fetch(_):
            return load("demo/shoal", type="model", provider="modelscope",
                        download=DownloadConfig(force=True))

        with patch.object(modelscope, "_get", side_effect=respond), ThreadPoolExecutor(2) as pool:
            first, second = pool.map(fetch, range(2))

        self.assertEqual(first, second)
        self.assertEqual(list(first.parent.iterdir()), [first])
        self.assertEqual((first / "train.jsonl").read_bytes(), self.body)

    def test_unchanged_whole_refresh_supersedes_named_override(self):
        force = DownloadConfig(force=True)

        def fetch(download=False, **kwargs):
            return load("demo/shoal", type="model", provider="modelscope", download=download, **kwargs)

        with patch.object(modelscope, "_get", side_effect=self.response) as requests:
            original = self.body
            first = fetch(force)
            self.body = b"?" * len(original)
            self.entry["Sha256"] = hashlib.sha256(self.body).hexdigest()
            override = fetch(force, file="train.jsonl")
            self.assertEqual(fetch(force, file="train.jsonl"), override)
            self.assertEqual(fetch(file="train.jsonl"), override)

            self.body = original
            self.entry["Sha256"] = hashlib.sha256(original).hexdigest()
            self.assertEqual(fetch(force), first)
            self.assertEqual(fetch(file="train.jsonl"), first / "train.jsonl")
            self.assertEqual(override.read_bytes(), b"?" * len(original))
            self.assertEqual(requests.call_count, 8)

            # A local extra file prevents reusing the old directory.
            (first / "stale.bin").write_bytes(b"stale")
            clean = fetch(force)
            self.assertNotEqual(clean, first)
            self.assertEqual({path.name for path in clean.iterdir()}, {"train.jsonl"})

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

    def test_cold_named_fill_does_not_replace_an_inventory_published_while_waiting(self):
        old = {"weights.bin": b"old weights"}
        new = {"weights.bin": b"new weights", "config.json": b"{}"}
        named_listing = threading.Event()
        release_listing = threading.Event()

        def respond(url, token):
            params = parse_qs(urlsplit(url).query)
            files = new if token == "named" else old
            if "FilePath" in params:
                name, = params["FilePath"]
                return io.BytesIO(files[name])
            if token == "named":
                named_listing.set()
                self.assertTrue(release_listing.wait(timeout=5))
            inventory = [dict(self.entry, Path=name, Size=len(body), Sha256=hashlib.sha256(body).hexdigest())
                         for name, body in files.items()]
            return io.BytesIO(json.dumps({"Code": 200, "Data": {"Files": inventory}}).encode())

        def fetch(**kwargs):
            return load("demo/shoal", type="model", provider="modelscope", **kwargs)

        with patch.object(modelscope, "_get", side_effect=respond), ThreadPoolExecutor(1) as pool:
            pending = pool.submit(fetch, file="config.json", download=True, token="named")
            try:
                self.assertTrue(named_listing.wait(timeout=5))
                snapshot = fetch(download=True)
                self.assertEqual(fetch(), snapshot)
            finally:
                release_listing.set()
            config = pending.result(timeout=5)

        with patch.object(modelscope, "_get", side_effect=AssertionError("unexpected network")):
            self.assertEqual(fetch(), snapshot)
            self.assertEqual({path.name: path.read_bytes() for path in snapshot.iterdir()}, old)
            self.assertEqual(fetch(file="config.json"), config)
            self.assertEqual(config.read_bytes(), new["config.json"])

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

    def test_dataset_inventory_pins_later_pages(self):
        old_rev, new_rev = "a" * 40, "b" * 40
        calls = []

        def respond(url, token):
            params = parse_qs(urlsplit(url).query)
            revision, = params["Revision"]
            if "FilePath" in params:
                self.assertEqual(revision, old_rev)
                return io.BytesIO(self.body)
            page = int(params["PageNumber"][0])
            calls.append((revision, page))
            if page == 1:
                names, marker = [f"row-{i:03d}.jsonl" for i in range(100)], old_rev[:8]
            elif revision == old_rev[:8]:
                names, marker = ["old-last.jsonl"], old_rev[:8]
            else:
                names, marker = ["new-last.jsonl"], new_rev[:8]
            files = [dict(self.entry, Path=name, Revision=old_rev if marker == old_rev[:8] else new_rev)
                     for name in names]
            return io.BytesIO(json.dumps({"Code": 200, "Data": {
                "Files": files, "LatestCommitter": {"ShortId": marker},
            }}).encode())

        with patch.object(modelscope, "_get", side_effect=respond):
            snapshot = load("demo/shoal", type="dataset", provider="modelscope",
                            download=DownloadConfig(force=True))
        self.assertEqual(calls, [("master", 1), (old_rev[:8], 2)])
        self.assertEqual(len(list(snapshot.iterdir())), 101)
        self.assertTrue((snapshot / "old-last.jsonl").is_file())

    def test_cold_named_dataset_stops_at_matching_page(self):
        calls = []

        def respond(url, token):
            params = parse_qs(urlsplit(url).query)
            if "FilePath" in params:
                return io.BytesIO(self.body)
            number = int(params["PageNumber"][0])
            calls.append(number)
            files = [self.entry] + [dict(self.entry, Path=f"other-{i:03d}.jsonl")
                                    for i in range(99)] if number == 1 else []
            return io.BytesIO(json.dumps({"Code": 200, "Data": {
                "Files": files, "LatestCommitter": {"ShortId": "a" * 8},
            }}).encode())

        with patch.object(modelscope, "_get", side_effect=respond):
            cached = modelscope_compat.dataset_file_download("demo/shoal", "train.jsonl", local_files_only=False)
        self.assertEqual(calls, [1])
        with patch.object(modelscope, "_get", side_effect=AssertionError("network")):
            self.assertEqual(modelscope_compat.dataset_file_download("demo/shoal", "train.jsonl"), cached)
            with self.assertRaises(FileNotFoundError):
                modelscope_compat.dataset_snapshot_download("demo/shoal")

    def test_late_older_modelscope_refresh_keeps_published_ref(self):
        started, resume = threading.Event(), threading.Event()
        payloads = {"older": b"older", "newer": b"newer"}

        def respond(url, token):
            params = parse_qs(urlsplit(url).query)
            payload = payloads[token]
            if "FilePath" in params:
                if token == "older":
                    started.set()
                    self.assertTrue(resume.wait(timeout=5))
                return io.BytesIO(payload)
            files = [dict(self.entry, Size=len(payload), Sha256=hashlib.sha256(payload).hexdigest())]
            return io.BytesIO(json.dumps({"Code": 200, "Data": {"Files": files}}).encode())

        def refresh(token):
            return load("demo/shoal", type="model", provider="modelscope",
                        token=token, download=DownloadConfig(force=True))

        with patch.object(modelscope, "_get", side_effect=respond), ThreadPoolExecutor(1) as pool:
            pending = pool.submit(refresh, "older")
            try:
                self.assertTrue(started.wait(timeout=5))
                newer = refresh("newer")
            finally:
                resume.set()
            older = pending.result(timeout=5)
        self.assertNotEqual(older, newer)
        self.assertEqual(load("demo/shoal", type="model", provider="modelscope"), newer)

    def test_duplicate_page_rejected(self):
        with patch.object(modelscope, "_entries", return_value=[self.entry, self.entry]), self.assertRaises(ValueError):
            modelscope_compat.dataset_snapshot_download("demo/shoal", local_files_only=False)

    @unittest.skipIf(os.name == "nt", "POSIX permission bits")
    def test_published_generation_follows_the_umask(self):
        previous = os.umask(0o022)
        try:
            with patch.object(modelscope, "_get", side_effect=self.response):
                snapshot = load("demo/shoal", type="model", provider="modelscope",
                                download=DownloadConfig(force=True))
            # Ordinary entries created in the same cache are the expected modes.
            plain_dir = snapshot.parent / "plain-dir"
            plain_dir.mkdir()
            with open(plain_dir / "plain", "wb"):
                pass
        finally:
            os.umask(previous)
        self.assertEqual(os.stat(plain_dir).st_mode & 0o777, 0o755)
        self.assertEqual(os.stat(snapshot).st_mode & 0o777, os.stat(plain_dir).st_mode & 0o777)
        self.assertEqual(os.stat(snapshot / "train.jsonl").st_mode & 0o777,
                         os.stat(plain_dir / "plain").st_mode & 0o777)
