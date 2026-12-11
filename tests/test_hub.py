# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
import errno
import hashlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from datashoal import DownloadConfig, hf_compat, hub, load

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

    def test_hf_compat_revision_none_means_main(self):
        # HF APIs default revision to None and treat it as the main branch;
        # consumers forward an optional revision unchanged.
        data = b'id\n1\n'
        blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        info = {"sha": COMMIT, "siblings": [{"rfilename": "data/train.csv", "blobId": blob, "size": len(data)}]}
        with patch("datashoal.hub._open", side_effect=[Response(json.dumps(info).encode()), Response(data)]):
            load("demo/fish", type="dataset", file="data/train.csv", download=True)
        with patch("datashoal.hub._open", side_effect=AssertionError):
            expected = hf_compat.hf_hub_download("demo/fish", "data/train.csv", repo_type="dataset")
            self.assertEqual(
                hf_compat.hf_hub_download("demo/fish", "data/train.csv", repo_type="dataset", revision=None), expected
            )
            self.assertEqual(
                hf_compat.snapshot_download("demo/fish", repo_type="dataset", revision=None),
                hf_compat.snapshot_download("demo/fish", repo_type="dataset"),
            )
            rows = hf_compat.load_dataset("demo/fish", data_files="data/train.csv", split="train", revision=None)
            self.assertEqual(rows["id"], ["1"])

    def test_cache_paths_expand_environment_variables_like_huggingface_hub(self):
        # huggingface_hub applies expanduser and expandvars to HF_HOME and HF_HUB_CACHE,
        # so a literal "$VAR" from an env file names the same cache for both clients.
        data = b"fixture"
        blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        listing = json.dumps({"sha": COMMIT, "siblings": [
            {"rfilename": "config.json", "size": len(data), "blobId": blob},
        ]}).encode()
        workdir = Path(self.home) / "cwd"
        workdir.mkdir()
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(workdir)
        for environment, hub_cache in (
            ({"HF_HOME": "$DS_ROOT/home"}, Path(self.home) / "home" / "hub"),
            ({"HF_HUB_CACHE": "${DS_ROOT}/hub-cache"}, Path(self.home) / "hub-cache"),
        ):
            with self.subTest(environment=environment), patch.dict(os.environ, {"DS_ROOT": self.home, **environment}):
                with patch("datashoal.hub._open", side_effect=lambda url, token: Response(
                        listing if "/api/" in url else data)):
                    path = load("demo/vars", type="model", file="config.json", download=True)
                self.assertEqual(path, hub_cache / "models--demo--vars" / "snapshots" / COMMIT / "config.json")
                self.assertEqual(path.read_bytes(), data)
                with patch("datashoal.hub._open", side_effect=AssertionError("unexpected network")):
                    self.assertEqual(load("demo/vars", type="model", file="config.json"), path)
                    self.assertEqual(hf_compat.hf_hub_download("demo/vars", "config.json"), str(path))
        self.assertEqual(list(workdir.iterdir()), [])

    def test_explicit_anonymous_hub_download_ignores_environment_token(self):
        data = b"fixture"
        blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        listing = json.dumps({"sha": COMMIT, "siblings": [
            {"rfilename": "config.json", "size": len(data), "blobId": blob},
        ]}).encode()

        def response(request, **kwargs):
            self.assertIsNone(request.get_header("Authorization"))
            return Response(listing if "/api/" in request.full_url else data)

        with patch.dict(os.environ, {"HF_TOKEN": "fixture-token"}), patch.object(hub._OPENER, "open", side_effect=response):
            path = hf_compat.hf_hub_download("demo/test", "config.json", local_files_only=False, token=False)
        self.assertEqual(Path(path).read_bytes(), data)

    def test_token_true_sends_the_configured_hub_token(self):
        # HF semantics: token=True means "use the configured token", never the literal string.
        data = b"fixture"
        blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        listing = json.dumps({"sha": COMMIT, "siblings": [
            {"rfilename": "config.json", "size": len(data), "blobId": blob},
        ]}).encode()
        sent = []

        def response(request, **kwargs):
            sent.append(request.get_header("Authorization"))
            return Response(listing if "/api/" in request.full_url else data)

        with patch.dict(os.environ, {"HF_TOKEN": "fixture-token"}), patch.object(hub._OPENER, "open", side_effect=response):
            path = hf_compat.hf_hub_download("demo/test", "config.json", local_files_only=False, token=True)
        self.assertEqual(Path(path).read_bytes(), data)
        self.assertEqual(sent, ["Bearer fixture-token"] * 2)

        with patch.object(hub._OPENER, "open", side_effect=AssertionError("unexpected network")):
            with self.assertRaisesRegex(ValueError, "HF_TOKEN"):
                hf_compat.hf_hub_download("demo/other", "config.json", local_files_only=False, token=True)
            for token in (1, b"fixture-token"):
                with self.subTest(token=token), self.assertRaises(TypeError):
                    hf_compat.hf_hub_download("demo/other", "config.json", local_files_only=False, token=token)

    def test_disable_implicit_token_keeps_token_none_anonymous(self):
        # huggingface_hub sends no credential for token=None when HF_HUB_DISABLE_IMPLICIT_TOKEN
        # is set; token=True and an explicit string still authenticate.
        from datashoal import upload

        data = b"fixture"
        blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        listing = json.dumps({"sha": COMMIT, "siblings": [
            {"rfilename": "config.json", "size": len(data), "blobId": blob},
        ]}).encode()
        sent = []

        def response(request, **kwargs):
            sent.append(request.get_header("Authorization"))
            return Response(listing if "/api/" in request.full_url else data)

        (Path(self.home) / "token").write_text("stored-token\n")
        source = Path(self.home) / "weights.bin"
        source.write_bytes(b"x")
        for value in ("1", "true", "ON", "yes"):
            sent.clear()
            with self.subTest(value=value), patch.dict(os.environ, {"HF_HUB_DISABLE_IMPLICIT_TOKEN": value}), \
                    patch.object(hub._OPENER, "open", side_effect=response):
                hf_compat.hf_hub_download(f"demo/implicit{value}", "config.json", local_files_only=False)
                with patch.dict(os.environ, {"HF_TOKEN": "env-token"}):
                    hf_compat.hf_hub_download(f"demo/env{value}", "config.json", local_files_only=False)
                    hf_compat.hf_hub_download(f"demo/required{value}", "config.json", local_files_only=False,
                                              token=True)
                hf_compat.hf_hub_download(f"demo/explicit{value}", "config.json", local_files_only=False,
                                          token="explicit-token")
                self.assertEqual(sent, [None] * 4 + ["Bearer env-token"] * 2 + ["Bearer explicit-token"] * 2)
                with patch.object(hub, "_info", side_effect=AssertionError("unexpected network")), \
                        self.assertRaisesRegex(ValueError, "write token"):
                    upload(source, "demo/test", type="model")
        for value in ("0", "", "false"):
            sent.clear()
            with self.subTest(value=value), patch.dict(os.environ, {"HF_HUB_DISABLE_IMPLICIT_TOKEN": value}), \
                    patch.object(hub._OPENER, "open", side_effect=response):
                hf_compat.hf_hub_download(f"demo/enabled{value}", "config.json", local_files_only=False)
                self.assertEqual(sent, ["Bearer stored-token"] * 2)

    def test_upload_token_follows_hub_token_semantics(self):
        from datashoal import upload

        source = Path(self.home) / "weights.bin"
        source.write_bytes(b"x")
        with patch.object(hub, "_info", side_effect=AssertionError("unexpected network")):
            # token=False is an explicit anonymous request even when HF_TOKEN is set.
            with patch.dict(os.environ, {"HF_TOKEN": "fixture-token"}), \
                    self.assertRaisesRegex(ValueError, "write token"):
                upload(source, "demo/test", type="model", token=False)
            with self.assertRaisesRegex(ValueError, "HF_TOKEN"):
                upload(source, "demo/test", type="model", token=True)
        sent = []

        def info(repo, revision, token, **kwargs):
            sent.append(token)
            raise RuntimeError("stop after authentication")

        with patch.dict(os.environ, {"HF_TOKEN": "fixture-token"}), patch.object(hub, "_info", side_effect=info), \
                self.assertRaisesRegex(RuntimeError, "stop after"):
            upload(source, "demo/test", type="model", token=True)
        self.assertEqual(sent, ["fixture-token"])

    def test_transformers_offline_disables_hub_requests(self):
        # huggingface_hub reads HF_HUB_OFFLINE, or TRANSFORMERS_OFFLINE when it is unset or empty.
        from datashoal import upload

        source = Path(self.home) / "weights.bin"
        source.write_bytes(b"x")
        for value in ("1", "on", "YES", "true"):
            with self.subTest(value=value), patch.dict(os.environ, {"TRANSFORMERS_OFFLINE": value, "HF_TOKEN": "t",
                                                                     "MODELSCOPE_CACHE": str(Path(self.home) / "modelscope")}), \
                    patch.object(hub._OPENER, "open", side_effect=AssertionError("unexpected network")), \
                    patch("datashoal.modelscope.urlopen", side_effect=AssertionError("unexpected network")):
                with self.assertRaises(FileNotFoundError):
                    hf_compat.hf_hub_download("demo/test", "config.json", local_files_only=False)
                with self.assertRaises(FileNotFoundError):
                    hf_compat.snapshot_download("demo/test", local_files_only=False)
                with self.assertRaises(FileNotFoundError):
                    load("demo/test", type="model", file="config.json", download=True)
                with self.assertRaises(FileNotFoundError):
                    load("demo/test", type="dataset", split="train", download=True)
                with self.assertRaises(FileNotFoundError):
                    load("demo/test", type="model", file="config.json", download=True, provider="modelscope")
                with self.assertRaises(PermissionError):
                    load("demo/test", type="model", file="config.json", download=DownloadConfig(force=True))
                with self.assertRaises(PermissionError):
                    upload(source, "demo/test", type="model")
        for environment in ({"TRANSFORMERS_OFFLINE": "1", "HF_HUB_OFFLINE": "0"}, {"TRANSFORMERS_OFFLINE": "0"},
                            {"TRANSFORMERS_OFFLINE": ""}):
            with self.subTest(environment=environment), patch.dict(os.environ, environment):
                self.assertFalse(hub._offline(False))
        with patch.dict(os.environ, {"TRANSFORMERS_OFFLINE": "1", "HF_HUB_OFFLINE": ""}):
            self.assertTrue(hub._offline(False))

    def test_hub_token_uses_the_stored_login_like_huggingface_hub(self):
        # `hf auth login` stores the token at $HF_HOME/token (or HF_TOKEN_PATH) with a
        # trailing newline; huggingface_hub uses it after HF_TOKEN and strips whitespace.
        data = b"fixture"
        blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        listing = json.dumps({"sha": COMMIT, "siblings": [
            {"rfilename": "config.json", "size": len(data), "blobId": blob},
        ]}).encode()
        sent = []

        def response(request, **kwargs):
            sent.append(request.get_header("Authorization"))
            return Response(listing if "/api/" in request.full_url else data)

        stored = Path(self.home) / "token"
        stored.write_text("stored-token\n")
        with patch.object(hub._OPENER, "open", side_effect=response):
            hf_compat.hf_hub_download("demo/login", "config.json", local_files_only=False)
            hf_compat.hf_hub_download("demo/required", "config.json", local_files_only=False, token=True)
            with patch.dict(os.environ, {"HF_TOKEN": " env-token\n"}):
                hf_compat.hf_hub_download("demo/env", "config.json", local_files_only=False)
            hf_compat.hf_hub_download("demo/anonymous", "config.json", local_files_only=False, token=False)
            custom = Path(self.home) / "custom-token"
            custom.write_text("custom-token")
            with patch.dict(os.environ, {"HF_TOKEN_PATH": str(custom)}):
                hf_compat.hf_hub_download("demo/custom", "config.json", local_files_only=False)
        self.assertEqual(sent, ["Bearer stored-token"] * 4 + ["Bearer env-token"] * 2 + [None] * 2
                         + ["Bearer custom-token"] * 2)

        stored.write_text("\n")
        with patch.object(hub._OPENER, "open", side_effect=AssertionError("unexpected network")), \
                self.assertRaisesRegex(ValueError, "HF_TOKEN"):
            hf_compat.hf_hub_download("demo/none", "config.json", local_files_only=False, token=True)

    def test_download_and_force_refresh_without_symlinks(self):
        data = b"checkpoint metadata"
        name = "nested/config.json"
        blob_id = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        listing = json.dumps({"sha": COMMIT, "siblings": [
            {"rfilename": name, "blobId": blob_id, "size": len(data)},
        ]}).encode()

        def server(url, token):
            return Response(listing if "/api/" in url else data)

        def fetch(download=False):
            return load("demo/model", type="model", file=name, download=download)

        with patch("datashoal.hub._open", side_effect=server), patch.object(
            Path, "symlink_to", side_effect=PermissionError(errno.EPERM, "symlinks unavailable"),
        ):
            path = fetch(True)
            self.assertFalse(path.is_symlink())
            self.assertEqual(path.read_bytes(), data)
            previous = b"x" * len(data)
            path.write_bytes(previous)
            replacing, release = Event(), Event()
            replace = hub._replace

            def monitor(source, destination):
                if destination == path:
                    self.assertEqual(source.read_bytes(), data)
                    replacing.set()
                    self.assertTrue(release.wait(timeout=5))
                replace(source, destination)

            with patch.object(hub, "_replace", side_effect=monitor), ThreadPoolExecutor(1) as pool:
                refresh = pool.submit(fetch, DownloadConfig(force=True))
                try:
                    self.assertTrue(replacing.wait(timeout=5))
                    self.assertEqual(fetch().read_bytes(), previous)
                finally:
                    release.set()
                self.assertEqual(refresh.result(timeout=5), path)
            self.assertEqual(path.read_bytes(), data)

        with patch("datashoal.hub._open", side_effect=AssertionError("unexpected network request")):
            self.assertEqual(fetch(), path)
            self.assertEqual(load("demo/model", type="model"), path.parent.parent)

    def test_snapshot_copy_repairs_a_corrupt_cached_blob(self):
        data = b"{}"
        blob_id = hashlib.sha1(b"blob 2\0" + data).hexdigest()
        listing = json.dumps({"sha": COMMIT, "siblings": [
            {"rfilename": "config.json", "blobId": blob_id, "size": len(data)},
        ]}).encode()
        repo = Path(self.home) / "hub/models--demo--model"
        blob = repo / "blobs" / blob_id
        snapshot = repo / "snapshots" / COMMIT / "config.json"
        blob.parent.mkdir(parents=True)
        blob.write_bytes(b"[]")

        def fetch(download=False):
            return load("demo/model", type="model", file="config.json", download=download)

        def no_links(path, target):
            if path.exists():
                raise FileExistsError(errno.EEXIST, "snapshot already exists")
            raise OSError(errno.ENOTSUP, "symlinks unavailable")

        # A failed repair publishes neither the blob nor the snapshot.
        responses = [Response(listing), Response(b"[]")]
        with patch("datashoal.hub._open", side_effect=responses) as request, patch.object(
            Path, "symlink_to", no_links,
        ), self.assertRaisesRegex(ValueError, "Downloaded bytes do not match"):
            fetch(True)
        self.assertEqual(request.call_count, 2)
        self.assertEqual(blob.read_bytes(), b"[]")
        self.assertEqual(list(snapshot.parent.iterdir()), [])
        self.assertFalse((repo / "refs" / "main").exists())

        # Both workers reach the replacement transfer while the old blob is present.
        downloading = Barrier(2)
        def server(url, token):
            if "/api/" in url:
                return Response(listing)
            downloading.wait(timeout=5)
            self.assertEqual(blob.read_bytes(), b"[]")
            self.assertFalse(snapshot.exists())
            downloading.wait(timeout=5)
            return Response(data)

        with patch("datashoal.hub._open", side_effect=server), patch.object(
            Path, "symlink_to", no_links,
        ), ThreadPoolExecutor(2) as pool:
            first, second = pool.map(fetch, (True, True))
        self.assertEqual(first, second)
        self.assertEqual(first, snapshot)
        self.assertFalse(snapshot.is_symlink())
        self.assertEqual(snapshot.read_bytes(), data)
        self.assertEqual(blob.read_bytes(), data)
        with patch("datashoal.hub._open", side_effect=AssertionError("unexpected network")):
            self.assertEqual(fetch(), snapshot)

    def test_cache_fill_never_reverts_a_concurrent_branch_refresh(self):
        # A download at the cached branch commit must not republish that older
        # commit over a forced refresh that finished while the bytes were in flight.
        new = "b" * 40
        old_data, new_data = b"old", b"new-bytes"

        def blob(data):
            return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()

        def listing(commit, data):
            return json.dumps({"sha": commit, "siblings": [
                {"rfilename": "config.json", "size": len(data), "blobId": blob(data)},
                {"rfilename": "weights.bin", "size": len(data) + 1, "blobId": blob(data + b"w")},
            ]}).encode()

        with patch("datashoal.hub._open", side_effect=[Response(listing(COMMIT, old_data)), Response(old_data)]):
            load("demo/model", type="model", file="config.json", download=True)
        ref = Path(self.home) / "hub/models--demo--model/refs/main"
        self.assertEqual(ref.read_text(), COMMIT)

        started, release = Event(), Event()

        def server(url, token):
            if "/api/" in url:
                return Response(listing(new, new_data))
            if f"/resolve/{COMMIT}/" in url:
                started.set()
                self.assertTrue(release.wait(5))
                return Response(old_data + b"w")
            return Response(new_data)

        with patch("datashoal.hub._open", side_effect=server), ThreadPoolExecutor(1) as pool:
            pending = pool.submit(load, "demo/model", type="model", file="weights.bin", download=True)
            try:
                self.assertTrue(started.wait(5))
                refreshed = load("demo/model", type="model", file="config.json", download=DownloadConfig(force=True))
                self.assertEqual(ref.read_text(), new)
            finally:
                release.set()
            self.assertEqual(pending.result(timeout=5).read_bytes(), old_data + b"w")
        self.assertEqual(ref.read_text(), new)
        with patch("datashoal.hub._open", side_effect=AssertionError("unexpected network")):
            self.assertEqual(load("demo/model", type="model", file="config.json"), refreshed)
            self.assertEqual(refreshed.read_bytes(), new_data)

    def test_git_download_stops_at_declared_size(self):
        data = b"{}"
        blob_id = hashlib.sha1(b"blob 2\0" + data).hexdigest()
        listing = json.dumps({"sha": COMMIT, "siblings": [
            {"rfilename": "config.json", "blobId": blob_id, "size": len(data)},
        ]}).encode()

        class Endless:
            # A server that keeps streaming past the declared size.
            served = 0

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def read(self, count=-1):
                if count < 0 or self.served >= 64 << 20:
                    raise AssertionError("unbounded read of the blob response")
                self.served += count
                return b"x" * count

        body = Endless()
        with patch("datashoal.hub._open", side_effect=[Response(listing), body]), \
                self.assertRaisesRegex(ValueError, "do not match"):
            load("demo/model", type="model", file="config.json", download=True)
        self.assertLessEqual(body.served, len(data) + 1)
        self.assertEqual(list((Path(self.home) / "hub/models--demo--model/blobs").iterdir()), [])

    def retained_failure(self, call):
        # Keep the exception and its traceback frames as an ordinary caller would;
        # assertRaises clears the frames and would hide what they still reference.
        try:
            call()
        except ValueError as error:
            return error
        self.fail("expected ValueError")

    def test_failed_blob_download_releases_its_source_before_raising(self):
        # A caller that keeps the exception (assertRaises, retry loops, logging)
        # also keeps the failed download's frames alive. The open Hub response
        # and the suspended Xet window must not outlive the failure with them.
        data = b"{}"
        git_listing = json.dumps({"sha": COMMIT, "siblings": [
            {"rfilename": "config.json", "blobId": hashlib.sha1(b"blob 2\0" + data).hexdigest(), "size": 2},
        ]}).encode()

        class Body(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                self.close()
                return False

        for payload in (data + b"extra", b"xy"):
            body = Body(payload)
            with self.subTest(payload=payload), \
                    patch("datashoal.hub._open", side_effect=[Response(git_listing), body]):
                caught = self.retained_failure(
                    lambda: load("demo/model", type="model", file="config.json", download=DownloadConfig(force=True)))
            self.assertIn("do not match", str(caught))
            self.assertTrue(body.closed, "the Hub response stays open while the exception is retained")

        oid = hashlib.sha256(data).hexdigest()
        lfs_listing = json.dumps({"sha": COMMIT, "siblings": [
            {"rfilename": "weights.bin", "blobId": "b" * 40, "size": 2, "lfs": {"sha256": oid}},
        ]}).encode()
        released = []

        def reconstruct(*_):
            try:
                yield data + b"extra"
                yield data
            finally:
                released.append(True)

        with patch("datashoal.hub._open", side_effect=[Response(lfs_listing)]), \
                patch("datashoal.xet.reconstruct", reconstruct):
            caught = self.retained_failure(lambda: load("demo/model", type="model", file="weights.bin", download=True))
        self.assertIn("do not match", str(caught))
        self.assertEqual(released, [True], "the Xet reconstruction stays suspended while the exception is retained")

    def test_hub_listing_rejects_invalid_sizes(self):
        for size in (-1, True, 1.5, "2", None):
            listing = json.dumps({"sha": COMMIT, "siblings": [
                {"rfilename": "config.json", "blobId": "b" * 40, "size": size},
            ]}).encode()
            with self.subTest(size=size), patch("datashoal.hub._open", side_effect=[Response(listing)]), \
                    self.assertRaisesRegex(ValueError, "Invalid file size"):
                load("demo/model", type="model", file="config.json", download=True)

    def test_unrelated_symlink_error_is_propagated(self):
        data = b"{}"
        blob_id = hashlib.sha1(b"blob 2\0" + data).hexdigest()
        listing = json.dumps({"sha": COMMIT, "siblings": [
            {"rfilename": "config.json", "blobId": blob_id, "size": len(data)},
        ]}).encode()
        failure = OSError(errno.ENOSPC, "disk full")
        with patch("datashoal.hub._open", side_effect=[Response(listing), Response(data)]), patch.object(
            Path, "symlink_to", side_effect=failure,
        ), self.assertRaises(OSError) as exc:
            load("demo/model", type="model", file="config.json", download=True)
        self.assertIs(exc.exception, failure)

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

    def test_forced_split_refresh_publishes_branch_after_complete_iteration(self):
        repo = "demo/rows"
        new_commit = "b" * 40
        ref = Path(self.home) / "hub/datasets--demo--rows/refs/main"
        phase = COMMIT
        fail_last_page = False

        def server(url, token):
            if "/revision/" in url:
                return Response(json.dumps({"sha": phase}).encode())
            if phase == COMMIT:
                offset, total, value = 0, 1, 1
            elif "offset=0" in url:
                offset, total, value = 0, 2, 2
            elif fail_last_page:
                raise OSError("unavailable final page")
            else:
                offset, total, value = 1, 2, 3
            response = Response(json.dumps({
                "rows": [{"row_idx": offset, "row": {"id": value}}],
                "num_rows_total": total,
            }).encode())
            response.headers = {"X-Revision": phase}
            return response

        def fetch(download=False):
            return load(repo, type="dataset", split="train", download=download)

        with patch("datashoal.hub._open", side_effect=server):
            self.assertEqual(fetch(True).collect(), [{"id": 1}])
            phase = new_commit
            refresh = fetch(DownloadConfig(force=True))
            self.assertEqual(ref.read_text(), COMMIT)
            self.assertEqual(refresh.take(1), [{"id": 2}])
            self.assertEqual(fetch().collect(), [{"id": 1}])
            fail_last_page = True
            with self.assertRaisesRegex(OSError, "unavailable final page"):
                refresh.collect()
            self.assertEqual(fetch().collect(), [{"id": 1}])
            fail_last_page = False
            self.assertEqual(refresh.collect(), [{"id": 2}, {"id": 3}])
            self.assertEqual(ref.read_text(), new_commit)
            self.assertEqual(fetch().collect(), [{"id": 2}, {"id": 3}])

    def test_exact_viewer_prefix_and_competing_refresh_publication(self):
        repo = "demo/rows"
        ref = Path(self.home) / "hub/datasets--demo--rows/refs/main"
        ref.parent.mkdir(parents=True)
        ref.write_text(COMMIT)
        old_target, new_target = "b" * 40, "c" * 40

        def server(url, token):
            revision = url.split("revision=")[-1]
            response = Response(json.dumps({
                "rows": [{"row_idx": 0, "row": {"id": revision[0]}}],
                "num_rows_total": 1,
            }).encode())
            response.headers = {"X-Revision": revision}
            return response

        def refresh():
            return load(repo, type="dataset", split="train", download=DownloadConfig(force=True))

        with patch.object(hub, "_info", side_effect=[{"sha": old_target}, {"sha": new_target}]), \
             patch.object(hub, "_open", side_effect=server):
            older, newer = refresh(), refresh()
            self.assertEqual(newer.take(1), [{"id": "c"}])
            self.assertEqual(ref.read_text(), new_target)
            self.assertEqual(older.collect(), [{"id": "b"}])
            self.assertEqual(ref.read_text(), new_target)
            self.assertEqual(load(repo, type="dataset", split="train").collect(), [{"id": "c"}])

    def test_rejects_inconsistent_viewer_page_totals(self):
        first = Response(b'{"num_rows_total":2,"rows":[{"row_idx":0,"row":{"id":1}}]}')
        second = Response(b'{"num_rows_total":1,"rows":[]}')
        with patch.object(hub, "_open", side_effect=[first, second]):
            loaded = load("demo/rows", type="dataset", split="train", revision=COMMIT, download=True)
            with self.assertRaisesRegex(ValueError, "Viewer row count changed"):
                loaded.collect()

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

    @unittest.skipIf(os.name == "nt", "POSIX permission bits")
    def test_published_cache_and_saved_files_follow_the_umask(self):
        from datashoal import Parquet, SafeTensors

        data = b"{}"
        blob_id = hashlib.sha1(b"blob 2\0" + data).hexdigest()
        listing = json.dumps({"sha": COMMIT, "siblings": [
            {"rfilename": "config.json", "blobId": blob_id, "size": len(data)},
        ]}).encode()
        out = Path(self.home) / "saved"
        out.mkdir()
        previous = os.umask(0o022)
        try:
            with patch("datashoal.hub._open", side_effect=[Response(listing), Response(data)]):
                path = load("demo/model", type="model", file="config.json", download=True)
            SafeTensors.save(out / "a.safetensors", {})
            Parquet.save(out / "a.parquet", [{"x": 1}], schema={"x": "int64"})
            # An ordinary file created by open() in the same directory is the expected mode.
            with open(out / "plain", "wb"):
                pass
        finally:
            os.umask(previous)
        expected = os.stat(out / "plain").st_mode & 0o777
        self.assertEqual(expected, 0o644)
        repo = Path(self.home) / "hub/models--demo--model"
        for published in (repo / "blobs" / blob_id, repo / "refs/main", repo / "trees" / f"{COMMIT}.json",
                          path, out / "a.safetensors", out / "a.parquet"):
            with self.subTest(path=published.name):
                self.assertEqual(os.stat(published).st_mode & 0o777, expected)


    def test_cached_file_lookups_parse_the_tree_manifest_once(self):
        # Opening each shard of a large cached repository must not re-parse the
        # whole tree manifest per shard, which made loading every shard quadratic.
        repo = Path(self.home) / "hub/datasets--demo--many"
        (repo / "refs").mkdir(parents=True)
        (repo / "refs/main").write_text(COMMIT)
        snapshot = repo / "snapshots" / COMMIT
        (snapshot / "data").mkdir(parents=True)
        names = [f"data/train-{index:05d}-of-00040.jsonl" for index in range(40)]
        for name in names:
            (snapshot / name).write_bytes(b'{"a": 1}\n')
        manifest = repo / "trees" / f"{COMMIT}.json"
        manifest.parent.mkdir()
        manifest.write_text(json.dumps({"format_version": 1, "files": {
            name: {"blob_id": "b" * 40, "size": 9} for name in names}}))
        listing = manifest.read_bytes()
        decode = json.loads
        parses = []

        def counting_loads(data, *args, **kwargs):
            if data == listing:
                parses.append(data)
            return decode(data, *args, **kwargs)

        with patch("datashoal.hub._open", side_effect=AssertionError("unexpected network")), \
                patch("json.loads", side_effect=counting_loads):
            for name in names:
                self.assertEqual(load("demo/many", type="dataset", file=name).collect(), [{"a": 1}])
            self.assertEqual(len(load("demo/many", type="dataset", split="train").collect()), 40)
            self.assertEqual(hf_compat.snapshot_download("demo/many", repo_type="dataset"), str(snapshot))
        self.assertEqual(len(parses), 1)

        # A rewritten manifest is a different file and is read again: the cached
        # shard no longer matches its recorded size, so the offline lookup fails.
        manifest.write_text(json.dumps({"format_version": 1, "files": {
            name: {"blob_id": "b" * 40, "size": 10} for name in names}}))
        with patch("datashoal.hub._open", side_effect=AssertionError("unexpected network")):
            with self.assertRaises(FileNotFoundError):
                load("demo/many", type="dataset", file=names[0])


class HubRedirectTests(unittest.TestCase):
    """Run the real urllib transport against local servers standing in for the Hub."""

    def setUp(self):
        self.home = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {"HF_HOME": self.home}, clear=True))

    def serve(self, handle):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from threading import Thread

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                status, headers, body = handle(self.path, self.headers.get("Authorization"))
                self.send_response(status)
                for name, value in {**headers, "Content-Length": str(len(body))}.items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(body)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_port}"

    def test_renamed_private_repo_keeps_credential_on_same_origin_redirect(self):
        data = b"private config"
        blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        listing = json.dumps({"sha": COMMIT, "siblings": [
            {"rfilename": "config.json", "size": len(data), "blobId": blob},
        ]}).encode()
        seen = []

        def handle(path, credential):
            seen.append((path, credential))
            if "/old/" in path:
                # The Hub answers a renamed repository with a relative redirect.
                return 307, {"Location": path.replace("/old/", "/new/")}, b""
            if credential != "Bearer secret":
                return 401, {}, b""
            return 200, {}, listing if path.startswith("/api/") else data

        with patch.object(hub, "_HUB", self.serve(handle)):
            path = hf_compat.hf_hub_download("demo/old", "config.json", local_files_only=False, token="secret")
        self.assertEqual(Path(path).read_bytes(), data)
        self.assertEqual([credential for _, credential in seen], ["Bearer secret"] * 4)

    def test_cross_origin_redirect_never_receives_the_credential(self):
        seen = []

        def storage(path, credential):
            seen.append(credential)
            return 200, {}, b"signed bytes"

        storage_url = self.serve(storage)

        def origin(path, credential):
            if path == "/same":
                return 302, {"Location": "/cross"}, b""
            if credential != "Bearer secret":
                return 401, {}, b""
            return 302, {"Location": f"{storage_url}/blob"}, b""

        origin_url = self.serve(origin)
        with hub._open(f"{origin_url}/same", "secret") as response:
            self.assertEqual(response.read(), b"signed bytes")
        self.assertEqual(seen, [None])
