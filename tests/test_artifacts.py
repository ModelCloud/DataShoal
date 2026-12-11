# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

import base64
import hashlib
import io
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from datashoal import hf_compat, load, upload
from datashoal._xet_upload import keyed
from datashoal._xet_upload import _send_shard
from datashoal.xet import _chunk


class ArtifactTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {"HF_HOME": str(self.home)}, clear=True))

    def test_cache_first(self):
        sha = "a" * 40
        data = b'{"id":1}\n'
        name = "data/train.jsonl"
        root = self.home / "hub/datasets--org--demo"
        folder = root / "snapshots" / sha
        file = folder / name
        file.parent.mkdir(parents=True)
        file.write_bytes(data)
        (root / "refs").mkdir()
        (root / "refs/main").write_text(sha)
        with patch("urllib.request.OpenerDirector.open", side_effect=AssertionError):
            for value in (None, 1, "false"):
                with self.assertRaises(TypeError):
                    load("org/demo", type="dataset", download=value)
            with self.assertRaises(FileNotFoundError):
                load("org/demo", type="model")
            self.assertEqual(list(load("org/demo", type="dataset", file=name)), [{"id": 1}])
            with self.assertRaises(FileNotFoundError):
                load("org/demo", type="dataset")
            (root / "trees").mkdir()
            (root / "trees" / (sha + ".json")).write_text(json.dumps({
                "format_version": 1, "files": {name: {"size": len(data)}}}))
            self.assertEqual(load("org/demo", type="dataset", download=True), folder)
            self.assertEqual(list(load("org/demo", type="dataset", split="train")), [{"id": 1}])
            self.assertEqual(list(hf_compat.load_dataset("org/demo", split="train")), [{"id": 1}])
            file.write_bytes(b"")
            with self.assertRaises(FileNotFoundError):
                load("org/demo", type="dataset")

    def test_shims(self):
        with patch.dict(sys.modules):
            sys.modules["huggingface_hub"] = object()
            with self.assertRaises(RuntimeError):
                hf_compat.install("datasets", "huggingface_hub")
            self.assertNotIn("datasets", sys.modules)
            del sys.modules["huggingface_hub"]
            hf_compat.install("datasets", "huggingface_hub")
            from huggingface_hub import snapshot_download
            from datasets import load_dataset
            self.assertIs(snapshot_download, hf_compat.snapshot_download)
            self.assertIs(load_dataset, hf_compat.load_dataset)

    def test_directory_upload_propagates_traversal_error_before_network(self):
        source = self.home / "upload"
        unreadable = source / "private"
        unreadable.mkdir(parents=True)
        (source / "visible.txt").write_text("visible")
        (unreadable / "needed.txt").write_text("needed")
        error = PermissionError(13, "Permission denied", str(unreadable))
        scandir = os.scandir

        def scan(path):
            if Path(path) == unreadable:
                raise error
            return scandir(path)

        with (
            patch("os.scandir", side_effect=scan),
            patch("datashoal.hub._info", side_effect=AssertionError("unexpected Hub request")) as info,
            patch("datashoal.xet._request", side_effect=AssertionError("unexpected transfer")) as request,
        ):
            with self.assertRaises(PermissionError) as failure:
                upload(source, "org/demo", type="model", token="write")

        self.assertIs(failure.exception, error)
        info.assert_not_called()
        request.assert_not_called()

    def test_directory_upload_skips_git_and_cache_entries_of_any_type(self):
        # A git worktree or submodule checkout has a ``.git`` file naming a local
        # path. Like huggingface_hub's upload_folder, it must not be committed.
        source = self.home / "upload"
        (source / "sub").mkdir(parents=True)
        (source / ".git").write_text("gitdir: /home/user/repo/.git/worktrees/model\n")
        (source / "sub" / ".git").write_text("gitdir: ../.git/modules/sub\n")
        (source / "sub" / ".cache").write_text("local state")
        (source / ".cache" / "huggingface").mkdir(parents=True)
        (source / ".cache" / "huggingface" / "upload.lock").write_text("")
        (source / "config.json").write_text("{}")
        (source / "sub" / "weights.txt").write_text("w")
        sent = []

        def request(url, *, token, body, headers):
            if "/preupload/" in url:
                files = json.loads(body)["files"]
                sent.extend(entry["path"] for entry in files)
                return io.BytesIO(json.dumps({"files": [
                    {"path": entry["path"], "uploadMode": "regular"} for entry in files
                ]}).encode())
            sent.extend(json.loads(op)["value"]["path"] for op in list(body)[1:])
            return io.BytesIO(b'{"commitOid":"published"}')

        with (
            patch("datashoal.hub._info", return_value={"sha": "a" * 40}),
            patch("datashoal.xet._request", side_effect=request),
        ):
            self.assertEqual(upload(source, "org/demo", type="model", token="write"), "published")
        self.assertEqual(sent, ["config.json", "sub/weights.txt"] * 2)

    def test_upload_rejects_destinations_under_git_or_cache(self):
        source = self.home / "upload"
        source.mkdir()
        (source / "weights.txt").write_text("w")
        single = self.home / ".git"
        single.write_text("gitdir: /home/user/repo")
        cases = [
            (source / "weights.txt", ".git/hooks/post-checkout"),
            (source / "weights.txt", "nested/.cache/weights.txt"),
            (source, ".git"),
            (source, "prefix/.cache"),
            (single, None),
        ]
        with (
            patch("datashoal.hub._info", side_effect=AssertionError("unexpected Hub request")),
            patch("datashoal.xet._request", side_effect=AssertionError("unexpected transfer")),
        ):
            for item, remote in cases:
                with self.subTest(item=item.name, remote=remote), self.assertRaisesRegex(ValueError, "forbidden"):
                    upload(item, "org/demo", type="model", file=remote, token="write")
            with self.assertRaisesRegex(ValueError, "forbidden"):
                hf_compat.upload_file(path_or_fileobj=str(source / "weights.txt"), path_in_repo=".git/config",
                                      repo_id="org/demo", token="write")

    def test_upload_batches_preupload_and_keeps_commit_order(self):
        source = self.home / "upload"
        source.mkdir()
        names = [f"{index:03d}.txt" for index in range(257)]
        regular, blob, ignored, empty = names[:4]
        for name in names:
            (source / name).write_bytes(b"" if name == empty else name.encode())
        batches, commits = [], []

        def request(url, *, token, body, headers):
            if "/preupload/" in url:
                entries = json.loads(body)["files"]
                batches.append([entry["path"] for entry in entries])
                decisions = []
                for entry in reversed(entries):
                    name = entry["path"].removeprefix("prefix/")
                    sample = b"" if name == empty else name.encode()
                    self.assertEqual(entry["size"], len(sample))
                    self.assertEqual(base64.b64decode(entry["sample"]), sample)
                    decisions.append({
                        "path": entry["path"],
                        "uploadMode": "lfs" if name in (blob, empty) else "regular",
                        "shouldIgnore": name == ignored,
                    })
                return io.BytesIO(json.dumps({"files": decisions}).encode())
            self.assertIn("/commit/", url)
            commits.append(list(map(json.loads, body)))
            return io.BytesIO(b'{"commitOid":"published"}')

        def store(reader, session, *, recent):
            self.assertEqual(reader.read(), blob.encode())
            return "digest", len(blob)

        with (
            patch("datashoal.hub._info", return_value={"sha": "a" * 40}),
            patch("datashoal.xet._request", side_effect=request),
            patch("datashoal._xet_upload.store", side_effect=store) as send,
        ):
            self.assertEqual(upload(source, "org/demo", type="model", file="prefix", token="write"), "published")
            send.assert_called_once()

        paths = [f"prefix/{name}" for name in names]
        self.assertEqual(batches, [paths[:256], paths[256:]])
        self.assertEqual(len(commits), 1)
        header, *ops = commits[0]
        self.assertEqual(header["value"]["parentCommit"], "a" * 40)
        self.assertEqual([op["value"]["path"] for op in ops], [path for path in paths if path != f"prefix/{ignored}"])
        self.assertEqual(ops[0]["value"]["content"], base64.b64encode(regular.encode()).decode())
        self.assertEqual(ops[1], {
            "key": "lfsFile",
            "value": {"path": f"prefix/{blob}", "algo": "sha256", "oid": "digest", "size": len(blob)},
        })
        self.assertEqual(ops[2]["key"], "file")
        self.assertEqual(ops[2]["value"]["content"], "")

    def test_directory_upload_reuses_xorbs_between_files(self):
        source = self.home / "upload"
        source.mkdir()
        payload = b"ordinary checkpoint data" * 1024
        for name in ("a.bin", "b.bin"):
            (source / name).write_bytes(payload)
        requests, commits = [], []

        def request(url, *, token, body, headers):
            if "/preupload/" in url:
                return io.BytesIO(json.dumps({"files": [
                    {"path": entry["path"], "uploadMode": "lfs"}
                    for entry in json.loads(body)["files"]
                ]}).encode())
            commits.append(list(map(json.loads, body)))
            return io.BytesIO(b'{"commitOid":"published"}')

        def cas(url, *, body, headers):
            requests.append(url)
            return io.BytesIO(b'{"type":"result"}\n' if url == "/v2/shards" else b"")

        with (
            patch("datashoal.hub._info", return_value={"sha": "a" * 40}),
            patch("datashoal.xet._request", side_effect=request),
            patch("datashoal.xet._Session.request", side_effect=cas),
        ):
            for _ in range(2):
                requests.clear()
                self.assertEqual(upload(source, "org/demo", type="model", token="write"), "published")
                self.assertEqual(sum(url.startswith("/v1/xorbs/") for url in requests), 1)
                self.assertEqual(requests.count("/v2/shards"), 2)
        for operations in commits:
            self.assertEqual([op["value"]["path"] for op in operations[1:]], ["a.bin", "b.bin"])

    def test_upload_skips_xet_only_when_local_and_parent_content_match(self):
        source = self.home / "upload"
        source.mkdir()
        config = source / "config.json"
        config.write_bytes(b"{}")
        unchanged = source / "same.bin"
        unchanged.write_bytes(b"same")
        changed = source / "local-change.bin"
        changed.write_bytes(b"change")
        branch_changed = source / "branch-change.bin"
        branch_changed.write_bytes(b"new")

        def oid(data):
            return hashlib.sha256(data).hexdigest()

        parent = "a" * 40
        parent_files = {
            unchanged.name: b"same",
            changed.name: b"before",
            branch_changed.name: b"old",
        }
        advertised = {**parent_files, branch_changed.name: b"new"}
        info = {"sha": parent, "siblings": [
            {"rfilename": name, "size": len(data), "lfs": {"sha256": oid(data)}}
            for name, data in parent_files.items()
        ]}
        committed, uploaded = [], []

        def request(url, *, token, body, headers):
            if "/preupload/" in url:
                files = []
                for entry in json.loads(body)["files"]:
                    name = entry["path"]
                    files.append({"path": name, "uploadMode": "lfs", "oid": oid(advertised[name])}
                                 if name in advertised else {"path": name, "uploadMode": "regular"})
                return io.BytesIO(json.dumps({"files": files}).encode())
            self.assertIn("/commit/", url)
            committed.append(list(map(json.loads, body)))
            return io.BytesIO(b'{"commitOid":"published"}')

        def store(reader, session, *, recent):
            uploaded.append(reader.read())
            return oid(uploaded[-1]), len(uploaded[-1])

        with (
            patch("datashoal.hub._info", return_value=info) as metadata,
            patch("datashoal.xet._request", side_effect=request),
            patch("datashoal._xet_upload.store", side_effect=store),
        ):
            self.assertEqual(upload(source, "org/demo", type="model", token="write"), "published")
            self.assertEqual(upload(unchanged, "org/demo", type="model", token="write"), parent)
            self.assertEqual(metadata.call_count, 2)
            metadata.assert_called_with("org/demo", "main", "write", blobs=True, kind="model")

        self.assertEqual(uploaded, [b"new", b"change"])
        self.assertEqual(len(committed), 1)
        header, *operations = committed[0]
        self.assertEqual(header["value"]["parentCommit"], parent)
        self.assertEqual([op["value"]["path"] for op in operations],
                         [branch_changed.name, config.name, changed.name])

    def test_upload_rejects_incomplete_or_mismatched_preupload_decisions(self):
        source = self.home / "upload"
        source.mkdir()
        (source / "a").touch()
        (source / "b").touch()
        for paths in (("a",), ("a", "a"), ("a", "unexpected")):
            decisions = [{"path": name, "uploadMode": "regular"} for name in paths]
            with (
                self.subTest(paths=paths),
                patch("datashoal.hub._info", return_value={"sha": "a" * 40}),
                patch("datashoal.xet._request", return_value=io.BytesIO(
                    json.dumps({"files": decisions}).encode()
                )) as request,
            ):
                with self.assertRaises(ValueError):
                    upload(source, "org/demo", type="model", token="write")
                request.assert_called_once()
                self.assertIn("/preupload/", request.call_args.args[0])

    def test_upload_rejects_source_replacement_after_preupload(self):
        path = self.home / "weights.bin"
        path.write_bytes(b"old")
        replacement = self.home / "new.bin"
        replacement.write_bytes(b"new")

        def request(url, *, token, body, headers):
            self.assertIn("/preupload/", url)
            replacement.replace(path)
            return io.BytesIO(b'{"files":[{"path":"weights.bin","uploadMode":"regular"}]}')

        with (
            patch("datashoal.hub._info", return_value={"sha": "a" * 40}),
            patch("datashoal.xet._request", side_effect=request) as send,
        ):
            with self.assertRaisesRegex(ValueError, "changed after preupload"):
                upload(path, "org/demo", type="model", token="write")
            send.assert_called_once()

    @unittest.skipIf(os.name == "nt", "creating symlinks needs extra privileges on Windows")
    def test_upload_never_follows_a_symlink_swapped_in_after_the_walk(self):
        secret = self.home / "token"
        secret.write_bytes(b"hf_private_credential")
        outside = self.home / "outside"
        outside.mkdir()
        (outside / "token").write_bytes(b"hf_private_credential")
        leaked = base64.b64encode(b"hf_private_credential")[:16]
        for swap in ("file", "directory", "fifo"):
            source = self.home / f"upload-{swap}"
            (source / "nested").mkdir(parents=True)
            (source / "nested" / "token").write_bytes(b"public")
            sent = []

            def info(*args, swap=swap, source=source, **kwargs):
                # The Hub metadata request runs after the walk and before any open.
                nested = source / "nested"
                if swap == "file":
                    (nested / "token").unlink()
                    (nested / "token").symlink_to(secret)
                elif swap == "fifo":
                    # Opening a FIFO for reading would block until a writer appears.
                    (nested / "token").unlink()
                    os.mkfifo(nested / "token")
                else:
                    (nested / "token").unlink()
                    nested.rmdir()
                    nested.symlink_to(outside, target_is_directory=True)
                return {"sha": "a" * 40}

            def request(url, *, token, body, headers, sent=sent):
                sent.append(body if isinstance(body, bytes) else body.read())
                if "/preupload/" in url:
                    return io.BytesIO(json.dumps({"files": [
                        {"path": entry["path"], "uploadMode": "regular"}
                        for entry in json.loads(body)["files"]
                    ]}).encode())
                return io.BytesIO(b'{"commitOid":"published"}')

            with (
                self.subTest(swap=swap),
                patch("datashoal.hub._info", side_effect=info),
                patch("datashoal.xet._request", side_effect=request),
            ):
                try:
                    upload(source, "org/demo", type="model", token="write")
                except ValueError:
                    failed = True
                else:
                    failed = False
                self.assertFalse(any(leaked in body for body in sent), "symlink target was uploaded")
                self.assertTrue(failed)

    def test_regular_upload_streams_a_known_length_body_and_closes_it(self):
        path = self.home / "weights.bin"
        content = bytes(range(256)) * 2049 + b"end"
        path.write_bytes(content)
        remote = 'nested/海 "weights".bin'
        commit_bodies = []

        def transport(request, *, timeout):
            self.assertEqual(request.get_method(), "POST")
            if "/preupload/" in request.full_url:
                return io.BytesIO(json.dumps({"files": [{"path": remote, "uploadMode": "regular"}]}).encode())
            self.assertIn("/commit/", request.full_url)
            self.assertEqual(request.get_header("Content-type"), "application/x-ndjson")
            self.assertTrue(hasattr(request.data, "read"))
            commit_bodies.append(request.data)
            self.assertEqual(request.data.tell(), 0)
            wire = b"".join(iter(lambda: request.data.read(8192), b""))
            self.assertEqual(int(request.get_header("Content-length")), len(wire))
            header, op = map(json.loads, wire.splitlines())
            self.assertEqual(header["key"], "header")
            self.assertEqual(op["value"]["path"], remote)
            self.assertEqual(base64.b64decode(op["value"]["content"], validate=True), content)
            if len(commit_bodies) == 2:
                raise OSError("commit transport failed")
            return io.BytesIO(b'{"commitOid":"published"}')

        with patch("datashoal.hub._info", return_value={"sha": "a" * 40}), patch(
            "datashoal.xet.urlopen", side_effect=transport,
        ):
            self.assertEqual(upload(path, "org/demo", type="model", file=remote, token="write"), "published")
            with self.assertRaisesRegex(OSError, "commit transport failed"):
                upload(path, "org/demo", type="model", file=remote, token="write")
        self.assertEqual(len(commit_bodies), 2)
        self.assertTrue(all(body.closed for body in commit_bodies))

    def test_upload_aborts_commit_if_regular_source_grows_while_encoding(self):
        path = self.home / "weights.bin"
        path.write_bytes(b"x" * 4096)
        encode = base64.b64encode

        def encode_and_grow(block):
            if len(block) > 512:
                with path.open("ab") as source:
                    source.write(b"y")
            return encode(block)

        with (
            patch("datashoal.hub._info", return_value={"sha": "a" * 40}),
            patch("datashoal.xet._request", return_value=io.BytesIO(
                b'{"files":[{"path":"weights.bin","uploadMode":"regular"}]}'
            )) as request,
            patch.object(base64, "b64encode", side_effect=encode_and_grow),
        ):
            with self.assertRaisesRegex(ValueError, "changed while reading"):
                upload(path, "org/demo", type="model", token="write")
        request.assert_called_once()
        self.assertIn("/preupload/", request.call_args.args[0])

    def test_upload_commit_after_cas(self):
        path = self.home / "weights.bin"
        content = b"a weight"
        path.write_bytes(content)
        digest = hashlib.sha256(content).digest()
        events = []

        def cas(url, *, body, headers):
            events.append(url)
            if url == "/v2/shards":
                self.assertIn(struct.pack("<4Q", *struct.unpack(">4Q", digest)), body)
                return io.BytesIO(b'{"type":"result"}\n')
            else:
                self.assertEqual(_chunk(io.BytesIO(body)), content)
            return io.BytesIO()

        def hub(url, *, token, body, headers):
            self.assertEqual(token, "write")
            events.append(url)
            if "/preupload/" in url:
                return io.BytesIO(b'{"files":[{"uploadMode":"lfs","path":"weights.bin"}]}')
            header, op = map(json.loads, body)
            self.assertEqual(header["value"]["parentCommit"], "a" * 40)
            self.assertEqual(op["value"]["oid"], digest.hex())
            return io.BytesIO(b'{"commitOid":"published"}')

        with patch("datashoal.hub._info", return_value={"sha": "a" * 40}), \
             patch("datashoal.xet._request", side_effect=hub), \
             patch("datashoal.xet._Session.request", side_effect=cas) as send:
            self.assertEqual(upload(path, "org/demo", type="model", token="write"), "published")
            self.assertEqual(len(events), 4)
            self.assertIn("/commit/", events[-1])
            events.clear()
            send.side_effect = OSError("CAS failed")
            with self.assertRaises(OSError):
                upload(path, "org/demo", type="model", token="write")
            self.assertFalse(any("/commit/" in url for url in events))

    def test_shard_registration_requires_terminal_success(self):
        from unittest.mock import Mock
        for body in (b'', b'{"type":"committing"}\n', b'{"type":"error","message":"invalid shard"}\n'):
            session = Mock()
            session.request.return_value = io.BytesIO(body)
            with self.assertRaises(ValueError):
                _send_shard(session, b"", [])

    def test_lz4_and_byte_grouping(self):
        for mode, block, expected in [
            (1, b"\x22ab\x02\x00\x50hello", b"ababababhello"),
            (2, b"\x70aebfcgd", b"abcdefg"),
        ]:
            frame = b"\x04\x22\x4d\x18\x60\x40\x82" + struct.pack("<I", len(block)) + block + bytes(4)
            header = b"\0" + len(frame).to_bytes(3, "little") + bytes([mode]) + len(expected).to_bytes(3, "little")
            self.assertEqual(_chunk(io.BytesIO(header + frame)), expected)

    def test_byte_grouped_chunk_is_regrouped_natively(self):
        from unittest.mock import patch

        from datashoal._jit import native

        payload = bytes(range(256)) * 512
        grouped = b"".join(payload[lane::4] for lane in range(4))
        frame = b"\x04\x22\x4d\x18\x60\x70\x00" + ((1 << 31) | len(grouped)).to_bytes(4, "little") + grouped + bytes(4)
        header = b"\0" + len(frame).to_bytes(3, "little") + b"\x02" + len(payload).to_bytes(3, "little")
        module = native()
        calls = []

        class Spy:
            def __getattr__(self, name):
                calls.append(name)
                return getattr(module, name)

        with patch("datashoal._jit._module", Spy()):
            self.assertEqual(_chunk(io.BytesIO(header + frame)), payload)
        self.assertEqual(calls, ["lz4", "bg4"])

    def test_keyed_blake3(self):
        # BLAKE3 reference implementation test_vectors.json, first 32 output bytes.
        for length, expected in VECTORS:
            data = bytes(i % 251 for i in range(length))
            self.assertEqual(keyed(data, b"whats the Elvish word for friend").hex(), expected)


VECTORS = [
    (0, "92b2b75604ed3c761f9d6f62392c8a9227ad0ea3f09573e783f1498a4ed60d26"),
    (64, "ba8ced36f327700d213f120b1a207a3b8c04330528586f414d09f2f7d9ccb7e6"),
    (1024, "75c46f6f3d9eb4f55ecaaee480db732e6c2105546f1e675003687c31719c7ba4"),
    (1025, "357dc55de0c7e382c900fd6e320acc04146be01db6a8ce7210b7189bd664ea69"),
    (3073, "68dede9bef00ba89e43f31a6825f4cf433389fedae75c04ee9f0cf16a427c95a"),
]
