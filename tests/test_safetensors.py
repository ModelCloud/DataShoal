# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

import importlib.util
import json
import os
import sys
import tempfile
import threading
import unittest
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from datashoal import TensorData, TensorLimits, load, write_safetensors
from datashoal import safetensors as st


class SafeTensorsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "weights.safetensors"

    def test_load_from_model_cache_without_network(self):
        revision = "a" * 40
        root = self.path.parent / "hub/models--org--model"
        path = root / "snapshots" / revision / self.path.name
        write_safetensors(path, {"scale": TensorData("U8", (), b"x")})
        (root / "refs").mkdir()
        (root / "refs/main").write_text(revision)
        with patch.dict(os.environ, {"HF_HOME": self.temp.name}, clear=True), patch(
            "urllib.request.OpenerDirector.open", side_effect=AssertionError("unexpected network call")
        ):
            with load("org/model", type="safetensors", file=path.name) as archive:
                self.assertEqual(archive.read("scale"), b"x")
            self.assertEqual(load("org/model", type="model", file=path.name), path)
            with self.assertRaises(ValueError):
                load("org/model", type="safetensors", download=True)
            with self.assertRaises(ValueError):
                load(root, type="safetensors")

    def fixture(self, header, data=b""):
        raw = header if isinstance(header, bytes) else json.dumps(header).encode()
        self.path.write_bytes(len(raw).to_bytes(8, "little") + raw + data)

    @unittest.skipUnless(hasattr(os, "mkfifo"), "POSIX named pipe")
    def test_named_pipe_is_rejected_without_waiting_for_a_writer(self):
        os.mkfifo(self.path)
        with self.assertRaises(ValueError), load(self.path, type="safetensors"):
            pass

    def test_raw_wire_scalars_empty_packed_and_streams(self):
        tensors = {
            "α": TensorData("U16", (2,), b"\x01\x00\x02\x00"),
            "empty": TensorData("C64", (0, 2), b""),
            "scalar": TensorData("BOOL", (), b"\x01"),
            "packed": TensorData("F6_E2M3", (4,), bytes([1, 2, 3])),
        }
        write_safetensors(self.path, tensors, metadata={"trainer": "Δ"})
        with load(self.path, type="safetensors") as archive:
            self.assertEqual(archive.metadata, {"trainer": "Δ"})
            self.assertEqual(archive.tensors["empty"].shape, (0, 2))
            for name, tensor in tensors.items():
                self.assertEqual(archive.read(name), tensor.data)
                self.assertEqual(b"".join(archive.chunks(name, size=2)), tensor.data)
                target = bytearray(len(tensor.data))
                self.assertEqual(archive.readinto(name, target), len(tensor.data))
                self.assertEqual(target, tensor.data)
            with self.assertRaises(ValueError):
                archive.readinto("scalar", bytearray())
            with self.assertRaises(ValueError):
                archive.readinto("scalar", b"0")
            with self.assertRaises(ValueError):
                next(archive.chunks("scalar", 0))
            with self.assertRaises(TypeError):
                archive.tensors["new"] = None

    def test_invalid_headers_are_rejected_before_payload_access(self):
        good = dict(dtype="U8", shape=[2], data_offsets=[0, 2])
        examples = [
            (b'{"x":{},"x":{}}', b""),
            (b'{"__metadata__":{"a":"b","a":"c"}}', b""),
            (b" {}", b""),
            (b"{}\x00", b""),
            (rb'{"__metadata__":{"a":"\ud800"}}', b""),
            (b'{"a":NaN}', b""),
            (b'{"x":{"dtype":"U8","shape":[' + b"9" * 1200 + b'],"data_offsets":[0,0]}}', b""),
            (b'{"\xff":42}', b""),
            ({"__metadata__": {"a": True}}, b""),
            ({"a": {**good, "dtype": "U11"}}, b"ab"),
            ({"a": {**good, "shape": [-1]}}, b"ab"),
            ({"a": {**good, "shape": [False]}}, b"ab"),
            ({"a": {**good, "shape": [sys.maxsize, 2]}}, b"ab"),
            ({"a": {**good, "data_offsets": [False, 2]}}, b"ab"),
            ({"a": {**good, "data_offsets": [2, 1]}}, b"ab"),
            ({"a": {**good, "data_offsets": [2, 4]}}, b"abcd"),
            ({"a": good, "b": good}, b"abcd"),
            ({"a": good}, b"abc"),
            ({"a": good}, b"a"),
            ({"a": {**good, "dtype": "F4", "shape": [1]}}, b"a"),
        ]
        for header, payload in examples:
            with self.subTest(header=header, size=len(payload)):
                self.fixture(header, payload)
                with self.assertRaises(ValueError), load(self.path, type="safetensors"):
                    self.fail("accepted invalid header")
        self.path.write_bytes((100_000_001).to_bytes(8, "little"))
        with self.assertRaises(ValueError), load(self.path, type="safetensors"):
            self.fail("accepted excessive header size")

    def test_native_multichunk_and_fallback(self):
        data = b"abcde" * 1_750_000
        write_safetensors(self.path, {"w": TensorData("U8", (len(data),), data)})
        with load(self.path, type="safetensors") as archive:
            self.assertEqual(archive.read("w"), data)
            start, end = archive.chunks("w")
            self.assertEqual(start + end, data)
            with patch.object(st, "native", return_value=None):
                self.assertEqual(archive.read("w"), data)
            os.truncate(self.path, self.path.stat().st_size - 1)
            with self.assertRaises((ValueError, OSError)):
                archive.read("w")

    def test_native_bounds(self):
        module = st.native()
        if not hasattr(module, "tensor_read"):
            self.skipTest("POSIX native reader unavailable")
        self.path.write_bytes(b"abc")
        with self.path.open("rb") as file:
            fd = file.fileno()
            for pos, size in [(-1, 0), (0, -1), (1, 3), (3, 1), (sys.maxsize, 1)]:
                with self.assertRaises(ValueError):
                    module.tensor_read(fd, pos, size, False)
            with self.assertRaises(ValueError):
                module.tensor_read(fd, 0, 3, False, 1, 2)
            with self.assertRaises(ValueError):
                module.tensor_read(fd, 0, 3, False, 0)
            self.assertEqual(module.tensor_read(fd, 3, 0, True), bytearray())
            self.assertEqual(module.tensor_read(fd, 1, 2, False), b"bc")

    def test_reader_keeps_original_file_and_close_during_read(self):
        write_safetensors(self.path, {"w": TensorData("U8", (3,), b"old")})
        entered, finish = threading.Event(), threading.Event()
        with load(self.path, type="safetensors") as archive, ThreadPoolExecutor(max_workers=1) as workers:
            # New opens get the replacement, existing readers retain the original inode.
            write_safetensors(self.path, {"w": TensorData("U8", (3,), b"new")})
            original = archive._fill

            def blocked(file, start, dest):
                entered.set()
                self.assertTrue(finish.wait(5))
                original(file, start, dest)

            target = bytearray(3)
            with patch.object(archive, "_fill", side_effect=blocked):
                future = workers.submit(archive.readinto, "w", target)
                self.assertTrue(entered.wait(5))
                archive.close()
                try:
                    with self.assertRaises(ValueError):
                        archive.read("w")
                finally:
                    finish.set()
                self.assertEqual(future.result(5), 3)
            self.assertEqual(target, b"old")
        with load(self.path, type="safetensors") as archive:
            self.assertEqual(archive.read("w"), b"new")

    def test_failed_write_preserves_destination(self):
        self.path.write_bytes(b"original")
        for tensors in [
            {"x": TensorData("U8", (1,), b"")},
            {"__metadata__": TensorData("U8", (), b"o")},
            {"x": TensorData("U8", (-1,), b"")},
        ]:
            with self.assertRaises(ValueError):
                write_safetensors(self.path, tensors)
            self.assertEqual(self.path.read_bytes(), b"original")

    def test_limits_are_enforced_before_header_decode_and_payload_allocations(self):
        entries = {str(i): {"dtype": "U8", "shape": [0], "data_offsets": [0, 0]} for i in range(6)}
        cases = [
            (entries, TensorLimits(max_tensors=2)),
            ({"t": {"dtype": "U8", "shape": [1] * 8, "data_offsets": [0, 1]}}, TensorLimits(max_rank=3)),
            ({"__metadata__": {str(i): "v" for i in range(9)}}, TensorLimits(max_metadata_entries=3)),
            (entries, TensorLimits(max_header_bytes=12)),
        ]
        for header, limits in cases:
            self.fixture(header)
            for fallback in (False, True):
                with self.subTest(limits=limits, fallback=fallback):
                    codec = patch.object(st, "native", return_value=None) if fallback else nullcontext()
                    with (
                        codec,
                        patch.object(
                            st.json, "JSONDecoder", side_effect=AssertionError("parsed excessive header")
                        ),
                    ):
                        with self.assertRaises(ValueError), load(self.path, type="safetensors", limits=limits):
                            pass

        # A sparse, multi-gigabyte tensor costs only header space in this test.
        count = 2 << 30
        self.fixture({"large": {"dtype": "U8", "shape": [count], "data_offsets": [0, count]}})
        os.truncate(self.path, self.path.stat().st_size + count)
        with (
            self.assertRaises(ValueError),
            load(self.path, type="safetensors", limits=TensorLimits(max_file_bytes=1024)),
        ):
            pass
        limits = TensorLimits(max_materialized_bytes=16, max_chunk_bytes=7)
        with load(self.path, type="safetensors", limits=limits) as archive:
            with patch.object(archive, "_bytes", side_effect=AssertionError("allocated oversized tensor")):
                with self.assertRaises(ValueError):
                    archive.read("large")
                if hasattr(archive, "torch"):
                    with self.assertRaises(ValueError):
                        archive.torch("large")
            self.assertEqual(next(archive.chunks("large")), bytes(7))
            with self.assertRaises(ValueError):
                next(archive.chunks("large", size=8))

    def test_write_budgets_and_optional_adapter_visibility(self):
        self.path.write_bytes(b"keep")
        tensors = {"a": TensorData("U8", (80,), bytes(80)), "b": TensorData("U8", (80,), bytes(80))}
        for limits in (
            TensorLimits(max_header_bytes=16),
            TensorLimits(max_tensors=1),
            TensorLimits(max_rank=0),
            TensorLimits(max_file_bytes=128),
        ):
            with self.assertRaises(ValueError):
                write_safetensors(self.path, tensors, limits=limits)
            self.assertEqual(self.path.read_bytes(), b"keep")
        with self.assertRaises(ValueError):
            write_safetensors(
                self.path, {}, metadata={"k": "x" * 1000}, limits=TensorLimits(max_header_bytes=128)
            )
        write_safetensors(self.path, tensors)
        with load(
            self.path, type="safetensors", limits=TensorLimits(max_materialized_bytes=1, max_chunk_bytes=3)
        ) as archive:
            with patch.object(st, "find_spec", return_value=None):
                self.assertFalse(hasattr(archive, "torch"))
                self.assertNotIn("torch", dir(archive))
            target = bytearray(80)
            self.assertEqual(archive.readinto("a", target), 80)
        with load(self.path, type="safetensors", limits=TensorLimits(max_materialized_bytes=80)) as archive:
            self.assertEqual(archive.read("a"), bytes(80))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch adapter requires optional torch install")
    def test_torch_owned_writable_and_noncontiguous(self):
        import torch

        tensors = {
            "matrix": torch.arange(12, dtype=torch.int32).reshape(3, 4).T,
            "bf": torch.tensor(-1.25, dtype=torch.bfloat16),
            "empty": torch.empty(0, 2),
        }
        with self.assertRaises(ValueError):
            write_safetensors(self.path, tensors, limits=TensorLimits(max_materialized_bytes=1))
        write_safetensors(self.path, tensors)
        with load(self.path, type="safetensors") as archive:
            self.assertIn("torch", dir(archive))
            loaded = {key: archive.torch(key) for key in tensors}
            loaded["matrix"][0, 0] = -99
            self.assertEqual(archive.torch("matrix")[0, 0].item(), 0)
        loaded["matrix"][0, 0] = 0
        for key, tensor in tensors.items():
            torch.testing.assert_close(loaded[key], tensor)
