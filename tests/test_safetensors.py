# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

import errno
import importlib.util
import json
import mmap
import os
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from datashoal import SafeTensors as st
from datashoal import load
from datashoal import safetensors as implementation
from datashoal import _jit
from oracles import backends, python_oracles


class SafeTensorsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "weights.safetensors"

    def test_native_private_mapping_validates_range(self):
        map_private = getattr(implementation.native(), "wire_map_private", None)
        if map_private is None:
            self.skipTest("POSIX JIT mapping unavailable")
        page = mmap.ALLOCATIONGRANULARITY
        self.path.write_bytes(b"\0" * page + b"abc")
        with self.path.open("rb") as file:
            fd = file.fileno()
            for offset, length in ((-1, 1), (0, -1), (0, 0), (page, 4), (page + 4, 1)):
                with self.subTest(offset=offset, length=length), self.assertRaises(ValueError):
                    map_private(fd, offset, length)
            with self.assertRaises(OverflowError):
                map_private(fd, 1 << 63, 1)
            with self.assertRaises(OSError):
                map_private(fd, 1, 1)
            owner = map_private(fd, page, 3)
        with self.assertRaises(TypeError):
            type(owner)()
        with memoryview(owner) as view:
            self.assertFalse(view.readonly)
            self.assertEqual(bytes(view), b"abc")
            view[:] = b"xyz"
        self.assertEqual(self.path.read_bytes()[-3:], b"abc")
        with self.assertRaises(OSError):
            map_private(-1, 0, 1)
        directory = os.open(self.path.parent, os.O_RDONLY)
        try:
            with self.assertRaises(ValueError):
                map_private(directory, 0, 1)
        finally:
            os.close(directory)

    def test_native_private_mapping_views_release_across_threads(self):
        map_private = getattr(implementation.native(), "wire_map_private", None)
        if map_private is None:
            self.skipTest("POSIX JIT mapping unavailable")
        self.path.write_bytes(b"abcd")
        overlap = threading.Barrier(2, timeout=10)

        def change_and_release(view, replacement):
            with view:
                before = bytes(view)
                overlap.wait()
                view[:] = replacement
                return before, bytes(view)

        # Each thread receives its own export of the mapping. Slices of one
        # memoryview share a managed buffer whose export count free-threaded
        # CPython does not update atomically, so releasing sibling slices
        # concurrently can leave the buffer, and the mapping, held.
        # Repeat so an owner that outlives its last released export fails.
        with ThreadPoolExecutor(2) as pool:
            for _ in range(200):
                with self.path.open("rb") as file:
                    owner = map_private(file.fileno(), 0, 4)
                first, second = memoryview(owner)[:2], memoryview(owner)[2:]
                del owner
                left = pool.submit(change_and_release, first, b"12")
                right = pool.submit(change_and_release, second, b"34")
                del first, second
                self.assertEqual(left.result(timeout=15), (b"ab", b"12"))
                self.assertEqual(right.result(timeout=15), (b"cd", b"34"))
                self.assertEqual(self.path.read_bytes(), b"abcd")
                if sys.platform == "linux":
                    self.assertNotIn(str(self.path), Path("/proc/self/maps").read_text())

    def test_load_from_model_cache_without_network(self):
        revision = "a" * 40
        root = self.path.parent / "hub/models--org--model"
        path = root / "snapshots" / revision / self.path.name
        st.save(path, {"scale": st.wire.TensorData("U8", (), b"x")})
        (root / "refs").mkdir()
        (root / "refs/main").write_text(revision)
        with (
            patch.dict(os.environ, {"HF_HOME": self.temp.name}, clear=True),
            patch(
                "urllib.request.OpenerDirector.open", side_effect=AssertionError("unexpected network call")
            ),
        ):
            with st.load("org/model", file=path.name) as archive:
                self.assertEqual(archive.read("scale"), b"x")
            with load("org/model", type="safetensors", file=path.name) as archive:
                self.assertEqual(archive.read("scale"), b"x")
            self.assertEqual(load("org/model", type="model", file=path.name), path)
            with self.assertRaises(ValueError):
                st.load("org/model", download=True)
            with self.assertRaises(ValueError):
                st.load(root)

    def test_in_memory_round_trip(self):
        tensors = {"ids": st.wire.TensorData("U8", (3,), b"abc")}
        data = st.dumps(tensors, metadata={"format": "pt"})
        st.save(self.path, tensors, metadata={"format": "pt"})
        self.assertEqual(data, self.path.read_bytes())
        with st.loads(data) as archive:
            self.assertEqual(archive.read("ids"), b"abc")
            self.assertEqual(dict(archive.wire.metadata), {"format": "pt"})
        with self.assertRaises(ValueError):
            st.dumps(tensors, limits=st.TensorLimits(max_materialized_bytes=16))
        with self.assertRaises(ValueError), st.loads(data[:-1]):
            pass

    def test_wire_descriptors_match_standard_header_offsets(self):
        values = st.wire.TensorData(dtype="U8", shape=(2,), data=b"ab")
        st.save(self.path, {"values": values}, metadata={"format": "pt"})
        layout = st.wire.layout(self.path)
        stored = layout.select("values")
        self.assertIs(stored.wire, layout.wire.tensors["values"])
        raw = self.path.read_bytes()
        payload_start = 8 + int.from_bytes(raw[:8], "little")
        header = json.loads(raw[8:payload_start])
        self.assertEqual(layout.wire.header(), header)
        self.assertEqual(header["values"], {"dtype": "U8", "shape": [2], "data_offsets": [0, 2]})
        self.assertEqual((stored.wire.begin, stored.wire.end), (payload_start, payload_start + 2))
        self.assertEqual(raw[stored.wire.begin:stored.wire.end], values.data)
        with st.load(self.path) as archive:
            self.assertTrue(archive.wire.has_metadata)
            self.assertEqual(archive.wire.metadata, header["__metadata__"])
            self.assertEqual(archive.wire.data_start, payload_start)
            info = archive.wire.tensors["values"]
            self.assertEqual((info.dtype, info.shape, info.nbytes), ("U8", (2,), 2))

    def test_copy_selected_rows_and_reject_replaced_source(self):
        st.save(self.path, {"x": st.wire.TensorData("U8", (3, 2), b"abcdef")})
        layout = st.wire.layout(self.path)
        subset = layout.select("x", rows=(1, 3))
        with st.loads(st.dumps({"y": subset})) as archive:
            self.assertEqual(archive.wire.tensors["y"].shape, (2, 2))
            self.assertEqual(archive.read("y"), b"cdef")
        st.save(self.path, {"x": st.wire.TensorData("U8", (3, 2), b"123456")})
        with self.assertRaises(ValueError):
            st.dumps({"y": subset})

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch")
    def test_indexed_ranges_are_private_and_limited(self):
        import torch

        data = torch.arange(1 << 19, dtype=torch.int32).reshape(-1, 2)
        st.save(self.path, {"x": data})
        index = st.index([self.path])
        ref = index["x"]
        self.assertEqual((ref.wire.dtype, ref.wire.shape), ("I32", tuple(data.shape)))
        self.assertEqual((ref.dtype, ref.shape), (data.dtype, data.shape))
        self.assertTrue(torch.equal(ref.load(rows=(1, 9)), data[1:9]))
        _, mapped = next(index.load(["x"]))
        mapped.fill_(4)
        self.assertTrue(torch.equal(ref.load(), data))
        with self.assertRaises(ValueError):
            list(index.load(window_bytes=0))
        with self.assertRaises(ValueError):
            list(
                index.load(
                    ["x"],
                    window_bytes=mmap.ALLOCATIONGRANULARITY,
                    limits=st.TensorLimits(max_materialized_bytes=16),
                )
            )
        st.save(self.path, {"x": data + 1})
        with self.assertRaises(ValueError):
            ref.load()

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch")
    def test_indexed_ranges_copy_after_mmap_failure(self):
        import torch

        from datashoal import torch_ranges

        values = torch.arange(mmap.ALLOCATIONGRANULARITY + 3, dtype=torch.float32)
        st.save(self.path, {"layer.a": values[:3].clone(), "layer.b": values.clone()})
        index = st.index(self.path, limits=st.TensorLimits(max_chunk_bytes=97))
        expected = {"layer.a": values[:3], "layer.b": values}
        for options in (
            {"window_bytes": 8 * mmap.ALLOCATIONGRANULARITY},
            {"window_bytes": mmap.ALLOCATIONGRANULARITY, "dtype": torch.float64},
        ):
            with self.subTest(options=options), patch.object(
                torch_ranges, "_map_window", side_effect=OSError(errno.EMFILE, "mmap unavailable")
            ) as mapping, patch.object(torch_ranges, "_fill_at", wraps=implementation._fill_at) as read:
                loaded = {ref.name: tensor for ref, tensor in index.load(**options)}
                mapping.assert_called_once()
                self.assertTrue(read.call_args_list)
                for call in read.call_args_list:
                    self.assertLessEqual(len(call.args[2]), options["window_bytes"])
                    self.assertEqual(call.args[3], 97)
                for name, tensor in loaded.items():
                    torch.testing.assert_close(tensor, expected[name].to(options.get("dtype", values.dtype)))
                loaded["layer.a"].zero_()
        with self.assertRaisesRegex(ValueError, "max_materialized_bytes"), patch.object(
            torch_ranges, "_map_window", side_effect=OSError(errno.ENOMEM, "mmap unavailable")
        ), patch.object(torch_ranges, "_fill_at") as read:
            list(index.load(limits=st.TensorLimits(max_materialized_bytes=2)))
        read.assert_not_called()
        torch.testing.assert_close(index["layer.a"].load(), expected["layer.a"])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch")
    @unittest.skipUnless(os.name == "posix", "requires replacing an open shard")
    def test_indexed_read_fallback_keeps_the_validated_descriptor(self):
        import torch

        from datashoal import torch_ranges

        weights = torch.arange(24).reshape(6, 4)
        replacement = self.path.with_name("replacement.safetensors")
        st.save(self.path, {"x": weights})
        st.save(replacement, {"x": weights + 100})
        ref = st.index(self.path)["x"]

        def fail_mapping(*args, **kwargs):
            os.replace(replacement, self.path)
            raise OSError(errno.ENOMEM, "mmap unavailable")

        with patch.object(torch_ranges, "_map_window", side_effect=fail_mapping):
            torch.testing.assert_close(ref.load(rows=(1, 4)), weights[1:4])
        with self.assertRaises(ValueError):
            ref.load()

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch")
    def test_indexed_read_fallback_rejects_short_payload(self):
        import torch

        from datashoal import torch_ranges

        st.save(self.path, {"x": torch.arange(16)})
        ref = st.index(self.path)["x"]

        def fail_mapping(*args, **kwargs):
            with self.path.open("r+b") as file:
                file.truncate(ref.wire.end - 1)
            raise OSError(errno.ENOMEM, "mmap unavailable")

        with self.assertRaisesRegex(ValueError, "Truncated SafeTensors tensor"), patch.object(
            torch_ranges, "_map_window", side_effect=fail_mapping
        ) as mapping:
            ref.load()
        mapping.assert_called_once()

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch")
    def test_indexed_read_fallback_overlapping_readers(self):
        import torch

        from datashoal import torch_ranges

        values = torch.arange(48).reshape(12, 4)
        st.save(self.path, {"x": values})
        ref = st.index(self.path)["x"]
        overlap = threading.Barrier(2, timeout=10)

        def fail_mapping(*args, **kwargs):
            overlap.wait()
            raise OSError(errno.EMFILE, "mmap unavailable")

        with patch.object(torch_ranges, "_map_window", side_effect=fail_mapping), ThreadPoolExecutor(2) as pool:
            first = pool.submit(ref.load, rows=(1, 4))
            second = pool.submit(ref.load, rows=(8, 12))
            torch.testing.assert_close(first.result(timeout=15), values[1:4])
            torch.testing.assert_close(second.result(timeout=15), values[8:12])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch")
    @unittest.skipUnless(sys.platform == "linux", "requires procfs")
    def test_indexed_tensor_views_survive_loader_without_descriptors(self):
        import torch

        from datashoal import torch_ranges

        if not torch_ranges._UNTRACKED_MMAP and not hasattr(implementation.native(), "wire_map_private"):
            self.skipTest("descriptor-free mapping unavailable")
        weights = {f"w{i:02d}": torch.tensor([i, i + 1], dtype=torch.int32) for i in range(96)}
        st.save(self.path, weights, metadata={"format": "pt"})
        index = st.index(self.path)
        views = {ref.name: tensor[1:] for ref, tensor in index.load(granularity="tensor")}
        descriptors = []
        for fd in Path("/proc/self/fd").iterdir():
            try:
                descriptors.append(fd.readlink())
            except FileNotFoundError:
                continue
        self.assertNotIn(self.path, descriptors)
        self.assertGreater(torch_ranges.mapped_bytes(self.path), 0)
        for name, view in views.items():
            torch.testing.assert_close(view, weights[name][1:])
        del view
        views["w00"].fill_(9)
        ((_, original),) = index.load(["w00"], zero_copy=False)
        torch.testing.assert_close(original, weights["w00"])
        views.clear()
        self.assertEqual(torch_ranges.mapped_bytes(self.path), 0)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch")
    @unittest.skipUnless(os.name == "posix" and sys.version_info < (3, 13), "requires legacy POSIX mmap")
    def test_indexed_tensor_owns_copy_without_native_mapping(self):
        import torch

        from datashoal import torch_ranges

        weights = torch.arange(6, dtype=torch.int32)
        st.save(self.path, {"x": weights}, metadata={"format": "pt"})
        # Python oracles lack the POSIX wire_map_private exporter, as Windows builds do.
        with patch.object(torch_ranges, "native", return_value=_jit.oracles):
            tensor = st.index(self.path)["x"].load()
        self.assertEqual(torch_ranges.mapped_bytes(self.path), 0)
        torch.testing.assert_close(tensor, weights)
        tensor.fill_(9)
        ((_, original),) = st.index(self.path).load(["x"], zero_copy=False)
        torch.testing.assert_close(original, weights)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch")
    def test_index_preserves_dtype_per_repeated_selection(self):
        import torch

        st.save(self.path, {"x": torch.arange(4), "y": torch.arange(3)})
        index = st.index(self.path)
        casts = iter((torch.float32, torch.float64, torch.float32))
        result = list(index.load(["x", "x", "y"], dtype=lambda _: next(casts)))

        self.assertEqual(
            [(ref.name, value.dtype, value.tolist()) for ref, value in result],
            [
                ("x", torch.float32, [0, 1, 2, 3]),
                ("x", torch.float64, [0, 1, 2, 3]),
                ("y", torch.float32, [0, 1, 2]),
            ],
        )

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch")
    def test_index_load_and_compat_safe_open(self):
        import torch

        from datashoal import hf_compat

        tensors = {"a.weight": torch.arange(6, dtype=torch.float32).reshape(3, 2), "b": torch.tensor([7])}
        st.save(self.path, tensors, metadata={"format": "pt"})
        index = st.index(self.path)
        loaded = {ref.name: value for ref, value in index.load(dtype=lambda ref: None)}
        self.assertEqual(loaded.keys(), tensors.keys())
        self.assertTrue(all(torch.equal(loaded[k], v) for k, v in tensors.items()))
        self.assertEqual([ref.name for ref, _ in index.load(["b"])], ["b"])
        with self.assertRaises(KeyError):
            next(index.load(["missing"]))
        budget = st.TensorLimits(max_materialized_bytes=2 << 30)
        wide = st.index(self.path, limits=budget)
        with patch("datashoal.torch_ranges._load_refs", return_value=iter(())) as loader:
            list(wide.load(["b"]))
        self.assertIs(loader.call_args.kwargs["limits"], budget)
        with hf_compat.safe_open(self.path, framework="pt") as handle:
            self.assertEqual(sorted(handle.keys()), sorted(tensors))
            self.assertEqual(handle.metadata(), {"format": "pt"})
            self.assertTrue(torch.equal(handle.get_tensor("b"), tensors["b"]))
            self.assertTrue(torch.equal(handle.get_slice("a.weight")[1:3], tensors["a.weight"][1:3]))
        with self.assertRaises(ValueError):
            hf_compat.safe_open(self.path, framework="np")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch")
    def test_single_tensor_reads_map_tensors_larger_than_the_default_window(self):
        import torch

        from datashoal import hf_compat, torch_ranges

        # A sparse shard whose one weight exceeds the default 256 MiB grouping
        # window, like a large model's embedding. safetensors.safe_open returns
        # it as a view; a single-tensor CPU read must not become a budgeted copy.
        page = mmap.ALLOCATIONGRANULARITY
        rows, width = torch_ranges.DEFAULT_WINDOW_BYTES // page + 2, page
        nbytes = rows * width
        header, total = st.wire.encode_header([("embed", "U8", (rows, width), nbytes)])
        with open(self.path, "wb") as file:
            file.write(len(header).to_bytes(8, "little") + header + b"\x11")
            file.seek(8 + len(header) + total - 1)
            file.write(b"\x22")
        data_start = 8 + len(header)
        tight = st.TensorLimits(max_materialized_bytes=1 << 20)

        def check(value, first):
            self.assertEqual(value.dtype, torch.uint8)
            self.assertEqual((value[0, 0].item(), value[-1, -1].item()), (first, 0x22))
            mapped = torch_ranges.mapped_bytes(self.path)
            if mapped >= 0:
                self.assertGreaterEqual(mapped, value.numel())
            # A private view: writes never reach the checkpoint.
            value[-1, -1] = 0x33
            with open(self.path, "rb") as file:
                file.seek(data_start + nbytes - 1)
                self.assertEqual(file.read(1), b"\x22")

        with hf_compat.safe_open(self.path, framework="pt", limits=tight) as handle:
            value = handle.get_tensor("embed")
            self.assertEqual(tuple(value.shape), (rows, width))
            check(value, 0x11)
            del value
            value = handle.get_slice("embed")[1:]
            self.assertEqual(tuple(value.shape), (rows - 1, width))
            check(value, 0)
            del value
        value = st.index(self.path, limits=tight)["embed"].load()
        check(value, 0x11)
        del value
        # Owning copies remain subject to the copy budget.
        with self.assertRaisesRegex(ValueError, "max_materialized_bytes"):
            next(st.index(self.path, limits=tight).load(zero_copy=False))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch")
    def test_index_tensor_limit_applies_per_shard(self):
        import torch

        second = self.path.with_name("second.safetensors")
        values = {name: torch.tensor([i]) for i, name in enumerate(("a.weight", "b.weight", "c.weight", "d.weight"))}
        st.save(self.path, {name: values[name] for name in ("a.weight", "b.weight")})
        st.save(second, {name: values[name] for name in ("c.weight", "d.weight")})
        limits = st.TensorLimits(max_tensors=2)
        index = st.index([self.path, second], limits=limits)
        for options in ({}, {"zero_copy": False, "granularity": "tensor", "limits": limits}):
            with self.subTest(options=options):
                tensors = {ref.name: value for ref, value in index.load(**options)}
                self.assertEqual(tensors.keys(), values.keys())
                for name, value in tensors.items():
                    torch.testing.assert_close(value, values[name])

        names = iter(("a.weight", "c.weight", "a.weight", "d.weight"))
        refs = [ref.name for ref, _ in index.load(names)]
        self.assertCountEqual(refs, ("a.weight", "a.weight", "c.weight", "d.weight"))

        # A small selection cannot bypass a new limit on the physical header.
        with self.assertRaises(ValueError):
            list(index.load(["a.weight"], limits=st.TensorLimits(max_tensors=1)))
        with self.assertRaises(ValueError):
            st.index([self.path, second], limits=st.TensorLimits(max_tensors=1))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch")
    def test_index_repeated_names_count_toward_shard_selection_limit(self):
        import torch

        second = self.path.with_name("second.safetensors")
        st.save(self.path, {"first": torch.arange(4)})
        st.save(second, {"second": torch.arange(4)})
        index = st.index([self.path, second], limits=st.TensorLimits(max_tensors=2))

        def names():
            yield from ("first", "second", "first", "first")
            self.fail("selection consumed another name after exceeding the shard limit")

        with patch("datashoal.torch_ranges._map_window") as mapping:
            with self.assertRaisesRegex(ValueError, "max_tensors"):
                next(index.load(names()))
        mapping.assert_not_called()

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch")
    def test_compat_safe_open_forwards_limits_to_every_read(self):
        import torch

        from datashoal import hf_compat

        tensors = {"a.weight": torch.arange(6, dtype=torch.float32).reshape(3, 2)}
        st.save(self.path, tensors, metadata={"format": "pt"})
        budget = st.TensorLimits(max_materialized_bytes=2 << 30)
        with hf_compat.safe_open(self.path, framework="pt", limits=budget) as handle:
            with patch("datashoal._compat_safetensors._load_one", return_value=torch.zeros(1)) as loader:
                handle.get_tensor("a.weight")
                handle.get_slice("a.weight")[1:3]
            self.assertEqual(loader.call_count, 2)
            for call in loader.call_args_list:
                self.assertIs(call.kwargs["limits"], budget)

        # The forwarded budget still governs the copy: a 2-byte cap rejects a
        # 24-byte tensor, so the parameter is not silently ignored.
        with hf_compat.safe_open(
            self.path, framework="pt", limits=st.TensorLimits(max_materialized_bytes=2)
        ) as handle:
            with self.assertRaisesRegex(ValueError, "max_materialized_bytes"):
                handle.get_tensor("a.weight")

        with self.assertRaises(TypeError):
            hf_compat.safe_open(self.path, framework="pt", limits=object())

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch")
    def test_compat_safe_open_uses_custom_rank_limit_for_metadata(self):
        from datashoal import hf_compat

        from datashoal.tensor_layout import UnsafeCheckpointError

        rank = 33
        budget = st.TensorLimits(max_rank=rank)
        tensor = st.wire.TensorData("U8", (1,) * rank, b"x")
        st.save(self.path, {"x": tensor}, metadata={"format": "pt"}, limits=budget)
        with self.assertRaises(UnsafeCheckpointError):
            hf_compat.safe_open(self.path, limits=st.TensorLimits(max_rank=rank - 1))
        with hf_compat.safe_open(self.path, limits=budget) as handle:
            self.assertEqual(handle.keys(), ["x"])
            self.assertEqual(handle.metadata(), {"format": "pt"})

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch")
    def test_compat_safe_open_lists_keys_sorted_and_offset_keys_by_payload_offset(self):
        from datashoal import hf_compat

        # The JSON header order (m, z, a), the payload order (z, a, m) and the
        # sorted order (a, m, z) all differ, so each listing is distinguishable.
        header = json.dumps(
            {
                "m": {"dtype": "U8", "shape": [1], "data_offsets": [2, 3]},
                "z": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]},
                "a": {"dtype": "U8", "shape": [1], "data_offsets": [1, 2]},
            },
            separators=(",", ":"),
        ).encode()
        header += b" " * (-len(header) % 8)
        self.path.write_bytes(len(header).to_bytes(8, "little") + header + b"zam")
        with hf_compat.safe_open(self.path, framework="pt") as handle:
            # safetensors.safe_open.keys() returns the names sorted, and
            # offset_keys() returns them in payload order.
            self.assertEqual(handle.keys(), ["a", "m", "z"])
            self.assertEqual(handle.offset_keys(), ["z", "a", "m"])
            self.assertEqual(
                [bytes(handle.get_tensor(name).tolist()) for name in handle.offset_keys()], [b"z", b"a", b"m"]
            )

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch")
    def test_compat_safe_open_keeps_keys_and_metadata_from_one_layout(self):
        from datashoal import hf_compat
        from datashoal.tensor_layout import UnsafeCheckpointError, layout

        tensor = st.wire.TensorData("U8", (1,), b"x")
        replacement = self.path.with_name("replacement.safetensors")
        st.save(self.path, {"old": tensor}, metadata={"revision": "old"})
        st.save(replacement, {"new": tensor}, metadata={"revision": "new"})

        def read_then_replace(path, *, limits):
            snapshot = layout(path, limits=limits)
            if replacement.exists():
                replacement.replace(path)
            return snapshot

        with (
            patch("datashoal.torch_ranges.parse_safetensors", side_effect=read_then_replace),
            patch("datashoal._compat_safetensors.parse_safetensors", side_effect=read_then_replace),
        ):
            with hf_compat.safe_open(self.path) as handle:
                self.assertEqual(handle.keys(), ["old"])
                self.assertEqual(handle.metadata(), {"revision": "old"})
                with self.assertRaises(UnsafeCheckpointError):
                    handle.get_tensor("old")

        with hf_compat.safe_open(self.path) as handle:
            self.assertEqual(handle.keys(), ["new"])
            self.assertEqual(handle.metadata(), {"revision": "new"})

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch")
    def test_compat_safe_open_reads_integer_rows_within_budget(self):
        import torch

        from datashoal import hf_compat

        tensor = torch.arange(32, dtype=torch.uint8).reshape(8, 4)
        st.save(self.path, {"x": tensor})
        with hf_compat.safe_open(self.path, limits=st.TensorLimits(max_materialized_bytes=4)) as handle:
            view = handle.get_slice("x")
            for index in (1, -1, -8, (1,), (-1, slice(None))):
                with self.subTest(index=index):
                    torch.testing.assert_close(view[index], tensor[index])
            for index in (8, -9):
                with self.subTest(index=index), self.assertRaises(IndexError):
                    view[index]
            with self.assertRaisesRegex(ValueError, "max_materialized_bytes"):
                handle.get_tensor("x")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch")
    def test_compat_safe_open_rejects_excess_full_slice_indices(self):
        import torch

        from datashoal import hf_compat

        vector = torch.arange(3, dtype=torch.uint8)
        matrix = torch.arange(6, dtype=torch.uint8).reshape(3, 2)
        st.save(self.path, {"vector": vector, "matrix": matrix})
        with hf_compat.safe_open(self.path, limits=st.TensorLimits(max_materialized_bytes=2)) as handle:
            vector_view = handle.get_slice("vector")
            matrix_view = handle.get_slice("matrix")
            torch.testing.assert_close(vector_view[:1], vector[:1])
            torch.testing.assert_close(matrix_view[:1, :], matrix[:1, :])
            with self.assertRaises(IndexError):
                vector_view[:1, :]
            with self.assertRaises(IndexError):
                matrix_view[:1, :, :]
            with self.assertRaises(IndexError):
                matrix_view[0, :, :]

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch")
    def test_compat_safe_open_applies_basic_trailing_selectors_to_targeted_rows(self):
        import torch

        from datashoal import hf_compat

        tensor = torch.arange(24, dtype=torch.uint8).reshape(3, 2, 4)
        st.save(self.path, {"x": tensor})
        cases = (
            (1, Ellipsis),
            (1, 1, 2),
            (-1, Ellipsis, -1),
            (1, None, Ellipsis, 2),
            (slice(1, 2), slice(None), slice(1, 4, 2)),
            (slice(1, 2), Ellipsis, -1),
            (slice(2, 1), Ellipsis, 1),
        )
        with hf_compat.safe_open(self.path, limits=st.TensorLimits(max_materialized_bytes=8)) as handle:
            view = handle.get_slice("x")
            for index in cases:
                with self.subTest(index=index):
                    torch.testing.assert_close(view[index], tensor[index])
            with self.assertRaises(IndexError):
                view[1, 2, Ellipsis]
            with self.assertRaisesRegex(ValueError, "max_materialized_bytes"):
                view[:2, 0, 0]

        with hf_compat.safe_open(self.path) as handle:
            view = handle.get_slice("x")
            for index in ((1, [0, 1]), (1, True), (Ellipsis, 2), (slice(None, None, 2), 1)):
                with self.subTest(index=index):
                    torch.testing.assert_close(view[index], tensor[index])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch")
    def test_packed_ref_metadata_matches_reads(self):
        import torch

        if not hasattr(torch, "float4_e2m1fn_x2"):
            self.skipTest("PyTorch lacks packed FP4")
        for shape in ((8,), (2, 4)):
            st.save(self.path, {"x": st.wire.TensorData("F4", shape, bytes(range(4)))})
            ref = st.index(self.path)["x"]
            self.assertEqual((ref.wire.dtype, ref.wire.shape, ref.wire.nbytes), ("F4", shape, 4))
            value = ref.load()
            self.assertEqual((ref.dtype, ref.shape), (value.dtype, value.shape))
            self.assertEqual(ref.shape, (*shape[:-1], shape[-1] // 2))
            self.assertTrue(torch.equal(ref.load(rows=(1, 2)).view(torch.uint8), value.view(torch.uint8)[1:2]))

    def fixture(self, header, data=b""):
        raw = header if isinstance(header, bytes) else json.dumps(header).encode()
        self.path.write_bytes(len(raw).to_bytes(8, "little") + raw + data)

    @unittest.skipUnless(hasattr(os, "mkfifo"), "POSIX named pipe")
    def test_named_pipe_is_rejected_without_waiting_for_a_writer(self):
        os.mkfifo(self.path)
        with self.assertRaises(ValueError), st.load(self.path):
            pass

    def test_layout_cache_charges_decoded_descriptors(self):
        from collections import OrderedDict

        from datashoal import tensor_layout

        tensor = st.wire.TensorData("U8", (1,), b"x")
        small = self.path.with_name("small.safetensors")
        other = self.path.with_name("other.safetensors")
        for path in (small, other):
            st.save(path, {f"weight{i}": tensor for i in range(7)})
        st.save(self.path, {f"weight{i}": tensor for i in range(32)})
        metadata = self.path.with_name("large-metadata.safetensors")
        st.save(metadata, {}, metadata={"note": "a" * 2000 + "🐋"})
        budget = 6144
        with patch.multiple(tensor_layout, _cache=OrderedDict(), _cached_bytes=0,
                            _CACHE_MAX_BYTES=budget):
            initial = st.wire.layout(small)
            self.assertIs(st.wire.layout(small), initial)

            large = st.wire.layout(self.path)
            self.assertLess(large.wire.data_start, budget)
            self.assertIsNot(st.wire.layout(self.path), large)
            long_metadata = st.wire.layout(metadata)
            self.assertLess(long_metadata.wire.data_start, budget)
            self.assertIsNot(st.wire.layout(metadata), long_metadata)
            self.assertIs(st.wire.layout(small), initial)

            second = st.wire.layout(other)
            self.assertIs(st.wire.layout(other), second)
            self.assertIsNot(st.wire.layout(small), initial)
            self.assertLessEqual(tensor_layout._cached_bytes, budget)

    def test_layout_cache_publishes_one_entry_after_concurrent_misses(self):
        from collections import OrderedDict

        from datashoal import tensor_layout

        tensor = st.wire.TensorData("U8", (1,), b"x")
        st.save(self.path, {"weight": tensor})
        rendezvous = threading.Barrier(2)

        def synchronized_load(*args, **kwargs):
            rendezvous.wait(timeout=5)
            return implementation._load_archive(*args, **kwargs)

        with patch.multiple(tensor_layout, _cache=OrderedDict(), _cached_bytes=0,
                            _load_archive=synchronized_load):
            with ThreadPoolExecutor(max_workers=2) as pool:
                first, second = pool.map(st.wire.layout, (self.path, self.path))
            self.assertIs(first, second)
            self.assertIs(st.wire.layout(self.path), first)
            self.assertEqual(len(tensor_layout._cache), 1)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch")
    def test_indexed_tensor_groups_reuse_layout_without_global_cache(self):
        from datashoal import tensor_layout

        tensor = st.wire.TensorData("U8", (1,), b"x")
        st.save(self.path, {"a": tensor, "b": tensor, "c": tensor})
        with patch.object(tensor_layout, "_CACHE_MAX_BYTES", 0):
            index = st.index(self.path)
            with patch.object(tensor_layout, "_load_archive", wraps=tensor_layout._load_archive) as read:
                self.assertEqual([ref.name for ref, _ in index.load(granularity="tensor")], ["a", "b", "c"])
            # The index retains the layout it validated, so loading reads no header.
            read.assert_not_called()

    def test_save_validates_stored_tensors_with_one_header_read_per_shard(self):
        # A layout too large for the shared cache must not be re-parsed once per
        # copied tensor: that makes resharding quadratic in the header size.
        from datashoal import tensor_layout

        tensor = st.wire.TensorData("U8", (1,), b"x")
        other = self.path.with_name("other.safetensors")
        st.save(self.path, {f"w{i}": tensor for i in range(4)})
        st.save(other, {f"v{i}": tensor for i in range(4)})
        with patch.object(tensor_layout, "_CACHE_MAX_BYTES", 0):
            first, second = st.wire.layout(self.path), st.wire.layout(other)
            # Interleave shards so per-tensor revalidation cannot reuse the previous one.
            stored = {}
            for i in range(4):
                stored[f"w{i}"] = first.select(f"w{i}")
                stored[f"v{i}"] = second.select(f"v{i}")
            output = self.path.with_name("copy.safetensors")
            with patch.object(tensor_layout, "_load_archive", wraps=tensor_layout._load_archive) as read:
                st.save(output, stored)
            self.assertEqual(read.call_count, 2)
        with st.load(output) as archive:
            self.assertEqual(sorted(archive.wire.tensors), sorted(stored))
            self.assertEqual(archive.read("v3"), b"x")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch")
    def test_per_tensor_reads_reuse_the_validated_layout(self):
        # safe_open and index references already hold a validated layout; each
        # tensor read must not parse the whole header again when the shared
        # cache cannot retain it.
        import torch

        from datashoal import hf_compat, tensor_layout

        tensor = torch.arange(6, dtype=torch.uint8).reshape(3, 2)
        st.save(self.path, {"a": tensor, "b": tensor, "c": tensor})
        with patch.object(tensor_layout, "_CACHE_MAX_BYTES", 0):
            index = st.index(self.path)
            with hf_compat.safe_open(self.path) as handle:
                with patch.object(tensor_layout, "_load_archive",
                                  side_effect=AssertionError("header parsed again")):
                    for name in ("a", "b", "c"):
                        self.assertTrue(torch.equal(handle.get_tensor(name), tensor))
                        self.assertTrue(torch.equal(handle.get_slice(name)[1:], tensor[1:]))
                        self.assertTrue(torch.equal(index[name].load(), tensor))
                        self.assertTrue(torch.equal(index[name].load(rows=(2, 3)), tensor[2:]))
                    self.assertEqual(len(list(index.load(granularity="tensor"))), 3)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch")
    def test_indexed_load_with_stricter_limits_revalidates_header(self):
        from datashoal.tensor_layout import UnsafeCheckpointError

        st.save(self.path, {"x": st.wire.TensorData("U8", (1,), b"x")})
        index = st.index(self.path)
        # Only a fresh header read can enforce a smaller header budget.
        strict = st.TensorLimits(max_header_bytes=16)
        with self.assertRaises(UnsafeCheckpointError):
            list(index.load(limits=strict))
        with self.assertRaises(UnsafeCheckpointError):
            index["x"].load(limits=strict)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch")
    def test_indexed_meta_tensor_reads_no_payload(self):
        import torch

        tensor = st.wire.TensorData("U8", (2, 2), b"abcd")
        st.save(self.path, {"x": tensor})
        index = st.index(self.path)
        with patch("datashoal.torch_ranges._map_window", side_effect=AssertionError("unexpected mapping")):
            ref, value = next(index.load(device="meta", dtype=torch.float32,
                                         limits=st.TensorLimits(max_materialized_bytes=0)))
        self.assertEqual(ref.name, "x")
        self.assertEqual(value.shape, (2, 2))
        self.assertEqual(value.device.type, "meta")
        self.assertEqual(value.dtype, torch.float32)

    def test_portable_owned_byte_read_uses_one_buffer_when_in_chunk_budget(self):
        # Platforms without the POSIX wire_read entry (Windows) read through the file object.
        st.save(self.path, {"x": st.wire.TensorData("U8", (8,), b"abcdefgh")})
        with st.load(self.path) as archive:
            with (python_oracles(),
                  patch.object(implementation, "_CHUNK", 1),
                  patch.object(archive, "_fill", side_effect=AssertionError("unexpected copy"))):
                self.assertEqual(archive.read("x"), b"abcdefgh")

    def test_raw_layout_selects_byte_aligned_packed_rows(self):
        for dtype, shape, payload, rows, offset, expected in (
            ("F4", (8,), bytes(range(4)), (2, 6), 1, b"\x01\x02"),
            ("F4", (4, 3), bytes(range(6)), (2, 4), 3, b"\x03\x04\x05"),
            ("F6_E2M3", (8,), bytes(range(6)), (4, 8), 3, b"\x03\x04\x05"),
            ("U16", (3, 2), bytes(range(12)), (1, 2), 4, b"\x04\x05\x06\x07"),
            ("F4", (0, 3), b"", (0, 0), 0, b""),
        ):
            with self.subTest(dtype=dtype, shape=shape):
                st.save(self.path, {"x": st.wire.TensorData(dtype, shape, payload)})
                layout = st.wire.layout(self.path)
                part = layout.select("x", rows=rows)
                expected_shape = (rows[1] - rows[0], *shape[1:])
                self.assertEqual(part.wire.shape, expected_shape)
                self.assertEqual(part.wire.begin, layout.wire.tensors["x"].begin + offset)
                self.assertEqual(part.wire.nbytes, len(expected))
                with st.loads(st.dumps({"part": part})) as archive:
                    self.assertEqual(archive.wire.tensors["part"].shape, expected_shape)
                    self.assertEqual(archive.read("part"), expected)

        st.save(self.path, {"x": st.wire.TensorData("F4", (8,), bytes(range(4)))})
        layout = st.wire.layout(self.path)
        self.assertEqual(layout.select("x", rows=(0, 8)).wire, layout.select("x").wire)
        self.assertEqual(layout.select("x", rows=(2, 2)).wire.nbytes, 0)
        for rows in ((1, 6), (2, 7), (1, 1), (1, 3)):
            with self.subTest(rows=rows), self.assertRaisesRegex(ValueError, "byte boundar"):
                layout.select("x", rows=rows)

    def test_raw_wire_scalars_empty_packed_and_streams(self):
        tensors = {
            "α": st.wire.TensorData("U16", (2,), b"\x01\x00\x02\x00"),
            "empty": st.wire.TensorData("C64", (0, 2), b""),
            "scalar": st.wire.TensorData("BOOL", (), b"\x01"),
            "packed": st.wire.TensorData("F6_E2M3", (4,), bytes([1, 2, 3])),
        }
        st.save(self.path, tensors, metadata={"trainer": "Δ"})
        with st.load(self.path) as archive:
            self.assertEqual(archive.wire.metadata, {"trainer": "Δ"})
            self.assertEqual(archive.wire.tensors["empty"].shape, (0, 2))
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
                archive.wire.tensors["new"] = None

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
                with self.assertRaises(ValueError), st.load(self.path):
                    self.fail("accepted invalid header")
        self.path.write_bytes((100_000_001).to_bytes(8, "little"))
        with self.assertRaises(ValueError), st.load(self.path):
            self.fail("accepted excessive header size")

    def test_native_multichunk_and_portable_reads(self):
        data = b"abcde" * 1_750_000
        st.save(self.path, {"w": st.wire.TensorData("U8", (len(data),), data)})
        with st.load(self.path) as archive:
            module = implementation.native()
            if os.name != "nt":
                with patch.object(module, "wire_read", wraps=module.wire_read) as read:
                    self.assertEqual(archive.read("w"), data)
                    read.assert_called_once()
            else:
                self.assertEqual(archive.read("w"), data)
            start, end = archive.chunks("w")
            self.assertEqual(start + end, data)
            with python_oracles():
                self.assertEqual(archive.read("w"), data)
            os.truncate(self.path, self.path.stat().st_size - 1)
            with self.assertRaises((ValueError, OSError)):
                archive.read("w")

    @unittest.skipUnless(hasattr(os, "writev"), "requires vectored writes")
    def test_chunked_save_retries_partial_writes_and_preserves_target_on_failure(self):
        limits = st.TensorLimits(max_chunk_bytes=8)
        tensors = {str(i): st.wire.TensorData("U8", (3,), bytes([i, i + 1, i + 2])) for i in range(20)}
        expected = st.dumps(tensors, limits=limits)
        real_writev = os.writev
        calls = []

        def short_write(fd, parts):
            size = sum(map(len, parts))
            calls.append((size, len(parts)))
            # Cross into a later vector entry when a batch spans small tensors.
            first = len(parts[0])
            count = first if len(parts) == 1 else first + 1
            written = real_writev(fd, [b"".join(parts)[:count]])
            self.assertGreater(written, 0)
            return written

        with patch.object(os, "writev", side_effect=short_write):
            st.save(self.path, tensors, limits=limits, durable=True)
        self.assertEqual(self.path.read_bytes(), expected)
        self.assertTrue(all(size <= limits.max_chunk_bytes for size, _ in calls))
        self.assertTrue(any(parts > 1 for _, parts in calls))
        with patch.object(os, "writev", side_effect=OSError("simulated write failure")):
            with self.assertRaisesRegex(OSError, "simulated write failure"):
                st.save(self.path, tensors, limits=limits)
        self.assertEqual(self.path.read_bytes(), expected)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    @unittest.skipUnless(hasattr(os, "preadv"), "requires vectored reads")
    def test_chunked_readinto_retries_short_positional_reads(self):
        payload = b"abcdefg" * 9
        limits = st.TensorLimits(max_chunk_bytes=8)
        st.save(self.path, {"w": st.wire.TensorData("U8", (len(payload),), payload)}, limits=limits)
        real_preadv = os.preadv
        offsets = []

        def short_read(fd, parts, offset):
            offsets.append(offset)
            self.assertLessEqual(len(parts[0]), limits.max_chunk_bytes)
            return real_preadv(fd, (parts[0][:3],), offset)

        with st.load(self.path, limits=limits) as archive:
            output = bytearray(len(payload))
            with patch.object(os, "preadv", side_effect=short_read):
                self.assertEqual(archive.readinto("w", output), len(payload))
            self.assertEqual(output, payload)
            self.assertEqual(offsets, list(range(archive.wire.tensors["w"].begin, archive.wire.tensors["w"].end, 3)))

    def test_native_bounds(self):
        module = implementation.native()
        if os.name == "nt":
            self.skipTest("POSIX native reader unavailable")
        self.path.write_bytes(b"abc")
        with self.path.open("rb") as file:
            fd = file.fileno()
            for pos, size in [(-1, 0), (0, -1), (1, 3), (3, 1), (sys.maxsize, 1)]:
                with self.assertRaises(ValueError):
                    module.wire_read(fd, pos, size, False)
            with self.assertRaises(ValueError):
                module.wire_read(fd, 0, 3, False, 1, 2)
            with self.assertRaises(ValueError):
                module.wire_read(fd, 0, 3, False, 0)
            self.assertEqual(module.wire_read(fd, 3, 0, True), bytearray())
            self.assertEqual(module.wire_read(fd, 1, 2, False), b"bc")

    @unittest.skipIf(sys.platform == "win32", "Windows cannot replace a file held open by a reader")
    def test_reader_keeps_original_file_and_close_during_read(self):
        st.save(self.path, {"w": st.wire.TensorData("U8", (3,), b"old")})
        entered, finish = threading.Event(), threading.Event()
        with st.load(self.path) as archive, ThreadPoolExecutor(max_workers=1) as workers:
            # New opens get the replacement, existing readers retain the original inode.
            st.save(self.path, {"w": st.wire.TensorData("U8", (3,), b"new")})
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
        with st.load(self.path) as archive:
            self.assertEqual(archive.read("w"), b"new")

    def test_failed_write_preserves_destination(self):
        self.path.write_bytes(b"original")
        for tensors in [
            {"x": st.wire.TensorData("U8", (1,), b"")},
            {"__metadata__": st.wire.TensorData("U8", (), b"o")},
            {"x": st.wire.TensorData("U8", (-1,), b"")},
        ]:
            with self.assertRaises(ValueError):
                st.save(self.path, tensors)
            self.assertEqual(self.path.read_bytes(), b"original")

    def test_limits_are_enforced_before_header_decode_and_payload_allocations(self):
        entries = {str(i): {"dtype": "U8", "shape": [0], "data_offsets": [0, 0]} for i in range(6)}
        cases = [
            (entries, st.TensorLimits(max_tensors=2)),
            ({"t": {"dtype": "U8", "shape": [1] * 8, "data_offsets": [0, 1]}}, st.TensorLimits(max_rank=3)),
            ({"__metadata__": {str(i): "v" for i in range(9)}}, st.TensorLimits(max_metadata_entries=3)),
            (entries, st.TensorLimits(max_header_bytes=12)),
        ]
        for header, limits in cases:
            self.fixture(header)
            for name, codec in backends():
                with self.subTest(limits=limits, backend=name):
                    with (
                        codec,
                        patch.object(
                            json, "JSONDecoder", side_effect=AssertionError("parsed excessive header")
                        ),
                    ):
                        with self.assertRaises(ValueError), st.load(self.path, limits=limits):
                            pass

        # A sparse, multi-gigabyte tensor costs only header space in this test.
        count = 2 << 30
        self.fixture({"large": {"dtype": "U8", "shape": [count], "data_offsets": [0, count]}})
        os.truncate(self.path, self.path.stat().st_size + count)
        with (
            self.assertRaises(ValueError),
            st.load(self.path, limits=st.TensorLimits(max_file_bytes=1024)),
        ):
            pass
        limits = st.TensorLimits(max_materialized_bytes=16, max_chunk_bytes=7)
        with st.load(self.path, limits=limits) as archive:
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
        tensors = {"a": st.wire.TensorData("U8", (80,), bytes(80)), "b": st.wire.TensorData("U8", (80,), bytes(80))}
        for limits in (
            st.TensorLimits(max_header_bytes=16),
            st.TensorLimits(max_tensors=1),
            st.TensorLimits(max_rank=0),
            st.TensorLimits(max_file_bytes=128),
        ):
            with self.assertRaises(ValueError):
                st.save(self.path, tensors, limits=limits)
            self.assertEqual(self.path.read_bytes(), b"keep")
        with self.assertRaises(ValueError):
            st.save(self.path, {}, metadata={"k": "x" * 1000}, limits=st.TensorLimits(max_header_bytes=128))
        st.save(self.path, tensors)
        with st.load(
            self.path, limits=st.TensorLimits(max_materialized_bytes=1, max_chunk_bytes=3)
        ) as archive:
            with patch.object(implementation, "find_spec", return_value=None):
                self.assertFalse(hasattr(archive, "torch"))
                self.assertNotIn("torch", dir(archive))
            target = bytearray(80)
            self.assertEqual(archive.readinto("a", target), 80)
        with st.load(self.path, limits=st.TensorLimits(max_materialized_bytes=80)) as archive:
            self.assertEqual(archive.read("a"), bytes(80))

    def test_save_rejects_unwrapped_raw_buffers_without_importing_torch(self):
        import subprocess

        # A payload that is neither TensorData, a stored range nor a PyTorch
        # tensor is a TypeError whether or not PyTorch is installed. No tensor
        # can exist before torch is imported, so the check must not import it.
        script = """
import sys
from datashoal import SafeTensors as st
for value in (b"abc", bytearray(3), memoryview(b"abc"), [1, 2, 3]):
    for call in (lambda: st.save(sys.argv[1], {"x": value}), lambda: st.dumps({"x": value})):
        try:
            call()
        except TypeError as exc:
            assert "TensorData" in str(exc), exc
        else:
            raise AssertionError(f"accepted {type(value).__name__}")
assert "torch" not in sys.modules, "raw save imported torch"
"""
        result = subprocess.run(
            [sys.executable, "-c", script, str(self.path)],
            env={**os.environ, "PYTHONPATH": str(Path(implementation.__file__).resolve().parents[1])},
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(self.path.exists())

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch adapter requires optional torch install")
    def test_torch_owned_writable_and_noncontiguous(self):
        import torch

        tensors = {
            "matrix": torch.arange(12, dtype=torch.int32).reshape(3, 4).T,
            "bf": torch.tensor(-1.25, dtype=torch.bfloat16),
            "empty": torch.empty(0, 2),
        }
        with self.assertRaises(ValueError):
            st.save(self.path, tensors, limits=st.TensorLimits(max_materialized_bytes=1))
        st.save(self.path, tensors)
        with st.load(self.path) as archive:
            self.assertIn("torch", dir(archive))
            loaded = {key: archive.torch(key) for key in tensors}
            loaded["matrix"][0, 0] = -99
            self.assertEqual(archive.torch("matrix")[0, 0].item(), 0)
        loaded["matrix"][0, 0] = 0
        for key, tensor in tensors.items():
            torch.testing.assert_close(loaded[key], tensor)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch adapter requires optional torch install")
    def test_torch_save_accepts_contiguous_tensors_with_non_unit_strides(self):
        import torch

        # PyTorch reports a tensor of at most one element as contiguous whatever
        # its strides, so contiguous() keeps a stride that a dtype view rejects.
        def tensors():
            return {
                "strided_row": torch.arange(4, dtype=torch.float32)[::2][:1],
                "expanded": torch.tensor(7, dtype=torch.int64).expand(1),
                "deep": torch.arange(30, dtype=torch.float16).as_strided((1, 1, 1), (3, 9, 2), 5),
                "empty": torch.arange(4, dtype=torch.bfloat16)[::2][:0],
                "bytes": torch.arange(4, dtype=torch.uint8)[::2][:1],
            }

        with torch.inference_mode():
            frozen = tensors()
        for case, values in (("tensor", tensors()), ("inference", frozen)):
            self.assertTrue(all(value.is_contiguous() for value in values.values()))
            self.assertEqual(values["strided_row"].stride(), (2,))
            for path in (self.path, None):
                with self.subTest(case=case, path=path):
                    if path is None:
                        context = st.loads(st.dumps(values))
                    else:
                        st.save(path, values)
                        context = st.load(path)
                    with context as archive:
                        for key, tensor in values.items():
                            loaded = archive.torch(key)
                            self.assertEqual(loaded.dtype, tensor.dtype)
                            self.assertEqual(loaded.shape, tensor.shape)
                            self.assertEqual(loaded.tolist(), tensor.tolist())
