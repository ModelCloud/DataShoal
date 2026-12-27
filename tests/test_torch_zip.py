# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

import io
import os
import subprocess
import sys
import tempfile
import unittest
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from struct import pack
from threading import Barrier

from datashoal import SafeTensors as st


def zip_state_dict(data, *, offset=0, size=None, stride=1, count=None, metadata=None):
    count = len(data) if count is None else count
    size = count if size is None else size

    def string(value):
        raw = value.encode("ascii")
        return b"X" + pack("<I", len(raw)) + raw

    def number(value):
        return b"J" + pack("<i", value)

    if metadata is None:
        metadata = (
            b"\x80\x02}" + string("x") + b"ctorch._utils\n_rebuild_tensor_v2\n(("
            + string("storage") + b"ctorch\nByteStorage\n" + string("0") + string("cpu") + number(count)
            + b"tQ" + number(offset) + number(size) + b"\x85" + number(stride) + b"\x85"
            + b"\x89ccollections\nOrderedDict\n)RtRs."
        )
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w") as archive:
        archive.writestr("archive/data.pkl", metadata)
        archive.writestr("archive/byteorder", "little")
        archive.writestr("archive/data/0", data)
    return output.getvalue()


class TorchZipConversionTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.src = self.root / "pytorch_model.bin"
        self.dst = self.root / "model.safetensors"

    def test_copy_sliced_tensor_with_bounded_reads(self):
        self.src.write_bytes(zip_state_dict(b"abcdefgh", offset=2, size=5))
        limits = st.TensorLimits(max_chunk_bytes=2, max_materialized_bytes=1)
        self.assertEqual(st.convert_pytorch_zip(self.src, self.dst, limits=limits, expected_keys={"x"}), {"x": 5})
        with st.load(self.dst) as archive:
            self.assertEqual(archive.wire.tensors["x"].shape, (5,))
            self.assertEqual(archive.wire.tensors["x"].dtype, "U8")
            self.assertEqual(archive.read("x"), b"cdefg")
            self.assertEqual(archive.wire.metadata, {"format": "pt"})

    def test_rejected_archive_keeps_previous_destination(self):
        data = zip_state_dict(b"abc")
        corrupted = data.replace(b"abc", b"abz", 1)
        for label, payload, options in (
            ("uncaught keys", data, {"expected_keys": {"different"}}),
            ("non-zip pickle", b"\x80\x02}.", {}),
            ("truncated storage", zip_state_dict(b"abc", count=4), {}),
            ("out-of-bounds tensor", zip_state_dict(b"abc", offset=1), {}),
            ("noncontiguous view", zip_state_dict(b"abc", size=2, stride=2), {}),
            ("metadata only", zip_state_dict(b"abc", metadata=b"\x80\x02}."), {}),
            ("unrecognized symbol", zip_state_dict(b"abc", metadata=b"\x80\x02cexample\nunknown\n)R."), {}),
            ("bad CRC", corrupted, {}),
            ("restricted metadata", data, {"limits": st.TensorLimits(max_header_bytes=100)}),
            ("restricted files", data, {"limits": st.TensorLimits(max_file_bytes=3)}),
        ):
            with self.subTest(case=label):
                self.src.write_bytes(payload)
                self.dst.write_bytes(b"keep")
                with self.assertRaises(ValueError):
                    st.convert_pytorch_zip(self.src, self.dst, **options)
                self.assertEqual(self.dst.read_bytes(), b"keep")
                self.assertEqual(sorted(self.root.iterdir()), [self.dst, self.src])

    def test_conversion_never_imports_torch(self):
        self.src.write_bytes(zip_state_dict(b"abcd"))
        code = """
import sys
class BlockTorch:
    def find_spec(self, fullname, *_):
        if fullname == "torch" or fullname.startswith("torch."):
            raise AssertionError("imported torch")
sys.meta_path.insert(0, BlockTorch())
from datashoal import SafeTensors
assert SafeTensors.convert_pytorch_zip(*sys.argv[1:]) == {"x": 4}
"""
        subprocess.run([sys.executable, "-c", code, self.src, self.dst], check=True, timeout=30)

    def test_two_conversions_publish_one_complete_archive(self):
        other = self.root / "other.bin"
        data = [b"a" * 16384, b"b" * 2048]
        self.src.write_bytes(zip_state_dict(data[0]))
        other.write_bytes(zip_state_dict(data[1]))
        ready = Barrier(2, timeout=10)

        def convert(path):
            ready.wait()
            return st.convert_pytorch_zip(path, self.dst)["x"]

        with ThreadPoolExecutor(2) as pool:
            self.assertEqual(list(pool.map(convert, [self.src, other])), list(map(len, data)))
        with st.load(self.dst) as archive:
            self.assertIn(archive.read("x"), data)
        self.assertEqual(set(self.root.iterdir()), {self.src, other, self.dst})

    def test_torch_state_dict_with_versions_aliases_and_empty_tensor(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch interoperability test")
        layer = torch.nn.Linear(4, 2)
        state = layer.state_dict()
        state["tied"] = state["weight"]
        state["empty"] = torch.empty((3, 0, 2), dtype=torch.int16)
        state["scalar"] = torch.tensor(True)
        state["low_precision"] = torch.tensor([1, 2], dtype=torch.bfloat16)
        for protocol in (2, 4, 5):
            with self.subTest(protocol=protocol):
                torch.save(state, self.src, pickle_protocol=protocol)
                report = st.convert_pytorch_zip(self.src, self.dst)
                with st.load(self.dst) as archive:
                    self.assertEqual(report.keys(), state.keys())
                    for name, expected in state.items():
                        self.assertTrue(torch.equal(archive.torch(name), expected), name)

    @unittest.skipUnless(hasattr(os, "mkfifo"), "POSIX non-regular input")
    def test_fifo_is_refused_without_opening_it_as_a_stream(self):
        os.mkfifo(self.src)
        with self.assertRaisesRegex(ValueError, "regular"):
            st.convert_pytorch_zip(self.src, self.dst)
        self.assertFalse(self.dst.exists())
