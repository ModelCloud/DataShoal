# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

import base64
import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

from datashoal import ArrowIPC, Parquet, SafeTensors as st
from test_parquet import ARROW, ROWS


class LocalStorageTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_relative_loads_bind_the_original_directory(self):
        subdir = self.root / "other"
        subdir.mkdir()
        schema = {"id": "int32"}
        with chdir(self.root):
            Parquet.save("train.parquet", [{"id": 1}], schema=schema)
            Path("train.arrow").write_bytes(base64.b64decode(ARROW))
            st.save("source.st", {"x": st.wire.TensorData("U8", (1,), b"x")})
            parquet = Parquet.load("train.parquet")
            buffers = Parquet.load_buffers("train.parquet", "id")
            arrow = ArrowIPC.load("train.arrow")
            archive = st.load("source.st")
            selection = st.wire.layout("source.st").select("x")
        with chdir(subdir):
            self.assertEqual(parquet.collect(), [{"id": 1}])
            self.assertEqual([row for page in buffers for row in page], [1])
            self.assertEqual(arrow.collect(), ROWS)
            with archive as handle:
                self.assertEqual(handle.read("x"), b"x")
            with st.loads(st.dumps({"x": selection})) as handle:
                self.assertEqual(handle.read("x"), b"x")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
    def test_index_binds_relative_shard_paths(self):
        subdir = self.root / "other"
        subdir.mkdir()
        with chdir(self.root):
            st.save("source.st", {"x": st.wire.TensorData("U8", (1,), bytes([42]))})
            index = st.index("source.st")
        with chdir(subdir):
            self.assertEqual(index["x"].load().tolist(), [42])

    @unittest.skipUnless(hasattr(os, "pread"), "requires positional byte reads")
    def test_short_pread_retries_against_the_same_open_shard(self):
        path = self.root / "source.st"
        st.save(path, {"x": st.wire.TensorData("U8", (4,), b"abcd")})
        pread = os.pread

        def short_read(fd, count, offset):
            return pread(fd, min(count, 2), offset)

        with st.load(path) as handle, patch.object(os, "pread", side_effect=short_read) as read:
            self.assertEqual(handle.read("x"), b"abcd")
            read.assert_called()

    @unittest.skipUnless(hasattr(os, "mkfifo"), "requires POSIX FIFO")
    def test_binary_readers_reject_a_fifo_without_waiting_for_a_writer(self):
        path = self.root / "source"
        os.mkfifo(path)
        script = """
import sys
from datashoal import ArrowIPC, Parquet

for reader in (Parquet, ArrowIPC):
    try:
        reader.load(sys.argv[1]).take(1)
    except ValueError as exc:
        assert "regular" in str(exc), exc
    else:
        raise AssertionError("FIFO was accepted")
"""
        subprocess.run([sys.executable, "-c", script, str(path)], check=True, timeout=5)

    def test_atomic_parquet_save_does_not_follow_chdir(self):
        subdir = self.root / "other"
        subdir.mkdir()
        schema = {"id": "int32"}
        Parquet.save(subdir / "output.parquet", [{"id": 2}], schema=schema)

        def rows():
            yield {"id": 41}
            os.chdir(subdir)
            yield {"id": 42}

        with chdir(self.root):
            Parquet.save("output.parquet", rows(), schema=schema, row_group_size=1)

        self.assertEqual(Parquet.load(self.root / "output.parquet").collect(), [{"id": 41}, {"id": 42}])
        self.assertEqual(Parquet.load(subdir / "output.parquet").collect(), [{"id": 2}])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
    def test_meta_tensor_does_not_read_or_charge_payload(self):
        import torch

        path = self.root / "source.st"
        st.save(path, {"x": st.wire.TensorData("F32", (4, 4), bytes(64))})
        with st.load(path, limits=st.TensorLimits(max_materialized_bytes=1)) as handle:
            with patch.object(handle, "_bytes", side_effect=AssertionError("unexpected payload read")):
                value = handle.torch("x", device="meta")
            self.assertEqual((value.device.type, value.dtype, value.shape), ("meta", torch.float32, (4, 4)))
            with self.assertRaisesRegex(ValueError, "max_materialized_bytes"):
                handle.torch("x")
        with self.assertRaisesRegex(ValueError, "Closed SafeTensors archive"):
            handle.torch("x", device="meta")
