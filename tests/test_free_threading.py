# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

import hashlib
import io
import json
import os
import subprocess
import sysconfig
import tempfile
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event
from unittest.mock import patch

from datashoal import Dataset, hf_compat, load


class FreeThreadingTests(unittest.TestCase):
    def test_shared_cursor(self):
        started, release = Event(), Event()

        def rows():
            started.set()
            if not release.wait(10):
                raise TimeoutError("test worker did not release source")
            yield from ({"i": i} for i in range(40))

        for cursor in (iter(Dataset(rows)), Dataset(rows).batches(2)):
            started.clear()
            release.clear()
            with ThreadPoolExecutor(4) as pool:
                first = pool.submit(next, cursor)
                self.assertTrue(started.wait(10))
                followers = [pool.submit(list, cursor) for _ in range(3)]
                release.set()
                items = [first.result()] + [item for f in followers for item in f.result()]
            if isinstance(items[0], list):
                self.assertTrue(all(len(batch) == 2 for batch in items))
                items = [row for batch in items for row in batch]
            self.assertEqual(sorted(row["i"] for row in items), list(range(40)))

    def test_independent_passes_can_run_callbacks_in_parallel(self):
        gate = Barrier(4, timeout=10)
        def transform(row):
            gate.wait()
            return row

        with tempfile.TemporaryDirectory() as folder:
            shard = Path(folder) / "data.txt"
            shard.write_text("a\nb\nc\n")
            data = load(shard, type="dataset").map(transform)
            with ThreadPoolExecutor(4) as pool:
                samples = list(pool.map(lambda _: data.sample(2, seed=12), range(4)))
        self.assertTrue(all(sample == samples[0] for sample in samples))

    def test_materialized_rows_own_their_nested_values(self):
        original = [{"input_ids": [1, 2]}]
        ds = hf_compat.Dataset.from_list(original)
        original[0]["input_ids"].clear()
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(lambda _: ds[0]["input_ids"].append(3), range(32)))
        self.assertEqual(ds["input_ids"], [[1, 2]])

    def test_callbacks_can_edit_source_split_mapping(self):
        ds = hf_compat.Dataset.from_list([{"x": 1}])
        splits = hf_compat.DatasetDict(a=ds, b=ds)
        def visit(row):
            splits.pop("b", None)
            return row
        self.assertEqual(list(splits.map(visit)), ["a", "b"])

    def test_racing_downloads_publish_one_valid_snapshot(self):
        workers = 6
        gate = Barrier(workers, timeout=10)
        data = b"calibration\n"
        digest = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        commit = "a" * 40
        info = {"sha": commit, "siblings": [{"rfilename": "text.txt", "size": len(data), "blobId": digest}]}

        def open_response(url, token):
            if "/api/" in url:
                return io.BytesIO(json.dumps(info).encode())
            return io.BytesIO(data)

        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {"HF_HOME": folder}, clear=True):
            def fetch(_):
                gate.wait()
                return Path(hf_compat.hf_hub_download("demo/fish", "text.txt", repo_type="dataset", local_files_only=False))

            with patch("datashoal.hub._open", open_response), ThreadPoolExecutor(workers) as pool:
                paths = list(pool.map(fetch, range(workers)))
            cached = Path(hf_compat.hf_hub_download("demo/fish", "text.txt", repo_type="dataset"))
            self.assertEqual(paths, [cached] * workers)
            self.assertEqual(cached.read_bytes(), data)
            root = Path(folder) / "hub/datasets--demo--fish"
            self.assertEqual([p.name for p in (root / "blobs").iterdir()], [digest])
            self.assertEqual((root / "refs/main").read_text(), commit)


    @unittest.skipUnless(sys.version_info >= (3, 14), "stdlib zstd requires Python 3.14")
    def test_concurrent_zstd_reads(self):
        from compression import zstd

        with tempfile.TemporaryDirectory() as folder:
            shard = Path(folder) / "tokens.jsonl.zst"
            shard.write_bytes(zstd.compress(b'{"input_ids":[1,2]}\n' * 8))
            ds = load(shard, type="dataset")
            with ThreadPoolExecutor(4) as pool:
                for rows in pool.map(lambda _: list(ds), range(12)):
                    self.assertEqual(rows, [{"input_ids": [1, 2]}] * 8)

    @unittest.skipUnless(sysconfig.get_config_var("Py_GIL_DISABLED"), "requires free-threaded CPython")
    def test_default_interpreter_keeps_the_gil_disabled(self):
        # The free-threaded suites run with -X gil=0, which keeps the GIL off even
        # when an extension does not declare Py_mod_gil. A default free-threaded
        # interpreter instead re-enables the GIL for the whole process, so check
        # DataShoal, its native extension and its dependencies the way users run them.
        import datashoal

        torch_modules = {"datashoal._compat_safetensors", "datashoal._torch_tensors", "datashoal.torch_ranges"}
        script = (
            "import importlib, importlib.util, pkgutil, sys\n"
            "import datashoal\n"
            "from datashoal._jit import native\n"
            "assert native() is not None\n"
            "torch = importlib.util.find_spec('torch') is not None\n"
            "for info in pkgutil.iter_modules(datashoal.__path__, 'datashoal.'):\n"
            f"    if torch or info.name not in {torch_modules!r}:\n"
            "        importlib.import_module(info.name)\n"
            "print(sys._is_gil_enabled())\n"
        )
        env = {key: value for key, value in os.environ.items() if key != "PYTHON_GIL"}
        env["PYTHONPATH"] = str(Path(datashoal.__file__).resolve().parents[1])
        result = subprocess.run(
            [sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=300
        )
        self.assertEqual(result.returncode, 0, result.stderr[-3000:])
        self.assertEqual(result.stdout.strip().splitlines()[-1], "False", result.stderr[-3000:])

    def test_streaming_transform_captures_options_at_construction(self):
        ds = hf_compat.IterableDataset(lambda: [{"x": 1, "label": 2}])
        columns = ["label"]
        options = {"n": 3}
        mapped = ds.map(lambda row, n: {"x": row["x"] * n}, remove_columns=columns, fn_kwargs=options)
        columns.clear()
        options.clear()
        self.assertEqual(list(mapped), [{"x": 3}])
