# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from datashoal import hf_compat


class CompatTests(unittest.TestCase):
    def test_selection_and_indexing(self):
        ds = hf_compat.Dataset.from_dict({"x": [0, 1, 2], "text": ["a", "b", "c"]})
        self.assertEqual(ds.select([2, 1, 2])["x"], [2, 1, 2])
        self.assertEqual(ds[1:], {"x": [1, 2], "text": ["b", "c"]})
        self.assertEqual(ds.filter(lambda row: row["x"] > 1)[0], ds[2])
        self.assertEqual(ds.shuffle(seed=42)[:], ds.shuffle(seed=42)[:])
        self.assertEqual(ds.select([]).column_names, ["x", "text"])
        with self.assertRaises(ValueError):
            hf_compat.Dataset.from_dict({"x": [1], "y": []})

    def test_row_and_batched_map(self):
        ds = hf_compat.Dataset.from_list([{"x": 1}, {"x": 2}])
        self.assertEqual(ds.map(lambda row: {"y": -row["x"]})[0], {"x": 1, "y": -1})
        result = ds.map(lambda batch, n: {"sum": [sum(batch["x"]) * n]}, batched=True,
                        batch_size=len(ds), remove_columns=ds.column_names, fn_kwargs={"n": 2},
                        keep_in_memory=True, load_from_cache_file=False, num_proc=1)
        self.assertEqual(result[:], {"sum": [6]})
        with self.assertRaisesRegex(ValueError, "equal lengths"):
            ds.map(lambda batch: {"mismatch": [1]}, batched=True)

    def test_streaming_and_materialized_local_splits(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "data.jsonl"
            p.write_text('{"x":1}\n{"x":2}\n', encoding="utf-8")
            splits = hf_compat.load_dataset("json", data_files={"train": p, "test": [p]})
            self.assertIsInstance(splits, hf_compat.DatasetDict)
            self.assertEqual(splits.map(lambda row: {"y": 3})["test"][1], {"x": 2, "y": 3})
            ds = hf_compat.load_dataset("json", data_files=p, split="train", streaming=True)
            mapped = ds.filter(lambda row: True).map(lambda b: {"y": b["x"]}, batched=True).take(1)
            self.assertIsInstance(mapped, hf_compat.IterableDataset)
            self.assertEqual(list(mapped), [{"x": 1, "y": 1}])
            self.assertEqual(list(mapped), [{"x": 1, "y": 1}])

    def test_hub_split_discovery_and_offline_replay(self):
        from test_hub import COMMIT, Response
        import os
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {"HF_HOME": folder}, clear=True):
            splits = {"splits": [{"dataset": "demo/fish", "config": "small", "split": "test"}]}
            rows = {"rows": [{"row_idx": 0, "row": {"x": 1}}], "num_rows_total": 1}
            replies = [Response(json.dumps(value).encode()) for value in (splits, rows)]
            with patch("datashoal.hub._open", side_effect=replies):
                ds = hf_compat.load_dataset("demo/fish", "small", revision=COMMIT, local_only=False)
            offline = hf_compat.load_dataset("demo/fish", "small", revision=COMMIT, local_only=True)
            self.assertEqual(ds["test"][:], offline["test"][:])
