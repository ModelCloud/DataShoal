# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

import json
import tempfile
from copy import deepcopy
import unittest
from pathlib import Path
from unittest.mock import patch

from datashoal import hf_compat


class CompatTests(unittest.TestCase):
    def test_index_only_selections_share_storage_and_detach_public_rows(self):
        source = hf_compat.Dataset.from_list([{"ids": [1, 2]}, {"ids": [3]}])
        selection = source.select([0, 0, 1])
        self.assertIs(selection._rows[0], source._rows[0])
        self.assertIs(selection._rows[1], source._rows[0])
        selection[0]["ids"].append(9)
        self.assertEqual(selection["ids"], [[1, 2], [1, 2], [3]])
        filtered = source.filter(lambda row: row["ids"].pop(0) == 1)
        self.assertEqual(filtered["ids"], [[1, 2]])
        self.assertIs(filtered._rows[0], source._rows[0])
        self.assertEqual(source["ids"], [[1, 2], [3]])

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

    def test_map_removes_columns_from_a_returned_input_row(self):
        # HF callbacks often update the input row or batch in place and return it.
        def update_row(row):
            row["n"] = len(row["text"])
            return row

        def update_batch(batch):
            batch["n"] = [len(text) for text in batch["text"]]
            return batch

        source = [{"text": "ab", "id": 1}, {"text": "c", "id": 2}]
        expected = [{"id": 1, "n": 2}, {"id": 2, "n": 1}]
        for batched, callback in ((False, update_row), (True, update_batch)):
            with self.subTest(batched=batched, streaming=False):
                mapped = hf_compat.Dataset.from_list(source).map(callback, batched=batched, remove_columns="text")
                self.assertEqual(mapped.column_names, ["id", "n"])
                self.assertEqual(list(mapped), expected)
            with self.subTest(batched=batched, streaming=True):
                stream = hf_compat.IterableDataset(lambda: iter([dict(row) for row in source]))
                mapped = stream.map(callback, batched=batched, remove_columns=["text"])
                self.assertEqual(list(mapped), expected)
        # A new output mapping may still deliberately restore a removed column.
        restored = hf_compat.Dataset.from_list(source).map(lambda row: {"text": "x"}, remove_columns="text")
        self.assertEqual(restored["text"], ["x", "x"])

    def test_materialized_map_rejects_unknown_removed_columns_before_callback(self):
        def unexpected(_):
            self.fail("map called the callback before validating remove_columns")

        for values in ([], ["hello"]):
            dataset = hf_compat.Dataset.from_dict({"text": values})
            for batched in (False, True):
                with self.subTest(values=values, batched=batched):
                    with self.assertRaisesRegex(ValueError, "unknown_text"):
                        dataset.map(unexpected, batched=batched, remove_columns="unknown_text")

    def test_materialized_map_preserves_known_columns_on_empty_dataset(self):
        ds = hf_compat.Dataset.from_dict({"x": [], "text": []})

        def unexpected(_):
            self.fail("map called the callback for an empty dataset")

        for batched in (False, True):
            with self.subTest(batched=batched):
                self.assertEqual(ds.map(unexpected, batched=batched)[:], {"x": [], "text": []})
                mapped = ds.map(unexpected, batched=batched, remove_columns="x")
                self.assertEqual(mapped.column_names, ["text"])
                self.assertEqual(mapped["text"], [])

    def test_materialized_map_accepts_side_effect_only_callbacks(self):
        ds = hf_compat.Dataset.from_dict({"x": [[1], [2]], "text": ["a", "b"]})
        for batched in (False, True):
            with self.subTest(batched=batched):
                seen = []

                def inspect(row, *, suffix):
                    value = row["x"][0] if batched else row["x"]
                    seen.append(str(value[0]) + suffix)
                    value.append(999)

                mapped = ds.map(inspect, batched=batched, batch_size=1,
                                remove_columns="text", fn_kwargs={"suffix": "!"})
                self.assertEqual(seen, ["1!", "2!"])
                self.assertEqual(mapped[:], {"x": [[1], [2]], "text": ["a", "b"]})

    def test_empty_map_batches_keep_the_declared_output_columns(self):
        source = hf_compat.Dataset.from_dict({"id": [1, 2]})
        unchanged = source.map(lambda batch: {"id": []}, batched=True)
        self.assertEqual(unchanged["id"], [])
        renamed = source.map(lambda batch: {"label": []}, batched=True, remove_columns="id")
        self.assertEqual(renamed.column_names, ["label"])
        self.assertEqual(renamed["label"], [])

    def test_materialized_map_rejects_mixed_return_modes(self):
        source = hf_compat.Dataset.from_dict({"id": [1, 2]})
        for batched in (False, True):
            for empty_id in (1, 2):
                def mixed(row):
                    first = row["id"][0] if batched else row["id"]
                    if first == empty_id:
                        return None
                    return {"label": [9] if batched else 9}

                with self.subTest(batched=batched, empty_id=empty_id):
                    with self.assertRaisesRegex(TypeError, "mapping or None consistently"):
                        source.map(mixed, batched=batched, batch_size=1)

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

    def test_materialized_load_keeps_decoded_rows_without_copying_them(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "data.jsonl"
            p.write_text("".join(json.dumps({"x": i, "nested": {"ids": [i]}}) + "\n" for i in range(4)))
            custom = Path(folder) / "data.custom"
            custom.touch()
            retained = [{"x": 0, "nested": {"ids": [0]}}, {"x": 1, "nested": {"ids": [1]}}]
            copies = []

            def counted(value, *args):
                copies.append(value)
                return deepcopy(value, *args)

            def reader(_):
                yield from retained

            with patch("datashoal.hf_compat.deepcopy", counted):
                splits = {"train": [0, 1, 2, 3], "train[:2]": [0, 1], "train[1:3]": [1, 2],
                          "train[-2:]": [2, 3], "train[:50%]": [0, 1]}
                for split, expected in splits.items():
                    with self.subTest(split=split):
                        copies.clear()
                        ds = hf_compat.load_dataset("json", data_files=p, split=split)
                        # Rows a built-in reader just decoded have no other owner.
                        self.assertEqual(copies, [])
                        self.assertEqual(ds["x"], expected)
                        ds[0]["nested"]["ids"].append(9)
                        self.assertEqual(ds[0]["nested"], {"ids": [expected[0]]})
                for split in ("train", "train[:1]", "train[-1:]"):
                    with self.subTest(custom=split):
                        ds = hf_compat.load_dataset(folder, data_files=custom, split=split,
                                                    readers={".custom": reader})
                        first = ds[0]["x"]
                        # Rows a custom reader keeps are still detached from it.
                        retained[first]["nested"]["ids"].append(7)
                        self.assertEqual(ds[0]["nested"], {"ids": [first]})
                        retained[first]["nested"]["ids"].pop()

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

    def test_datasets_offline_disables_hub_requests_for_load_dataset(self):
        # datasets reads HF_DATASETS_OFFLINE before HF_HUB_OFFLINE; a true value keeps
        # load_dataset on the cache even when the call permits downloads.
        from test_hub import COMMIT, Response
        import os
        from datashoal import hub

        with tempfile.TemporaryDirectory() as folder:
            for value in ("1", "on", "YES", "true"):
                environment = {"HF_HOME": folder, "HF_DATASETS_OFFLINE": value}
                with self.subTest(value=value), patch.dict(os.environ, environment, clear=True), \
                        patch.object(hub._OPENER, "open", side_effect=AssertionError("unexpected network")):
                    for arguments in ({"split": "train"}, {}, {"data_files": "data/train.csv", "split": "train"}):
                        with self.assertRaises(FileNotFoundError):
                            hf_compat.load_dataset("demo/fish", local_only=False, **arguments)
            # The cached replay still works offline, and false values leave downloads permitted.
            splits = {"splits": [{"dataset": "demo/fish", "config": "small", "split": "test"}]}
            rows = {"rows": [{"row_idx": 0, "row": {"x": 1}}], "num_rows_total": 1}
            replies = [Response(json.dumps(value).encode()) for value in (splits, rows)]
            with patch.dict(os.environ, {"HF_HOME": folder, "HF_DATASETS_OFFLINE": "0"}, clear=True), \
                    patch("datashoal.hub._open", side_effect=replies):
                online = hf_compat.load_dataset("demo/fish", "small", revision=COMMIT, local_only=False)
            with patch.dict(os.environ, {"HF_HOME": folder, "HF_DATASETS_OFFLINE": "1"}, clear=True), \
                    patch("datashoal.hub._open", side_effect=AssertionError("unexpected network")):
                offline = hf_compat.load_dataset("demo/fish", "small", revision=COMMIT, local_only=False)
            self.assertEqual(offline["test"][:], online["test"][:])
            # HF_DATASETS_OFFLINE affects datasets only, not huggingface_hub file downloads.
            with patch.dict(os.environ, {"HF_HOME": folder, "HF_DATASETS_OFFLINE": "1"}, clear=True):
                self.assertFalse(hub._offline(False))
