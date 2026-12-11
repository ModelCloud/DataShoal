# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

import gzip
import json
import random
import tempfile
import unittest
from pathlib import Path

from datashoal import Dataset, Parquet, hf_compat, load


class DatasetTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_ordered_shards_and_independent_passes(self):
        first = self.root / "tokens.jsonl.gz"
        second = self.root / "chat.jsonl"
        rows = [
            {"input_ids": [7, 5], "attention_mask": [1, 1]},
            {"messages": [{"role": "user", "content": "🐋"}]},
        ]
        with gzip.open(first, "wt", encoding="utf-8") as stream:
            stream.write(json.dumps(rows[0]) + "\n")
        second.write_text("\n" + json.dumps(rows[1], ensure_ascii=False), encoding="utf-8")
        dataset = load([first, second], type="dataset")
        self.assertEqual(dataset.take(1), rows[:1])
        self.assertEqual(list(dataset), rows)
        self.assertEqual(list(dataset), rows)

    def test_text_preserves_empty_lines_and_spaces(self):
        for path, opener in [(self.root / "a.txt", open), (self.root / "a.txt.gz", gzip.open)]:
            with opener(path, "wb") as stream:
                stream.write(b"  first  \r\n\r\nlast")
            self.assertEqual(list(load(path, type="dataset")), [{"text": "  first  "}, {"text": ""}, {"text": "last"}])

    def test_partial_read_avoids_later_errors(self):
        path = self.root / "bad.jsonl"
        path.write_text('{"text":"valid"}\n\n{broken\n', encoding="utf-8")
        dataset = load(path, type="dataset")
        self.assertEqual(dataset.take(1), [{"text": "valid"}])
        with self.assertRaisesRegex(ValueError, r"bad\.jsonl:3:"):
            list(dataset)
        path.write_text('["not a row"]', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "expected a JSON object"):
            list(dataset)

    def test_sampling(self):
        dataset = Dataset(lambda: ({"id": i} for i in range(100)))
        global_state = random.getstate()
        result = dataset.sample(7, seed=42)
        self.assertEqual(result, dataset.sample(7, seed=42))
        self.assertEqual(random.getstate(), global_state)
        self.assertEqual(len({row["id"] for row in result}), 7)
        self.assertNotEqual(result, dataset.sample(7, seed=123))
        self.assertCountEqual(dataset.sample(101, seed=42), dataset)
        # A zero-size sample never opens the missing shard.
        self.assertEqual(load([self.root / "missing.txt"], type="dataset").sample(0, seed=42), [])

    def test_zero_row_prefix_does_not_open_source(self):
        def unexpected():
            self.fail("zero-row prefix opened the source")

        self.assertEqual(Dataset(unexpected).take(0), [])
        self.assertEqual(list(hf_compat.IterableDataset(unexpected).take(0)), [])
        invalid = self.root / "shard.parquet"
        invalid.write_bytes(b"not parquet")
        self.assertEqual(Parquet.load(invalid).take(0), [])

    def test_derived_cursors_close_the_owned_source(self):
        class Rows:
            def __init__(self):
                self.rows = iter([{"id": 1}, {"id": 2}])
                self.closed = False

            def __iter__(self):
                return self

            def __next__(self):
                return next(self.rows)

            def close(self):
                self.closed = True

        for constructor in (Dataset, hf_compat.IterableDataset):
            for transform in (lambda ds: ds.map(lambda row: row), lambda ds: ds.filter(bool)):
                source = Rows()
                cursor = iter(transform(constructor(lambda: source)))
                self.assertEqual(next(cursor), {"id": 1})
                cursor.close()
                self.assertTrue(source.closed)
        source = Rows()
        batches = Dataset(lambda: source).batches(1)
        self.assertEqual(next(batches), [{"id": 1}])
        batches.close()
        self.assertTrue(source.closed)
        source = Rows()
        rows = iter(hf_compat.IterableDataset(lambda: source).take(1))
        self.assertEqual(next(rows), {"id": 1})
        rows.close()
        self.assertTrue(source.closed)

    def test_complete_reads_close_owned_iterators_on_success_and_failure(self):
        class Rows:
            def __init__(self, error):
                self.error = error
                self.index = 0
                self.closed = False

            def __iter__(self):
                return self

            def __next__(self):
                self.index += 1
                if self.index == 1:
                    return {"id": 1}
                if self.error:
                    raise ValueError("source failed")
                raise StopIteration

            def close(self):
                self.closed = True

        for operation in (lambda ds: ds.collect(), lambda ds: ds.sample(1, seed=1)):
            source = Rows(error=False)
            self.assertEqual(operation(Dataset(lambda: source)), [{"id": 1}])
            self.assertTrue(source.closed)
            source = Rows(error=True)
            with self.assertRaisesRegex(ValueError, "source failed"):
                operation(Dataset(lambda: source))
            self.assertTrue(source.closed)

    def test_transforms_and_partial_batches(self):
        ds = Dataset(lambda: ({"id": i} for i in range(6)))
        texts = ds.filter(lambda row: row["id"] % 2 == 0).map(lambda row: {"text": str(row["id"])})
        self.assertEqual(list(texts.batches(2)), [[{"text": "0"}, {"text": "2"}], [{"text": "4"}]])
        self.assertEqual(texts.take(1), [{"text": "0"}])

    def test_empty_and_invalid_inputs(self):
        ds = Dataset(lambda: ())
        self.assertEqual(ds.sample(2, seed=1), [])
        self.assertEqual(list(ds.batches(2)), [])
        for action in (lambda: ds.take(-1), lambda: ds.sample(-1, seed=0), lambda: list(ds.batches(0)),
                       lambda: load([], type="dataset"), lambda: load(["rows.zip"], type="dataset")):
            with self.assertRaises(ValueError):
                action()
