import csv
import gzip
import json
import random
from collections.abc import Callable, Iterable, Iterator
from itertools import islice
from pathlib import Path
from threading import RLock
from typing import Any

Row = dict[str, Any]


class _Cursor(Iterator):
    """Serialize advances on this pass, even when the source releases the GIL."""

    def __init__(self, rows):
        self._iterator = iter(rows)
        self._lock = RLock()

    def __next__(self):
        with self._lock:
            return next(self._iterator)

    def close(self):
        with self._lock:
            close = getattr(self._iterator, "close", None)
            if close is not None:
                close()
            self._iterator = iter(())


class Dataset:
    """A repeatable row stream. The factory opens a fresh iterable for each pass."""

    def __init__(self, rows: Callable[[], Iterable[Row]]):
        self._rows = rows

    def __iter__(self) -> Iterator[Row]:
        return _Cursor(self._rows())

    def map(self, transform: Callable[[Row], Row]) -> "Dataset":
        """Apply a row transform lazily."""
        return Dataset(lambda: map(transform, self))

    def filter(self, predicate: Callable[[Row], bool]) -> "Dataset":
        """Keep matching rows in source order."""
        return Dataset(lambda: filter(predicate, self))

    def take(self, count: int) -> list[Row]:
        """Read up to count rows from the start of the stream."""
        if count < 0:
            raise ValueError("count must be nonnegative")
        return list(islice(self, count))

    def sample(self, count: int, *, seed: int) -> list[Row]:
        """Uniform sample without replacement in shuffled order, using O(count) rows."""
        if count < 0:
            raise ValueError("count must be nonnegative")
        if count == 0:
            return []
        rng = random.Random(seed)
        rows = iter(self)
        reservoir = list(islice(rows, count))
        for index, row in enumerate(rows, start=count):
            slot = rng.randrange(index + 1)
            if slot < count:
                reservoir[slot] = row
        rng.shuffle(reservoir)
        return reservoir

    def batches(self, size: int) -> Iterator[list[Row]]:
        """Yield consecutive batches, including the last partial batch."""
        if size < 1:
            raise ValueError("size must be positive")
        def groups():
            rows = iter(self)
            while batch := list(islice(rows, size)):
                yield batch

        return _Cursor(groups())


def _read_shard(path: Path, kind: str) -> Iterator[Row]:
    opener = open
    if path.suffix.lower() == ".gz":
        opener = gzip.open
    elif path.suffix.lower() == ".zst":
        try:
            from compression import zstd
        except ImportError as exc:
            raise RuntimeError("Reading .zst shards requires Python 3.14+ with compression.zstd") from exc
        opener = zstd.open
    with opener(path, "rt", encoding="utf-8", newline="" if kind == ".csv" else None) as stream:
        if kind == ".csv":
            reader = csv.DictReader(stream)
            fields = reader.fieldnames
            if fields is None:
                return
            if len(set(fields)) != len(fields) or "" in fields:
                raise ValueError(f"{path}: expected distinct nonempty CSV headers")
            for row in reader:
                if None in row or None in row.values():
                    raise ValueError(f"{path}:{reader.line_num}: incorrect CSV field count")
                yield row
            return
        for number, line in enumerate(stream, 1):
            if kind == ".txt":
                yield {"text": line.removesuffix("\n")}
                continue
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{number}: {exc.msg}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{number}: expected a JSON object")
            yield row


def read(*paths: str | Path) -> Dataset:
    """Stream local JSONL, CSV or text shards in argument order."""
    if not paths:
        raise ValueError("supply at least one shard path")
    shards = []
    for value in paths:
        path = Path(value)
        name = path.with_suffix("") if path.suffix.lower() in {".gz", ".zst"} else path
        kind = name.suffix.lower()
        if kind not in {".jsonl", ".csv", ".txt"}:
            raise ValueError(f"{path}: expected .jsonl, .csv or .txt, optionally with .gz or .zst")
        shards.append((path, kind))

    def rows() -> Iterator[Row]:
        for path, kind in shards:
            yield from _read_shard(path, kind)

    return Dataset(rows)
