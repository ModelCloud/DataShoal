# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

import codecs
import gzip
import io
import json
import random
import zlib
from collections.abc import Callable, Iterable, Iterator
from functools import partial
from itertools import chain, islice
from pathlib import Path
from string import hexdigits
from threading import RLock
from typing import Any
from contextlib import closing, contextmanager

import pcre

Row = dict[str, Any]


def _close_iterator(iterator):
    close = getattr(iterator, "close", None)
    if close is not None:
        close()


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
            _close_iterator(self._iterator)
            self._iterator = iter(())


class Dataset:
    """A repeatable row stream. The factory opens a fresh iterable for each pass."""

    def __init__(self, rows: Callable[[], Iterable[Row]]):
        self._rows = rows

    def __iter__(self) -> Iterator[Row]:
        return _Cursor(self._rows())

    def collect(self) -> list[Row]:
        """Materialize all rows in source order using a private cursor."""
        rows = iter(self._rows())
        try:
            return list(rows)
        finally:
            _close_iterator(rows)

    def _row_count(self) -> int:
        """Count the rows of one pass. Formats that record row counts override this."""
        rows = iter(self._rows())
        try:
            return sum(1 for _ in rows)
        finally:
            _close_iterator(rows)

    def _derive(self, operation):
        def rows():
            with closing(iter(self)) as cursor:
                yield from operation(cursor)

        return rows

    def map(self, transform: Callable[[Row], Row]) -> "Dataset":
        """Apply a row transform lazily."""
        return Dataset(self._derive(lambda rows: map(transform, rows)))

    def filter(self, predicate: Callable[[Row], bool]) -> "Dataset":
        """Keep matching rows in source order."""
        return Dataset(self._derive(lambda rows: filter(predicate, rows)))

    def take(self, count: int) -> list[Row]:
        """Read up to count rows from the start of the stream."""
        if count < 0:
            raise ValueError("count must be nonnegative")
        if count == 0:
            return []
        with closing(iter(self)) as cursor:
            return list(islice(cursor, count))

    def sample(self, count: int, *, seed: int) -> list[Row]:
        """Uniform sample without replacement in shuffled order, using O(count) rows."""
        if count < 0:
            raise ValueError("count must be nonnegative")
        if count == 0:
            return []
        rng = random.Random(seed)
        with closing(iter(self)) as rows:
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
        def groups(rows):
            while batch := list(islice(rows, size)):
                yield batch

        return _Cursor(self._derive(groups)())


def _incomplete_json(error):
    """Check whether appending text could resolve this decoder error."""
    text, pos, message = error.doc, error.pos, error.msg
    remaining = len(text) - pos
    if remaining == 0 or message == "Unterminated string starting at":
        return True
    # The decoder reports these errors at the start of a partial token,
    # rather than at the end of the buffer.
    if message == "Expecting value" and remaining < len("-Infinity"):
        fragment = text[pos:]
        return any(token.startswith(fragment) for token in ("null", "true", "false", "NaN", "Infinity", "-Infinity"))
    if message == "Expecting ',' delimiter" and remaining <= 2:
        # A number can appear complete until its fraction or exponent has digits.
        return text[pos:] in {".", "e", "E", "e+", "e-", "E+", "E-"}
    if message == r"Invalid \uXXXX escape" and remaining <= 5:
        # The offset points to the 'u'. Older decoders also need one character
        # of lookahead after the four digits.
        return all(char in hexdigits for char in text[pos + 1:])
    return False



_JSON_MARKS = pcre.compile(rb'["{}\\]')
_JSON_SPACE = " \t\n\r"


def _skip_json_space(stream):
    """Return the first text block that starts with JSON content, and the newlines skipped before it."""
    newlines = 0
    while block := stream.read(65536):
        if content := block.lstrip(_JSON_SPACE):
            return content, newlines + block.count("\n", 0, len(block) - len(content))
        newlines += block.count("\n")
    return "", newlines


def _skip_space_at(text, pos):
    """Return the first non-whitespace offset, copying at most twice the whitespace run."""
    window = 64
    while pos < len(text) and text[pos] in _JSON_SPACE:
        part = text[pos:pos + window]
        pos += len(part) - len(part.lstrip(_JSON_SPACE))
        window = min(window * 2, 65536)
    return pos


class _ObjectEnd:
    """Find the closing brace of an object without revisiting previous blocks."""

    def __init__(self):
        self.depth = 0
        self.quoted = False
        self.escaped = False

    def scan(self, text):
        wire = text.encode()
        escaped_at = 0 if self.escaped else -1
        for mark in _JSON_MARKS.finditer(wire):
            offset = mark.start()
            symbol = mark[0]
            if self.quoted and offset == escaped_at:
                continue
            if symbol == b'"':
                self.quoted = not self.quoted
            elif self.quoted:
                if symbol == b"\\":
                    escaped_at = offset + 1
            elif symbol == b"{":
                self.depth += 1
            elif symbol == b"}":
                self.depth -= 1
                if self.depth == 0:
                    return True
        self.escaped = self.quoted and escaped_at == len(wire)
        return False


def _resume_pipe_row(stream, tail):
    size = len(tail)
    threshold = max(65536, size * 2)
    pieces = [tail]
    boundary = _ObjectEnd()
    boundary.scan(tail)
    while more := stream.read(65536):
        pieces.append(more)
        size += len(more)
        if boundary.scan(more) or size >= threshold:
            break
    return "".join(pieces)


def _array_rows(stream, path, buf=""):
    """Read a top-level JSON array one object at a time, after the opening bracket.

    ``buf`` holds text already read past the bracket.
    """
    decoder = json.JSONDecoder()
    pos = 0

    def peek():
        nonlocal buf, pos
        while True:
            # Step over the usual short separators directly, then skip long
            # padding in growing slices: a character loop over 50 MB of
            # decompressed whitespace takes seconds.
            start = pos
            while pos < len(buf) and buf[pos] in _JSON_SPACE:
                pos += 1
                if pos - start == 16:
                    pos = _skip_space_at(buf, pos)
                    break
            if pos < len(buf):
                return buf[pos]
            buf = stream.read(65536)
            pos = 0
            if not buf:
                return ""

    if peek() != "]":
        while True:
            if peek() != "{":
                raise ValueError(f"{path}: expected a JSON object")
            while True:
                try:
                    row, pos = decoder.raw_decode(buf, pos)
                    break
                except json.JSONDecodeError as exc:
                    if not _incomplete_json(exc):
                        raise ValueError(f"{path}: {exc.msg}") from exc
                    tail = buf[pos:]
                    if isinstance(stream, _AvailableJSONText):
                        # A short pipe read need not reach the growth threshold.
                        expanded = _resume_pipe_row(stream, tail)
                    else:
                        expanded = tail + stream.read(max(65536, len(tail)))
                    if len(expanded) == len(tail):
                        raise ValueError(f"{path}: {exc.msg}") from exc
                    buf, pos = expanded, 0
            yield row
            delimiter = peek()
            if delimiter == "]":
                break
            if delimiter != ",":
                raise ValueError(f"{path}: expected a comma or closing bracket")
            pos += 1
    pos += 1
    if peek():
        raise ValueError(f"{path}: unexpected content after JSON array")


class _AvailableJSONText:
    """Decode one available block at a time on a nonseekable JSON stream."""

    def __init__(self, stream, encoding):
        self.stream = stream
        self.decoder = io.IncrementalNewlineDecoder(codecs.getincrementaldecoder(encoding)(), True)
        self.text = ""
        self.pos = 0
        self.eof = False

    def _fill(self, size):
        while self.pos == len(self.text) and not self.eof:
            block = self.stream.read1(min(65536, max(io.DEFAULT_BUFFER_SIZE, size)))
            self.eof = not block
            self.text = self.decoder.decode(block, final=self.eof)
            self.pos = 0
        return self.pos < len(self.text)

    def read(self, size):
        if not self._fill(size):
            return ""
        end = min(self.pos + size, len(self.text))
        text = self.text[self.pos:end]
        self.pos = end
        return text

    def readline(self):
        parts = []
        while self._fill(65536):
            end = self.text.find("\n", self.pos)
            if end >= 0:
                parts.append(self.text[self.pos:end + 1])
                self.pos = end + 1
                break
            parts.append(self.text[self.pos:])
            self.pos = len(self.text)
        return "".join(parts)

    def __iter__(self):
        return iter(self.readline, "")


class _GzipBlocks(io.RawIOBase):
    """Incrementally decode available gzip pipe blocks with bounded output."""

    def __init__(self, stream):
        self.stream = stream
        self.pending = b""
        self.member = None
        self.completed = False

    def read1(self, size):
        while True:
            if not self.pending:
                if self.member is not None:
                    # Drain any output buffered by zlib before waiting for the pipe.
                    data = self.member.decompress(b"", size)
                    if data:
                        return data
                self.pending = self.stream.read(65536)
                if not self.pending:
                    if self.member is not None:
                        raise EOFError("Compressed shard ended before the gzip member finished")
                    return b""
            if self.member is None:
                if self.completed:
                    self.pending = self.pending.lstrip(b"\0")
                    if not self.pending:
                        continue
                self.member = zlib.decompressobj(31)
            try:
                data = self.member.decompress(self.pending, size)
            except zlib.error as exc:
                raise gzip.BadGzipFile(str(exc)) from exc
            if self.member.eof:
                self.pending = self.member.unused_data
                self.member = None
                self.completed = True
            else:
                self.pending = self.member.unconsumed_tail
            if data:
                return data

    def readable(self):
        return True

    def readinto(self, buffer):
        with memoryview(buffer) as view, view.cast("B") as destination:
            if not destination:
                # zlib treats a zero output limit as unlimited.
                return 0
            data = self.read1(len(destination))
            destination[:len(data)] = data
            return len(data)


@contextmanager
def _compressed_text(path, mode, *, encoding, newline, codec, short_reads):
    # A buffered file waits for a full block on a pipe. Decoding unbuffered
    # reads releases each complete row as soon as the writer flushes it.
    # Regular gzip files use the same decoder: gzip.GzipFile copies the rest
    # of its 128 KiB input block for every member, so a shard of empty
    # members costs seconds per megabyte.
    with open(path, "rb", buffering=0) as raw:
        if codec == ".gz":
            decoded = io.BufferedReader(_GzipBlocks(raw))
        else:
            from compression import zstd

            decoded = zstd.ZstdFile(raw)
        with decoded:
            if short_reads:
                yield _AvailableJSONText(decoded, encoding)
            else:
                with io.TextIOWrapper(decoded, encoding=encoding, newline=newline) as stream:
                    yield stream


def _open_shard(path):
    # Text shards are read, never mapped: a writer that truncates a mapped
    # shard makes the next copy fault (SIGBUS) and kills the interpreter,
    # while a read just reports the shorter file.
    return open(path, "rb")


@contextmanager
def _shard_text(path, mode, *, encoding, newline, short_reads=False):
    with _open_shard(path) as buffered:
        if short_reads and not buffered.seekable():
            yield _AvailableJSONText(buffered, encoding)
        else:
            with io.TextIOWrapper(buffered, encoding=encoding, newline=newline) as stream:
                yield stream


def _read_shard(path: Path, kind: str) -> Iterator[Row]:
    opener = partial(_shard_text, short_reads=kind == ".json")
    codec = path.suffix.lower()
    if codec == ".gz":
        opener = partial(_compressed_text, codec=codec, short_reads=False)
    elif codec == ".zst":
        try:
            from compression import zstd
        except ImportError as exc:
            raise RuntimeError("Reading .zst shards requires Python 3.14+ with compression.zstd") from exc
        opener = zstd.open
    if codec in {".gz", ".zst"} and path.is_fifo():
        opener = partial(_compressed_text, codec=codec, short_reads=kind == ".json")
    # CSV and JSON shards may start with a UTF-8 signature, as HF datasets accepts.
    # Text keeps it as data, matching the HF text builder.
    encoding = "utf-8" if kind == ".txt" else "utf-8-sig"
    with opener(path, "rt", encoding=encoding, newline="" if kind == ".csv" else None) as stream:
        lines = stream
        first_line = 1
        if kind == ".json":
            head, skipped = _skip_json_space(stream)
            if not head:
                return
            first_line += skipped
            if head[0] == "[":
                yield from _array_rows(stream, path, head[1:])
                return
            if not head.endswith("\n"):
                # Complete the line the block ends in, without waiting for
                # the next row from a pipe.
                head += stream.readline()
            lines = chain(io.StringIO(head, newline="\n"), stream)
        if kind == ".csv":
            from ._csv_shard import read_rows

            yield from read_rows(stream, path)
            return
        for number, line in enumerate(lines, first_line):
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


def _suffix(path):
    if path.suffix.lower() in {".gz", ".zst"}:
        path = path.with_suffix("")
    return path.suffix.lower()


def _read(*paths: str | Path, readers=None) -> Dataset:
    """Stream ordered shards. Optional suffix-to-reader callbacks take a Path and yield rows."""
    if not paths:
        raise ValueError("supply at least one shard path")
    readers = dict(readers or {})
    shards = []
    for value in paths:
        path = Path(value).expanduser().absolute()
        kind = _suffix(path)
        if kind in {".arrow", ".parquet"} and path.suffix.lower() != kind:
            raise ValueError(f"{path}: binary shards must use their own internal compression")
        if kind not in {".arrow", ".parquet", ".json", ".jsonl", ".csv", ".txt"} and kind not in readers:
            raise ValueError(f"{path}: expected a supported dataset shard (.arrow, .parquet, .json, .jsonl, .csv or .txt)")
        shards.append((path, kind))

    if len(shards) == 1 and shards[0][1] == ".parquet" and ".parquet" not in readers:
        from .parquet import _load as load_parquet
        return load_parquet(shards[0][0])

    return _Shards(shards, readers)


class _Shards(Dataset):
    """Ordered shards, counted from Parquet and Arrow metadata without decoding rows."""

    def __init__(self, shards, readers):
        super().__init__(self._stream)
        self._shards = shards
        self._readers = readers

    def _shard(self, path, kind):
        if kind in self._readers:
            return Dataset(partial(self._readers[kind], path))
        if kind == ".parquet":
            from .parquet import _load as load_parquet
            return load_parquet(path)
        if kind == ".arrow":
            from .arrow import _load as load_arrow
            return load_arrow(path)
        return Dataset(partial(_read_shard, path, kind))

    def _stream(self) -> Iterator[Row]:
        for path, kind in self._shards:
            yield from self._shard(path, kind)._rows()

    def _row_count(self):
        return sum(self._shard(path, kind)._row_count() for path, kind in self._shards)
