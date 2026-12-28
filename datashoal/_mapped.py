# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

"""Independent cursors over one open binary shard.

Cursors use positional reads instead of memory mappings. Another process can
truncate or rewrite a shard while it is open. A mapped page past the new end of
file raises SIGBUS and kills the interpreter. A short read raises ValueError.
"""

import io
import os
import stat
from contextlib import contextmanager
from threading import Lock


class _Source:
    def __init__(self, file):
        self.file = file
        self.fd = file.fileno()
        self.size = os.fstat(self.fd).st_size
        # Without pread (Windows), seek and read must not interleave across cursors.
        self.lock = None if hasattr(os, "pread") else Lock()

    def read(self, size, offset):
        """Read up to size bytes at offset; a file truncated since opening returns fewer."""
        parts = None
        while size:
            if self.lock is None:
                piece = os.pread(self.fd, size, offset)
            else:
                with self.lock:
                    os.lseek(self.fd, offset, os.SEEK_SET)
                    piece = os.read(self.fd, size)
            if not piece:
                break
            if parts is None:
                if len(piece) == size:
                    return piece
                parts = []
            parts.append(piece)
            size -= len(piece)
            offset += len(piece)
        return b"".join(parts) if parts else b""


class MappedReader(io.RawIOBase):
    """One position per cursor over a shared descriptor. Returned bytes are owned copies."""

    def __init__(self, source):
        super().__init__()
        self.source = source
        self.pos = 0

    def fileno(self):
        return self.source.fd

    def fork(self):
        return MappedReader(self.source)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        self._checkClosed()
        return self.pos

    def seek(self, offset, whence=os.SEEK_SET):
        self._checkClosed()
        if whence == os.SEEK_CUR:
            offset += self.pos
        elif whence == os.SEEK_END:
            offset += self.source.size
        elif whence != os.SEEK_SET:
            raise ValueError("Invalid seek mode")
        if offset < 0:
            raise ValueError("Negative seek offset")
        self.pos = offset
        return offset

    def read(self, size=-1):
        self._checkClosed()
        remaining = self.source.size - self.pos
        if remaining <= 0 or not size:
            return b""
        if size < 0 or size > remaining:
            size = remaining
        data = self.source.read(size, self.pos)
        if len(data) != size:
            # The size recorded at open bounds every read; a shorter file was
            # truncated or rewritten underneath this cursor.
            raise ValueError(f"Binary shard truncated while reading: {self.source.file.name}")
        self.pos += size
        return data

    def readinto(self, buffer):
        self._checkClosed()
        with memoryview(buffer) as view:
            if view.readonly:
                raise TypeError("readinto() requires a writable buffer")
            with view.cast("B") as destination:
                data = self.read(len(destination))
                destination[: len(data)] = data
                return len(data)


@contextmanager
def mapped_file(path):
    def opener(name, flags):
        return os.open(name, flags | getattr(os, "O_NONBLOCK", 0))

    with open(path, "rb", opener=opener) as file:
        if not stat.S_ISREG(os.fstat(file.fileno()).st_mode):
            raise ValueError("Mapped binary shards require a regular file")
        with MappedReader(_Source(file)) as cursor:
            yield cursor
