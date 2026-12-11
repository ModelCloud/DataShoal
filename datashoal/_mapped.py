# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

"""Independent cursors over bounded, read-only regions of one open file."""

import io
import mmap
import os
import stat
import sys
from contextlib import contextmanager
from threading import Lock

# Round to a mapping boundary on every supported platform.
_WINDOW = max(8 << 20, mmap.ALLOCATIONGRANULARITY)
_UNTRACKED_MMAP = os.name == "posix" and sys.implementation.name == "cpython" and sys.version_info >= (3, 13)


class _Source:
    def __init__(self, file, window=None):
        self.file = file
        self.fd = file.fileno()
        self.size = os.fstat(self.fd).st_size
        self.window = _WINDOW if window is None else max(window, mmap.ALLOCATIONGRANULARITY)
        self.lock = Lock()
        self.windows = {}

    def acquire(self, offset):
        with self.lock:
            entry = self.windows.get(offset)
            if entry is None:
                length = min(self.window, self.size - offset)
                options = {"trackfd": False} if _UNTRACKED_MMAP else {}
                region = mmap.mmap(self.fd, length, access=mmap.ACCESS_READ, offset=offset, **options)
                entry = self.windows[offset] = [region, 0]
            entry[1] += 1
            return entry[0]

    def release(self, offset):
        with self.lock:
            entry = self.windows[offset]
            entry[1] -= 1
            if entry[1] == 0:
                entry[0].close()
                del self.windows[offset]


class MappedReader(io.RawIOBase):
    """One window per cursor. Returned bytes never borrow a mapping."""

    def __init__(self, source):
        super().__init__()
        self.source = source
        self.pos = 0
        self.offset = 0
        self.region = None

    def fileno(self):
        return self.source.fd

    def fork(self):
        return MappedReader(self.source)

    def release(self):
        if self.region is not None:
            self.source.release(self.offset)
            self.region = None

    def close(self):
        self.release()
        super().close()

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
        if self.region is not None and not self.offset <= offset < self.offset + len(self.region):
            self.release()
        self.pos = offset
        return offset

    def _map(self):
        if self.closed:
            raise ValueError("Read from closed mapped cursor")
        if self.region is None:
            self.offset = (self.pos // self.source.window) * self.source.window
            self.region = self.source.acquire(self.offset)
        return self.pos - self.offset

    def decode_snappy(self, length, size, codec):
        if length > 0 and length <= self.source.size - self.pos:
            start = self._map()
            if length <= len(self.region) - start:
                data = codec.snappy_region(self.region, start, length, size)
                self.pos += length
                if start + length == len(self.region):
                    self.release()
                return data
        return codec.snappy(self.read(length), size)

    def _piece(self, count):
        start = self._map()
        stop = min(start + count, len(self.region))
        piece = self.region[start:stop]
        self.pos += stop - start
        if stop == len(self.region):
            self.release()
        return piece

    def read(self, size=-1):
        self._checkClosed()
        remaining = max(0, self.source.size - self.pos)
        size = remaining if size < 0 else min(size, remaining)
        if not size:
            return b""
        first = self._piece(size)
        if len(first) == size:
            return first
        output = io.BytesIO()
        output.write(first)
        del first
        while output.tell() < size:
            output.write(self._piece(size - output.tell()))
        return output.getvalue()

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
def mapped_file(path, *, allow_stream=False, window=None):
    opener = None
    if not allow_stream:
        def opener(name, flags):
            return os.open(name, flags | getattr(os, "O_NONBLOCK", 0))

    with open(path, "rb", opener=opener) as file:
        if not stat.S_ISREG(os.fstat(file.fileno()).st_mode):
            if not allow_stream:
                raise ValueError("Mapped binary shards require a regular file")
            yield file
        else:
            with MappedReader(_Source(file, window)) as cursor:
                yield cursor
