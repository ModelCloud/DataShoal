# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

"""Xet CAS v2 reconstruction and xorb chunk decoding (Xet protocol 1.1)."""

import io
import json
import time
from bisect import bisect_left, bisect_right
from email.message import Message
from email.parser import BytesHeaderParser
from email.policy import default
from operator import index
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import Request, urlopen

import pcre

from . import hub
from ._jit import native_call


def _request(url, *, token=None, body=None, headers=None):
    address = urlsplit(url)
    if address.scheme != "https" or not address.hostname or address.username or address.password:
        raise ValueError("Expected an HTTPS transfer URL")
    request = Request(url, data=body, headers=headers or {})
    if token:
        request.add_unredirected_header("Authorization", f"Bearer {token}")
    return urlopen(request, timeout=120)


class _Session:
    def __init__(self, repo, kind, revision, scope, token):
        self.url = f"{hub._HUB}/api/{kind}s/{quote(repo)}/xet-{scope}-token/{quote(revision, safe='')}"
        self.hub_token = token
        self.expires = 0

    def request(self, path, **kwargs):
        if self.expires < time.time() + 30:
            with hub._open(self.url, self.hub_token) as response:
                auth = _json(response, _TOKEN_BYTES, "Xet access token")
            self.endpoint = auth["casUrl"].rstrip("/")
            self.token = auth["accessToken"]
            self.expires = int(auth["exp"])
        return _request(self.endpoint + path, token=self.token, **kwargs)


def _exact(reader, count):
    data = reader.read(count)
    if len(data) != count:
        raise ValueError("Truncated Xet chunk")
    return data


def _lz4(frame, expected):
    # Standard LZ4 frame: independent or linked blocks, optional content size
    # and checksums. The complete artifact also has a mandatory SHA-256 check.
    # Like native lz4, accept immutable bytes within one Xet chunk's bounds.
    if not isinstance(frame, bytes):
        raise TypeError(f"lz4() argument 1 must be bytes, not {type(frame).__name__}")
    expected = index(expected)
    if not 0 <= expected <= 131072 or len(frame) > 132096:
        raise ValueError("Invalid Xet LZ4 size")
    src = io.BytesIO(frame)
    if _exact(src, 4) != b"\x04\x22\x4d\x18":
        raise ValueError("Invalid LZ4 frame magic")
    flags, descriptor = _exact(src, 2)
    if flags >> 6 != 1 or flags & 3 or not 4 <= (descriptor >> 4) <= 7:
        raise ValueError("Unsupported LZ4 frame flags")
    if flags & 8 and int.from_bytes(_exact(src, 8), "little") != expected:
        raise ValueError("Invalid LZ4 content length")
    _exact(src, 1)
    output = bytearray()
    while True:
        size = int.from_bytes(_exact(src, 4), "little")
        if size == 0:
            break
        block = io.BytesIO(_exact(src, size & 0x7fffffff))
        if size >> 31:
            output.extend(block.read())
        else:
            base = len(output) if flags & 32 else 0
            def length(n):
                if n == 15:
                    while True:
                        extra = _exact(block, 1)[0]
                        n += extra
                        if extra != 255:
                            break
                return n
            while command := block.read(1):
                value = command[0]
                output.extend(_exact(block, length(value >> 4)))
                distance = block.read(2)
                if not distance:
                    break
                offset = int.from_bytes(distance, "little")
                count = length(value & 15) + 4
                if len(distance) != 2 or not 0 < offset <= len(output) - base or len(output) + count > expected:
                    raise ValueError("Invalid LZ4 match")
                pattern = output[-offset:][:count]
                output.extend((pattern * ((count + len(pattern) - 1) // len(pattern)))[:count])
        if len(output) > expected:
            raise ValueError("Oversized Xet chunk")
        if flags & 16:
            _exact(src, 4)
    if flags & 4:
        _exact(src, 4)
    if src.read(1) or len(output) != expected:
        raise ValueError("Invalid LZ4 frame length")
    return bytes(output)


_lz4 = native_call(_lz4, "lz4")


def _bg4(data):
    # Xet BG4 stores byte k, k + 4, ... of a chunk in lane k, lanes in order;
    # the first size % 4 lanes hold one extra byte. Like native bg4, accept
    # immutable bytes within one Xet chunk's bounds.
    if not isinstance(data, bytes):
        raise TypeError(f"bg4() argument 1 must be bytes, not {type(data).__name__}")
    size = len(data)
    if size > 131072:
        raise ValueError("Invalid Xet BG4 size")
    result = bytearray(size)
    start = 0
    for lane in range(4):
        end = start + (size + 3 - lane) // 4
        result[lane::4] = data[start:end]
        start = end
    return bytes(result)


_bg4 = native_call(_bg4, "bg4")


def _chunk(reader, window=None):
    header = _exact(reader, 8)
    size = int.from_bytes(header[1:4], "little")
    expected = int.from_bytes(header[5:], "little")
    mode = header[4]
    if header[0] or mode > 2 or expected > 131072 or size > 132096:
        raise ValueError("Unsupported Xet chunk header")
    if window is not None:
        window.decode(expected)
    data = _exact(reader, size)
    if mode:
        data = _lz4(data, expected)
    if len(data) != expected:
        raise ValueError("Invalid Xet chunk size")
    return _bg4(data) if mode == 2 else data


_RANGE_BYTES = 128 << 20
_WINDOW_BYTES = 8 << 20
_MIN_CHUNK_BYTES = 8192
_HEADER_BYTES = 4096
# A live 8 MiB window plan is about 1 KiB. Even a window split into one term
# and one signed fetch entry per minimum-size chunk stays near 1 MiB.
_PLAN_BYTES = 16 << 20
# Access tokens and one-path metadata are a few hundred bytes from the Hub.
_TOKEN_BYTES = 64 << 10
_PATHS_INFO_BYTES = 1 << 20
# Parsing builds a Python object of about 60 bytes or more for every JSON value
# and key, so 16 MiB of "[]," expands to about 360 MiB. Each value or key after
# the first follows one of these bytes; counting them, including any inside
# strings, bounds the parsed plan before it is built. That near-1 MiB plan has
# about 50,000.
_PLAN_SEPARATORS = (b",", b":", b"[", b"{")
_PLAN_VALUES = 1 << 18
_CONTENT_RANGE = pcre.compile(r"bytes ([0-9]{1,20})-([0-9]{1,20})/(?:[0-9]{1,20}|\*)")


class _Window:
    """Charge one reconstruction window's transfer, retained chunks and term walk.

    A plan may list any number of fetch entries, and LZ4 expands a small range
    into many full chunks. Terms may also revisit the same retained chunks any
    number of times. Each total has its own budget across the window. A chunk
    costs at least the Xet minimum chunk size so empty chunks are charged.
    """

    def __init__(self):
        self.fetched = 0
        self.decoded = 0
        self.visited = 0

    def fetch(self, count):
        if count > _RANGE_BYTES - self.fetched:
            raise ValueError("Oversized Xet byte ranges")
        self.fetched += count

    def decode(self, count):
        count = max(count, _MIN_CHUNK_BYTES)
        if count > _RANGE_BYTES - self.decoded:
            raise ValueError("Oversized Xet reconstruction window")
        self.decoded += count

    def visit(self, count):
        count = max(count, _MIN_CHUNK_BYTES)
        if count > _RANGE_BYTES - self.visited:
            raise ValueError("Oversized Xet reconstruction terms")
        self.visited += count


def _json(response, limit, name, values=None):
    body = response.read(limit + 1)
    if len(body) > limit or (values is not None and sum(body.count(b) for b in _PLAN_SEPARATORS) >= values):
        raise ValueError(f"Oversized {name}")
    try:
        return json.loads(body)
    except RecursionError:
        raise ValueError(f"Invalid {name} nesting") from None


def _plan(response):
    return _json(response, _PLAN_BYTES, "Xet reconstruction plan", _PLAN_VALUES)


class _RangeReader:
    def __init__(self, reader, length):
        self.reader = reader
        self.remaining = length

    def read(self, count):
        data = self.reader.read(min(self.remaining, count))
        self.remaining -= len(data)
        return data


def _skip_bytes(reader, count):
    while count:
        count -= len(_exact(reader, min(count, 65536)))


def _content_range(value):
    match = _CONTENT_RANGE.fullmatch(value)
    if match is None:
        raise ValueError("Invalid Xet Content-Range")
    start, end = int(match[1]), int(match[2])
    if start > end:
        raise ValueError("Invalid Xet Content-Range")
    return start, end


def _multipart_headers(response, boundary):
    marker = b"--" + boundary
    final = marker + b"--"

    def line(*, allow_final=False):
        data = response.readline(_HEADER_BYTES + 1)
        terminated = data.endswith(b"\n") or (allow_final and data.rstrip(b" \t") == final)
        if not terminated or len(data) > _HEADER_BYTES:
            raise ValueError("Invalid Xet multipart header line")
        return data

    remaining = _HEADER_BYTES
    while (delimiter := line()).rstrip() not in (marker, final):
        remaining -= len(delimiter)
        if remaining <= 0:
            raise ValueError("Oversized Xet multipart preamble")

    while delimiter.rstrip() != final:
        if delimiter.rstrip() != marker:
            raise ValueError("Unexpected Xet multipart boundary")
        header = bytearray()
        while (row := line()).strip(b"\r\n"):
            header.extend(row)
            if len(header) > _HEADER_BYTES:
                raise ValueError("Oversized Xet multipart headers")
        yield BytesHeaderParser(policy=default).parsebytes(bytes(header))
        if line().strip(b"\r\n"):
            raise ValueError("Missing Xet multipart separator")
        delimiter = line(allow_final=True)


def _ranges(entry, window=None):
    if window is None:
        window = _Window()
    ranges = entry["ranges"]
    spans = [(r["bytes"]["start"], r["bytes"]["end"]) for r in ranges]
    count = sum(end - start + 1 for start, end in spans)
    if not spans or any(not 0 <= start <= end for start, end in spans) or count > _RANGE_BYTES:
        raise ValueError("Invalid Xet byte ranges")
    if count > _RANGE_BYTES - window.fetched:
        raise ValueError("Oversized Xet byte ranges")
    pending = {start: (end, spec) for (start, end), spec in zip(spans, ranges)}
    starts = sorted(pending)
    if len(starts) != len(spans) or any(pending[left][0] >= right for left, right in zip(starts, starts[1:])):
        raise ValueError("Overlapping Xet byte ranges")
    header = "bytes=" + ",".join(f"{s}-{e}" for s, e in spans)
    with _request(entry["url"], headers={"Range": header}) as response:
        if response.status != 206:
            raise ValueError("Xet transfer server did not honor byte ranges")
        content_type = Message()
        content_type["Content-Type"] = response.headers.get("Content-Type", "application/octet-stream")
        multipart = content_type.get_content_type() == "multipart/byteranges"
        if multipart:
            boundary = content_type.get_boundary()
            if not boundary or not boundary.isascii() or len(boundary) > 70:
                raise ValueError("Invalid Xet multipart boundary")
            parts = _multipart_headers(response, boundary.encode("ascii"))
        else:
            parts = (response.headers,)
        for part in parts:
            content_range = part.get("Content-Range")
            if content_range is None and not multipart and len(spans) == 1:
                start, end = spans[0]
            elif content_range is None:
                raise ValueError("Missing Xet Content-Range")
            else:
                start, end = _content_range(content_range)
            window.fetch(end - start + 1)
            matching = starts[bisect_left(starts, start) : bisect_right(starts, end)]
            if not matching or any(left not in pending or pending[left][0] > end for left in matching):
                raise ValueError("Unexpected Xet Content-Range")
            for left in matching:
                right, spec = pending.pop(left)
                _skip_bytes(response, left - start)
                reader = _RangeReader(response, right - left + 1)
                for index in range(spec["chunks"]["start"], spec["chunks"]["end"]):
                    yield index, _chunk(reader, window)
                if reader.remaining:
                    raise ValueError("Trailing Xet chunk bytes")
                start = right + 1
            _skip_bytes(response, end - start + 1)
        if pending:
            raise ValueError("Incomplete Xet byte ranges")


def reconstruct(repo, kind, commit, filename, size, file_id, token):
    if not file_id:
        url = f"{hub._HUB}/api/{kind}s/{quote(repo)}/paths-info/{commit}"
        with _request(url, token=hub._read_token(token), body=urlencode({"paths": filename}).encode()) as r:
            entries = _json(r, _PATHS_INFO_BYTES, "Hub paths-info response")
        file_id = next((e.get("xetHash") for e in entries if e["path"] == filename), None)
    if not isinstance(file_id, str) or not pcre.fullmatch("[a-f0-9]{64}", file_id):
        raise ValueError(f"Hub has no Xet file ID for {filename}")
    session = _Session(repo, kind, commit, "read", token)
    for start in range(0, size, _WINDOW_BYTES):
        end = min(size, start + _WINDOW_BYTES)
        with session.request(f"/v2/reconstructions/{file_id}", headers={"Range": f"bytes={start}-{end-1}"}) as r:
            plan = _plan(r)
        chunks = {}
        window = _Window()
        for digest, entries in plan["xorbs"].items():
            for entry in entries:
                for index, data in _ranges(entry, window):
                    chunks[digest, index] = data
        skip = plan["offset_into_first_range"]
        remaining = end - start
        for term in plan["terms"]:
            indexes = term["range"]
            length = 0
            for i in range(indexes["start"], indexes["end"]):
                data = chunks[term["hash"], i]
                window.visit(len(data))
                length += len(data)
                offset = min(skip, len(data))
                skip -= offset
                data = data[offset:offset + remaining]
                remaining -= len(data)
                if data:
                    yield data
            if length != term["unpacked_length"]:
                raise ValueError("Invalid Xet reconstruction term length")
        if remaining or skip:
            raise ValueError("Incomplete Xet reconstruction")
