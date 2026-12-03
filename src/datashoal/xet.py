# SPDX-FileCopyrightText: 2026 ModelCloud.ai, qubitium@modelcloud.ai, and DataShoal contributors

"""Xet CAS v2 reconstruction and xorb chunk decoding (Xet protocol 1.1)."""

import io
import json
import os
import re
import time
from email.parser import BytesParser
from email.policy import default
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import Request, urlopen

from . import hub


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
                auth = json.load(response)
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


try:
    from ._native import lz4 as _lz4
except ModuleNotFoundError as exc:
    if exc.name != __package__ + "._native":
        raise


def _chunk(reader):
    header = _exact(reader, 8)
    size = int.from_bytes(header[1:4], "little")
    expected = int.from_bytes(header[5:], "little")
    mode = header[4]
    if header[0] or mode > 2 or expected > 131072 or size > 132096:
        raise ValueError("Unsupported Xet chunk header")
    data = _exact(reader, size)
    if mode:
        data = _lz4(data, expected)
    if len(data) != expected:
        raise ValueError("Invalid Xet chunk size")
    if mode == 2:
        result = bytearray(expected)
        start = 0
        for lane in range(4):
            end = start + (expected + 3 - lane) // 4
            result[lane::4] = data[start:end]
            start = end
        return bytes(result)
    return data


def _ranges(entry):
    ranges = entry["ranges"]
    spans = [(r["bytes"]["start"], r["bytes"]["end"]) for r in ranges]
    count = sum(end - start + 1 for start, end in spans)
    if not spans or any(not 0 <= start <= end for start, end in spans) or count > 128 << 20:
        raise ValueError("Invalid Xet byte ranges")
    header = "bytes=" + ",".join(f"{s}-{e}" for s, e in spans)
    with _request(entry["url"], headers={"Range": header}) as response:
        if response.status != 206:
            raise ValueError("Xet transfer server did not honor byte ranges")
        if len(ranges) == 1:
            parts = [_exact(response, count)]
        else:
            limit = count + 4096 * (1 + len(spans))
            raw = response.read(limit + 1)
            if len(raw) > limit:
                raise ValueError("Oversized Xet multipart response")
            mime = f"Content-Type: {response.headers['Content-Type']}\r\n\r\n".encode()
            message = BytesParser(policy=default).parsebytes(mime + raw)
            parts = [item.get_payload(decode=True) for item in message.iter_parts()]
    for spec, (start, end), part in zip(ranges, spans, parts, strict=True):
        if len(part) != end - start + 1:
            raise ValueError("Truncated Xet byte range")
        reader = io.BytesIO(part)
        for index in range(spec["chunks"]["start"], spec["chunks"]["end"]):
            yield index, _chunk(reader)
        if reader.read(1):
            raise ValueError("Trailing Xet chunk bytes")


def reconstruct(repo, kind, commit, filename, size, file_id, token):
    if not file_id:
        url = f"{hub._HUB}/api/{kind}s/{quote(repo)}/paths-info/{commit}"
        with _request(url, token=token or os.getenv("HF_TOKEN"), body=urlencode({"paths": filename}).encode()) as r:
            entries = json.load(r)
        file_id = next((e.get("xetHash") for e in entries if e["path"] == filename), None)
    if not isinstance(file_id, str) or not re.fullmatch("[a-f0-9]{64}", file_id):
        raise ValueError(f"Hub has no Xet file ID for {filename}")
    session = _Session(repo, kind, commit, "read", token)
    for start in range(0, size, 8 << 20):
        end = min(size, start + (8 << 20))
        with session.request(f"/v2/reconstructions/{file_id}", headers={"Range": f"bytes={start}-{end-1}"}) as r:
            plan = json.load(r)
        chunks = {}
        for digest, entries in plan["xorbs"].items():
            for entry in entries:
                for index, data in _ranges(entry):
                    chunks[digest, index] = data
        skip = plan["offset_into_first_range"]
        remaining = end - start
        for term in plan["terms"]:
            indexes = term["range"]
            length = 0
            for i in range(indexes["start"], indexes["end"]):
                data = chunks[term["hash"], i]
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
