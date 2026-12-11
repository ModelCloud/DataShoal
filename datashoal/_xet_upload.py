# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

"""Encode a single file as Xet xorbs and footerless verification shards."""

import hashlib
import json
import struct
from collections import OrderedDict
from operator import index

from ._blake3 import keyed
from ._gear import TABLE
from ._jit import native_call

_DATA = bytes.fromhex("6697f5775b9550de3135cbaca597181c9de421109beb2b58b4d0b04b93adf229")
_NODE = bytes.fromhex("017ec5c7a5472996fd946666b48a02e65ddd536f37c76dd2f86352e64a53713f")
_VERIFY = bytes.fromhex("7f1857d6ce56ed66127ff913e7a5c3f3a4cd26d5b5db49e64124987f28fb94c3")
_HEADER = bytes.fromhex("48465265706f4d6574614461746100556967456a7b815783a5bdd95ccdd14aa9") + struct.pack("<QQ", 2, 0)
_END = b"\xff" * 32 + bytes(16)
_XORB_BYTES = 64 << 20
_RECENT_XORBS = 256
# A registration event is one short JSON object per line.
_EVENT_BYTES = 64 << 10


def _hex(digest):
    return "".join(f"{word:016x}" for word in struct.unpack("<4Q", digest))


def _parent(group):
    description = "".join(f"{_hex(h)} : {n}\n" for h, n in group)
    return keyed(description.encode(), _NODE), sum(n for _, n in group)


class _FileRoot:
    """Retain only the pending group at each level of the Xet tree."""

    def __init__(self):
        self.levels = []

    def add(self, node, level=0):
        while True:
            if level == len(self.levels):
                self.levels.append([])
            group = self.levels[level]
            group.append(node)
            if len(group) < 9 and (len(group) < 3 or node[0][24] & 3):
                return
            node = _parent(group)
            group.clear()
            level += 1

    def digest(self):
        for level, group in enumerate(self.levels):
            if group:
                if level == len(self.levels) - 1 and len(group) == 1:
                    return group[0][0]
                self.add(_parent(group), level + 1)
                group.clear()
        return bytes(32)


def _root(nodes):
    while len(nodes) > 1:
        parents = []
        start = 0
        while start < len(nodes):
            stop = min(start + 9, len(nodes))
            for i in range(start + 2, stop):
                if nodes[i][0][24] & 3 == 0:
                    stop = i + 1
                    break
            group = nodes[start:stop]
            parents.append(_parent(group))
            start = stop
        nodes = parents
    return nodes[0][0] if nodes else bytes(32)


def _chunks(reader):
    pending = b""
    for block in iter(lambda: reader.read(1 << 20), b""):
        pending += block
        start = 0
        while len(pending) - start >= 131072:
            end = _boundary(pending, start)
            yield pending[start:end]
            start = end
        pending = pending[start:]
    start = 0
    while start < len(pending):
        end = _boundary(pending, start)
        yield pending[start:end]
        start = end


def _boundary(data, start):
    # Like native chunk_boundary, scan immutable bytes from a start inside them or at their end.
    if not isinstance(data, bytes):
        raise TypeError(f"chunk_boundary() argument 1 must be bytes, not {type(data).__name__}")
    start = index(start)
    if not 0 <= start <= len(data):
        raise ValueError("Invalid chunk start")
    end = min(start + 131072, len(data))
    state = 0
    for i in range(start + 8192 - 64, end):
        state = ((state << 1) + TABLE[data[i]]) & 0xffffffffffffffff
        if i + 1 >= start + 8192 and state >> 48 == 0:
            return i + 1
    return end


_boundary = native_call(_boundary, "chunk_boundary")
keyed = native_call(keyed, "blake3_keyed")


def _pack_xorb(session, packed, nodes, recent):
    digest = _root(nodes)
    if digest in recent:
        recent.move_to_end(digest)
    else:
        with session.request("/v1/xorbs/default/" + _hex(digest), body=packed,
                             headers={"Content-Type": "application/octet-stream"}):
            pass
        recent[digest] = None
        if len(recent) > _RECENT_XORBS:
            recent.popitem(last=False)
    length = sum(n for _, n in nodes)
    index = bytearray(digest + struct.pack("<4I", 0, len(nodes), length, len(packed)))
    offset = 0
    for h, n in nodes:
        index.extend(h + struct.pack("<4I", offset, n, 0, 0))
        offset += n
    term = digest + struct.pack("<4I", 0, length, 0, len(nodes))
    verification = keyed(b"".join(h for h, _ in nodes), _VERIFY) + bytes(16)
    return term, verification, index


def _send_shard(session, file_info, indexes):
    body = _HEADER + file_info + _END + b"".join(indexes) + _END
    with session.request("/v2/shards", body=body, headers={"Content-Type": "application/octet-stream"}) as response:
        event_type = None
        while line := response.readline(_EVENT_BYTES + 1):
            if len(line) > _EVENT_BYTES:
                raise ValueError("Oversized Xet shard registration event")
            event = json.loads(line)
            event_type = event["type"]
            if event_type == "error":
                raise ValueError(f"Xet shard registration failed: {event.get('message', 'unknown error')}")
        if event_type != "result":
            raise ValueError("Xet shard registration ended without confirmation")


def store(reader, session, *, recent=None):
    sha256 = hashlib.sha256()
    root = _FileRoot()
    if recent is None:
        recent = OrderedDict()
    terms, checks, indexes = [], [], []
    index_size = 0
    packed = bytearray()
    nodes = []
    size = 0
    def flush():
        nonlocal index_size
        term, check, index = _pack_xorb(session, packed, nodes, recent)
        terms.append(term)
        checks.append(check)
        indexes.append(index)
        index_size += len(index)
        if index_size >= 16 << 20:
            _send_shard(session, b"", indexes)
            indexes.clear()
            index_size = 0
        packed.clear()
        nodes.clear()

    for chunk in _chunks(reader):
        n = len(chunk)
        node = (keyed(chunk, _DATA), n)
        if packed and len(packed) + n + 8 > _XORB_BYTES:
            flush()
        nodes.append(node)
        root.add(node)
        sha256.update(chunk)
        size += n
        packed.extend((b"\0" + n.to_bytes(3, "little")) * 2)
        packed.extend(chunk)
    if nodes:
        flush()
    file_id = keyed(root.digest(), bytes(32)) if size else bytes(32)
    record = file_id + struct.pack("<IIQ", 0xc0000000, len(terms), 0)
    record += b"".join(terms) + b"".join(checks) + struct.pack("<4Q", *struct.unpack(">4Q", sha256.digest())) + bytes(16)
    _send_shard(session, record, indexes)
    return sha256.hexdigest(), size
