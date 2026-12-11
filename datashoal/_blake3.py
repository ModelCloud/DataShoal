# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

"""One-shot, 32-byte keyed BLAKE3 for Xet's bounded chunks and Merkle nodes."""

import struct

_IV = (0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A)
_PERMUTE = (2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8)
_MASK = 0xffffffff


def _rotate(value, distance):
    return ((value >> distance) | (value << (32 - distance))) & _MASK


def _mix(v, a, b, c, d, x, y):
    v[a] = (v[a] + v[b] + x) & _MASK
    v[d] = _rotate(v[d] ^ v[a], 16)
    v[c] = (v[c] + v[d]) & _MASK
    v[b] = _rotate(v[b] ^ v[c], 12)
    v[a] = (v[a] + v[b] + y) & _MASK
    v[d] = _rotate(v[d] ^ v[a], 8)
    v[c] = (v[c] + v[d]) & _MASK
    v[b] = _rotate(v[b] ^ v[c], 7)


def _compress(cv, words, counter, length, flags):
    v = [*cv, *_IV, counter & _MASK, counter >> 32, length, flags]
    for _ in range(7):
        for i in range(4):
            _mix(v, i, i+4, i+8, i+12, words[2*i], words[2*i+1])
        for i in range(4):
            _mix(v, i, 4+(i+1)%4, 8+(i+2)%4, 12+(i+3)%4, words[8+2*i], words[9+2*i])
        words = [words[i] for i in _PERMUTE]
    return tuple(v[i] ^ v[i+8] for i in range(8))


def keyed(data, key):
    # Like native blake3_keyed, hash immutable bytes under a 32-byte key.
    for name, value in (("1", data), ("2", key)):
        if not isinstance(value, bytes):
            raise TypeError(f"blake3_keyed() argument {name} must be bytes, not {type(value).__name__}")
    if len(key) != 32:
        raise ValueError("BLAKE3 key must contain 32 bytes")
    key_words = struct.unpack("<8I", key)
    def subtree(start, end, root):
        if end - start > 1024:
            chunks = (end - start + 1023) // 1024
            middle = start + 1024 * (1 << ((chunks - 1).bit_length() - 1))
            words = subtree(start, middle, False) + subtree(middle, end, False)
            return _compress(key_words, words, 0, 64, 16 | 4 | (8 if root else 0))
        cv = key_words
        for offset in range(start, max(start + 1, end), 64):
            block = data[offset:min(end, offset+64)]
            final = offset+64 >= end
            flags = 16 | int(offset == start) | (2 if final else 0) | (8 if final and root else 0)
            cv = _compress(cv, struct.unpack("<16I", block.ljust(64, b"\0")), start//1024, len(block), flags)
        return cv
    return struct.pack("<8I", *subtree(0, len(data), True))
