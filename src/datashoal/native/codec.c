// SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal
// contributors

// Stateless CPython accelerators for Xet. Only immutable bytes cross a GIL release.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <string.h>
#include "gear.h"

static uint32_t read32(const uint8_t *p) {
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

static uint32_t rotate(uint32_t x, unsigned n) { return (x >> n) | (x << (32 - n)); }

static void mix(uint32_t *a, uint32_t *b, uint32_t *c, uint32_t *d, uint32_t x, uint32_t y) {
    *a += *b + x;
    *d = rotate(*d ^ *a, 16);
    *c += *d;
    *b = rotate(*b ^ *c, 12);
    *a += *b + y;
    *d = rotate(*d ^ *a, 8);
    *c += *d;
    *b = rotate(*b ^ *c, 7);
}

static void compress(uint32_t cv[8], const uint32_t words[16], uint64_t counter, uint32_t length,
                     uint32_t flags) {
    static const unsigned perm[16] = {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8};
    uint32_t v[16], m[16], next[16];
    memcpy(v, cv, 32);
    memcpy(m, words, 64);
    v[8] = 0x6a09e667;
    v[9] = 0xbb67ae85;
    v[10] = 0x3c6ef372;
    v[11] = 0xa54ff53a;
    v[12] = (uint32_t)counter;
    v[13] = (uint32_t)(counter >> 32);
    v[14] = length;
    v[15] = flags;
    for (int round = 0; round < 7; round++) {
        for (int i = 0; i < 4; i++)
            mix(&v[i], &v[4 + i], &v[8 + i], &v[12 + i], m[2 * i], m[2 * i + 1]);
        for (int i = 0; i < 4; i++)
            mix(&v[i], &v[4 + (i + 1) % 4], &v[8 + (i + 2) % 4], &v[12 + (i + 3) % 4], m[8 + 2 * i],
                m[9 + 2 * i]);
        for (int i = 0; i < 16; i++)
            next[i] = m[perm[i]];
        memcpy(m, next, 64);
    }
    for (int i = 0; i < 8; i++)
        cv[i] = v[i] ^ v[i + 8];
}

enum { START = 1, END = 2, PARENT = 4, ROOT = 8, KEYED = 16 };

static void subtree(uint32_t result[8], const uint32_t key[8], const uint8_t *p, size_t size,
                    uint64_t counter, uint32_t flags) {
    uint32_t words[16];
    memcpy(result, key, 32);
    if (size > 1024) {
        size_t left = 1024;
        while (left <= (size - 1) / 2)
            left *= 2;
        subtree(words, key, p, left, counter, 0);
        subtree(words + 8, key, p + left, size - left, counter + left / 1024, 0);
        compress(result, words, 0, 64, KEYED | PARENT | flags);
        return;
    }
    uint32_t start = START;
    while (size > 64) {
        for (int i = 0; i < 16; i++)
            words[i] = read32(p + 4 * i);
        compress(result, words, counter, 64, KEYED | start);
        size -= 64;
        p += 64;
        start = 0;
    }
    uint8_t tail[64] = {0};
    memcpy(tail, p, size);
    for (int i = 0; i < 16; i++)
        words[i] = read32(tail + 4 * i);
    compress(result, words, counter, (uint32_t)size, KEYED | start | END | flags);
}

static PyObject *keyed(PyObject *self, PyObject *args) {
    PyObject *data, *key;
    if (!PyArg_ParseTuple(args, "SS:keyed", &data, &key))
        return NULL;
    if (PyBytes_GET_SIZE(key) != 32) {
        PyErr_SetString(PyExc_ValueError, "BLAKE3 key must contain 32 bytes");
        return NULL;
    }
    const uint8_t *p = (const uint8_t *)PyBytes_AS_STRING(data);
    size_t size = (size_t)PyBytes_GET_SIZE(data);
    uint32_t k[8], result[8];
    for (int i = 0; i < 8; i++)
        k[i] = read32((const uint8_t *)PyBytes_AS_STRING(key) + 4 * i);
    Py_BEGIN_ALLOW_THREADS subtree(result, k, p, size, 0, ROOT);
    Py_END_ALLOW_THREADS uint8_t digest[32];
    for (int i = 0; i < 32; i++)
        digest[i] = (uint8_t)(result[i / 4] >> (8 * (i % 4)));
    return PyBytes_FromStringAndSize((const char *)digest, 32);
}

static PyObject *boundary(PyObject *self, PyObject *args) {
    PyObject *data;
    Py_ssize_t start;
    if (!PyArg_ParseTuple(args, "Sn:boundary", &data, &start))
        return NULL;
    Py_ssize_t total = PyBytes_GET_SIZE(data);
    if (start < 0 || start > total) {
        PyErr_SetString(PyExc_ValueError, "Invalid chunk start");
        return NULL;
    }
    const uint8_t *p = (const uint8_t *)PyBytes_AS_STRING(data) + start;
    Py_ssize_t n = Py_MIN(total - start, 131072);
    uint64_t state = 0;
    Py_BEGIN_ALLOW_THREADS for (Py_ssize_t i = 8192 - 64; i < n; i++) {
        state = (state << 1) + gear[p[i]];
        if (i + 1 >= 8192 && (state >> 48) == 0) {
            n = i + 1;
            break;
        }
    }
    Py_END_ALLOW_THREADS return PyLong_FromSsize_t(start + n);
}

// Parse a length nibble with the LZ4 extension bytes. Input is bounded by one Xet chunk.
static int length(const uint8_t **src, const uint8_t *end, size_t *n) {
    if (*n != 15)
        return 1;
    for (;;) {
        if (*src == end)
            return 0;
        unsigned extra = *(*src)++;
        *n += extra;
        if (extra != 255)
            return 1;
    }
}

static int decode_frame(const uint8_t *p, size_t size, uint8_t *out, size_t expected) {
    const uint8_t *end = p + size;
    if (size < 7 || read32(p) != 0x184d2204)
        return 0;
    unsigned flags = p[4], block_code = p[5] >> 4;
    if ((flags >> 6) != 1 || (flags & 3) || block_code < 4 || block_code > 7)
        return 0;
    p += 6;
    if (flags & 8) {
        if (end - p < 9 || read32(p) != expected || read32(p + 4) != 0)
            return 0;
        p += 8;
    }
    p++; // Header checksum. The outer Xet download verifies the artifact SHA-256.
    size_t used = 0;
    while (end - p >= 4) {
        uint32_t header = read32(p);
        p += 4;
        if (!header)
            return used == expected && end - p == ((flags & 4) ? 4 : 0);
        size_t count = header & 0x7fffffff;
        if (count > (size_t)(end - p))
            return 0;
        const uint8_t *stop = p + count;
        size_t base = (flags & 32) ? used : 0;
        if (header >> 31) {
            if (count > expected - used)
                return 0;
            memcpy(out + used, p, count);
            used += count;
            p = stop;
        } else
            while (p < stop) {
                unsigned token = *p++;
                size_t literals = token >> 4, match = token & 15;
                if (!length(&p, stop, &literals) || literals > (size_t)(stop - p) ||
                    literals > expected - used)
                    return 0;
                memcpy(out + used, p, literals);
                used += literals;
                p += literals;
                if (p == stop)
                    break;
                if (stop - p < 2)
                    return 0;
                size_t offset = (unsigned)p[0] + ((unsigned)p[1] << 8);
                p += 2;
                if (!offset || offset > used - base || !length(&p, stop, &match))
                    return 0;
                match += 4;
                if (match > expected - used)
                    return 0;
                // Expand overlapping matches by doubling the available prefix.
                size_t available = offset;
                while (match) {
                    size_t take = Py_MIN(match, available);
                    memcpy(out + used, out + used - available, take);
                    used += take;
                    match -= take;
                    available += take;
                }
            }
        if (flags & 16) {
            if (end - p < 4)
                return 0;
            p += 4;
        }
    }
    return 0;
}

static PyObject *lz4(PyObject *self, PyObject *args) {
    PyObject *frame;
    Py_ssize_t expected;
    if (!PyArg_ParseTuple(args, "Sn:lz4", &frame, &expected))
        return NULL;
    Py_ssize_t size = PyBytes_GET_SIZE(frame);
    if (expected < 0 || expected > 131072 || size > 132096) {
        PyErr_SetString(PyExc_ValueError, "Invalid Xet LZ4 size");
        return NULL;
    }
    PyObject *result = PyBytes_FromStringAndSize(NULL, expected);
    if (!result)
        return NULL;
    uint8_t *out = (uint8_t *)PyBytes_AS_STRING(result);
    const uint8_t *src = (const uint8_t *)PyBytes_AS_STRING(frame);
    int ok;
    Py_BEGIN_ALLOW_THREADS ok = decode_frame(src, (size_t)size, out, (size_t)expected);
    Py_END_ALLOW_THREADS if (ok) return result;
    Py_DECREF(result);
    PyErr_SetString(PyExc_ValueError, "Invalid Xet LZ4 frame");
    return NULL;
}

#include "parquet.h"
#include "safetensors.h"
#include "compact.h"

static PyMethodDef methods[] = {{"byte_arrays", pq_byte_arrays, METH_VARARGS, NULL},
                                {"binary_levels", pq_binary_levels, METH_VARARGS, NULL},
                                {"encode_levels", pq_encode_levels, METH_VARARGS, NULL},
                                {"pack_arrays", pq_pack_arrays, METH_VARARGS, NULL},
                                {"unpack_bits", pq_unpack_bits, METH_VARARGS, NULL},
                                {"dictionary_values", pq_dictionary_values, METH_VARARGS, NULL},
                                {"dense_lists", pq_dense_lists, METH_VARARGS, NULL},
                                {"split_list", pq_split_list, METH_VARARGS, NULL},
                                {"split_struct", pq_split_struct, METH_VARARGS, NULL},
                                {"fields", pq_fields, METH_O, NULL},
                                {"list_column", pq_list_column, METH_VARARGS, NULL},
                                {"records", pq_records, METH_VARARGS, NULL},
                                {"snappy_region", pq_snappy_region, METH_VARARGS, NULL},
                                {"tensor_header_limits", st_header_limits, METH_VARARGS, NULL},
#ifndef MS_WINDOWS
                                {"tensor_read", st_read, METH_VARARGS, NULL},
#endif
                                {"snappy", pq_snappy, METH_VARARGS, NULL},
                                {"keyed", keyed, METH_VARARGS, NULL},
                                {"boundary", boundary, METH_VARARGS, NULL},
                                {"lz4", lz4, METH_VARARGS, NULL},
                                {NULL, NULL, 0, NULL}};
static PyModuleDef_Slot slots[] = {
#if PY_VERSION_HEX >= 0x030d0000
    {Py_mod_gil, Py_MOD_GIL_NOT_USED},
#endif
    {0, NULL}};
static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_native", NULL, 0, methods, slots, NULL, NULL, NULL};
PyMODINIT_FUNC PyInit__native(void) { return PyModuleDef_Init(&module); }
