// SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal
// contributors

// Stateless CPython accelerators for Xet. Only immutable bytes cross a GIL release.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <string.h>
#include "gear.h"

// Detaching the thread state costs more than decoding a few KiB, so short work
// keeps it. Only immutable input and private output are touched either way.
#define DS_NOGIL_MIN 16384
#define DS_NOGIL_BEGIN(work)                                                                       \
    {                                                                                              \
        PyThreadState *ds_saved_ = (uint64_t)(work) >= DS_NOGIL_MIN ? PyEval_SaveThread() : NULL;
#define DS_NOGIL_END                                                                               \
    if (ds_saved_)                                                                                 \
        PyEval_RestoreThread(ds_saved_);                                                           \
    }

static inline uint32_t read32(const uint8_t *p) {
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

// BLAKE3 uses one fixed message schedule. Expanding it lets every round index
// its message words directly instead of permuting a copy.
static const uint8_t b3_schedule[7][16] = {
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
    {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8},
    {3, 4, 10, 12, 13, 2, 7, 14, 6, 5, 9, 0, 11, 15, 8, 1},
    {10, 7, 12, 9, 14, 3, 13, 15, 4, 0, 11, 2, 5, 8, 1, 6},
    {12, 13, 9, 11, 15, 10, 14, 8, 7, 2, 5, 3, 0, 1, 6, 4},
    {9, 14, 11, 5, 8, 12, 15, 1, 13, 3, 0, 10, 2, 6, 4, 7},
    {11, 15, 5, 0, 1, 9, 8, 6, 14, 10, 2, 12, 3, 4, 7, 13}};

#define B3_ROTR(x, n) (((x) >> (n)) | ((x) << (32 - (n))))
#define B3_G(a, b, c, d, x, y)                                                                     \
    do {                                                                                           \
        a += b + (x);                                                                              \
        d = B3_ROTR(d ^ a, 16);                                                                    \
        c += d;                                                                                    \
        b = B3_ROTR(b ^ c, 12);                                                                    \
        a += b + (y);                                                                              \
        d = B3_ROTR(d ^ a, 8);                                                                     \
        c += d;                                                                                    \
        b = B3_ROTR(b ^ c, 7);                                                                     \
    } while (0)
// Seven rounds over locals v0..v15 and message array m. Works for scalars and
// for GCC/Clang lane vectors alike.
#define B3_ROUNDS(m)                                                                               \
    for (int r = 0; r < 7; r++) {                                                                  \
        const uint8_t *s = b3_schedule[r];                                                         \
        B3_G(v0, v4, v8, v12, m[s[0]], m[s[1]]);                                                   \
        B3_G(v1, v5, v9, v13, m[s[2]], m[s[3]]);                                                   \
        B3_G(v2, v6, v10, v14, m[s[4]], m[s[5]]);                                                  \
        B3_G(v3, v7, v11, v15, m[s[6]], m[s[7]]);                                                  \
        B3_G(v0, v5, v10, v15, m[s[8]], m[s[9]]);                                                  \
        B3_G(v1, v6, v11, v12, m[s[10]], m[s[11]]);                                                \
        B3_G(v2, v7, v8, v13, m[s[12]], m[s[13]]);                                                 \
        B3_G(v3, v4, v9, v14, m[s[14]], m[s[15]]);                                                 \
    }

enum { START = 1, END = 2, PARENT = 4, ROOT = 8, KEYED = 16 };
#define B3_IV0 0x6a09e667u
#define B3_IV1 0xbb67ae85u
#define B3_IV2 0x3c6ef372u
#define B3_IV3 0xa54ff53au

static void compress(uint32_t cv[8], const uint32_t m[16], uint64_t counter, uint32_t length,
                     uint32_t flags) {
    uint32_t v0 = cv[0], v1 = cv[1], v2 = cv[2], v3 = cv[3], v4 = cv[4], v5 = cv[5], v6 = cv[6],
             v7 = cv[7], v8 = B3_IV0, v9 = B3_IV1, v10 = B3_IV2, v11 = B3_IV3,
             v12 = (uint32_t)counter, v13 = (uint32_t)(counter >> 32), v14 = length, v15 = flags;
    B3_ROUNDS(m)
    cv[0] = v0 ^ v8;
    cv[1] = v1 ^ v9;
    cv[2] = v2 ^ v10;
    cv[3] = v3 ^ v11;
    cv[4] = v4 ^ v12;
    cv[5] = v5 ^ v13;
    cv[6] = v6 ^ v14;
    cv[7] = v7 ^ v15;
}

// Hash one chunk of at most 1024 bytes. A zero-length chunk is one empty block.
static void b3_chunk(uint32_t result[8], const uint32_t key[8], const uint8_t *p, size_t size,
                     uint64_t counter, uint32_t flags) {
    uint32_t words[16];
    memcpy(result, key, 32);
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

static void b3_parent(uint32_t result[8], const uint32_t key[8], const uint32_t left[8],
                      const uint32_t right[8], uint32_t flags) {
    uint32_t words[16];
    memcpy(words, left, 32);
    memcpy(words + 8, right, 32);
    memcpy(result, key, 32);
    compress(result, words, 0, 64, KEYED | PARENT | flags);
}

#if defined(__GNUC__) || defined(__clang__)
// Hash LANES consecutive full chunks at once, one chunk per vector lane, then
// reduce them into their subtree. Outputs live on the stack; inputs are read only.
#define B3_DEFINE_LANES(NAME, VT, LANES, ATTR)                                                     \
    ATTR static void NAME(uint32_t result[8], const uint32_t key[8], const uint8_t *p,             \
                          uint64_t counter, uint32_t flags) {                                      \
        VT cv[8], m[16];                                                                           \
        uint32_t lo[LANES], hi[LANES];                                                             \
        for (int l = 0; l < LANES; l++) {                                                          \
            lo[l] = (uint32_t)(counter + (uint64_t)l);                                             \
            hi[l] = (uint32_t)((counter + (uint64_t)l) >> 32);                                     \
        }                                                                                          \
        VT vlo, vhi;                                                                               \
        memcpy(&vlo, lo, sizeof(vlo));                                                             \
        memcpy(&vhi, hi, sizeof(vhi));                                                             \
        for (int i = 0; i < 8; i++)                                                                \
            cv[i] = (VT){0} + key[i];                                                              \
        for (int block = 0; block < 16; block++) {                                                 \
            uint32_t lanes[16][LANES];                                                             \
            for (int l = 0; l < LANES; l++)                                                        \
                for (int w = 0; w < 16; w++)                                                       \
                    lanes[w][l] = read32(p + (size_t)l * 1024 + (size_t)block * 64 + 4 * (size_t)w); \
            memcpy(m, lanes, sizeof(m));                                                           \
            uint32_t f = KEYED | (block == 0 ? START : 0) | (block == 15 ? END : 0);               \
            VT v0 = cv[0], v1 = cv[1], v2 = cv[2], v3 = cv[3], v4 = cv[4], v5 = cv[5],             \
               v6 = cv[6], v7 = cv[7], v8 = (VT){0} + B3_IV0, v9 = (VT){0} + B3_IV1,               \
               v10 = (VT){0} + B3_IV2, v11 = (VT){0} + B3_IV3, v12 = vlo, v13 = vhi,               \
               v14 = (VT){0} + 64u, v15 = (VT){0} + f;                                             \
            B3_ROUNDS(m)                                                                           \
            cv[0] = v0 ^ v8;                                                                       \
            cv[1] = v1 ^ v9;                                                                       \
            cv[2] = v2 ^ v10;                                                                      \
            cv[3] = v3 ^ v11;                                                                      \
            cv[4] = v4 ^ v12;                                                                      \
            cv[5] = v5 ^ v13;                                                                      \
            cv[6] = v6 ^ v14;                                                                      \
            cv[7] = v7 ^ v15;                                                                      \
        }                                                                                          \
        uint32_t out[LANES][8];                                                                    \
        for (int i = 0; i < 8; i++)                                                                \
            for (int l = 0; l < LANES; l++)                                                        \
                out[l][i] = cv[i][l];                                                              \
        for (int n = LANES; n > 2; n /= 2)                                                         \
            for (int l = 0; l < n / 2; l++)                                                        \
                b3_parent(out[l], key, out[2 * l], out[2 * l + 1], 0);                             \
        b3_parent(result, key, out[0], out[1], flags);                                             \
    }

typedef uint32_t b3_v4 __attribute__((vector_size(16)));
B3_DEFINE_LANES(b3_lanes4, b3_v4, 4, )
#if defined(__x86_64__) || defined(__i386__)
#define B3_AVX2 1
typedef uint32_t b3_v8 __attribute__((vector_size(32)));
B3_DEFINE_LANES(b3_lanes8, b3_v8, 8, __attribute__((target("avx2"))))
static int b3_have_avx2(void) {
    static int cached = -1;
    int value = __atomic_load_n(&cached, __ATOMIC_RELAXED);
    if (value < 0) {
        __builtin_cpu_init();
        value = __builtin_cpu_supports("avx2") ? 1 : 0;
        __atomic_store_n(&cached, value, __ATOMIC_RELAXED);
    }
    return value;
}
#endif
#endif

// Left subtrees always hold a power-of-two count of full chunks, so they map
// onto whole lane groups. The partial right edge falls back to scalar chunks.
static void subtree(uint32_t result[8], const uint32_t key[8], const uint8_t *p, size_t size,
                    uint64_t counter, uint32_t flags) {
    if (size <= 1024) {
        b3_chunk(result, key, p, size, counter, flags);
        return;
    }
#ifdef B3_AVX2
    if (size == 8192 && b3_have_avx2()) {
        b3_lanes8(result, key, p, counter, flags);
        return;
    }
#endif
#if defined(__GNUC__) || defined(__clang__)
    if (size == 4096) {
        b3_lanes4(result, key, p, counter, flags);
        return;
    }
#endif
    uint32_t left_cv[8], right_cv[8];
    size_t left = 1024;
    while (left <= (size - 1) / 2)
        left *= 2;
    subtree(left_cv, key, p, left, counter, 0);
    subtree(right_cv, key, p + left, size - left, counter + left / 1024, 0);
    b3_parent(result, key, left_cv, right_cv, flags);
}

static PyObject *keyed(PyObject *self, PyObject *args) {
    PyObject *data, *key;
    if (!PyArg_ParseTuple(args, "SS:blake3_keyed", &data, &key))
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
    DS_NOGIL_BEGIN(size)
    subtree(result, k, p, size, 0, ROOT);
    DS_NOGIL_END
    uint8_t digest[32];
    for (int i = 0; i < 32; i++)
        digest[i] = (uint8_t)(result[i / 4] >> (8 * (i % 4)));
    return PyBytes_FromStringAndSize((const char *)digest, 32);
}

// The gear hash at position i covers bytes i-63..i. Warm it on the 64 bytes
// before the first eligible cut, then test every later position. Returns the
// cut length; the caller bounds n to one maximum chunk.
static Py_ssize_t gear_cut(const uint8_t *p, Py_ssize_t n) {
    const Py_ssize_t first = 8192 - 1;
    if (n <= first)
        return n;
    uint64_t state = 0;
    for (Py_ssize_t i = first - 64; i < first; i++)
        state = (state << 1) + gear[p[i]];
    for (Py_ssize_t i = first; i < n; i++) {
        state = (state << 1) + gear[p[i]];
        if (state < (UINT64_C(1) << 48))
            return i + 1;
    }
    return n;
}

static PyObject *boundary(PyObject *self, PyObject *args) {
    PyObject *data;
    Py_ssize_t start;
    if (!PyArg_ParseTuple(args, "Sn:chunk_boundary", &data, &start))
        return NULL;
    Py_ssize_t total = PyBytes_GET_SIZE(data);
    if (start < 0 || start > total) {
        PyErr_SetString(PyExc_ValueError, "Invalid chunk start");
        return NULL;
    }
    const uint8_t *p = (const uint8_t *)PyBytes_AS_STRING(data) + start;
    Py_ssize_t n = Py_MIN(total - start, 131072);
    DS_NOGIL_BEGIN(n)
    n = gear_cut(p, n);
    DS_NOGIL_END
    return PyLong_FromSsize_t(start + n);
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
                // Short literal runs copy one fixed 16-byte lane when both the
                // frame and the output have that much room; only `literals` count.
                if (literals < 15 && (size_t)(end - p) >= 16 && expected - used >= 16) {
                    if (literals > (size_t)(stop - p))
                        return 0;
                    memcpy(out + used, p, 16);
                } else {
                    if (!length(&p, stop, &literals) || literals > (size_t)(stop - p) ||
                        literals > expected - used)
                        return 0;
                    memcpy(out + used, p, literals);
                }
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
                uint8_t *dest = out + used;
                // Each 16-byte lane reads history at least 16 bytes behind it, so
                // it never observes its own output. Lanes may overshoot the match
                // by up to 15 bytes of not-yet-decoded output; later sequences
                // overwrite them and a short frame is rejected as a whole.
                if (offset >= 16 && expected - used >= match + 15) {
                    for (size_t k = 0; k < match; k += 16)
                        memcpy(dest + k, dest + k - offset, 16);
                    used += match;
                    continue;
                }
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
    DS_NOGIL_BEGIN(expected)
    ok = decode_frame(src, (size_t)size, out, (size_t)expected);
    DS_NOGIL_END
    if (ok)
        return result;
    Py_DECREF(result);
    PyErr_SetString(PyExc_ValueError, "Invalid Xet LZ4 frame");
    return NULL;
}

// Undo Xet BG4 byte grouping: lane k holds bytes k, k + 4, ... of one chunk, and
// the first size % 4 lanes hold one extra byte. Input is bounded by one Xet chunk.
static PyObject *bg4(PyObject *self, PyObject *args) {
    PyObject *data;
    if (!PyArg_ParseTuple(args, "S:bg4", &data))
        return NULL;
    Py_ssize_t size = PyBytes_GET_SIZE(data);
    if (size > 131072) {
        PyErr_SetString(PyExc_ValueError, "Invalid Xet BG4 size");
        return NULL;
    }
    PyObject *result = PyBytes_FromStringAndSize(NULL, size);
    if (!result)
        return NULL;
    uint8_t *out = (uint8_t *)PyBytes_AS_STRING(result);
    const uint8_t *src = (const uint8_t *)PyBytes_AS_STRING(data);
    size_t whole = (size_t)size / 4, extra = (size_t)size % 4;
    DS_NOGIL_BEGIN(size)
    const uint8_t *lane[4];
    lane[0] = src;
    for (size_t k = 1; k < 4; k++)
        lane[k] = lane[k - 1] + whole + (k - 1 < extra);
    for (size_t i = 0; i < whole; i++) {
        out[4 * i] = lane[0][i];
        out[4 * i + 1] = lane[1][i];
        out[4 * i + 2] = lane[2][i];
        out[4 * i + 3] = lane[3][i];
    }
    for (size_t k = 0; k < extra; k++)
        out[4 * whole + k] = lane[k][whole];
    DS_NOGIL_END
    return result;
}

#include "unicode.h"
#include "parquet.h"
#include "arrow.h"
#include "safetensors.h"
#include "compact.h"

static PyMethodDef methods[] = {{"byte_arrays", pq_byte_arrays, METH_VARARGS, NULL},
                                {"arrow_values", arrow_values, METH_VARARGS, NULL},
                                {"binary_levels", pq_binary_levels, METH_VARARGS, NULL},
                                {"pack_bools", pq_pack_bools, METH_O, NULL},
                                {"unpack_bools", pq_unpack_bools, METH_VARARGS, NULL},
                                {"encode_levels", pq_encode_levels, METH_VARARGS, NULL},
                                {"pack_arrays", pq_pack_arrays, METH_VARARGS, NULL},
                                {"unpack_bits", pq_unpack_bits, METH_VARARGS, NULL},
                                {"dictionary_values", pq_dictionary_values, METH_VARARGS, NULL},
                                {"dense_lists", pq_dense_lists, METH_VARARGS, NULL},
                                {"split_list", pq_split_list, METH_VARARGS, NULL},
                                {"split_struct", pq_split_struct, METH_VARARGS, NULL},
                                {"compact_fields", pq_fields, METH_O, NULL},
                                {"list_column", pq_list_column, METH_VARARGS, NULL},
                                {"expand_nulls", pq_expand_nulls, METH_VARARGS, NULL},
                                {"records", pq_records, METH_VARARGS, NULL},
                                {"snappy_region", pq_snappy_region, METH_VARARGS, NULL},
                                {"wire_check_header", st_header_limits, METH_VARARGS, NULL},
#ifndef MS_WINDOWS
                                {"wire_map_private", st_map_private, METH_VARARGS, NULL},
                                {"wire_read", st_read, METH_VARARGS, NULL},
#endif
                                {"snappy", pq_snappy, METH_VARARGS, NULL},
                                {"blake3_keyed", keyed, METH_VARARGS, NULL},
                                {"chunk_boundary", boundary, METH_VARARGS, NULL},
                                {"bg4", bg4, METH_VARARGS, NULL},
                                {"lz4", lz4, METH_VARARGS, NULL},
                                {NULL, NULL, 0, NULL}};
static PyModuleDef_Slot slots[] = {
#ifndef MS_WINDOWS
    {Py_mod_exec, st_mapping_init},
#endif
#if PY_VERSION_HEX >= 0x030d0000
    {Py_mod_gil, Py_MOD_GIL_NOT_USED},
#endif
    {0, NULL}};
static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_native", NULL,
#ifndef MS_WINDOWS
    sizeof(StModuleState), methods, slots, st_mapping_traverse, st_mapping_clear, NULL
#else
    0, methods, slots, NULL, NULL, NULL
#endif
};
PyMODINIT_FUNC PyInit__native(void) { return PyModuleDef_Init(&module); }
