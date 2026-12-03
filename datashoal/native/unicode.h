// SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

// Strict UTF-8 encoding for Parquet byte arrays, read straight from each str's
// code points. Unlike PyUnicode_AsUTF8AndSize, this never attaches a cached
// UTF-8 copy to caller strings, which would live as long as the strings do.
#define DS_HIGH_BITS UINT64_C(0x8080808080808080)

static inline uint64_t ds_load64(const uint8_t *p) {
    uint64_t w;
    memcpy(&w, p, 8);
    return w;
}

// Reuse a UTF-8 copy CPython already attached to a non-ASCII str, never
// creating one. CPython stores the length before publishing the pointer with
// release semantics, so an acquire load observes both.
static const char *ds_cached_utf8(PyObject *s, Py_ssize_t *size) {
    PyCompactUnicodeObject *compact = (PyCompactUnicodeObject *)s;
#ifdef Py_GIL_DISABLED
    const char *utf8 = (const char *)_Py_atomic_load_ptr_acquire(&compact->utf8);
#else
    const char *utf8 = compact->utf8;
#endif
    if (utf8)
        *size = compact->utf8_length;
    return utf8;
}

// UTF-8 size of a str without creating or caching CPython's UTF-8 copy.
// Returns -1 for lone surrogates, which strict UTF-8 cannot encode.
static Py_ssize_t ds_utf8_size(PyObject *s) {
    Py_ssize_t n = PyUnicode_GET_LENGTH(s), size = n;
    if (PyUnicode_IS_ASCII(s))
        return n;
    if (ds_cached_utf8(s, &size))
        return size;
    size = n;
    int kind = PyUnicode_KIND(s);
    if (kind == PyUnicode_1BYTE_KIND) {
        const Py_UCS1 *u = PyUnicode_1BYTE_DATA(s);
        for (Py_ssize_t i = 0; i < n; i++)
            size += u[i] >> 7;
        return size;
    }
    int surrogate = 0;
    if (kind == PyUnicode_2BYTE_KIND) {
        const Py_UCS2 *u = PyUnicode_2BYTE_DATA(s);
        for (Py_ssize_t i = 0; i < n; i++) {
            Py_UCS2 c = u[i];
            size += (c >= 0x80) + (c >= 0x800);
            surrogate |= (c & 0xF800) == 0xD800;
        }
    } else {
        const Py_UCS4 *u = PyUnicode_4BYTE_DATA(s);
        for (Py_ssize_t i = 0; i < n; i++) {
            Py_UCS4 c = u[i];
            size += (c >= 0x80) + (c >= 0x800) + (c >= 0x10000);
            surrogate |= (c & 0xFFFFF800) == 0xD800;
        }
    }
    return surrogate ? -1 : size;
}

#define DS_UTF8_ENCODE(NAME, T)                                                                    \
    static uint8_t *NAME(const T *u, Py_ssize_t n, uint8_t *out) {                                 \
        for (Py_ssize_t i = 0; i < n; i++) {                                                       \
            Py_UCS4 c = u[i];                                                                      \
            if (c < 0x80)                                                                          \
                *out++ = (uint8_t)c;                                                               \
            else if (c < 0x800) {                                                                  \
                out[0] = (uint8_t)(0xC0 | c >> 6);                                                 \
                out[1] = (uint8_t)(0x80 | (c & 0x3F));                                             \
                out += 2;                                                                          \
            } else if (c < 0x10000) {                                                              \
                out[0] = (uint8_t)(0xE0 | c >> 12);                                                \
                out[1] = (uint8_t)(0x80 | (c >> 6 & 0x3F));                                        \
                out[2] = (uint8_t)(0x80 | (c & 0x3F));                                             \
                out += 3;                                                                          \
            } else {                                                                               \
                out[0] = (uint8_t)(0xF0 | c >> 18);                                                \
                out[1] = (uint8_t)(0x80 | (c >> 12 & 0x3F));                                       \
                out[2] = (uint8_t)(0x80 | (c >> 6 & 0x3F));                                        \
                out[3] = (uint8_t)(0x80 | (c & 0x3F));                                             \
                out += 4;                                                                          \
            }                                                                                      \
        }                                                                                          \
        return out;                                                                                \
    }
DS_UTF8_ENCODE(ds_encode_ucs2, Py_UCS2)
DS_UTF8_ENCODE(ds_encode_ucs4, Py_UCS4)

// Latin-1 text is mostly ASCII; copy clean 8-byte words and expand the rest.
static uint8_t *ds_encode_ucs1(const Py_UCS1 *u, Py_ssize_t n, uint8_t *out) {
    Py_ssize_t i = 0;
    while (i < n) {
        if (n - i >= 8 && !(ds_load64(u + i) & DS_HIGH_BITS)) {
            memcpy(out, u + i, 8);
            out += 8;
            i += 8;
            continue;
        }
        Py_UCS1 c = u[i++];
        if (c < 0x80)
            *out++ = c;
        else {
            out[0] = (uint8_t)(0xC0 | c >> 6);
            out[1] = (uint8_t)(0x80 | (c & 0x3F));
            out += 2;
        }
    }
    return out;
}

// Write exactly the bytes ds_utf8_size counted.
static uint8_t *ds_utf8_encode(PyObject *s, uint8_t *out) {
    Py_ssize_t n = PyUnicode_GET_LENGTH(s);
    if (PyUnicode_IS_ASCII(s)) {
        memcpy(out, PyUnicode_1BYTE_DATA(s), (size_t)n);
        return out + n;
    }
    Py_ssize_t cached;
    const char *utf8 = ds_cached_utf8(s, &cached);
    if (utf8) {
        memcpy(out, utf8, (size_t)cached);
        return out + cached;
    }
    switch (PyUnicode_KIND(s)) {
    case PyUnicode_1BYTE_KIND:
        return ds_encode_ucs1(PyUnicode_1BYTE_DATA(s), n, out);
    case PyUnicode_2BYTE_KIND:
        return ds_encode_ucs2(PyUnicode_2BYTE_DATA(s), n, out);
    default:
        return ds_encode_ucs4(PyUnicode_4BYTE_DATA(s), n, out);
    }
}
