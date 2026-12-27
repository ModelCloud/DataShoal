// SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal
// contributors

// Parquet page primitives. GIL-free decoders pin immutable bytes or a read-only file mapping.
static PyObject *pq_invalid(const char *message) {
    PyErr_SetString(PyExc_ValueError, message);
    return NULL;
}

// Classify long UTF-8 dictionary entries in parallel before allocating Python strings.
static int pq_ascii_flags(const uint8_t *p, const uint8_t *end, uint8_t *ascii, Py_ssize_t count) {
    for (Py_ssize_t i = 0; i < count; ++i) {
        if (end - p < 4)
            return 0;
        uint32_t size = read32(p);
        p += 4;
        if ((size_t)(end - p) < size)
            return 0;
        uint8_t mask = 0;
        for (uint32_t j = 0; j < size; ++j)
            mask |= p[j];
        ascii[i] = !(mask & 128);
        p += size;
    }
    return p == end;
}

static PyObject *pq_byte_arrays(PyObject *self, PyObject *args) {
    PyObject *data;
    Py_ssize_t count;
    int text;
    if (!PyArg_ParseTuple(args, "Snp", &data, &count, &text))
        return NULL;
    const uint8_t *p = (const uint8_t *)PyBytes_AS_STRING(data);
    const uint8_t *end = p + PyBytes_GET_SIZE(data);
    if (count < 0 || count > (end - p) / 4)
        return pq_invalid("Invalid byte-array count");
    PyObject *result = PyList_New(count);
    if (!result)
        return NULL;
    uint8_t *ascii = NULL;
    if (text && count > 0 && count <= 1048576 && (end - p) / count >= 64 && end - p >= 65536) {
        ascii = PyMem_Malloc((size_t)count);
        if (!ascii) {
            Py_DECREF(result);
            return PyErr_NoMemory();
        }
        int valid;
        Py_BEGIN_ALLOW_THREADS valid = pq_ascii_flags(p, end, ascii, count);
        Py_END_ALLOW_THREADS if (!valid) goto invalid;
    }
    for (Py_ssize_t i = 0; i < count; ++i) {
        if (end - p < 4)
            goto invalid;
        uint32_t n = read32(p);
        p += 4;
        if ((size_t)(end - p) < n)
            goto invalid;
        PyObject *value;
        if (ascii && ascii[i] && n > 1) {
            value = PyUnicode_New(n, 127);
            if (value)
                memcpy(PyUnicode_1BYTE_DATA(value), p, n);
        } else {
            value = text ? PyUnicode_DecodeUTF8((const char *)p, n, NULL)
                         : PyBytes_FromStringAndSize((const char *)p, n);
        }
        if (!value) {
            PyMem_Free(ascii);
            Py_DECREF(result);
            return NULL;
        }
        PyList_SET_ITEM(result, i, value);
        p += n;
    }
    if (p == end) {
        PyMem_Free(ascii);
        return result;
    }
invalid:
    PyMem_Free(ascii);
    Py_DECREF(result);
    return pq_invalid("Invalid Parquet byte array");
}

// Size one value. Text is measured from its code points so CPython never
// attaches a cached UTF-8 copy to caller strings.
static int pq_payload_size(PyObject *obj, int text, Py_ssize_t *size) {
    if (text && PyUnicode_Check(obj)) {
        *size = ds_utf8_size(obj);
        if (*size >= 0)
            return 1;
        // Let CPython raise its canonical UnicodeEncodeError for surrogates.
        PyObject *encoded = PyUnicode_AsUTF8String(obj);
        Py_XDECREF(encoded);
        if (!encoded)
            return 0;
        PyErr_SetString(PyExc_ValueError, "Invalid Parquet text value");
        return 0;
    }
    if (!text && PyBytes_Check(obj)) {
        *size = PyBytes_GET_SIZE(obj);
        return 1;
    }
    PyErr_SetString(PyExc_TypeError, "Invalid Parquet byte-array value");
    return 0;
}

static PyObject *pq_pack_arrays(PyObject *self, PyObject *args) {
    PyObject *seq;
    int text;
    if (!PyArg_ParseTuple(args, "Op", &seq, &text))
        return NULL;
    // Snapshot the values; str and bytes are immutable once referenced.
    PyObject *items = PySequence_Tuple(seq);
    if (!items)
        return NULL;
    Py_ssize_t count = PyTuple_GET_SIZE(items), total = 0;
    for (Py_ssize_t i = 0; i < count; ++i) {
        Py_ssize_t size;
        if (!pq_payload_size(PyTuple_GET_ITEM(items, i), text, &size)) {
            Py_DECREF(items);
            return NULL;
        }
        if ((uint64_t)size > INT32_MAX || total > PY_SSIZE_T_MAX - 4 - size) {
            Py_DECREF(items);
            return pq_invalid("Oversized Parquet byte array");
        }
        total += 4 + size;
    }
    PyObject *dest = PyBytes_FromStringAndSize(NULL, total);
    if (dest) {
        uint8_t *p = (uint8_t *)PyBytes_AS_STRING(dest);
        for (Py_ssize_t i = 0; i < count; ++i) {
            PyObject *value = PyTuple_GET_ITEM(items, i);
            uint8_t *start = p + 4;
            if (text)
                p = ds_utf8_encode(value, start);
            else {
                memcpy(start, PyBytes_AS_STRING(value), (size_t)PyBytes_GET_SIZE(value));
                p = start + PyBytes_GET_SIZE(value);
            }
            uint32_t size = (uint32_t)(p - start);
            for (int j = 0; j < 4; ++j)
                start[j - 4] = (uint8_t)(size >> (8 * j));
        }
    }
    Py_DECREF(items);
    return dest;
}

// Full bytes have independent lanes. Keep the partial final byte bounded by count.
static inline void pq_expand_levels(PyObject *result, PyObject **values, const uint8_t *p,
                                    Py_ssize_t count, unsigned width) {
    const unsigned lanes = 8 / width, mask = (1u << width) - 1;
    Py_ssize_t i = 0;
    for (; i + lanes <= count; i += lanes) {
        unsigned byte = *p++;
        for (unsigned j = 0; j < lanes; ++j)
            PyList_SET_ITEM(result, i + j, Py_NewRef(values[(byte >> (j * width)) & mask]));
    }
    for (unsigned j = 0; i < count; ++i, ++j)
        PyList_SET_ITEM(result, i, Py_NewRef(values[(*p >> (j * width)) & mask]));
}

// PLAIN booleans have no run header. Validate while packing the tuple snapshot.
static PyObject *pq_pack_bools(PyObject *self, PyObject *items) {
    if (!PyTuple_Check(items)) {
        PyErr_SetString(PyExc_TypeError, "Expected a tuple of booleans");
        return NULL;
    }
    Py_ssize_t count = PyTuple_GET_SIZE(items);
    if (count > (1 << 24))
        return pq_invalid("Oversized Parquet run");
    PyObject *result = PyBytes_FromStringAndSize(NULL, (count + 7) / 8);
    if (!result)
        return NULL;
    uint8_t *out = (uint8_t *)PyBytes_AS_STRING(result);
    Py_ssize_t i = 0;
    for (; i + 8 <= count; i += 8) {
        unsigned byte = 0, valid = 1;
        for (unsigned j = 0; j < 8; ++j) {
            PyObject *item = PyTuple_GET_ITEM(items, i + j);
            valid &= PyBool_Check(item);
            byte |= (item == Py_True) << j;
        }
        if (!valid)
            goto invalid;
        *out++ = (uint8_t)byte;
    }
    if (i < count) {
        unsigned byte = 0;
        for (unsigned j = 0; i < count; ++i, ++j) {
            PyObject *item = PyTuple_GET_ITEM(items, i);
            if (!PyBool_Check(item))
                goto invalid;
            byte |= (item == Py_True) << j;
        }
        *out = (uint8_t)byte;
    }
    return result;
invalid:
    Py_DECREF(result);
    PyErr_SetString(PyExc_TypeError, "Expected booleans");
    return NULL;
}

static PyObject *pq_unpack_bools(PyObject *self, PyObject *args) {
    PyObject *data;
    Py_ssize_t count;
    if (!PyArg_ParseTuple(args, "Sn", &data, &count))
        return NULL;
    if (count < 0 || count > (1 << 24) || PyBytes_GET_SIZE(data) != (count + 7) / 8)
        return pq_invalid("Invalid PLAIN boolean page");
    PyObject *result = PyList_New(count);
    if (!result)
        return NULL;
    PyObject *values[2] = {Py_False, Py_True};
    pq_expand_levels(result, values, (const uint8_t *)PyBytes_AS_STRING(data), count, 1);
    return result;
}

static PyObject *pq_unpack_bits(PyObject *self, PyObject *args) {
    PyObject *data;
    int width;
    Py_ssize_t count;
    if (!PyArg_ParseTuple(args, "Sin", &data, &width, &count))
        return NULL;
    if (width < 0 || width > 32 || count < 0 || count > 16777216 ||
        ((uint64_t)width * count + 7) / 8 > (uint64_t)PyBytes_GET_SIZE(data))
        return pq_invalid("Invalid packed values");
    const uint8_t *p = (const uint8_t *)PyBytes_AS_STRING(data);
    uint64_t acc = 0, mask = (UINT64_C(1) << width) - 1;
    int bits = 0;
    PyObject *result = PyList_New(count);
    if (!result)
        return NULL;
    if (width <= 8 && count > 256 && count > (16 << width)) {
        // Amortize the small-integer table over at least 16 uses per possible value.
        PyObject *values[256];
        int used = 0;
        for (; used <= (int)mask; ++used)
            if (!(values[used] = PyLong_FromLong(used)))
                goto fail;
        if (width == 1)
            pq_expand_levels(result, values, p, count, 1);
        else if (width == 2)
            pq_expand_levels(result, values, p, count, 2);
        else if (width == 0) {
            for (Py_ssize_t i = 0; i < count; ++i)
                PyList_SET_ITEM(result, i, Py_NewRef(values[0]));
        } else if (width == 4)
            pq_expand_levels(result, values, p, count, 4);
        else if (width == 8)
            pq_expand_levels(result, values, p, count, 8);
        else {
            for (Py_ssize_t i = 0; i < count; ++i) {
                if (bits < width) {
                    acc |= (uint64_t)*p++ << bits;
                    bits += 8;
                }
                PyList_SET_ITEM(result, i, Py_NewRef(values[acc & mask]));
                acc >>= width;
                bits -= width;
            }
        }
        while (used)
            Py_DECREF(values[--used]);
        return result;
    fail:
        while (used)
            Py_DECREF(values[--used]);
        Py_DECREF(result);
        return NULL;
    }
    for (Py_ssize_t i = 0; i < count; ++i) {
        while (bits < width) {
            acc |= (uint64_t)*p++ << bits;
            bits += 8;
        }
        PyObject *v = PyLong_FromUnsignedLong((unsigned long)(acc & mask));
        if (!v) {
            Py_DECREF(result);
            return NULL;
        }
        PyList_SET_ITEM(result, i, v);
        acc >>= width;
        bits -= width;
    }
    return result;
}

static int pq_snappy_block(const uint8_t *p, const uint8_t *end, uint8_t *out, size_t size) {
    uint64_t declared = 0;
    unsigned shift = 0;
    for (;;) {
        if (p == end || shift > 28)
            return 0;
        unsigned b = *p++;
        declared |= (uint64_t)(b & 127) << shift;
        if (b < 128)
            break;
        shift += 7;
    }
    if (declared != size)
        return 0;
    size_t pos = 0;
    while (p < end) {
        // Fast zone: at least 20 input bytes (tag, offset, one 16-byte literal
        // lane) and 80 output bytes (a 64-byte copy plus an 8-byte overshoot)
        // remain. Every length and offset is still validated; lanes may only
        // overshoot into output that later tags overwrite before success.
        while ((size_t)(end - p) >= 20 && size - pos >= 80) {
            const unsigned tag = *p, kind = tag & 3;
            static const uint32_t masks[] = {0, 0xff, 0xffff, UINT32_MAX};
            static const unsigned widths[] = {1, 2, 3, 5};
            const unsigned copy1 = kind == 1;
            const size_t n = ((tag >> 2) & (copy1 ? 7u : 63u)) + (copy1 ? 4u : 1u);
            const size_t offset = (read32(p + 1) & masks[kind]) | ((tag & 0xe0u) << 3) * copy1;
            if (offset > pos || (!offset && kind))
                return 0;
            uint8_t *dest = out + pos;
            const uint8_t *src = kind ? dest - offset : p + 1;
            if (n <= 16 && (!offset || offset >= 16)) {
                memcpy(dest, src, 16);
            } else if (!kind) {
                if (n > 60 || n >= (size_t)(end - p))
                    break;
                memcpy(dest, src, n);
            } else if (offset >= 16) {
                memcpy(dest, src, 16);
                if (n > 16)
                    memcpy(dest + 16, src + 16, 16);
                if (n > 32)
                    memcpy(dest + 32, src + 32, 16);
                if (n > 48)
                    memcpy(dest + 48, src + 48, 16);
            } else if (offset >= 8) {
                for (size_t k = 0; k < n; k += 8)
                    memcpy(dest + k, src + k, 8);
            } else {
                // Extend a short period byte by byte, then copy lanes from
                // a whole number of periods back.
                for (size_t k = 0; k < 8; ++k)
                    dest[k] = src[k];
                size_t period = offset;
                while (period < 8)
                    period += offset;
                for (size_t k = 8; k < n; k += 8)
                    memcpy(dest + k, dest + k - period, 8);
            }
            p += widths[kind] + (kind ? 0 : n);
            pos += n;
        }
        if (p == end)
            break;
        unsigned tag = *p++, kind = tag & 3;
        size_t n = tag >> 2, offset = 0;
        if (!kind) {
            if (n >= 60) {
                unsigned bytes = (unsigned)n - 59;
                if ((size_t)(end - p) < bytes)
                    return 0;
                n = 0;
                for (unsigned j = 0; j < bytes; ++j)
                    n |= (size_t)*p++ << (8 * j);
            }
            if (n >= size - pos || n >= (size_t)(end - p))
                return 0;
            ++n;
            memcpy(out + pos, p, n);
            p += n;
            pos += n;
        } else {
            unsigned bytes = kind == 1 ? 1 : kind == 2 ? 2 : 4;
            if ((size_t)(end - p) < bytes)
                return 0;
            for (unsigned j = 0; j < bytes; ++j)
                offset |= (size_t)*p++ << (8 * j);
            if (kind == 1) {
                offset += (n & 56) << 5;
                n = (n & 7) + 4;
            } else
                ++n;
            if (!offset || offset > pos || n > size - pos)
                return 0;
            // A Snappy copy is at most 64 bytes. With sufficient destination
            // space, constant-size transfers avoid the variable-length memcpy
            // call. Each completed lane supplies valid history for the next.
            if (offset >= 16 && size - pos >= 64) {
                uint8_t *dest = out + pos;
                memcpy(dest, dest - offset, 16);
                if (n > 16)
                    memcpy(dest + 16, dest - offset + 16, 16);
                if (n > 32)
                    memcpy(dest + 32, dest - offset + 32, 16);
                if (n > 48)
                    memcpy(dest + 48, dest - offset + 48, 16);
                pos += n;
                continue;
            }
            while (n) {
                size_t take = Py_MIN(n, offset);
                memcpy(out + pos, out + pos - offset, take);
                pos += take;
                n -= take;
                offset += take;
            }
        }
    }
    return pos == size;
}

static PyObject *pq_snappy_range(const uint8_t *p, Py_ssize_t length, Py_ssize_t size) {
    if (size < 0 || size > (256 << 20) || length <= 0 || (size + 63) / 64 > length)
        return pq_invalid("Invalid Snappy size");
    PyObject *dest = PyBytes_FromStringAndSize(NULL, size);
    if (!dest)
        return NULL;
    const uint8_t *end = p + length;
    uint8_t *out = (uint8_t *)PyBytes_AS_STRING(dest);
    int ok;
    DS_NOGIL_BEGIN(size)
    ok = pq_snappy_block(p, end, out, (size_t)size);
    DS_NOGIL_END
    if (ok)
        return dest;
    Py_DECREF(dest);
    return pq_invalid("Invalid Snappy block");
}

static PyObject *pq_snappy(PyObject *self, PyObject *args) {
    PyObject *src;
    Py_ssize_t size;
    if (!PyArg_ParseTuple(args, "Sn", &src, &size))
        return NULL;
    return pq_snappy_range((const uint8_t *)PyBytes_AS_STRING(src), PyBytes_GET_SIZE(src), size);
}

// Hold the export until the GIL is reacquired. No mapped pointers escape.
static PyObject *pq_snappy_region(PyObject *self, PyObject *args) {
    PyObject *source;
    Py_ssize_t start, length, size;
    if (!PyArg_ParseTuple(args, "Onnn", &source, &start, &length, &size))
        return NULL;
    Py_buffer view;
    if (PyObject_GetBuffer(source, &view, PyBUF_SIMPLE) < 0)
        return NULL;
    PyObject *result;
    if (!view.readonly || PyMemoryView_Check(source) || start < 0 || length <= 0 || start > view.len ||
        length > view.len - start)
        result = pq_invalid("Invalid read-only Snappy region");
    else
        result = pq_snappy_range((const uint8_t *)view.buf + start, length, size);
    PyBuffer_Release(&view);
    return result;
}

/* A final bit-packed run can have whole groups after its logical values. Writers
   such as DuckDB leave stale bits there, so only the padding length is checked. */
static const uint8_t *pq_packed_run_end(const uint8_t *p, const uint8_t *end, uint64_t groups,
                                        unsigned width) {
    if (groups > INT32_MAX / 8 || (width && groups > (uint64_t)(end - p) / width))
        return NULL;
    return p + groups * width;
}

// Expand one-bit Parquet repetition levels directly into owned bytes.
static PyObject *pq_binary_levels(PyObject *self, PyObject *args) {
    PyObject *data;
    Py_ssize_t count;
    if (!PyArg_ParseTuple(args, "Sn", &data, &count))
        return NULL;
    if (count < 0 || count > (1 << 24))
        return pq_invalid("Invalid repetition level count");
    const uint8_t *p = (const uint8_t *)PyBytes_AS_STRING(data), *end = p + PyBytes_GET_SIZE(data);
    PyObject *result = PyBytes_FromStringAndSize(NULL, count);
    if (!result)
        return NULL;
    uint8_t *out = (uint8_t *)PyBytes_AS_STRING(result);
    Py_ssize_t pos = 0;
    while (pos < count) {
        uint64_t header = 0;
        for (unsigned shift = 0;; shift += 7) {
            if (p == end || shift > 28)
                goto invalid;
            unsigned b = *p++;
            header |= (uint64_t)(b & 127) << shift;
            if (b < 128)
                break;
        }
        uint64_t n = header >> 1;
        if (n == 0)
            goto invalid;
        if (header & 1) {
            const uint8_t *next = pq_packed_run_end(p, end, n, 1);
            if (!next)
                goto invalid;
            // Keep the full groups branch-free so the compiler can vectorize
            // expansion. Only the final requested group may need a short write.
            Py_ssize_t groups = Py_MIN(next - p, (count - pos) / 8);
            for (Py_ssize_t i = 0; i < groups; ++i) {
                unsigned bits = p[i];
                for (unsigned j = 0; j < 8; ++j)
                    out[pos + 8 * i + j] = (bits >> j) & 1;
            }
            pos += 8 * groups;
            if (p + groups < next && pos < count) {
                unsigned bits = p[groups];
                for (unsigned j = 0; pos < count; ++j)
                    out[pos++] = (bits >> j) & 1;
            }
            p = next;
        } else {
            if (p == end || *p > 1 || n > (uint64_t)(count - pos))
                goto invalid;
            memset(out + pos, *p++, (size_t)n);
            pos += (Py_ssize_t)n;
        }
    }
    if (p == end)
        return result;
invalid:
    Py_DECREF(result);
    return pq_invalid("Invalid binary repetition levels");
}

#if PY_VERSION_HEX >= 0x030C0000
// Pack eight values into width bytes. On a miss, restart that group in
// the generic loop so subclasses, invalid values and padding keep their semantics.
static inline Py_ssize_t pq_pack_small(PyObject *items, Py_ssize_t count, uint8_t *out, unsigned width) {
    const unsigned lanes = 8;
    Py_ssize_t i = 0;
    for (; i + lanes <= count; i += lanes) {
        uint64_t packed = 0;
        for (unsigned j = 0; j < lanes; ++j) {
            PyObject *item = PyTuple_GET_ITEM(items, i + j);
            if ((!PyLong_CheckExact(item) && !PyBool_Check(item)) || !PyUnstable_Long_IsCompact((PyLongObject *)item))
                return i;
            size_t value = (size_t)PyUnstable_Long_CompactValue((PyLongObject *)item);
            if (value >= (1u << width))
                return i;
            packed |= (uint64_t)value << (width * j);
        }
        for (unsigned j = 0; j < width; ++j)
            *out++ = (uint8_t)(packed >> (8 * j));
    }
    return i;
}
#endif

static PyObject *pq_encode_levels(PyObject *self, PyObject *args) {
    PyObject *sequence;
    int width;
    if (!PyArg_ParseTuple(args, "Oi", &sequence, &width))
        return NULL;
    if (width < 1 || width > 32)
        return pq_invalid("Invalid Parquet bit width");
    int binary = width == 1 && PyBytes_CheckExact(sequence);
    PyObject *items = binary ? Py_NewRef(sequence) : PySequence_Tuple(sequence);
    if (!items)
        return NULL;
    Py_ssize_t count = binary ? PyBytes_GET_SIZE(items) : PyTuple_GET_SIZE(items);
    if (count > (1 << 24)) {
        Py_DECREF(items);
        return pq_invalid("Oversized Parquet run");
    }
    Py_ssize_t groups = (count + 7) / 8;
    uint32_t header = (uint32_t)(groups * 2 + 1);
    uint8_t prefix[5];
    int len = 0;
    while (header >= 128) {
        prefix[len++] = (header & 127) | 128;
        header >>= 7;
    }
    prefix[len++] = (uint8_t)header;
    PyObject *result = PyBytes_FromStringAndSize(NULL, len + groups * width);
    if (!result) {
        Py_DECREF(items);
        return NULL;
    }
    uint8_t *out = (uint8_t *)PyBytes_AS_STRING(result);
    memcpy(out, prefix, len);
    out += len;
    if (binary) {
        // The flat writer supplies one definition byte per row.
        const uint8_t *levels = (const uint8_t *)PyBytes_AS_STRING(items);
        // Gather the low bit of each little-endian byte into the high
        // byte of the product. Check all other bits before returning.
        uint64_t seen = 0;
        Py_ssize_t i = 0;
        for (; i + 8 <= count; i += 8) {
            uint64_t lanes = read32(levels + i) | (uint64_t)read32(levels + i + 4) << 32;
            seen |= lanes;
            *out++ = (uint8_t)((lanes * UINT64_C(0x0102040810204080)) >> 56);
        }
        if (i < count) {
            unsigned byte = 0;
            for (unsigned j = 0; i < count; ++i, ++j) {
                seen |= levels[i];
                byte |= (unsigned)levels[i] << j;
            }
            *out = (uint8_t)byte;
        }
        Py_DECREF(items);
        if (seen & UINT64_C(0xfefefefefefefefe)) {
            Py_DECREF(result);
            return pq_invalid("Invalid level value");
        }
        return result;
    }
    uint64_t acc = 0;
    int bits = 0;
    Py_ssize_t start = 0;
#if PY_VERSION_HEX >= 0x030C0000
    if (width == 1)
        start = pq_pack_small(items, count, out, 1);
    else if (width == 2)
        start = pq_pack_small(items, count, out, 2);
    else if (width == 3)
        start = pq_pack_small(items, count, out, 3);
    else if (width == 4)
        start = pq_pack_small(items, count, out, 4);
    else if (width == 5)
        start = pq_pack_small(items, count, out, 5);
    else if (width == 6)
        start = pq_pack_small(items, count, out, 6);
    else if (width == 7)
        start = pq_pack_small(items, count, out, 7);
    else if (width == 8)
        start = pq_pack_small(items, count, out, 8);
    out += start * width / 8;
#endif
    for (Py_ssize_t i = start; i < groups * 8; ++i) {
        unsigned long value = 0;
        if (i < count) {
            PyObject *item = PyTuple_GET_ITEM(items, i);
#if PY_VERSION_HEX >= 0x030C0000
            // Small exact ints skip the generic conversion; others keep its errors.
            Py_ssize_t small;
            if (PyLong_CheckExact(item) && PyUnstable_Long_IsCompact((PyLongObject *)item) &&
                (small = PyUnstable_Long_CompactValue((PyLongObject *)item)) >= 0)
                value = (unsigned long)small;
            else
#endif
                value = PyLong_AsUnsignedLong(item);
        }
        if ((value == (unsigned long)-1 && PyErr_Occurred()) || value >= (UINT64_C(1) << width)) {
            Py_DECREF(result);
            Py_DECREF(items);
            // A negative or huge integer is an invalid level, like any other out-of-range value.
            if (PyErr_Occurred() && !PyErr_ExceptionMatches(PyExc_OverflowError))
                return NULL;
            PyErr_Clear();
            return pq_invalid("Invalid level value");
        }
        acc |= (uint64_t)value << bits;
        bits += width;
        while (bits >= 8) {
            *out++ = (uint8_t)acc;
            acc >>= 8;
            bits -= 8;
        }
    }
    Py_DECREF(items);
    return result;
}

// Caller validated all column lengths and keeps the enclosing tuples alive.
static PyObject *pq_record_at(PyObject *names, PyObject *columns, Py_ssize_t i) {
    PyObject *row = PyDict_New();
    if (!row)
        return NULL;
    for (Py_ssize_t j = 0; j < PyTuple_GET_SIZE(names); ++j) {
        PyObject *value = PyTuple_GET_ITEM(PyTuple_GET_ITEM(columns, j), i);
        if (PyDict_SetItem(row, PyTuple_GET_ITEM(names, j), value) < 0) {
            Py_DECREF(row);
            return NULL;
        }
    }
    return row;
}

// Flat optional columns have one definition byte per row and no value for nulls.
static PyObject *pq_expand_nulls(PyObject *self, PyObject *args) {
    PyObject *defs, *values;
    if (!PyArg_ParseTuple(args, "SO!", &defs, &PyTuple_Type, &values))
        return NULL;
    Py_ssize_t count = PyBytes_GET_SIZE(defs), size = PyTuple_GET_SIZE(values);
    if (count > (1 << 24) || size > count)
        return pq_invalid("Invalid optional column");
    const uint8_t *levels = (const uint8_t *)PyBytes_AS_STRING(defs);
    PyObject *out = PyTuple_New(count);
    if (!out)
        return NULL;
    Py_ssize_t pos = 0;
    for (Py_ssize_t i = 0; i < count; ++i) {
        PyObject *item = Py_None;
        if (levels[i]) {
            if (levels[i] != 1 || pos == size)
                goto invalid;
            item = PyTuple_GET_ITEM(values, pos++);
        }
        PyTuple_SET_ITEM(out, i, Py_NewRef(item));
    }
    if (pos == size)
        return out;
invalid:
    Py_DECREF(out);
    return pq_invalid("Invalid optional column");
}

// Assemble projected columns in one pass while keeping the names shared.
// All inputs are snapshots owned by the decoder.
static PyObject *pq_records(PyObject *self, PyObject *args) {
    PyObject *names, *columns;
    Py_ssize_t start, count;
    if (!PyArg_ParseTuple(args, "O!O!nn", &PyTuple_Type, &names, &PyTuple_Type, &columns, &start, &count))
        return NULL;
    Py_ssize_t width = PyTuple_GET_SIZE(names);
    if (start < 0 || count < 0 || count > (1 << 24) || count > PY_SSIZE_T_MAX - start || width != PyTuple_GET_SIZE(columns))
        return pq_invalid("Invalid column slice");
    for (Py_ssize_t j = 0; j < width; ++j) {
        PyObject *values = PyTuple_GET_ITEM(columns, j);
        if (!PyTuple_CheckExact(values) || start > PyTuple_GET_SIZE(values) ||
            count > PyTuple_GET_SIZE(values) - start)
            return pq_invalid("Invalid column length");
    }
    PyObject *rows = PyList_New(count);
    if (!rows)
        return NULL;
    for (Py_ssize_t i = 0; i < count; ++i) {
        PyObject *row = pq_record_at(names, columns, start + i);
        if (!row) {
            Py_DECREF(rows);
            return NULL;
        }
        PyList_SET_ITEM(rows, i, row);
    }
    return rows;
}

static PyObject *pq_list_column(PyObject *self, PyObject *args) {
    PyObject *reps, *defs, *values, *names, *maxima;
    int list_level, item_level;
    if (!PyArg_ParseTuple(args, "O!O!O!O!O!ii", &PyTuple_Type, &reps, &PyTuple_Type, &defs, &PyTuple_Type,
                          &values, &PyTuple_Type, &names, &PyTuple_Type, &maxima, &list_level, &item_level))
        return NULL;
    Py_ssize_t n = PyTuple_GET_SIZE(reps), width = PyTuple_GET_SIZE(defs);
    int group = PyTuple_GET_SIZE(names) != 0;
    if (!width || PyTuple_GET_SIZE(values) != width || PyTuple_GET_SIZE(maxima) != width ||
        (group ? PyTuple_GET_SIZE(names) != width : width != 1))
        return pq_invalid("Invalid list fields");
    // One allocation holds per-field cursors and the hoisted maximum levels.
    Py_ssize_t *consumed = PyMem_Calloc((size_t)width, 2 * sizeof(*consumed));
    if (!consumed)
        return PyErr_NoMemory();
    Py_ssize_t *maximum_of = consumed + width;
    for (Py_ssize_t j = 0; j < width; j++) {
        long value = PyLong_AsLong(PyTuple_GET_ITEM(maxima, j));
        if (value == -1 && PyErr_Occurred()) {
            PyMem_Free(consumed);
            return NULL;
        }
        maximum_of[j] = value;
    }
    PyObject *rows = PyList_New(0), *items = NULL, *item = NULL;
    if (!rows)
        goto fail;
    for (Py_ssize_t j = 0; j < width; j++) {
        PyObject *d = PyTuple_GET_ITEM(defs, j), *v = PyTuple_GET_ITEM(values, j);
        if (!PyTuple_CheckExact(d) || PyTuple_GET_SIZE(d) != n || !PyTuple_CheckExact(v))
            goto invalid;
    }
    // A repetition continues a list only when the previous entry put an
    // element in it; an empty or null list has nothing to continue.
    long previous = 0;
    for (Py_ssize_t i = 0; i < n; i++) {
        long rep = PyLong_AsLong(PyTuple_GET_ITEM(reps, i));
        long level = PyLong_AsLong(PyTuple_GET_ITEM(PyTuple_GET_ITEM(defs, 0), i));
        if (PyErr_Occurred())
            goto fail;
        if (!rep) {
            Py_CLEAR(items);
            if (level >= list_level && !(items = PyList_New(0)))
                goto fail;
            if (PyList_Append(rows, items ? items : Py_None) < 0)
                goto fail;
        } else if (rep != 1 || !items || previous <= list_level || level <= list_level)
            goto invalid;
        previous = level;
        if (group && level >= item_level && !(item = PyDict_New()))
            goto fail;
        for (Py_ssize_t j = 0; j < width; j++) {
            long d = j ? PyLong_AsLong(PyTuple_GET_ITEM(PyTuple_GET_ITEM(defs, j), i)) : level;
            long maximum = (long)maximum_of[j];
            if (d == -1 && PyErr_Occurred())
                goto fail;
            if (Py_MIN(d, item_level) != Py_MIN(level, item_level))
                goto invalid;
            PyObject *column = PyTuple_GET_ITEM(values, j), *value = Py_None;
            if (d == maximum) {
                if (consumed[j] >= PyTuple_GET_SIZE(column))
                    goto invalid;
                value = PyTuple_GET_ITEM(column, consumed[j]++);
            }
            if (item && PyDict_SetItem(item, PyTuple_GET_ITEM(names, j), value) < 0)
                goto fail;
            if (!group && level > list_level && PyList_Append(items, value) < 0)
                goto fail;
        }
        if (group && level > list_level && PyList_Append(items, item ? item : Py_None) < 0)
            goto fail;
        Py_CLEAR(item);
    }
    for (Py_ssize_t j = 0; j < width; j++)
        if (consumed[j] != PyTuple_GET_SIZE(PyTuple_GET_ITEM(values, j)))
            goto invalid;
    Py_XDECREF(items);
    PyMem_Free(consumed);
    return rows;
invalid:
    PyErr_SetString(PyExc_ValueError, "Inconsistent Parquet LIST levels");
fail:
    Py_XDECREF(item);
    Py_XDECREF(items);
    Py_XDECREF(rows);
    PyMem_Free(consumed);
    return NULL;
}

// Project nullable struct fields and derive their definition levels together.
static PyObject *pq_split_struct(PyObject *self, PyObject *args) {
    PyObject *rows, *levels, *names;
    int byte_levels = 0;
    if (!PyArg_ParseTuple(args, "O!OO!|p", &PyTuple_Type, &rows, &levels, &PyTuple_Type, &names, &byte_levels))
        return NULL;
    Py_ssize_t n = PyTuple_GET_SIZE(rows), width = PyTuple_GET_SIZE(names);
    // Flat root rows start at level zero. Only present values go to the writer.
    int flat = levels == Py_None;
    if (byte_levels && !flat)
        return pq_invalid("Byte levels require flat rows");
    if (flat) {
        if (n > (1 << 24))
            return pq_invalid("Parquet page too large, reduce row_group_size");
        for (Py_ssize_t i = 0; i < n; ++i) {
            if (!PyDict_Check(PyTuple_GET_ITEM(rows, i)))
                return pq_invalid("Expected Parquet rows to be dictionaries");
        }
    } else if (!PyTuple_Check(levels)) {
        PyErr_SetString(PyExc_TypeError, "Expected a tuple of struct levels");
        return NULL;
    } else if (PyTuple_GET_SIZE(levels) != n)
        return pq_invalid("Invalid struct levels");
    PyObject *columns = PyTuple_New(width);
    if (!columns)
        return NULL;
    // Flat columns only emit levels zero and one. Share these integers
    // across all cells and avoid converting a parent level on each row.
    PyObject *binary[2] = {NULL, NULL};
    if (flat && !byte_levels) {
        binary[0] = PyLong_FromLong(0);
        binary[1] = PyLong_FromLong(1);
        if (!binary[0] || !binary[1])
            goto fail;
    }
    for (Py_ssize_t j = 0; j < width; j++) {
        PyObject *values = PyList_New(flat ? 0 : n);
        PyObject *defs = byte_levels ? PyBytes_FromStringAndSize(NULL, n) : PyList_New(n);
        if (!values || !defs) {
            Py_XDECREF(values);
            Py_XDECREF(defs);
            goto fail;
        }
        PyObject *pair = Py_BuildValue("(NN)", values, defs);
        if (!pair)
            goto fail;
        PyTuple_SET_ITEM(columns, j, pair);
    }
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *row = PyTuple_GET_ITEM(rows, i);
        long level = 0;
        if (!flat) {
            if (row != Py_None && !PyDict_Check(row)) {
                pq_invalid("Expected a struct mapping");
                goto fail;
            }
            level = PyLong_AsLong(PyTuple_GET_ITEM(levels, i));
            if (PyErr_Occurred() && !PyErr_ExceptionMatches(PyExc_OverflowError))
                goto fail;
            // A huge integer is an invalid level like any other out-of-range value.
            if (PyErr_Occurred() || level < 0 || level >= INT32_MAX) {
                PyErr_Clear();
                pq_invalid("Invalid struct level");
                goto fail;
            }
        }
        Py_ssize_t found = 0;
        for (Py_ssize_t j = 0; j < width; j++) {
            PyObject *v = NULL, *pair = PyTuple_GET_ITEM(columns, j);
            if (row != Py_None) {
#if PY_VERSION_HEX >= 0x030d0000
                int status = PyDict_GetItemRef(row, PyTuple_GET_ITEM(names, j), &v);
                if (status < 0)
                    goto fail;
#else
                v = PyDict_GetItemWithError(row, PyTuple_GET_ITEM(names, j));
                if (!v && PyErr_Occurred())
                    goto fail;
                Py_XINCREF(v);
#endif
            }
            if (v)
                found++;
            else
                v = Py_NewRef(Py_None);
            PyObject *values = PyTuple_GET_ITEM(pair, 0);
            int present = v != Py_None;
            if (flat) {
                int status = present ? PyList_Append(values, v) : 0;
                Py_DECREF(v);
                if (status < 0)
                    goto fail;
            } else {
                PyList_SET_ITEM(values, i, v);
            }
            if (byte_levels) {
                PyBytes_AS_STRING(PyTuple_GET_ITEM(pair, 1))[i] = (char)present;
                continue;
            }
            PyObject *d = flat ? Py_NewRef(binary[present]) : PyLong_FromLong(level + present);
            if (!d)
                goto fail;
            PyList_SET_ITEM(PyTuple_GET_ITEM(pair, 1), i, d);
        }
        if (row != Py_None && found != PyDict_Size(row)) {
            pq_invalid("Unexpected struct field");
            goto fail;
        }
    }
    goto done;
fail:
    Py_CLEAR(columns);
done:
    Py_XDECREF(binary[0]);
    Py_XDECREF(binary[1]);
    return columns;
}

// For complete dictionaries every lane is valid. Read only the requested
// indices from the last byte, even when the run includes padding.
static inline void pq_expand_dictionary(PyObject *result, PyObject *dictionary, const uint8_t *p,
                                        Py_ssize_t pos, Py_ssize_t limit, unsigned width) {
    const unsigned lanes = 8 / width, mask = (1u << width) - 1;
    while (limit - pos >= lanes) {
        unsigned byte = *p++;
        for (unsigned j = 0; j < lanes; j++) {
            unsigned idx = (byte >> (j * width)) & mask;
            PyTuple_SET_ITEM(result, pos++, Py_NewRef(PyTuple_GET_ITEM(dictionary, idx)));
        }
    }
    for (unsigned j = 0; pos < limit; j++) {
        unsigned idx = (*p >> (j * width)) & mask;
        PyTuple_SET_ITEM(result, pos++, Py_NewRef(PyTuple_GET_ITEM(dictionary, idx)));
    }
}

// Decode dictionary indices directly into the immutable values column.
static PyObject *pq_dictionary_values(PyObject *self, PyObject *args) {
    PyObject *data, *dictionary;
    Py_ssize_t count;
    if (!PyArg_ParseTuple(args, "SO!n", &data, &PyTuple_Type, &dictionary, &count))
        return NULL;
    const uint8_t *p = (const uint8_t *)PyBytes_AS_STRING(data), *end = p + PyBytes_GET_SIZE(data);
    if (count < 0 || count > (1 << 24) || p == end || *p > 32)
        return pq_invalid("Invalid dictionary page");
    unsigned width = *p++;
    uint64_t mask = (UINT64_C(1) << width) - 1;
    size_t size = (size_t)PyTuple_GET_SIZE(dictionary);
    PyObject *result = PyTuple_New(count);
    if (!result)
        return NULL;
    Py_ssize_t pos = 0;
    while (pos < count) {
        uint64_t header = 0;
        unsigned shift = 0;
        for (;;) {
            if (p == end || shift > 28)
                goto invalid;
            unsigned b = *p++;
            header |= (uint64_t)(b & 127) << shift;
            if (b < 128)
                break;
            shift += 7;
        }
        uint64_t run = header >> 1;
        if (!run)
            goto invalid;
        if (header & 1) {
            const uint8_t *next = pq_packed_run_end(p, end, run, width);
            if (!next)
                goto invalid;
            uint64_t acc = 0;
            unsigned bits = 0;
            Py_ssize_t limit = pos + (Py_ssize_t)Py_MIN(run * 8, (uint64_t)(count - pos));
            // A complete one-bit dictionary makes both indices valid.
            // Expand whole bytes here and leave padding to the bounded tail.
            if (width == 1 && size >= 2) {
                PyObject *pair[] = {PyTuple_GET_ITEM(dictionary, 0), PyTuple_GET_ITEM(dictionary, 1)};
                while (limit - pos >= 8) {
                    unsigned byte = *p++;
                    for (unsigned bit = 0; bit < 8; bit++)
                        PyTuple_SET_ITEM(result, pos++, Py_NewRef(pair[(byte >> bit) & 1]));
                }
            } else if (size > mask && (width == 2 || width == 4 || width == 8)) {
                if (width == 2)
                    pq_expand_dictionary(result, dictionary, p, pos, limit, 2);
                else if (width == 4)
                    pq_expand_dictionary(result, dictionary, p, pos, limit, 4);
                else
                    pq_expand_dictionary(result, dictionary, p, pos, limit, 8);
                pos = limit;
                p = next;
                continue;
            }
            while (pos < limit) {
                while (bits < width) {
                    acc |= (uint64_t)*p++ << bits;
                    bits += 8;
                }
                uint64_t idx = acc & mask;
                if (idx >= size || idx > mask)
                    goto invalid;
                PyTuple_SET_ITEM(result, pos++, Py_NewRef(PyTuple_GET_ITEM(dictionary, (Py_ssize_t)idx)));
                acc >>= width;
                bits -= width;
            }
            p = next;
        } else {
            unsigned bytes = (width + 7) / 8;
            if (end - p < bytes || run > (uint64_t)(count - pos))
                goto invalid;
            uint32_t idx = 0;
            for (unsigned j = 0; j < bytes; j++)
                idx |= (uint32_t)*p++ << (8 * j);
            if (idx >= size || idx > mask)
                goto invalid;
            PyObject *value = PyTuple_GET_ITEM(dictionary, idx);
            while (run--) {
                PyTuple_SET_ITEM(result, pos++, Py_NewRef(value));
            }
        }
    }
    if (p == end)
        return result;
invalid:
    Py_DECREF(result);
    return pq_invalid("Invalid dictionary indices");
}

// A dense list column has one value per repetition level. Its child structs
// are already assembled. Allocate each output list at its final length.
static PyObject *pq_dense_lists(PyObject *self, PyObject *args) {
    PyObject *levels, *names, *fields;
    if (!PyArg_ParseTuple(args, "SO!O!", &levels, &PyTuple_Type, &names, &PyTuple_Type, &fields))
        return NULL;
    Py_ssize_t n = PyBytes_GET_SIZE(levels), width = PyTuple_GET_SIZE(names);
    const uint8_t *p = (const uint8_t *)PyBytes_AS_STRING(levels);
    if (PyTuple_GET_SIZE(fields) != (width ? width : 1) || (n && p[0] != 0))
        return pq_invalid("Invalid dense LIST");
    for (Py_ssize_t j = 0; j < PyTuple_GET_SIZE(fields); ++j) {
        PyObject *column = PyTuple_GET_ITEM(fields, j);
        if (!PyTuple_CheckExact(column) || PyTuple_GET_SIZE(column) != n)
            return pq_invalid("Invalid dense LIST field");
    }
    PyObject *out = PyList_New(0);
    if (!out)
        return NULL;
    for (Py_ssize_t start = 0; start < n;) {
        Py_ssize_t stop = start + 1;
        while (stop < n && p[stop] == 1)
            ++stop;
        if (stop < n && p[stop] != 0) {
            Py_DECREF(out);
            return pq_invalid("Invalid repetition level");
        }
        PyObject *items = PyList_New(stop - start);
        if (!items) {
            Py_DECREF(out);
            return NULL;
        }
        for (Py_ssize_t i = start; i < stop; ++i) {
            PyObject *v = width ? pq_record_at(names, fields, i)
                                : Py_NewRef(PyTuple_GET_ITEM(PyTuple_GET_ITEM(fields, 0), i));
            if (!v) {
                Py_DECREF(items);
                Py_DECREF(out);
                return NULL;
            }
            PyList_SET_ITEM(items, i - start, v);
        }
        int status = PyList_Append(out, items);
        Py_DECREF(items);
        if (status < 0) {
            Py_DECREF(out);
            return NULL;
        }
        start = stop;
    }
    return out;
}

static PyObject *pq_split_list(PyObject *self, PyObject *args) {
    PyObject *values, *reps, *defs;
    int depth;
    if (!PyArg_ParseTuple(args, "O!O!O!i", &PyTuple_Type, &values, &PyTuple_Type, &reps, &PyTuple_Type,
                          &defs, &depth))
        return NULL;
    Py_ssize_t n = PyTuple_GET_SIZE(values);
    if (depth < 0 || depth >= INT32_MAX || PyTuple_GET_SIZE(reps) != n || PyTuple_GET_SIZE(defs) != n)
        return pq_invalid("Invalid LIST levels");
    PyObject *items = PyList_New(0), *rr = PyList_New(0), *dd = PyList_New(0);
    if (!items || !rr || !dd)
        goto fail;
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *value = PyTuple_GET_ITEM(values, i), *rep = PyTuple_GET_ITEM(reps, i),
                 *def = PyTuple_GET_ITEM(defs, i);
        long d = PyLong_AsLong(def);
        if (PyErr_Occurred() && !PyErr_ExceptionMatches(PyExc_OverflowError))
            goto fail;
        // A huge integer is an invalid level like any other out-of-range value.
        if (PyErr_Occurred() || d < 0 || d > INT32_MAX - 2) {
            PyErr_Clear();
            pq_invalid("Invalid definition level");
            goto fail;
        }
        if (value != Py_None && !PyList_Check(value) && !PyTuple_Check(value)) {
            PyErr_SetString(PyExc_TypeError, "Expected a list");
            goto fail;
        }
        PyObject *seq = value == Py_None ? NULL : PySequence_Tuple(value);
        if (!seq && value != Py_None)
            goto fail;
        Py_ssize_t k = seq ? PyTuple_GET_SIZE(seq) : 0;
        if (!k) {
            Py_XDECREF(seq);
            if (PyList_Append(items, Py_None) < 0 || PyList_Append(rr, rep) < 0 ||
                PyList_Append(dd, def) < 0)
                goto fail;
            continue;
        }
        for (Py_ssize_t j = 0; j < k; j++) {
            PyObject *child = PyTuple_GET_ITEM(seq, j);
            PyObject *r = j ? PyLong_FromLong(depth + 1) : Py_NewRef(rep),
                     *level = PyLong_FromLong(d + 1 + (child != Py_None));
            int ok = r && level && PyList_Append(items, child) == 0 && PyList_Append(rr, r) == 0 &&
                     PyList_Append(dd, level) == 0;
            Py_XDECREF(r);
            Py_XDECREF(level);
            if (!ok) {
                Py_DECREF(seq);
                goto fail;
            }
        }
        Py_DECREF(seq);
    }
    return Py_BuildValue("(NNN)", items, rr, dd);
fail:
    Py_XDECREF(items);
    Py_XDECREF(rr);
    Py_XDECREF(dd);
    return NULL;
}
