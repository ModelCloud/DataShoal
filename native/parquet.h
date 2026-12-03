// SPDX-FileCopyrightText: 2026 ModelCloud.ai, qubitium@modelcloud.ai, and DataShoal contributors

// Parquet page primitives. Inputs crossing a GIL release are immutable bytes.
static PyObject *pq_invalid(const char *message) {
    PyErr_SetString(PyExc_ValueError, message);
    return NULL;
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
    for (Py_ssize_t i = 0; i < count; ++i) {
        if (end - p < 4)
            goto invalid;
        uint32_t n = read32(p);
        p += 4;
        if ((size_t)(end - p) < n)
            goto invalid;
        PyObject *value = text ? PyUnicode_DecodeUTF8((const char *)p, n, NULL)
                               : PyBytes_FromStringAndSize((const char *)p, n);
        if (!value) {
            Py_DECREF(result);
            return NULL;
        }
        PyList_SET_ITEM(result, i, value);
        p += n;
    }
    if (p == end)
        return result;
invalid:
    Py_DECREF(result);
    return pq_invalid("Invalid Parquet byte array");
}

static const char *pq_payload(PyObject *obj, int text, Py_ssize_t *size) {
    if (text && PyUnicode_Check(obj))
        return PyUnicode_AsUTF8AndSize(obj, size);
    if (!text && PyBytes_Check(obj)) {
        *size = PyBytes_GET_SIZE(obj);
        return PyBytes_AS_STRING(obj);
    }
    PyErr_SetString(PyExc_TypeError, "Invalid Parquet byte-array value");
    return NULL;
}

static PyObject *pq_pack_arrays(PyObject *self, PyObject *args) {
    PyObject *seq;
    int text;
    if (!PyArg_ParseTuple(args, "Op", &seq, &text))
        return NULL;
    PyObject *items = PySequence_Tuple(seq);
    if (!items)
        return NULL;
    Py_ssize_t count = PyTuple_GET_SIZE(items), total = 0;
    for (Py_ssize_t i = 0; i < count; ++i) {
        Py_ssize_t size;
        if (!pq_payload(PyTuple_GET_ITEM(items, i), text, &size)) {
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
            Py_ssize_t size;
            const char *value = pq_payload(PyTuple_GET_ITEM(items, i), text, &size);
            if (!value) {
                Py_DECREF(items);
                Py_DECREF(dest);
                return NULL;
            }
            for (int j = 0; j < 4; ++j)
                *p++ = (uint8_t)((uint32_t)size >> (8 * j));
            memcpy(p, value, size);
            p += size;
        }
    }
    Py_DECREF(items);
    return dest;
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

static PyObject *pq_snappy(PyObject *self, PyObject *args) {
    PyObject *src;
    Py_ssize_t size;
    if (!PyArg_ParseTuple(args, "Sn", &src, &size))
        return NULL;
    if (size < 0 || size > (256 << 20))
        return pq_invalid("Invalid Snappy size");
    PyObject *dest = PyBytes_FromStringAndSize(NULL, size);
    if (!dest)
        return NULL;
    const uint8_t *p = (const uint8_t *)PyBytes_AS_STRING(src);
    const uint8_t *end = p + PyBytes_GET_SIZE(src);
    uint8_t *out = (uint8_t *)PyBytes_AS_STRING(dest);
    int ok;
    Py_BEGIN_ALLOW_THREADS ok = pq_snappy_block(p, end, out, (size_t)size);
    Py_END_ALLOW_THREADS if (ok) return dest;
    Py_DECREF(dest);
    return pq_invalid("Invalid Snappy block");
}

static PyObject *pq_encode_levels(PyObject *self, PyObject *args) {
    PyObject *sequence;
    int width;
    if (!PyArg_ParseTuple(args, "Oi", &sequence, &width))
        return NULL;
    if (width < 1 || width > 32)
        return pq_invalid("Invalid Parquet bit width");
    PyObject *items = PySequence_Tuple(sequence);
    if (!items)
        return NULL;
    Py_ssize_t count = PyTuple_GET_SIZE(items);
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
    uint64_t acc = 0;
    int bits = 0;
    for (Py_ssize_t i = 0; i < groups * 8; ++i) {
        unsigned long value = i < count ? PyLong_AsUnsignedLong(PyTuple_GET_ITEM(items, i)) : 0;
        if (PyErr_Occurred() || value >= (UINT64_C(1) << width)) {
            Py_DECREF(result);
            Py_DECREF(items);
            if (PyErr_Occurred())
                return NULL;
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
