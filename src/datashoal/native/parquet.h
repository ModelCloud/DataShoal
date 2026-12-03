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
        // Short tags dominate dictionary pages. Fixed-width copies let the
        // compiler emit unaligned loads/stores without a variable-size memcpy.
        if ((size_t)(end - p) >= 16 && size - pos >= 16) {
            if (!kind && n < 16) {
                memcpy(out + pos, p, 16);
                pos += n + 1;
                p += n + 1;
                continue;
            }
            if (kind == 1 || (kind == 2 && n < 16)) {
                size_t distance = kind == 1 ? ((n & 56) << 5) + p[0] : p[0] + ((unsigned)p[1] << 8);
                if (distance >= 16 && distance <= pos) {
                    memcpy(out + pos, out + pos - distance, 16);
                    pos += kind == 1 ? (n & 7) + 4 : n + 1;
                    p += kind;
                    continue;
                }
            }
        }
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

// Assemble projected columns in one pass while keeping the names shared.
// All inputs are snapshots owned by the decoder.
static PyObject *pq_records(PyObject *self, PyObject *args) {
    PyObject *names, *columns;
    Py_ssize_t start, count;
    if (!PyArg_ParseTuple(args, "O!O!nn", &PyTuple_Type, &names, &PyTuple_Type, &columns, &start, &count))
        return NULL;
    Py_ssize_t width = PyTuple_GET_SIZE(names);
    if (start < 0 || count < 0 || width != PyTuple_GET_SIZE(columns))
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
        PyObject *row = PyDict_New();
        if (!row) {
            Py_DECREF(rows);
            return NULL;
        }
        PyList_SET_ITEM(rows, i, row);
        for (Py_ssize_t j = 0; j < width; ++j) {
            PyObject *column = PyTuple_GET_ITEM(columns, j);
            if (PyDict_SetItem(row, PyTuple_GET_ITEM(names, j), PyTuple_GET_ITEM(column, start + i)) < 0) {
                Py_DECREF(rows);
                return NULL;
            }
        }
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
    Py_ssize_t *consumed = PyMem_Calloc(width, sizeof(*consumed));
    if (!consumed)
        return PyErr_NoMemory();
    PyObject *rows = PyList_New(0), *items = NULL, *item = NULL;
    if (!rows)
        goto fail;
    for (Py_ssize_t j = 0; j < width; j++) {
        PyObject *d = PyTuple_GET_ITEM(defs, j), *v = PyTuple_GET_ITEM(values, j);
        if (!PyTuple_CheckExact(d) || PyTuple_GET_SIZE(d) != n || !PyTuple_CheckExact(v))
            goto invalid;
    }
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
        } else if (rep != 1 || !items || level <= list_level)
            goto invalid;
        if (group && level >= item_level && !(item = PyDict_New()))
            goto fail;
        for (Py_ssize_t j = 0; j < width; j++) {
            long d = PyLong_AsLong(PyTuple_GET_ITEM(PyTuple_GET_ITEM(defs, j), i));
            long maximum = PyLong_AsLong(PyTuple_GET_ITEM(maxima, j));
            if (PyErr_Occurred())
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
