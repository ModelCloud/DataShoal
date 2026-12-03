// SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

// Decode the compact-protocol subset used by Parquet. EOF lets callers retry
// a page header that exceeds the initial prefix using the streaming decoder.
typedef struct {
    const uint8_t *pos, *end;
    uint64_t budget;
} CompactReader;

static const uint8_t *compact_take(CompactReader *r, uint64_t n) {
    if (n > (uint64_t)(r->end - r->pos)) {
        PyErr_SetString(PyExc_EOFError, "Incomplete compact value");
        return NULL;
    }
    const uint8_t *p = r->pos;
    r->pos += n;
    return p;
}

static int compact_uint(CompactReader *r, uint64_t *out) {
    uint64_t value = 0;
    for (unsigned shift = 0; shift < 64; shift += 7) {
        const uint8_t *p = compact_take(r, 1);
        if (!p)
            return 0;
        if (shift == 63 && *p > 1)
            break;
        value |= (uint64_t)(*p & 127) << shift;
        if (*p < 128) {
            *out = value;
            return 1;
        }
    }
    pq_invalid("Invalid compact integer");
    return 0;
}

static PyObject *compact_value(CompactReader *r, int type, int depth) {
    uint64_t n;
    const uint8_t *p;
    if (depth > 64)
        return pq_invalid("Parquet metadata nested too deeply");
    switch (type) {
    case 1:
    case 2:
        return PyBool_FromLong(type == 1);
    case 3:
        p = compact_take(r, 1);
        return p ? PyLong_FromLong((int8_t)*p) : NULL;
    case 4:
    case 5:
    case 6:
        if (!compact_uint(r, &n))
            return NULL;
        return PyLong_FromLongLong((int64_t)(n >> 1) ^ -(int64_t)(n & 1));
    case 7: {
        p = compact_take(r, 8);
        if (!p)
            return NULL;
        double d = PyFloat_Unpack8((const char *)p, 1);
        return PyErr_Occurred() ? NULL : PyFloat_FromDouble(d);
    }
    case 8:
        if (!compact_uint(r, &n))
            return NULL;
        if (n > (64ULL << 20))
            return pq_invalid("Oversized metadata string");
        p = compact_take(r, n);
        return p ? PyBytes_FromStringAndSize((const char *)p, (Py_ssize_t)n) : NULL;
    case 9:
    case 10: {
        p = compact_take(r, 1);
        if (!p)
            return NULL;
        int subtype = *p & 15;
        n = *p >> 4;
        if (n == 15 && !compact_uint(r, &n))
            return NULL;
        if (n > r->budget || n > 1000000)
            return pq_invalid("Oversized metadata list");
        if (n > (uint64_t)(r->end - r->pos)) {
            PyErr_SetString(PyExc_EOFError, "Incomplete compact collection");
            return NULL;
        }
        r->budget -= n;
        PyObject *items = PyList_New((Py_ssize_t)n);
        if (!items)
            return NULL;
        for (Py_ssize_t i = 0; i < (Py_ssize_t)n; i++) {
            int type = subtype;
            if (subtype == 1 || subtype == 2) {
                p = compact_take(r, 1);
                if (!p) {
                    Py_DECREF(items);
                    return NULL;
                }
                type = *p;
                if (type != 1 && type != 2) {
                    Py_DECREF(items);
                    return pq_invalid("Invalid compact boolean");
                }
            }
            PyObject *value = compact_value(r, type, depth + 1);
            if (!value) {
                Py_DECREF(items);
                return NULL;
            }
            PyList_SET_ITEM(items, i, value);
        }
        return items;
    }
    case 12: {
        PyObject *fields = PyDict_New();
        if (!fields)
            return NULL;
        int last = 0;
        uint64_t seen = 0; // Field ids 0..63 are tracked without a dict probe.
        while ((p = compact_take(r, 1))) {
            int head = *p;
            if (!head)
                return fields;
            if (!r->budget) {
                pq_invalid("Oversized compact metadata");
                break;
            }
            r->budget--;
            if (head >> 4)
                last += head >> 4;
            else {
                if (!compact_uint(r, &n))
                    break;
                if (n > 65535) {
                    pq_invalid("Invalid compact field id");
                    break;
                }
                last = (int)(n >> 1) ^ -(int)(n & 1);
            }
            if (last > 32767) {
                pq_invalid("Invalid compact field id");
                break;
            }
            PyObject *key = PyLong_FromLong(last);
            if (!key)
                break;
            int duplicate;
            if (last >= 0 && last < 64) {
                duplicate = (seen >> last) & 1;
                seen |= UINT64_C(1) << last;
            } else
                duplicate = PyDict_Contains(fields, key);
            if (duplicate != 0) {
                Py_DECREF(key);
                pq_invalid("Duplicate compact field");
                break;
            }
            PyObject *value = compact_value(r, head & 15, depth + 1);
            int ok = value && PyDict_SetItem(fields, key, value) == 0;
            Py_XDECREF(value);
            Py_DECREF(key);
            if (!ok)
                break;
        }
        Py_DECREF(fields);
        return NULL;
    }
    default:
        return pq_invalid("Unsupported compact type");
    }
}

static PyObject *pq_fields(PyObject *self, PyObject *data) {
    if (!PyBytes_Check(data))
        return pq_invalid("Expected compact bytes");
    const uint8_t *start = (const uint8_t *)PyBytes_AS_STRING(data);
    CompactReader reader = {start, start + PyBytes_GET_SIZE(data), 1U << 20};
    PyObject *fields = compact_value(&reader, 12, 0);
    return fields ? Py_BuildValue("(Nn)", fields, (Py_ssize_t)(reader.pos - start)) : NULL;
}
