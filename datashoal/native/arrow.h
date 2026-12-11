// SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

// Arrow IPC byte arrays consist of signed little-endian offsets and an immutable payload.
static uint64_t arrow_offset(const uint8_t *data, int width) {
    uint64_t value = read32(data);
    if (width == 8)
        value |= (uint64_t)read32(data + 4) << 32;
    return value;
}

static int arrow_buffer(PyObject *object, Py_buffer *view) {
    if (PyBytes_CheckExact(object) || PyMemoryView_Check(object)) {
        if (PyObject_GetBuffer(object, view, PyBUF_SIMPLE) < 0)
            return 0;
        // Exporting a memoryview prevents releasing its immutable backing bytes.
        if (PyBytes_CheckExact(object) ||
            (PyMemoryView_GET_BASE(object) && PyBytes_CheckExact(PyMemoryView_GET_BASE(object))))
            return 1;
        PyBuffer_Release(view);
    }
    PyErr_SetString(PyExc_TypeError, "Arrow arrays require immutable byte buffers");
    return 0;
}

static PyObject *arrow_values(PyObject *Py_UNUSED(self), PyObject *args) {
    PyObject *offsets, *payload, *validity = Py_None, *result = NULL;
    int width, text;
    if (!PyArg_ParseTuple(args, "OOip|O:arrow_values", &offsets, &payload, &width, &text, &validity))
        return NULL;
    Py_buffer index = {0}, data = {0}, bitmap = {0};
    if (!arrow_buffer(offsets, &index))
        return NULL;
    if (!arrow_buffer(payload, &data)) {
        PyBuffer_Release(&index);
        return NULL;
    }
    if ((width != 4 && width != 8) || index.len < width || index.len % width ||
        index.len > (256 << 20) || data.len > (256 << 20)) {
        PyErr_SetString(PyExc_ValueError, "Invalid Arrow offset buffer");
        goto done;
    }

    const uint8_t *starts = index.buf;
    const char *bytes = data.buf;
    Py_ssize_t count = index.len / width - 1;
    const uint8_t *valid = NULL;
    if (validity != Py_None) {
        if (!arrow_buffer(validity, &bitmap))
            goto done;
        if (bitmap.len < (count + 7) / 8) {
            PyErr_SetString(PyExc_ValueError, "Missing Arrow validity bits");
            goto done;
        }
        valid = bitmap.buf;
    }
    uint64_t start = arrow_offset(starts, width);
    uint64_t end = arrow_offset(starts + count * width, width);
    if (end > (uint64_t)data.len || start > end)
        goto bad_offsets;
    for (Py_ssize_t i = 1; i < count; ++i) {
        uint64_t next = arrow_offset(starts + i * width, width);
        if (next < start || next > end)
            goto bad_offsets;
        start = next;
    }
    result = PyList_New(count);
    if (!result)
        goto done;
    start = arrow_offset(starts, width);
    for (Py_ssize_t i = 0; i < count; ++i) {
        uint64_t next = arrow_offset(starts + (i + 1) * width, width);
        Py_ssize_t length = (Py_ssize_t)(next - start);
        PyObject *value;
        if (valid && !(valid[i / 8] & (1u << (i % 8)))) {
            value = Py_NewRef(Py_None);
        } else {
            value = text ? PyUnicode_DecodeUTF8(bytes + start, length, NULL)
                         : PyBytes_FromStringAndSize(bytes + start, length);
        }
        if (!value) {
            Py_CLEAR(result);
            goto done;
        }
        PyList_SET_ITEM(result, i, value);
        start = next;
    }
    goto done;

bad_offsets:
    PyErr_SetString(PyExc_ValueError, "Invalid Arrow offsets");
done:
    PyBuffer_Release(&bitmap);
    PyBuffer_Release(&data);
    PyBuffer_Release(&index);
    return result;
}
