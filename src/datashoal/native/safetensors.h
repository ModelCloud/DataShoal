// SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

// A lexical preflight bounds JSON container sizes before CPython creates objects.
// The JSON decoder performs full grammar and duplicate-key validation afterwards.
static PyObject *st_header_limits(PyObject *self, PyObject *args) {
    PyObject *data;
    Py_ssize_t tensors, rank, metadata;
    if (!PyArg_ParseTuple(args, "Snnn", &data, &tensors, &rank, &metadata))
        return NULL;
    if (tensors < 0 || rank < 0 || metadata < 0) {
        PyErr_SetString(PyExc_ValueError, "Negative SafeTensors header limit");
        return NULL;
    }
    const unsigned char *p = (const unsigned char *)PyBytes_AS_STRING(data);
    const Py_ssize_t n = PyBytes_GET_SIZE(data);
    if (n > 100000000) {
        PyErr_SetString(PyExc_ValueError, "SafeTensors header exceeds 100 MB");
        return NULL;
    }
    Py_ssize_t commas[3] = {0}, depth = 0;
    int quoted = 0, large_object = 0, valid = 1;
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t i = 0; i < n && valid; i++) {
        unsigned char c = p[i];
        if (quoted) {
            if (c == '\\' && i + 1 < n)
                i++;
            else if (c == '"')
                quoted = 0;
        } else if (c == '"') {
            quoted = 1;
        } else if (c == '{' || c == '[') {
            if (depth == 3 || (c == '[') != (depth == 2))
                valid = 0;
            else
                commas[depth++] = 0;
        } else if (c == ',') {
            if (!depth) {
                valid = 0;
                continue;
            }
            Py_ssize_t count = ++commas[depth - 1];
            if ((depth == 1 && count > tensors) ||
                (depth == 2 && count >= (metadata > 3 ? metadata : 3)) ||
                (depth == 3 && count >= (rank > 2 ? rank : 2)))
                valid = 0;
        } else if (c == '}' || c == ']') {
            if (!depth || (c == ']') != (depth == 3)) {
                valid = 0;
                continue;
            }
            // Only the optional metadata object may have more than three fields.
            if (depth == 2 && commas[1] >= 3 && large_object++)
                valid = 0;
            depth--;
        }
    }
    Py_END_ALLOW_THREADS
    if (!valid || depth || quoted) {
        PyErr_SetString(PyExc_ValueError, "Malformed or excessive SafeTensors header structure");
        return NULL;
    }
    Py_RETURN_NONE;
}

#ifndef MS_WINDOWS
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

// The input descriptor is pinned and output private until success. Bounded positional
// reads handle truncation without mapping a missing page or sharing a cursor.
static PyObject *st_read_pinned(int fd, long long start, Py_ssize_t size, int writable, Py_ssize_t chunk) {
    struct stat info;
    if (fstat(fd, &info) != 0)
        return PyErr_SetFromErrno(PyExc_OSError);
    if (!S_ISREG(info.st_mode) || start < 0 || size < 0 || chunk <= 0 || start > info.st_size ||
        size > info.st_size - start) {
        PyErr_SetString(PyExc_ValueError, "Invalid SafeTensors payload extent");
        return NULL;
    }
    PyObject *out = writable ? PyByteArray_FromStringAndSize(NULL, size)
                             : PyBytes_FromStringAndSize(NULL, size);
    if (!out)
        return NULL;
    char *dest = writable ? PyByteArray_AS_STRING(out) : PyBytes_AS_STRING(out);
    int error = 0;
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t done = 0; done < size;) {
        size_t span = (size_t)(size - done);
        if (span > (size_t)chunk)
            span = (size_t)chunk;
        ssize_t count = pread(fd, dest + done, span, (off_t)start + done);
        if (count <= 0) {
            if (count < 0 && errno == EINTR)
                continue;
            error = count < 0 ? errno : EIO;
            break;
        }
        done += count;
    }
    Py_END_ALLOW_THREADS
    if (error) {
        Py_DECREF(out);
        errno = error;
        return PyErr_SetFromErrno(PyExc_OSError);
    }
    return out;
}

static PyObject *st_read(PyObject *self, PyObject *args) {
    int fd, writable;
    long long start;
    Py_ssize_t size, chunk = 8 * 1024 * 1024, limit = 1 << 30;
    if (!PyArg_ParseTuple(args, "iLnp|nn", &fd, &start, &size, &writable, &chunk, &limit))
        return NULL;
    if (limit < 0 || size > limit) {
        PyErr_SetString(PyExc_ValueError, "SafeTensors read exceeds materialization limit");
        return NULL;
    }
    if (chunk > 8 * 1024 * 1024)
        chunk = 8 * 1024 * 1024;
    int pinned = fcntl(fd, F_DUPFD_CLOEXEC, 0);
    if (pinned < 0)
        return PyErr_SetFromErrno(PyExc_OSError);
    PyObject *result = st_read_pinned(pinned, start, size, writable, chunk);
    close(pinned);
    return result;
}
#endif
