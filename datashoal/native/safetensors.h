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
    DS_NOGIL_BEGIN(n)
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
    DS_NOGIL_END
    if (!valid || depth || quoted) {
        PyErr_SetString(PyExc_ValueError, "Malformed or excessive SafeTensors header structure");
        return NULL;
    }
    Py_RETURN_NONE;
}

#ifndef MS_WINDOWS
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct {
    PyObject_HEAD
    void *address;
    Py_ssize_t length;
} StMapping;

typedef struct {
    PyObject *mapping_type;
} StModuleState;

static int st_mapping_buffer(PyObject *self, Py_buffer *view, int flags) {
    StMapping *mapping = (StMapping *)self;
    // Each export retains this owner for as long as it can access the address.
    return PyBuffer_FillInfo(view, self, mapping->address, mapping->length, 0, flags);
}

static void st_mapping_dealloc(PyObject *self) {
    StMapping *mapping = (StMapping *)self;
    PyTypeObject *type = Py_TYPE(self);
    munmap(mapping->address, (size_t)mapping->length);
    type->tp_free(self);
    Py_DECREF(type);
}

static PyType_Slot st_mapping_slots[] = {
    {Py_bf_getbuffer, st_mapping_buffer},
    {Py_tp_dealloc, st_mapping_dealloc},
    {0, NULL},
};

static PyType_Spec st_mapping_spec = {
    "datashoal._native._MappedWindow",
    sizeof(StMapping),
    0,
    Py_TPFLAGS_DEFAULT | Py_TPFLAGS_DISALLOW_INSTANTIATION | Py_TPFLAGS_IMMUTABLETYPE,
    st_mapping_slots,
};

static int st_mapping_init(PyObject *module) {
    StModuleState *state = PyModule_GetState(module);
    state->mapping_type = PyType_FromSpec(&st_mapping_spec);
    return state->mapping_type ? 0 : -1;
}

static int st_mapping_traverse(PyObject *module, visitproc visit, void *arg) {
    StModuleState *state = PyModule_GetState(module);
    if (state)
        Py_VISIT(state->mapping_type);
    return 0;
}

static int st_mapping_clear(PyObject *module) {
    StModuleState *state = PyModule_GetState(module);
    if (state)
        Py_CLEAR(state->mapping_type);
    return 0;
}

static PyObject *st_map_private(PyObject *self, PyObject *args) {
    int fd;
    long long offset;
    Py_ssize_t length;
    if (!PyArg_ParseTuple(args, "iLn:wire_map_private", &fd, &offset, &length))
        return NULL;
    if (offset < 0 || length <= 0) {
        PyErr_SetString(PyExc_ValueError, "Invalid SafeTensors mapping extent");
        return NULL;
    }
    // Pin the descriptor through both validation and mmap, then close it.
    int pinned = fcntl(fd, F_DUPFD_CLOEXEC, 0);
    if (pinned < 0)
        return PyErr_SetFromErrno(PyExc_OSError);
    struct stat info;
    if (fstat(pinned, &info) != 0) {
        int error = errno;
        close(pinned);
        errno = error;
        return PyErr_SetFromErrno(PyExc_OSError);
    }
    // The range check also proves that offset is representable as off_t.
    if (!S_ISREG(info.st_mode) || info.st_size < 0 || (uintmax_t)offset > (uintmax_t)info.st_size ||
        (uintmax_t)length > (uintmax_t)info.st_size - (uintmax_t)offset) {
        close(pinned);
        PyErr_SetString(PyExc_ValueError, "Invalid SafeTensors mapping extent");
        return NULL;
    }
    void *address = mmap(NULL, (size_t)length, PROT_READ | PROT_WRITE, MAP_PRIVATE, pinned, (off_t)offset);
    int error = errno;
    close(pinned);
    if (address == MAP_FAILED) {
        errno = error;
        return PyErr_SetFromErrno(PyExc_OSError);
    }
    StModuleState *state = PyModule_GetState(self);
    StMapping *mapping = PyObject_New(StMapping, (PyTypeObject *)state->mapping_type);
    if (!mapping) {
        munmap(address, (size_t)length);
        return NULL;
    }
    mapping->address = address;
    mapping->length = length;
#ifdef MADV_SEQUENTIAL
    (void)madvise(address, (size_t)length, MADV_SEQUENTIAL);
#endif
    return (PyObject *)mapping;
}

// Large reads split into this many positional readers at most. Each covers a
// disjoint, 2 MiB-aligned slice of the private destination.
enum { ST_READERS = 4 };
#define ST_PARALLEL_MIN ((Py_ssize_t)32 << 20)
#define ST_HUGE ((size_t)2 << 20)
#define ST_MAX_CHUNK ((Py_ssize_t)64 << 20)

typedef struct {
    int fd;
    char *dest;
    off_t offset;
    size_t size, chunk;
    int error;
} StSlice;

// Fill one slice. EOF before the end means the file shrank: report EIO.
static void *st_fill(void *arg) {
    StSlice *job = arg;
    for (size_t done = 0; done < job->size;) {
        size_t span = job->size - done;
        if (span > job->chunk)
            span = job->chunk;
        ssize_t count = pread(job->fd, job->dest + done, span, job->offset + (off_t)done);
        if (count <= 0) {
            if (count < 0 && errno == EINTR)
                continue;
            job->error = count < 0 ? errno : EIO;
            return NULL;
        }
        done += (size_t)count;
    }
    return NULL;
}

// Ask for transparent huge pages on the whole pages inside a fresh private
// buffer. This only changes the paging policy of memory this call owns and
// cuts first-touch page faults by up to 512x. Failure is harmless.
static void st_advise(char *dest, size_t size) {
#ifdef MADV_HUGEPAGE
    if (size < 2 * ST_HUGE)
        return;
    long page = sysconf(_SC_PAGESIZE);
    if (page <= 0)
        return;
    uintptr_t first = ((uintptr_t)dest + (uintptr_t)page - 1) & ~((uintptr_t)page - 1);
    uintptr_t last = ((uintptr_t)dest + size) & ~((uintptr_t)page - 1);
    if (last > first)
        (void)madvise((void *)first, last - first, MADV_HUGEPAGE);
#else
    (void)dest;
    (void)size;
#endif
}

// The input descriptor is pinned and output private until success. Bounded positional
// reads handle truncation without mapping a missing page or sharing a cursor.
// Helper threads touch only their slice of the private buffer and the pinned
// descriptor, never Python objects, and are joined before the GIL returns.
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
    StSlice jobs[ST_READERS];
    int readers = 1;
    if (size >= ST_PARALLEL_MIN) {
        readers = ST_READERS;
        if ((size_t)size / ST_HUGE < (size_t)readers)
            readers = (int)((size_t)size / ST_HUGE);
    }
    // Slice boundaries fall on 2 MiB multiples so readers fault distinct huge pages.
    size_t per = ((size_t)size / (size_t)readers + ST_HUGE - 1) & ~(ST_HUGE - 1);
    size_t offset = 0;
    for (int i = 0; i < readers; i++) {
        size_t span = (size_t)size - offset < per || i == readers - 1 ? (size_t)size - offset : per;
        jobs[i] = (StSlice){fd, dest + offset, (off_t)start + (off_t)offset, span, (size_t)chunk, 0};
        offset += span;
    }
    Py_BEGIN_ALLOW_THREADS
    st_advise(dest, (size_t)size);
    pthread_t threads[ST_READERS];
    int started[ST_READERS] = {0};
    if (readers > 1) {
        // Helpers inherit a fully blocked mask so process signals keep reaching
        // threads that run Python handlers.
        sigset_t all, previous;
        sigfillset(&all);
        int masked = pthread_sigmask(SIG_SETMASK, &all, &previous) == 0;
        for (int i = 1; i < readers; i++)
            started[i] = pthread_create(&threads[i], NULL, st_fill, &jobs[i]) == 0;
        if (masked)
            pthread_sigmask(SIG_SETMASK, &previous, NULL);
    }
    st_fill(&jobs[0]);
    // A slice whose helper could not start is read on this thread.
    for (int i = 1; i < readers; i++) {
        if (started[i])
            pthread_join(threads[i], NULL);
        else
            st_fill(&jobs[i]);
    }
    Py_END_ALLOW_THREADS
    int error = 0;
    for (int i = 0; i < readers && !error; i++)
        error = jobs[i].error;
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
    Py_ssize_t size, chunk = ST_MAX_CHUNK, limit = 1 << 30;
    if (!PyArg_ParseTuple(args, "iLnp|nn:wire_read", &fd, &start, &size, &writable, &chunk, &limit))
        return NULL;
    if (limit < 0 || size > limit) {
        PyErr_SetString(PyExc_ValueError, "SafeTensors read exceeds materialization limit");
        return NULL;
    }
    if (chunk > ST_MAX_CHUNK)
        chunk = ST_MAX_CHUNK;
    int pinned = fcntl(fd, F_DUPFD_CLOEXEC, 0);
    if (pinned < 0)
        return PyErr_SetFromErrno(PyExc_OSError);
    PyObject *result = st_read_pinned(pinned, start, size, writable, chunk);
    close(pinned);
    return result;
}
#endif
