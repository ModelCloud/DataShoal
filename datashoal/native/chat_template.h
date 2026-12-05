// SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

#define CHAT_MAX_SOURCE ((size_t)1 << 20)
#define CHAT_MAX_SEGMENTS ((size_t)32768)
#define CHAT_MAX_NESTING ((size_t)64)

static char chat_closing(char opening) {
    switch (opening) {
    case '(': return ')';
    case '[': return ']';
    case '{': return '}';
    default: return 0;
    }
}

static int chat_add_span(PyObject *spans, int kind, size_t start, size_t end) {
    if ((size_t)PyList_GET_SIZE(spans) == CHAT_MAX_SEGMENTS) {
        PyErr_SetString(PyExc_ValueError, "Chat template has too many source segments");
        return 0;
    }
    PyObject *span = Py_BuildValue("(inn)", kind, (Py_ssize_t)start, (Py_ssize_t)end);
    if (!span)
        return 0;
    int success = PyList_Append(spans, span) == 0;
    Py_DECREF(span);
    return success;
}

static PyObject *chat_template_segments(PyObject *Py_UNUSED(self), PyObject *source) {
    if (!PyBytes_CheckExact(source)) {
        PyErr_SetString(PyExc_TypeError, "Chat template source must be bytes");
        return NULL;
    }
    const size_t size = (size_t)PyBytes_GET_SIZE(source);
    if (size > CHAT_MAX_SOURCE) {
        PyErr_SetString(PyExc_ValueError, "Chat template source exceeds 1 MiB");
        return NULL;
    }
    const char *text = PyBytes_AS_STRING(source);
    PyObject *spans = PyList_New(0);
    if (!spans)
        return NULL;

    size_t start = 0, cursor = 0;
    while (size - cursor >= 2) {
        if (text[cursor] != '{' || (text[cursor + 1] != '{' &&
                                    text[cursor + 1] != '%' && text[cursor + 1] != '#')) {
            ++cursor;
            continue;
        }
        const int kind = text[cursor + 1];
        if (cursor != start && !chat_add_span(spans, 0, start, cursor))
            goto fail;
        cursor += 2;
        start = cursor;
        const char delimiter = kind == '{' ? '}' : (char)kind;
        char brackets[CHAT_MAX_NESTING], quote = 0;
        size_t depth = 0;
        for (; size - cursor >= 2; ++cursor) {
            const char current = text[cursor];
            if (kind != '#') {
                if (quote) {
                    if (current == '\\')
                        ++cursor;
                    else if (current == quote)
                        quote = 0;
                    continue;
                }
                if (current == '"' || current == '\'') {
                    quote = current;
                    continue;
                }
                const char closing = chat_closing(current);
                if (closing) {
                    if (depth == CHAT_MAX_NESTING)
                        goto malformed;
                    brackets[depth++] = closing;
                    continue;
                }
                if (depth && (current == ')' || current == ']' || current == '}')) {
                    if (current != brackets[--depth])
                        goto malformed;
                    continue;
                }
            }
            if (!depth && current == delimiter && text[cursor + 1] == '}')
                break;
        }
        if (size - cursor < 2 || !chat_add_span(spans, kind, start, cursor)) {
            if (!PyErr_Occurred())
                goto malformed;
            goto fail;
        }
        cursor += 2;
        start = cursor;
    }
    if (start < size && !chat_add_span(spans, 0, start, size))
        goto fail;
    return spans;

malformed:
    PyErr_SetString(PyExc_ValueError, "Malformed or deeply nested chat template tag");
fail:
    Py_DECREF(spans);
    return NULL;
}
