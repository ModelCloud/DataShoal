/* SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors */

#ifndef DATASHOAL_TEMPLATE_H
#define DATASHOAL_TEMPLATE_H

#include <string.h>

/* Limit both storage and work, including operations that emit no bytes. */
#define TPL_MAX_SOURCE (1024u * 1024u)
#define TPL_MAX_OUTPUT (16u * 1024u * 1024u)
#define TPL_MAX_CONTEXT (16u * 1024u * 1024u)
#define TPL_MAX_TAGS 32768u
#define TPL_MAX_DEPTH 64u
#define TPL_MAX_IDENTIFIER 128u
#define TPL_MAX_ITEMS 262144u
#define TPL_MAX_STEPS 1048576u
#define TPL_CAPSULE "datashoal.template"

typedef enum { TPL_TEXT, TPL_PRINT, TPL_IF, TPL_FOR } TplKind;

typedef struct {
    TplKind kind;
    size_t start, length; /* Text span inside the owning program's source. */
    size_t otherwise, end;
    int negate;
    PyObject *path, *name; /* Exact Unicode path segments and optional loop variable. */
} TplOp;

typedef struct {
    char *source;
    TplOp *ops;
    size_t count, capacity;
} TplProgram;

typedef struct {
    const char *cursor, *end;
} TplSpan;

typedef struct TplScope {
    const struct TplScope *parent;
    PyObject *name, *value, *loop; /* Borrowed from the program or render-local context. */
} TplScope;

typedef struct {
    size_t items, bytes, dict_storage;
} TplBudget;

typedef struct {
    char *data;
    size_t used, capacity, steps;
    PyObject *context, *loop_key;
} TplRender;

static void
tpl_free(TplProgram *program)
{
    for (size_t i = 0; i < program->count; ++i) {
        Py_XDECREF(program->ops[i].path);
        Py_XDECREF(program->ops[i].name);
    }
    PyMem_Free(program->ops);
    PyMem_Free(program->source);
    PyMem_Free(program);
}

static void
tpl_capsule_free(PyObject *capsule)
{
    TplProgram *program = PyCapsule_GetPointer(capsule, TPL_CAPSULE);
    if (program)
        tpl_free(program);
    else
        PyErr_Clear();
}

static int
tpl_error(const char *message)
{
    PyErr_SetString(PyExc_ValueError, message);
    return 0;
}

/* UTF-8 size of an exact str, or -1 with UnicodeEncodeError for lone surrogates. */
static Py_ssize_t
tpl_utf8_size(PyObject *text)
{
    Py_ssize_t size = ds_utf8_size(text);
    if (size < 0) {
        PyObject *encoded = PyUnicode_AsEncodedString(text, "utf-8", "strict");
        if (encoded) {
            Py_DECREF(encoded);
            PyErr_SetString(PyExc_ValueError, "Template text is not valid UTF-8");
        }
    }
    return size;
}

static int
tpl_space(char c)
{
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}

static int
tpl_name_start(char c)
{
    return c == '_' || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

static void
tpl_skip_space(TplSpan *span)
{
    while (span->cursor < span->end && tpl_space(*span->cursor))
        ++span->cursor;
}

static TplSpan
tpl_word(TplSpan *span)
{
    tpl_skip_space(span);
    TplSpan word = {span->cursor, span->cursor};
    if (span->cursor < span->end && tpl_name_start(*span->cursor)) {
        do {
            ++span->cursor;
        } while (span->cursor < span->end &&
                 (tpl_name_start(*span->cursor) || (*span->cursor >= '0' && *span->cursor <= '9')));
        word.end = span->cursor;
    }
    return word;
}

static int
tpl_is(TplSpan word, const char *value)
{
    size_t length = strlen(value);
    return (size_t)(word.end - word.cursor) == length && memcmp(word.cursor, value, length) == 0;
}

static PyObject *
tpl_identifier(TplSpan word)
{
    if (word.cursor == word.end || *word.cursor == '_') {
        tpl_error("Expected a public template identifier");
        return NULL;
    }
    if (word.end - word.cursor > TPL_MAX_IDENTIFIER) {
        tpl_error("Template identifier exceeds 128 bytes");
        return NULL;
    }
    return PyUnicode_DecodeASCII(word.cursor, word.end - word.cursor, NULL);
}

static PyObject *
tpl_path(TplSpan *span)
{
    PyObject *parts = PyList_New(0);
    if (!parts)
        return NULL;
    for (;;) {
        if (PyList_GET_SIZE(parts) == TPL_MAX_DEPTH) {
            tpl_error("Template lookup has too many segments");
            break;
        }
        PyObject *part = tpl_identifier(tpl_word(span));
        if (!part)
            break;
        int inserted = PyList_Append(parts, part);
        Py_DECREF(part);
        if (inserted < 0)
            break;
        tpl_skip_space(span);
        if (span->cursor == span->end || *span->cursor != '.') {
            PyObject *result = PyList_AsTuple(parts);
            Py_DECREF(parts);
            return result;
        }
        ++span->cursor;
    }
    Py_DECREF(parts);
    return NULL;
}

static TplOp *
tpl_add(TplProgram *program, TplKind kind)
{
    if (program->count == program->capacity) {
        if (program->capacity == 2 * TPL_MAX_TAGS + 1) {
            tpl_error("Template has too many operations");
            return NULL;
        }
        size_t capacity = program->capacity ? 2 * program->capacity : 16;
        if (capacity > 2 * TPL_MAX_TAGS + 1)
            capacity = 2 * TPL_MAX_TAGS + 1;
        TplOp *ops = PyMem_Realloc(program->ops, capacity * sizeof(*ops));
        if (!ops) {
            PyErr_NoMemory();
            return NULL;
        }
        program->ops = ops;
        program->capacity = capacity;
    }
    TplOp *op = &program->ops[program->count];
    *op = (TplOp){.kind = kind, .otherwise = SIZE_MAX};
    ++program->count;
    return op;
}

static int
tpl_text(TplProgram *program, const char *start, const char *end)
{
    if (start == end)
        return 1;
    TplOp *op = tpl_add(program, TPL_TEXT);
    if (!op)
        return 0;
    op->start = (size_t)(start - program->source);
    op->length = (size_t)(end - start);
    return 1;
}

static int
tpl_end_of_tag(TplSpan *span)
{
    tpl_skip_space(span);
    return span->cursor == span->end || tpl_error("Unsupported template expression");
}

static int
tpl_statement(TplProgram *program, TplSpan *span, size_t *blocks, size_t *depth)
{
    TplSpan keyword = tpl_word(span);
    if (tpl_is(keyword, "else") || tpl_is(keyword, "endif") || tpl_is(keyword, "endfor")) {
        if (!tpl_end_of_tag(span))
            return 0;
        if (!*depth)
            return tpl_error("Unexpected template block terminator");
        TplOp *op = &program->ops[blocks[*depth - 1]];
        if (tpl_is(keyword, "else")) {
            if (op->otherwise != SIZE_MAX)
                return tpl_error("Duplicate template else block");
            op->otherwise = program->count;
            return 1;
        }
        if ((op->kind == TPL_IF) != tpl_is(keyword, "endif"))
            return tpl_error("Mismatched template block terminator");
        op->end = program->count;
        if (op->otherwise == SIZE_MAX)
            op->otherwise = op->end;
        --*depth;
        return 1;
    }

    int is_if = tpl_is(keyword, "if");
    if (!is_if && !tpl_is(keyword, "for"))
        return tpl_error("Unsupported template statement");
    if (*depth == TPL_MAX_DEPTH)
        return tpl_error("Template nesting limit exceeded");
    size_t index = program->count;
    TplOp *op = tpl_add(program, is_if ? TPL_IF : TPL_FOR);
    if (!op)
        return 0;
    if (is_if) {
        TplSpan test = *span;
        if (tpl_is(tpl_word(&test), "not")) {
            *span = test;
            op->negate = 1;
        }
    } else {
        TplSpan name = tpl_word(span);
        if (tpl_is(name, "loop"))
            return tpl_error("The loop identifier is reserved");
        op->name = tpl_identifier(name);
        if (!op->name)
            return 0;
        if (!tpl_is(tpl_word(span), "in"))
            return tpl_error("Expected 'in' after the loop variable");
    }
    op->path = tpl_path(span);
    if (!op->path || !tpl_end_of_tag(span))
        return 0;
    blocks[(*depth)++] = index;
    return 1;
}

static int
tpl_parse(TplProgram *program, size_t length)
{
    const char *cursor = program->source;
    const char *end = cursor + length;
    size_t blocks[TPL_MAX_DEPTH];
    size_t depth = 0, tags = 0;
    while (cursor < end) {
        const char *open = cursor;
        while (end - open >= 2 &&
               (*open != '{' || (open[1] != '{' && open[1] != '%' && open[1] != '#')))
            ++open;
        if (end - open < 2) {
            if (!tpl_text(program, cursor, end))
                return 0;
            break;
        }
        if (tags == TPL_MAX_TAGS)
            return tpl_error("Template has too many tags");
        ++tags;
        char kind = open[1];
        char close_char = kind == '{' ? '}' : kind;
        const char *body = open + 2;
        const char *text_end = open;
        if (body < end && *body == '-') {
            ++body;
            while (text_end > cursor && tpl_space(text_end[-1]))
                --text_end;
        }
        if (!tpl_text(program, cursor, text_end))
            return 0;
        const char *close = body;
        while (end - close >= 2 && (*close != close_char || close[1] != '}'))
            ++close;
        if (end - close < 2)
            return tpl_error("Unterminated template tag");
        int trim = close > body && close[-1] == '-';
        TplSpan span = {body, close - trim};
        if (kind == '{') {
            TplOp *op = tpl_add(program, TPL_PRINT);
            if (!op)
                return 0;
            op->path = tpl_path(&span);
            if (!op->path || !tpl_end_of_tag(&span))
                return 0;
        } else if (kind == '%' && !tpl_statement(program, &span, blocks, &depth)) {
            return 0;
        }
        cursor = close + 2;
        if (trim) {
            while (cursor < end && tpl_space(*cursor))
                ++cursor;
        }
    }
    return !depth || tpl_error("Unclosed template block");
}

static PyObject *
tpl_compile(PyObject *Py_UNUSED(self), PyObject *source)
{
    if (!PyUnicode_CheckExact(source)) {
        PyErr_SetString(PyExc_TypeError, "Template source must be a str");
        return NULL;
    }
    if (PyUnicode_GET_LENGTH(source) > TPL_MAX_SOURCE) {
        tpl_error("Template source exceeds 1 MiB");
        return NULL;
    }
    /* Encode into the program's own buffer; never cache UTF-8 on the caller's str. */
    Py_ssize_t size = tpl_utf8_size(source);
    if (size < 0)
        return NULL;
    if (size > TPL_MAX_SOURCE) {
        tpl_error("Template source exceeds 1 MiB");
        return NULL;
    }
    TplProgram *program = PyMem_Calloc(1, sizeof(*program));
    if (!program)
        return PyErr_NoMemory();
    program->source = PyMem_Malloc(size ? (size_t)size : 1);
    if (!program->source) {
        tpl_free(program);
        return PyErr_NoMemory();
    }
    char *bytes = program->source;
    (void)ds_utf8_encode(source, (uint8_t *)bytes);
    /* Normalize newlines in place; the write cursor never passes the read cursor. */
    size_t used = 0;
    for (Py_ssize_t i = 0; i < size; ++i) {
        char ch = bytes[i];
        if (ch == '\r') {
            if (i + 1 < size && bytes[i + 1] == '\n')
                ++i;
            ch = '\n';
        }
        program->source[used++] = ch;
    }
    if (used && program->source[used - 1] == '\n')
        --used;
    PyObject *capsule = tpl_parse(program, used) ? PyCapsule_New(program, TPL_CAPSULE, tpl_capsule_free) : NULL;
    if (!capsule)
        tpl_free(program);
    return capsule;
}

typedef struct {
    PyObject *key, *value;
} TplDictEntry;

_Static_assert(2 * TPL_MAX_TAGS + 1 <= SIZE_MAX / sizeof(TplOp), "template op allocation must fit size_t");
_Static_assert(TPL_MAX_ITEMS <= SIZE_MAX / sizeof(TplDictEntry), "template dict allocation must fit size_t");

static int
tpl_reserve_items(TplBudget *budget, size_t count, size_t per_entry)
{
    if (count > (TPL_MAX_ITEMS - budget->items) / per_entry)
        return tpl_error("Template context has too many items");
    budget->items += count * per_entry;
    return 1;
}

static PyObject *tpl_copy(PyObject *value, TplBudget *budget, size_t depth);

static PyObject *
tpl_copy_dict(PyObject *value, TplBudget *budget, size_t depth)
{
    TplDictEntry *entries = NULL;
    size_t count = 0, taken = 0;
    /* Pin strong references while the dict is locked. Defer validation and all
       decrefs until after the lock. Never hash keys from the caller's dict. */
#if PY_VERSION_HEX >= 0x030d0000
    Py_BEGIN_CRITICAL_SECTION(value);
#endif
    PyObject *storage = PyObject_CallMethod(value, "__sizeof__", NULL);
    if (storage) {
        Py_ssize_t bytes = PyLong_AsSsize_t(storage);
        Py_DECREF(storage);
        if (bytes < 0) {
            if (!PyErr_Occurred())
                tpl_error("Invalid template dictionary storage size");
        } else if ((size_t)bytes > TPL_MAX_CONTEXT - budget->dict_storage) {
            tpl_error("Template dictionary storage exceeds 16 MiB");
        } else {
            count = (size_t)PyDict_Size(value);
            if (tpl_reserve_items(budget, count, 2)) {
                budget->dict_storage += (size_t)bytes;
                entries = PyMem_Malloc((count ? count : 1) * sizeof(*entries));
                if (!entries) {
                    PyErr_NoMemory();
                } else {
                    Py_ssize_t position = 0;
                    PyObject *key, *entry;
                    while (taken < count && PyDict_Next(value, &position, &key, &entry)) {
                        entries[taken] = (TplDictEntry){Py_NewRef(key), Py_NewRef(entry)};
                        ++taken;
                    }
                }
            }
        }
    }
#if PY_VERSION_HEX >= 0x030d0000
    Py_END_CRITICAL_SECTION();
#endif
    if (!entries)
        return NULL;

    PyObject *copy = NULL;
    if (taken == count)
        copy = PyDict_New();
    else
        tpl_error("Template dictionary changed during snapshot");
    for (size_t i = 0; i < taken; ++i) {
        PyObject *key = entries[i].key;
        PyObject *entry = entries[i].value;
        if (copy && !PyUnicode_CheckExact(key)) {
            PyErr_SetString(PyExc_TypeError, "Template context keys must be strings");
            Py_CLEAR(copy);
        }
        if (copy) {
            PyObject *checked_key = tpl_copy(key, budget, depth + 1);
            PyObject *checked_entry = checked_key ? tpl_copy(entry, budget, depth + 1) : NULL;
            if (!checked_entry || PyDict_SetItem(copy, checked_key, checked_entry) < 0)
                Py_CLEAR(copy);
            Py_XDECREF(checked_entry);
            Py_XDECREF(checked_key);
        }
        Py_DECREF(entry);
        Py_DECREF(key);
    }
    PyMem_Free(entries);
    return copy;
}

/* Snapshot the data into private exact containers before doing any lookup or conversion. */
static PyObject *
tpl_copy(PyObject *value, TplBudget *budget, size_t depth)
{
    if (depth == TPL_MAX_DEPTH) {
        tpl_error("Template context nesting limit exceeded");
        return NULL;
    }
    if (PyUnicode_CheckExact(value)) {
        if ((size_t)PyUnicode_GET_LENGTH(value) > TPL_MAX_CONTEXT - budget->bytes) {
            tpl_error("Template context text exceeds 16 MiB");
            return NULL;
        }
        /* Count UTF-8 bytes without attaching a cached UTF-8 copy to the
           caller's string, which would outlive the render. */
        Py_ssize_t size = tpl_utf8_size(value);
        if (size < 0)
            return NULL;
        if ((size_t)size > TPL_MAX_CONTEXT - budget->bytes) {
            tpl_error("Template context text exceeds 16 MiB");
            return NULL;
        }
        budget->bytes += (size_t)size;
        return Py_NewRef(value);
    }
    if (PyLong_CheckExact(value)) {
        /* Bound decimal conversion even if CPython's digit cap has been disabled. */
        int overflow;
        (void)PyLong_AsLongLongAndOverflow(value, &overflow);
        if (overflow) {
            tpl_error("Template integers must fit signed 64 bits");
            return NULL;
        }
        if (PyErr_Occurred())
            return NULL;
        return Py_NewRef(value);
    }
    if (PyFloat_CheckExact(value) || PyBool_Check(value) || value == Py_None)
        return Py_NewRef(value);

    if (PyDict_CheckExact(value))
        return tpl_copy_dict(value, budget, depth);

    if (PyList_CheckExact(value) || PyTuple_CheckExact(value)) {
        PyObject *sequence = NULL;
        if (PyTuple_CheckExact(value)) {
            if (tpl_reserve_items(budget, (size_t)PyTuple_GET_SIZE(value), 1))
                sequence = Py_NewRef(value);
        } else {
#if PY_VERSION_HEX >= 0x030d0000
            Py_BEGIN_CRITICAL_SECTION(value);
#endif
            if (tpl_reserve_items(budget, (size_t)PyList_Size(value), 1))
                sequence = PyList_AsTuple(value);
#if PY_VERSION_HEX >= 0x030d0000
            Py_END_CRITICAL_SECTION();
#endif
        }
        if (!sequence)
            return NULL;
        Py_ssize_t length = PyTuple_GET_SIZE(sequence);
        PyObject *copy = PyTuple_New(length);
        for (Py_ssize_t i = 0; copy && i < length; ++i) {
            PyObject *item = tpl_copy(PyTuple_GET_ITEM(sequence, i), budget, depth + 1);
            if (item)
                PyTuple_SET_ITEM(copy, i, item);
            else
                Py_CLEAR(copy);
        }
        Py_DECREF(sequence);
        return copy;
    }

    PyErr_SetString(PyExc_TypeError, "Template data requires plain dicts, lists, tuples and scalars");
    return NULL;
}

static int
tpl_step(TplRender *render)
{
    if (render->steps == TPL_MAX_STEPS)
        return tpl_error("Template render step limit exceeded");
    ++render->steps;
    return 1;
}

static PyObject *
tpl_lookup(TplRender *render, PyObject *path, const TplScope *scope)
{
    PyObject *name = PyTuple_GET_ITEM(path, 0);
    PyObject *value = NULL;
    for (const TplScope *frame = scope; frame; frame = frame->parent) {
        if (!tpl_step(render))
            return NULL;
        if (PyUnicode_Compare(name, render->loop_key) == 0) {
            value = frame->loop;
            break;
        }
        if (PyUnicode_Compare(name, frame->name) == 0) {
            value = frame->value;
            break;
        }
    }
    if (!value)
        value = PyDict_GetItemWithError(render->context, name);
    for (Py_ssize_t i = 1; value && i < PyTuple_GET_SIZE(path); ++i) {
        if (!tpl_step(render))
            return NULL;
        name = PyTuple_GET_ITEM(path, i);
        if (!PyDict_CheckExact(value)) {
            PyErr_SetString(PyExc_TypeError, "Dotted template lookup requires a dict");
            return NULL;
        }
        value = PyDict_GetItemWithError(value, name);
    }
    if (!value && !PyErr_Occurred())
        PyErr_Format(PyExc_KeyError, "Undefined template value %R", name);
    return value;
}

/* Reserve output space for length more bytes; the caller writes them. */
static int
tpl_reserve(TplRender *render, size_t length)
{
    if (length > TPL_MAX_OUTPUT - render->used)
        return tpl_error("Rendered template exceeds 16 MiB");
    size_t required = render->used + length;
    if (required > render->capacity) {
        size_t capacity = render->capacity ? 2 * render->capacity : 256;
        if (capacity < required)
            capacity = required;
        if (capacity > TPL_MAX_OUTPUT)
            capacity = TPL_MAX_OUTPUT;
        char *data = PyMem_Realloc(render->data, capacity);
        if (!data) {
            PyErr_NoMemory();
            return 0;
        }
        render->data = data;
        render->capacity = capacity;
    }
    return 1;
}

static int
tpl_emit(TplRender *render, const char *text, size_t length)
{
    if (!length)
        return 1;
    if (!tpl_reserve(render, length))
        return 0;
    memcpy(render->data + render->used, text, length);
    render->used += length;
    return 1;
}

static int
tpl_emit_value(TplRender *render, PyObject *value)
{
    if (PyDict_CheckExact(value) || PyTuple_CheckExact(value)) {
        PyErr_SetString(PyExc_TypeError, "Only scalar template values can be printed");
        return 0;
    }
    PyObject *text = PyObject_Str(value);
    if (!text)
        return 0;
    /* Encode straight into the output instead of through a cached UTF-8
       copy, which for str values would stay attached to the caller's data. */
    Py_ssize_t size = PyUnicode_CheckExact(text) ? tpl_utf8_size(text) : -1;
    if (size < 0 && !PyErr_Occurred())
        PyErr_SetString(PyExc_TypeError, "Template value did not convert to str");
    int ok = size >= 0 && (!size || tpl_reserve(render, (size_t)size));
    if (ok && size) {
        uint8_t *start = (uint8_t *)render->data + render->used;
        render->used += (size_t)(ds_utf8_encode(text, start) - start);
    }
    Py_DECREF(text);
    return ok;
}

static int
tpl_run(const TplProgram *program, TplRender *render, size_t start, size_t end, const TplScope *scope)
{
    /* Program block boundaries are fixed by the parser and its depth limit. */
    for (size_t index = start; index < end;) {
        if (!tpl_step(render))
            return 0;
        const TplOp *op = &program->ops[index++];
        if (op->kind == TPL_TEXT) {
            if (!tpl_emit(render, program->source + op->start, op->length))
                return 0;
            continue;
        }
        PyObject *value = tpl_lookup(render, op->path, scope);
        if (!value)
            return 0;
        if (op->kind == TPL_PRINT) {
            if (!tpl_emit_value(render, value))
                return 0;
            continue;
        }
        if (op->kind == TPL_IF) {
            int truth = PyObject_IsTrue(value);
            if (truth < 0)
                return 0;
            int match = truth != op->negate;
            if (!tpl_run(program, render, match ? index : op->otherwise,
                         match ? op->otherwise : op->end, scope))
                return 0;
        } else {
            if (!PyTuple_CheckExact(value)) {
                PyErr_SetString(PyExc_TypeError, "Template loops require a list or tuple");
                return 0;
            }
            Py_ssize_t count = PyTuple_GET_SIZE(value);
            if (!count && !tpl_run(program, render, op->otherwise, op->end, scope))
                return 0;
            for (Py_ssize_t i = 0; i < count; ++i) {
                if (!tpl_step(render))
                    return 0;
                PyObject *loop = Py_BuildValue("{s:n,s:n,s:O,s:O,s:n}",
                    "index", i + 1, "index0", i, "first", i == 0 ? Py_True : Py_False,
                    "last", i == count - 1 ? Py_True : Py_False, "length", count);
                if (!loop)
                    return 0;
                TplScope nested = {scope, op->name, PyTuple_GET_ITEM(value, i), loop};
                int ok = tpl_run(program, render, index, op->otherwise, &nested);
                Py_DECREF(loop);
                if (!ok)
                    return 0;
            }
        }
        index = op->end;
    }
    return 1;
}

static PyObject *
tpl_render(PyObject *Py_UNUSED(self), PyObject *args)
{
    PyObject *capsule, *context;
    if (!PyArg_ParseTuple(args, "OO:template_render", &capsule, &context))
        return NULL;
    const TplProgram *program = PyCapsule_GetPointer(capsule, TPL_CAPSULE);
    if (!program)
        return NULL;
    if (!PyDict_CheckExact(context)) {
        PyErr_SetString(PyExc_TypeError, "Template context must be a plain dict");
        return NULL;
    }
    TplBudget budget = {.items = 1};
    TplRender render = {0};
    render.context = tpl_copy(context, &budget, 0);
    if (!render.context)
        return NULL;
    render.loop_key = PyUnicode_FromString("loop");
    PyObject *result = NULL;
    if (render.loop_key && tpl_run(program, &render, 0, program->count, NULL))
        result = PyUnicode_DecodeUTF8(render.data ? render.data : "", (Py_ssize_t)render.used, NULL);
    Py_XDECREF(render.loop_key);
    Py_DECREF(render.context);
    PyMem_Free(render.data);
    return result;
}

#endif
