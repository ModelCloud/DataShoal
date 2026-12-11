# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

"""Bounded, standard-library implementation of the native template subset."""

from dataclasses import dataclass, field
from itertools import islice
from typing import NamedTuple

import pcre

_SPACE = " \t\n\r\f\v"
_BYTE_SPACE = _SPACE.encode("ascii")
_OPEN = pcre.compile(rb"\{([{%#])")
_WORD = pcre.compile(r"[A-Za-z_][A-Za-z_0-9]*")
_CLOSE = {b"{": b"}}", b"%": b"%}", b"#": b"#}"}
_MAX_SOURCE = 1 << 20
_MAX_BYTES = 16 << 20
_MAX_ITEMS = 262144
_MAX_DEPTH = 64
_MAX_STEPS = 1048576


class _Print(NamedTuple):
    path: tuple


class _Block(NamedTuple):
    kind: str
    path: tuple
    arg: str | bool
    body: tuple
    alternate: tuple


@dataclass
class _Frame:
    kind: str
    path: tuple
    arg: str | bool
    body: list = field(default_factory=list)
    alternate: list | None = None

    def emit(self, op):
        (self.body if self.alternate is None else self.alternate).append(op)


def _word(source):
    word = _WORD.match(source.lstrip(_SPACE))
    return (word.group(), word.string[word.end():]) if word else ("", source)


def _identifier(name):
    if not name or name[0] == "_" or _WORD.fullmatch(name) is None:
        raise ValueError("Expected a public template identifier")
    if len(name) > 128:
        raise ValueError("Template identifier exceeds 128 bytes")
    return name


def _path(source):
    if source.count(".") >= _MAX_DEPTH:
        raise ValueError("Template lookup has too many segments")
    return tuple(_identifier(part.strip(_SPACE)) for part in source.split("."))


def _statement(stack, source):
    name, rest = _word(source)
    if name in ("if", "for"):
        if len(stack) == _MAX_DEPTH + 1:
            raise ValueError("Template nesting limit exceeded")
        arg, after = _word(rest)
        if name == "if":
            arg, rest = arg == "not", after if arg == "not" else rest
        else:
            _identifier(arg)
            if arg == "loop":
                raise ValueError("The loop identifier is reserved")
            keyword, rest = _word(after)
            if keyword != "in":
                raise ValueError("Expected 'in' after the loop variable")
        stack.append(_Frame(name, _path(rest), arg))
        return
    if name not in ("else", "endif", "endfor"):
        raise ValueError("Unsupported template statement")
    if rest.strip(_SPACE):
        raise ValueError("Unsupported template expression")
    if len(stack) == 1:
        raise ValueError("Unexpected template block terminator")
    current = stack[-1]
    if name == "else":
        if current.alternate is not None:
            raise ValueError("Duplicate template else block")
        current.alternate = []
    else:
        if name != "end" + current.kind:
            raise ValueError("Mismatched template block terminator")
        stack.pop()
        stack[-1].emit(_Block(current.kind, current.path, current.arg, tuple(current.body),
                              tuple(current.alternate or ())))


def template_compile(source):
    if type(source) is not str:
        raise TypeError("Template source must be a str")
    if len(source) > _MAX_SOURCE or len(wire := source.encode("utf-8")) > _MAX_SOURCE:
        raise ValueError("Template source exceeds 1 MiB")
    # Byte positions let PyPcre resume without converting a Unicode offset
    # from the beginning of the source for each tag.
    wire = wire.replace(b"\r\n", b"\n").replace(b"\r", b"\n").removesuffix(b"\n")
    stack = [_Frame("", (), False)]
    cursor = tags = 0
    while (opening := _OPEN.search(wire, cursor)) is not None:
        tags += 1
        if tags > 32768:
            raise ValueError("Template has too many tags")
        kind = opening[1]
        body = opening.end()
        text = wire[cursor:opening.start()]
        if wire.startswith(b"-", body):
            body += 1
            text = text.rstrip(_BYTE_SPACE)
        if text:
            stack[-1].emit(text.decode("utf-8"))
        close = wire.find(_CLOSE[kind], body)
        if close < 0:
            raise ValueError("Unterminated template tag")
        trim = close > body and wire[close - 1] == ord("-")
        if kind == b"{":
            stack[-1].emit(_Print(_path(wire[body:close - trim].decode("utf-8"))))
        elif kind == b"%":
            _statement(stack, wire[body:close - trim].decode("utf-8"))
        cursor = close + 2
        if trim:
            while cursor < len(wire) and wire[cursor] in _BYTE_SPACE:
                cursor += 1
    if len(stack) != 1:
        raise ValueError("Unclosed template block")
    if cursor < len(wire):
        stack[0].emit(wire[cursor:].decode("utf-8"))
    return tuple(stack[0].body)


class _Context:
    def __init__(self, *, preserve_lists=False, preserve_aliases=False):
        self.items = 1
        self.text_bytes = self.dict_storage = 0
        self.preserve_lists = preserve_lists
        self.aliases = {} if preserve_aliases else None

    def _reserve(self, count):
        if count > _MAX_ITEMS - self.items:
            raise ValueError("Template context has too many items")
        self.items += count

    def _share(self, original, copied):
        if self.aliases is None:
            return copied
        # Record aliases only after traversal so depth and context budgets
        # still apply to every occurrence, including cyclic input.
        return self.aliases.setdefault(id(original), (original, copied))[1]

    def copy(self, value, depth=0):
        if depth == _MAX_DEPTH:
            raise ValueError("Template context nesting limit exceeded")
        kind = type(value)
        if kind is str:
            remaining = _MAX_BYTES - self.text_bytes
            if len(value) > remaining or (size := len(value.encode())) > remaining:
                raise ValueError("Template context text exceeds 16 MiB")
            self.text_bytes += size
            return value
        if kind is int:
            if not -(1 << 63) <= value < (1 << 63):
                raise ValueError("Template integers must fit signed 64 bits")
            return value
        if kind is bool or kind is float or value is None:
            return value
        if kind is dict:
            count = len(value)
            self._reserve(2 * count)
            # Some interpreters do not expose allocated dictionary storage.
            # The entry budget bounds copies on those runtimes.
            size_of = getattr(dict, "__sizeof__", None)
            if size_of is not None:
                try:
                    self.dict_storage += size_of(value)
                except TypeError:
                    pass
                if self.dict_storage > _MAX_BYTES:
                    raise ValueError("Template dictionary storage exceeds 16 MiB")
            entries = tuple(islice(value.items(), count + 1))
            if len(entries) != count:
                raise ValueError("Template dictionary changed during snapshot")
            copy = {}
            for key, entry in entries:
                if type(key) is not str:
                    raise TypeError("Template context keys must be strings")
                key = self.copy(key, depth + 1)
                copy[key] = self.copy(entry, depth + 1)
            return self._share(value, copy)
        if kind is list or kind is tuple:
            count = len(value)
            self._reserve(count)
            entries = tuple(islice(value, count + 1)) if kind is list else value
            if len(entries) != count:
                raise ValueError("Template sequence changed during snapshot")
            result = (self.copy(item, depth + 1) for item in entries)
            copied = list(result) if self.preserve_lists and kind is list else tuple(result)
            return self._share(value, copied)
        raise TypeError("Template data requires plain dicts, lists, tuples and scalars")


class _Render:
    def __init__(self, data):
        self.data = _Context().copy(data)
        self.out = bytearray()
        self.scopes = []
        self.steps = 0

    def step(self):
        self.steps += 1
        if self.steps > _MAX_STEPS:
            raise ValueError("Template render step limit exceeded")

    def lookup(self, path):
        name = path[0]
        try:
            for variable, item, loop in reversed(self.scopes):
                self.step()
                if name == "loop" or name == variable:
                    value = loop if name == "loop" else item
                    break
            else:
                value = self.data[name]
            for name in path[1:]:
                self.step()
                if type(value) is not dict:
                    raise TypeError("Dotted template lookup requires a dict")
                value = value[name]
        except KeyError:
            raise KeyError(f"Undefined template value {name!r}") from None
        return value

    def emit(self, value):
        remaining = _MAX_BYTES - len(self.out)
        if len(value) > remaining or len(encoded := value.encode()) > remaining:
            raise ValueError("Rendered template exceeds 16 MiB")
        self.out.extend(encoded)

    def run(self, blocks):
        for block in blocks:
            self.step()
            if type(block) is str:
                self.emit(block)
                continue
            value = self.lookup(block.path)
            if type(block) is _Print:
                if type(value) is dict or type(value) is tuple:
                    raise TypeError("Only scalar template values can be printed")
                self.emit(str(value))
            elif block.kind == "if":
                self.run(block.body if bool(value) != block.arg else block.alternate)
            else:
                if type(value) is not tuple:
                    raise TypeError("Template loops require a list or tuple")
                if not value:
                    self.run(block.alternate)
                count = len(value)
                for index, item in enumerate(value):
                    self.step()
                    loop = dict(index=index + 1, index0=index, first=index == 0, last=index == count - 1, length=count)
                    self.scopes.append((block.arg, item, loop))
                    self.run(block.body)
                    self.scopes.pop()


def template_render(program, context):
    if type(context) is not dict:
        raise TypeError("Template context must be a plain dict")
    render = _Render(context)
    render.run(program)
    return render.out.decode()
