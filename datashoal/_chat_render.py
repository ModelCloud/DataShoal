# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

"""Evaluate DataShoal's chat syntax tree against data-only render contexts."""

import json
import operator
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime

from ._template_fallback import _MAX_BYTES, _MAX_DEPTH, _MAX_ITEMS, _MAX_STEPS, _Context


class _Undefined:
    def __bool__(self):
        return False

    def __str__(self):
        return ""

    def __repr__(self):
        return "Undefined"


_UNDEFINED = _Undefined()
_CONSTANTS = {"true": True, "false": False, "none": None}
_OPERATORS = {
    "==": operator.eq,
    "!=": operator.ne,
    "<": operator.lt,
    ">": operator.gt,
    "<=": operator.le,
    ">=": operator.ge,
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "/": operator.truediv,
    "//": operator.floordiv,
    "%": operator.mod,
    "**": operator.pow,
}
_GLOBALS = {"namespace", "dict", "range", "raise_exception", "strftime_now"}
_STRING_METHODS = {
    "strip",
    "lstrip",
    "rstrip",
    "startswith",
    "endswith",
    "split",
    "rsplit",
    "lower",
    "upper",
    "replace",
    "capitalize",
    "count",
    "find",
    "rfind",
}
_DICT_METHODS = {"get", "items", "keys", "values"}


class _Break(Exception):
    pass


class _Continue(Exception):
    pass


class _Namespace(dict):
    pass


@dataclass(frozen=True)
class _Callable:
    name: str
    receiver: object = None


@dataclass(frozen=True)
class _Macro:
    parameters: tuple
    body: tuple
    scopes: tuple
    name: str
    specials: frozenset


class _LazyItems(Iterator):
    """A single-use, renderer-owned iterable."""

    def __init__(self, iterator):
        self.iterator = iterator

    def __next__(self):
        return next(self.iterator)


_NO_LOOKAHEAD = object()
_LOOP_END = object()


class _Loop(Iterator):
    def __init__(self, values, depth):
        self.iterator = iter(values)
        self.size = None if type(values) is _LazyItems else len(values)
        self.depth = depth
        self.index = -1
        self.previous = None
        self.item = self.previous_item = _UNDEFINED
        self.lookahead = _NO_LOOKAHEAD

    def _peek(self):
        if self.lookahead is _NO_LOOKAHEAD:
            self.lookahead = next(self.iterator, _LOOP_END)
        return self.lookahead

    def __next__(self):
        item = self._peek()
        if item is _LOOP_END:
            raise StopIteration
        self.lookahead = _NO_LOOKAHEAD
        self.previous_item, self.item = self.item, item
        self.index += 1
        return item

    def _length(self):
        if self.size is None:
            tail = list(self.iterator)
            self.iterator = iter(tail)
            has_lookahead = self.lookahead is not _NO_LOOKAHEAD and self.lookahead is not _LOOP_END
            self.size = self.index + 1 + len(tail) + has_lookahead
        return self.size

    def member(self, name):
        if name in {"cycle", "changed"}:
            return _Callable(name, self)
        if name == "last":
            return self._peek() is _LOOP_END
        if name == "nextitem":
            item = self._peek()
            return _UNDEFINED if item is _LOOP_END else item
        if name == "length":
            return self._length()
        if name in {"revindex", "revindex0"}:
            return self._length() - self.index - (name == "revindex0")
        return {
            "index0": self.index,
            "index": self.index + 1,
            "first": self.index == 0,
            "depth": self.depth,
            "depth0": self.depth - 1,
            "previtem": self.previous_item,
        }.get(name, _UNDEFINED)


class _Render:
    def __init__(self, data):
        self.scopes = [_Context(preserve_lists=True, preserve_aliases=True).copy(data)]
        self.output = bytearray()
        self.steps = self.depth = 0
        self.macro_specials = {}

    def charge(self, cost=1):
        self.steps += cost
        if self.steps > _MAX_STEPS:
            raise ValueError("Chat template render work limit exceeded")

    @contextmanager
    def nested(self):
        if self.depth >= _MAX_DEPTH:
            raise ValueError("Chat template render nesting limit exceeded")
        self.depth += 1
        try:
            yield
        finally:
            self.depth -= 1

    @contextmanager
    def scope(self, data):
        self.scopes.append(data)
        try:
            yield
        finally:
            self.scopes.pop()

    def text(self, value):
        if type(value) in (_Macro, _Callable, _Loop, _Namespace, _LazyItems):
            raise ValueError("Cannot output a chat template callable or namespace")
        if type(value) in (dict, tuple, list):
            self.measure(value, representation=True)
        text = str(value)
        if len(text) > _MAX_BYTES:
            raise ValueError("Chat template text exceeds 16 MiB")
        self.charge(1 + len(text) // 64)
        return text

    def measure(self, value, *, representation=False):
        """Bound structural work before hashing, comparing or formatting data."""
        pending = [(value, 0)]
        size = 0
        while pending:
            value, depth = pending.pop()
            kind = type(value)
            self.charge()
            if depth >= _MAX_DEPTH:
                raise ValueError("Chat template value nesting limit exceeded")
            if kind is str:
                size += (4 if representation else 1) * len(value) + 2
                self.charge(len(value) // 32)
            elif kind in (tuple, list, dict):
                count = len(value) * (2 if kind is dict else 1)
                self.charge(count)
                if len(pending) + count > _MAX_ITEMS:
                    raise ValueError(
                        "Chat template intermediate value has too many items"
                    )
                if kind is dict:
                    pending.extend(
                        (entry, depth + 1) for pair in value.items() for entry in pair
                    )
                else:
                    pending.extend((entry, depth + 1) for entry in value)
                size += 2 + count * 2
            elif kind in (_Macro, _Callable, _Loop, _Namespace, _LazyItems):
                raise ValueError(
                    "Cannot format or compare an internal chat template object"
                )
            else:
                size += 100
            if representation and size > _MAX_BYTES:
                raise ValueError("Chat template representation exceeds 16 MiB")

    def emit(self, value):
        text = self.text(value)
        encoded = text.encode()
        if len(encoded) > _MAX_BYTES - len(self.output):
            raise ValueError("Rendered chat template exceeds 16 MiB")
        self.output.extend(encoded)

    def capture(self, body):
        previous = self.output
        self.output = bytearray()
        try:
            self.run(body)
            return self.output.decode()
        finally:
            self.output = previous

    def resolve(self, name):
        for frame in reversed(self.scopes):
            if name in frame:
                return frame[name]
        return _Callable(name) if name in _GLOBALS else _UNDEFINED

    def member(self, value, name, *, allow_mapping_key=True):
        if name.startswith("_"):
            return _UNDEFINED
        kind = type(value)
        if kind is dict:
            if name in _DICT_METHODS:
                return _Callable(name, value)
            return value.get(name, _UNDEFINED) if allow_mapping_key else _UNDEFINED
        if kind is _Namespace:
            return value.get(name, _UNDEFINED)
        if kind is str and name in _STRING_METHODS:
            return _Callable(name, value)
        if kind is _Loop:
            return value.member(name)
        if kind is _Undefined:
            raise ValueError(
                f"Cannot read {name!r} from an undefined chat template value"
            )
        return _UNDEFINED

    def item(self, value, key):
        if type(value) in (dict, _Namespace, str, list, tuple, range):
            try:
                if type(key) is tuple:
                    self.measure(key)
                if type(key) is slice:
                    start, stop, stride = key.indices(len(value))
                    self.charge(1 + len(range(start, stop, stride)) // 16)
                return value[key]
            except (IndexError, KeyError, TypeError):
                pass
        return self.member(value, key) if type(key) is str else _UNDEFINED

    def tuple_value(self, nodes):
        values = tuple(self.eval(node) for node in nodes)
        return values[0] if len(values) == 1 else values

    def eval(self, node):
        self.charge()
        with self.nested():
            return self.expression(node)

    def expression(self, node):
        kind, value, children = node
        if kind == "name":
            return self.resolve(value)
        if kind == "string":
            return value
        if kind == "constant":
            return _CONSTANTS[value.lower()]
        if kind == "number":
            if len(value) > 64:
                raise ValueError("Chat template numeric literal is too long")
            if value[:2].lower() in {"0b", "0o", "0x"}:
                return int(value, 0)
            return float(value) if "." in value or "e" in value.lower() else int(value)
        if kind == "attribute":
            return self.member(self.eval(children[0]), value)
        if kind == "item":
            return self.item(self.eval(children[0]), self.eval(children[1]))
        if kind == "slice":
            return slice(*(self.eval(child) for child in children))
        if kind == "collection":
            if value == "{":
                result = {}
                for pair in children:
                    key = self.eval(pair.children[0])
                    if type(key) is tuple:
                        self.measure(key)
                    result[key] = self.eval(pair.children[1])
                return result
            values = [self.eval(child) for child in children]
            return values if value == "[" else tuple(values)
        if kind == "unary":
            operand = self.eval(children[0])
            return {"not": operator.not_, "-": operator.neg, "+": operator.pos}[value](
                operand
            )
        if kind == "conditional":
            if self.eval(children[0]):
                return self.eval(children[1])
            return self.eval(children[2]) if len(children) == 3 else _UNDEFINED
        if kind == "comparisons":
            left = self.eval(children[0])
            for comparison in children[1:]:
                right = self.eval(comparison.children[0])
                if not self.binary(comparison.value, left, right):
                    return False
                left = right
            return True
        if kind in {"binary", "compare"}:
            left = self.eval(children[0])
            if value == "and":
                return self.eval(children[1]) if left else left
            if value == "or":
                return left if left else self.eval(children[1])
            return self.binary(value, left, self.eval(children[1]))
        if kind == "call":
            target = self.eval(children[0])
            args, kwargs = self.arguments(children[1:])
            return self.call(target, args, kwargs)
        if kind in {"filter", "test"}:
            operand = self.eval(children[0])
            args, kwargs = self.arguments(children[1:])
            if kind == "filter":
                return self.filter(value, operand, args, kwargs)
            return self.test(value, operand, *args, **kwargs)
        raise ValueError(f"Unsupported chat template expression {kind!r}")

    def binary(self, op, left, right):
        if op == "~":
            left, right = self.text(left), self.text(right)
            op = "+"
        if op in {"in", "not in"}:
            if right is _UNDEFINED:
                return op == "not in"
            self.measure(left)
            if type(right) is not _LazyItems:
                self.measure(right)
            return (left in right) == (op == "in")
        if op in {"==", "!=", "<", ">", "<=", ">="}:
            self.measure(left)
            self.measure(right)
        if op == "+" and type(left) is type(right) and type(left) in (str, list, tuple):
            self.check_size(len(left) + len(right), type(left))
        if op == "*":
            seq, count = (right, left) if type(left) is int else (left, right)
            if type(seq) in (str, list, tuple) and type(count) is int:
                self.check_size(len(seq) * max(count, 0), type(seq))
        if op == "%" and type(left) is str:
            raise ValueError("Chat template string formatting with % is unsupported")
        if op == "**" and (type(right) not in (int, float) or abs(right) > 64):
            raise ValueError("Chat template exponent exceeds limit")
        result = _OPERATORS[op](left, right)
        if type(result) is int and result.bit_length() > 256:
            raise ValueError("Chat template integer exceeds limit")
        return result

    def check_size(self, size, kind):
        limit = _MAX_BYTES if kind is str else _MAX_ITEMS
        if size > limit:
            raise ValueError("Chat template intermediate value exceeds size limit")
        self.charge(1 + size // 32)

    def arguments(self, nodes):
        args = []
        kwargs = {}
        for node in nodes:
            if node.kind != "argument":
                args.append(self.eval(node))
                continue
            value = self.eval(node.children[0])
            if node.value == "*":
                args.extend(self.items(value))
            elif node.value == "**":
                if type(value) is not dict or any(
                    type(key) is not str for key in value
                ):
                    raise TypeError(
                        "Chat template keyword expansion requires a string-keyed dictionary"
                    )
                self.charge(len(value))
                if kwargs.keys() & value.keys():
                    raise TypeError("Duplicate chat template keyword argument")
                kwargs.update(value)
            else:
                kwargs[node.value] = value
        return args, kwargs

    def call(self, target, args, kwargs):
        if type(target) is _Macro:
            return self.macro(target, args, kwargs)
        if type(target) is not _Callable:
            raise ValueError(
                "Chat templates can call only supported helpers, methods and macros"
            )
        name, receiver = target.name, target.receiver
        if type(receiver) is str:
            return self.string_method(receiver, name, args, kwargs)
        if type(receiver) is dict:
            if name == "get":
                return receiver.get(*args, **kwargs)
            if args or kwargs:
                raise TypeError(f"Chat template {name} accepts no arguments")
            return list(self.items(getattr(receiver, name)(), count=len(receiver)))
        if type(receiver) is _Loop:
            if name == "cycle":
                return args[receiver.index % len(args)]
            prior, receiver.previous = receiver.previous, tuple(args)
            return receiver.previous != prior
        if name == "namespace":
            fields = dict(*args, **kwargs)
            if any(type(key) is not str or key.startswith("_") for key in fields):
                raise ValueError(
                    "Chat template namespace fields must be public strings"
                )
            return _Namespace(fields)
        if name == "dict":
            return dict(*args, **kwargs)
        if name == "range":
            result = range(*args, **kwargs)
            self.check_size(len(result), range)
            return result
        if name == "raise_exception":
            raise ValueError(self.text(*args, **kwargs))
        if name == "strftime_now":
            return datetime.now().strftime(*args, **kwargs)
        raise ValueError(f"Unknown chat template helper {name!r}")

    def make_macro(self, node, parameters, body, name):
        key = id(node)
        if key not in self.macro_specials:
            self.macro_specials[key] = self.find_macro_specials(parameters, body)
        return _Macro(parameters, body, tuple(self.scopes), name, self.macro_specials[key])

    def find_macro_specials(self, parameters, body):
        # Jinja reserves implicit parameters for special names read before a
        # declaration in the macro body. A formal parameter shadows that name.
        candidates = {"varargs", "kwargs", "caller"} - {parameter.value for parameter in parameters}
        captured = set()
        pending = [(node, False) for node in reversed(body)]
        while pending and candidates:
            node, target = pending.pop()
            self.charge()
            kind, value, children = node
            if kind == "name" and value in candidates:
                candidates.remove(value)
                if not target:
                    captured.add(value)
            elif kind == "targets" or (target and kind == "collection"):
                pending.extend((child, True) for child in reversed(children))
            elif target and kind == "filter":
                pending.extend((child, False) for child in reversed(children[1:]))
                pending.append((children[0], True))
            elif kind == "with":
                pending.append((children[-1], False))
                pending.extend((child, False) for child in reversed(children[1:-1:2]))
                pending.extend((child, True) for child in reversed(children[:-1:2]))
            elif kind in ("macro", "call_block"):
                parameters = children[:-1] if kind == "macro" else children[:-2]
                pending.append((children[-1], False))
                for parameter in reversed(parameters):
                    pending.extend((child, False) for child in reversed(parameter.children))
                pending.extend((parameter, True) for parameter in reversed(parameters))
                if kind == "call_block":
                    pending.append((children[-2], False))
            elif target and kind in ("parameter", "argument"):
                candidates.discard(value)
            elif not target:
                pending.extend((child, False) for child in reversed(children))
        return frozenset(captured)

    def macro(self, target, args, kwargs):
        frame = {}
        parameters = target.parameters
        if "varargs" in target.specials:
            frame["varargs"] = tuple(args[len(parameters) :])
        elif len(args) > len(parameters):
            raise TypeError(f"Too many positional arguments for chat macro {target.name!r}")
        for index, parameter in enumerate(parameters):
            name = parameter.value
            if index < len(args):
                if name in kwargs:
                    raise TypeError(f"Duplicate argument {name!r} for chat macro")
                frame[name] = args[index]
            elif name in kwargs:
                frame[name] = kwargs.pop(name)
        if "caller" in target.specials:
            frame["caller"] = kwargs.pop("caller", _UNDEFINED)
        if "kwargs" in target.specials:
            frame["kwargs"] = kwargs
        elif kwargs:
            raise TypeError(f"Unexpected keyword {next(iter(kwargs))!r} for chat macro {target.name!r}")
        saved, self.scopes = self.scopes, list(target.scopes)
        try:
            with self.scope(frame):
                for parameter in parameters:
                    if parameter.value not in frame:
                        frame[parameter.value] = (
                            self.eval(parameter.children[0]) if parameter.children else _UNDEFINED
                        )
                with self.nested():
                    return self.capture(target.body)
        finally:
            self.scopes = saved

    def string_method(self, text, name, args, kwargs):
        self.charge(1 + len(text) // 32)
        if name == "replace":
            return self.replace(text, *args, **kwargs)
        if name in {"split", "rsplit"}:
            sep, limit = args if len(args) == 2 else (args[0] if args else None, -1)
            limit = kwargs.pop("maxsplit", limit)
            sep = kwargs.pop("sep", sep)
            if kwargs or len(args) > 2:
                raise TypeError(f"Invalid chat template {name} arguments")
            result = getattr(text, name)(
                sep, min(limit, _MAX_ITEMS) if limit >= 0 else _MAX_ITEMS
            )
            self.check_size(len(result), list)
            return result
        return getattr(text, name)(*args, **kwargs)

    def replace(self, text, old, new, count=-1):
        if count is None:
            count = -1
        matches = text.count(old)
        if count >= 0:
            matches = min(matches, count)
        self.check_size(len(text) + (len(new) - len(old)) * matches, str)
        return text.replace(old, new, count)

    def items(self, value, *, count=None, charge_all=True):
        if value is _UNDEFINED:
            return ()
        if type(value) is _LazyItems:
            return value
        if count is None:
            if type(value) not in (str, tuple, list, dict, range):
                raise TypeError("Chat template expects an iterable data value")
            count = len(value)
        self.check_size(count, list)
        if charge_all:
            self.charge(count)
        return value

    def accessor(self, value, attr, default=_UNDEFINED):
        if attr is None:
            return value
        parts = attr.split(".") if type(attr) is str else (attr,)
        for part in parts:
            key = (
                int(part)
                if type(part) is str and part.isascii() and part.isdecimal()
                else part
            )
            value = self.item(value, key)
            if value is _UNDEFINED:
                value = default
        return value

    def tojson(
        self, value, ensure_ascii=False, indent=None, separators=None, sort_keys=False
    ):
        if indent is not None and (type(indent) is not int or abs(indent) > 16):
            raise ValueError("Chat template JSON indentation exceeds limit")
        self.measure(value)
        if separators is not None and (
            len(separators) != 2
            or any(type(sep) is not str or len(sep) > 16 for sep in separators)
        ):
            raise ValueError("Expected two short chat template JSON separators")
        encoder = json.JSONEncoder(
            ensure_ascii=ensure_ascii,
            indent=indent,
            separators=separators,
            sort_keys=sort_keys,
        )
        result = bytearray()
        for text in encoder.iterencode(value):
            encoded = text.encode()
            if len(encoded) > _MAX_BYTES - len(result):
                raise ValueError("Chat template JSON exceeds 16 MiB")
            self.charge(1 + len(encoded) // 32)
            result.extend(encoded)
        return result.decode()

    def attr_filter(self, value, name):
        if type(name) is str:
            return self.member(value, name, allow_mapping_key=False)
        return _UNDEFINED

    def map_filter(self, value, args, kwargs):
        for item in self.items(value, charge_all=False):
            self.charge()
            if "attribute" in kwargs:
                yield self.accessor(item, kwargs["attribute"], kwargs.get("default", _UNDEFINED))
            else:
                yield self.filter(args[0], item, args[1:], kwargs.copy())

    def selection_filter(self, value, attr, test_name, args, kwargs, *, reject):
        for item in self.items(value, charge_all=False):
            self.charge()
            if self.test(test_name, self.accessor(item, attr), *args, **kwargs) != reject:
                yield item

    def filter(self, name, value, args, kwargs):
        if name == "tojson":
            return self.tojson(value, *args, **kwargs)
        if name == "attr":
            return self.attr_filter(value, *args, **kwargs)
        if name == "default" or name == "d":
            default = args[0] if args else kwargs.get("default_value", "")
            use_false = args[1] if len(args) > 1 else kwargs.get("boolean", False)
            return (
                default if value is _UNDEFINED or (use_false and not value) else value
            )
        if name == "length" or name == "count":
            return 0 if value is _UNDEFINED else len(value)
        if name in {"string", "safe"}:
            return self.text(value)
        if name == "list":
            return list(self.items(value))
        if name == "items":
            return (
                []
                if value is _UNDEFINED
                else list(self.items(value.items(), count=len(value)))
            )
        if name in {"trim", "lower", "upper", "capitalize", "replace", "split"}:
            if name == "trim" and "chars" in kwargs:
                if args:
                    raise TypeError("Duplicate chars argument for chat template trim")
                args = [kwargs.pop("chars")]
            if name == "replace":
                args = [
                    self.text(arg) if index < 2 else arg
                    for index, arg in enumerate(args)
                ]
            return self.string_method(
                self.text(value), "strip" if name == "trim" else name, args, kwargs
            )
        if name in {"first", "last"}:
            if value is _UNDEFINED:
                return _UNDEFINED
            if name == "first" and type(value) is _LazyItems:
                return next(value, _UNDEFINED)
            if type(value) not in (str, tuple, list, dict, range):
                raise TypeError("Chat template expects an iterable data value")
            self.charge(1)
            if type(value) is dict:
                keys = iter(value) if name == "first" else reversed(value)
                return next(keys, _UNDEFINED)
            return value[0 if name == "first" else -1] if value else _UNDEFINED
        if name in {"int", "float"}:
            default = (
                args[0] if args else kwargs.get("default", 0 if name == "int" else 0.0)
            )
            try:
                if name == "int":
                    base = args[1] if len(args) > 1 else kwargs.get("base", 10)
                    if type(value) is str and len(value) > 256:
                        return default
                    return int(value, base) if type(value) is str else int(value)
                return float(value)
            except (TypeError, ValueError, OverflowError):
                if name == "int":
                    try:
                        return int(float(value))
                    except (TypeError, ValueError, OverflowError):
                        pass
                return default
        if name == "join":
            sep = self.text(args[0] if args else kwargs.get("d", ""))
            attr = args[1] if len(args) > 1 else kwargs.get("attribute")
            strings = [
                self.text(self.accessor(item, attr)) for item in self.items(value)
            ]
            self.check_size(
                sum(map(len, strings)) + len(sep) * max(0, len(strings) - 1), str
            )
            return sep.join(strings)
        if name == "map":
            return _LazyItems(self.map_filter(value, args, kwargs))
        if name in {"selectattr", "rejectattr", "select", "reject"}:
            if name.endswith("attr"):
                attr, *args = args
            else:
                attr = None
            test_name, *args = args or ["truthy"]
            return _LazyItems(self.selection_filter(value, attr, test_name, args, kwargs,
                                                    reject=name.startswith("reject")))
        if name == "unique":
            attr = args[1] if len(args) > 1 else kwargs.get("attribute")
            case = args[0] if args else kwargs.get("case_sensitive", False)
            result, seen = [], set()
            for item in self.items(value):
                key = self.accessor(item, attr)
                key = key.lower() if not case and type(key) is str else key
                if type(key) is tuple:
                    self.measure(key)
                if key not in seen:
                    seen.add(key)
                    result.append(item)
            return result
        if name == "dictsort":
            case = args[0] if args else kwargs.get("case_sensitive", False)
            by = args[1] if len(args) > 1 else kwargs.get("by", "key")
            reverse = args[2] if len(args) > 2 else kwargs.get("reverse", False)
            index = ("key", "value").index(by)

            def key(item):
                entry = item[index]
                self.measure(entry)
                return entry.lower() if not case and type(entry) is str else entry

            return sorted(
                self.items(value.items(), count=len(value)), key=key, reverse=reverse
            )
        raise ValueError(f"Unsupported chat template filter {name!r}")

    def test(self, name, value, *args, **kwargs):
        if name in {
            "eq",
            "equalto",
            "==",
            "ne",
            "!=",
            "lt",
            "lessthan",
            "gt",
            "greaterthan",
            "le",
            "ge",
            "in",
        }:
            op = {
                "eq": "==",
                "equalto": "==",
                "ne": "!=",
                "lt": "<",
                "lessthan": "<",
                "gt": ">",
                "greaterthan": ">",
                "le": "<=",
                "ge": ">=",
            }.get(name, name)
            return self.binary(op, value, *args, **kwargs)
        kinds = {
            "string": (str,),
            "mapping": (dict,),
            "sequence": (str, list, tuple, dict, range),
            "iterable": (str, list, tuple, dict, range, _LazyItems),
            "number": (int, bool, float),
            "integer": (int,),
            "float": (float,),
            "boolean": (bool,),
        }
        if name in kinds:
            return type(value) in kinds[name]
        if name == "sameas":
            return value is args[0]
        if name in {"even", "odd", "divisibleby"}:
            divisor = args[0] if name == "divisibleby" else 2
            return (value % divisor) == (1 if name == "odd" else 0)
        checks = {
            "defined": value is not _UNDEFINED,
            "undefined": value is _UNDEFINED,
            "none": value is None,
            "true": value is True,
            "false": value is False,
            "truthy": bool(value),
        }
        if name not in checks:
            raise ValueError(f"Unsupported chat template test {name!r}")
        return checks[name]

    def unpack(self, targets, value, frame):
        values = list(self.items(value))
        if len(values) != len(targets):
            raise ValueError("Wrong number of values for chat template assignment")
        for target, entry in zip(targets, values):
            self.bind((target,), entry, frame)

    def bind(self, targets, value, frame):
        if len(targets) != 1:
            self.unpack(targets, value, frame)
            return
        target = targets[0]
        if target.kind == "name":
            frame[target.value] = value
        elif target.kind == "collection":
            self.unpack(target.children, value, frame)
        elif target.kind == "attribute":
            receiver = self.eval(target.children[0])
            if type(receiver) is not _Namespace or target.value.startswith("_"):
                raise ValueError(
                    "Chat templates can assign only public namespace fields"
                )
            receiver[target.value] = value
        else:
            raise ValueError("Unsupported chat template assignment")

    def filter_loop(self, values, targets, condition, scopes):
        for item in values:
            self.charge()
            frame = {}
            # Lookahead may ask for the next predicate from inside the loop
            # body. Predicates see the lexical scope outside that body.
            saved, self.scopes = self.scopes, list(scopes)
            try:
                self.bind(targets, item, frame)
                with self.scope(frame):
                    chosen = self.eval(condition)
            finally:
                self.scopes = saved
            if chosen:
                yield item

    def for_(self, node):
        targets, iterable, condition, body, *alternate = node.children
        if node.value == "recursive":
            raise ValueError("Recursive chat template loops are unsupported")
        values = self.items(self.tuple_value(iterable.children))
        if condition.children:
            values = _LazyItems(self.filter_loop(values, targets.children, condition.children[0], tuple(self.scopes)))
        loop = _Loop(values, 1)
        completed_iteration = False
        for item in loop:
            self.charge()
            frame = {"loop": loop}
            self.bind(targets.children, item, frame)
            try:
                with self.scope(frame):
                    self.run(body.children)
            except _Continue:
                continue
            except _Break:
                break
            completed_iteration = True
        if not completed_iteration and alternate:
            with self.scope({}):
                self.run(alternate[0].children)

    def run(self, body):
        with self.nested():
            for node in body:
                self.charge()
                self.statement(node)

    def statement(self, node):
        kind, value, children = node
        if kind == "text":
            self.emit(value)
        elif kind in {"output", "print"}:
            for expression in children:
                self.emit(self.eval(expression))
        elif kind == "branches":
            for branch in children:
                if branch.kind == "body":
                    self.run(branch.children)
                else:
                    condition, body = branch.children
                    if self.tuple_value(condition.children):
                        self.run(body.children)
                        break
        elif kind == "for":
            self.for_(node)
        elif kind == "set":
            targets, *values = children
            if len(values) == 1 and values[0].kind == "body":
                (target,) = targets.children
                filters = []
                while target.kind == "filter":
                    filters.append(target)
                    target = target.children[0]
                with self.scope({}):
                    result = self.capture(values[0].children)
                    for operation in reversed(filters):
                        args, kwargs = self.arguments(operation.children[1:])
                        result = self.filter(operation.value, result, args, kwargs)
                self.bind((target,), result, self.scopes[-1])
            else:
                self.bind(targets.children, self.tuple_value(values), self.scopes[-1])
        elif kind == "macro":
            self.scopes[-1][value] = self.make_macro(node, children[:-1], children[-1].children, value)
        elif kind == "generation":
            self.run(children[0].children)
        elif kind == "do":
            for expression in children:
                self.eval(expression)
        elif kind == "with":
            *bindings, body = children
            frame = {}
            for target, expression in zip(bindings[::2], bindings[1::2]):
                self.bind((target,), self.eval(expression), frame)
            with self.scope(frame):
                self.run(body.children)
        elif kind == "call_block":
            *parameters, call, body = children
            caller = self.make_macro(node, tuple(parameters), body.children, "caller")
            target = self.eval(call.children[0])
            args, kwargs = self.arguments(call.children[1:])
            self.emit(self.call(target, args, {**kwargs, "caller": caller}))
        elif kind == "filter_block":
            *filters, body = children
            with self.scope({}):
                result = self.capture(body.children)
                for operation in filters:
                    args, kwargs = self.arguments(operation.children)
                    result = self.filter(operation.value, result, args, kwargs)
            self.emit(result)
        elif kind == "break":
            raise _Break
        elif kind == "continue":
            raise _Continue
        else:
            raise ValueError(f"Unsupported chat template statement {value or kind!r}")


def render(tree, data):
    context = _Render(data)
    try:
        context.run(tree.children)
    except (_Break, _Continue) as exc:
        raise ValueError("Chat template loop control used outside a loop") from exc
    finally:
        # Abandoned filter iterators can still refer to their render context.
        context.scopes[0].clear()
    return context.output.decode()
