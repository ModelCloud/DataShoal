# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

"""Bounded syntax analysis for checkpoint chat templates."""

from typing import NamedTuple

import pcre

from ._jit import accelerate

_MAX_SOURCE = 1 << 20
_MAX_SEGMENTS = 32768
_MAX_TOKENS = 65536
_MAX_DEPTH = 64
_OPEN = pcre.compile(rb"\{([{%#])")
_CLOSE = {ord("{"): b"}}", ord("%"): b"%}", ord("#"): b"#}"}
_BRACKETS = {ord("("): ord(")"), ord("["): ord("]"), ord("{"): ord("}")}
_TOKEN = pcre.compile(
    r"""\s+|(?P<string>'(?:[^'\\]|\\[\s\S])*'|"(?:[^"\\]|\\[\s\S])*")"""
    r"|(?P<number>0[xX][\da-fA-F_]+|0[bB][01_]+|0[oO][0-7_]+"
    r"|\d[\d_]*(?:\.(?!\.)\d[\d_]*)?(?:[eE][+-]?\d[\d_]*)?)"
    r"|(?P<name>[^\W\d]\w*)|(?P<op>==|!=|<=|>=|\*\*|//|[()\[\]{},.:%+*/~|=<>-])"
)
_VALID_NUMBER = pcre.compile(
    r"0[xX](?:_?[\da-fA-F])+|0[bB](?:_?[01])+|0[oO](?:_?[0-7])+"
    r"|\d(?:_?\d)*(?:\.\d(?:_?\d)*)?(?:[eE][+-]?\d(?:_?\d)*)?"
)
_COMPARISONS = {"==", "!=", "<", ">", "<=", ">=", "in", "not in"}
_PRECEDENCE = {
    "or": 1, "and": 2, **dict.fromkeys(_COMPARISONS, 3), "+": 4, "-": 4,
    "~": 5, "*": 6, "/": 6, "//": 6, "%": 6, "**": 7,
}
_SPECIAL = {"true", "True", "false", "False", "none", "None"}
_END = "<end of tag>"
_STRING = "<string>"
_NUMBER = "<number>"


class ChatNode(NamedTuple):
    """Immutable syntax node with a kind, optional text value and child nodes."""

    kind: str
    value: str | None = None
    children: tuple = ()


def _python_segments(source):
    if type(source) is not bytes:
        raise TypeError("Chat template source must be bytes")
    if len(source) > _MAX_SOURCE:
        raise ValueError("Chat template source exceeds 1 MiB")
    spans = []

    def add(kind, start, end):
        if len(spans) == _MAX_SEGMENTS:
            raise ValueError("Chat template has too many source segments")
        spans.append((kind, start, end))

    cursor = 0
    while opening := _OPEN.search(source, cursor):
        if cursor != opening.start():
            add(0, cursor, opening.start())
        start = opening.end()
        kind = source[start - 1]
        closing = _CLOSE[kind]
        cursor = start
        quote = None
        brackets = []
        while cursor + 1 < len(source):
            byte = source[cursor]
            cursor += 1
            if kind != ord("#"):
                if quote is not None:
                    if byte == ord("\\"):
                        cursor += 1
                    elif byte == quote:
                        quote = None
                    continue
                if byte in (ord("'"), ord('"')):
                    quote = byte
                    continue
                if byte in _BRACKETS:
                    if len(brackets) == _MAX_DEPTH:
                        raise ValueError("Chat template tag is too deeply nested")
                    brackets.append(_BRACKETS[byte])
                    continue
                if brackets and byte in _BRACKETS.values():
                    if brackets.pop() != byte:
                        raise ValueError("Mismatched brackets in chat template tag")
                    continue
            if not brackets and source.startswith(closing, cursor - 1):
                add(kind, start, cursor - 1)
                cursor += 1
                break
        else:
            raise ValueError("Malformed or deeply nested chat template tag")
    if cursor < len(source):
        add(0, cursor, len(source))
    return spans


_segments = accelerate(_python_segments, "chat_template_segments")


def _tokens(source):
    # One scan keeps PyPcre's resume offset internal. Matching from a str
    # position per token would convert that offset from the start of the tag
    # each time, which is quadratic once the tag holds non-ASCII text. No
    # alternative matches empty text, so a gap marks an invalid token.
    cursor = 0
    for match in _TOKEN.finditer(source):
        if match.start() != cursor:
            break
        cursor = match.end()
        if match.lastgroup:
            yield match.lastgroup, match.group()
    if cursor != len(source):
        raise ValueError("Invalid chat template token")


class _Tag:
    __slots__ = ("depth", "parser", "pos", "tokens")

    def __init__(self, source, parser):
        self.tokens = []
        self.pos = self.depth = 0
        self.parser = parser
        for token in _tokens(source):
            parser.tokens += 1
            if parser.tokens > _MAX_TOKENS:
                raise ValueError("Chat template has too many expression tokens")
            self.tokens.append(token)

    def peek(self, advance=0):
        index = self.pos + advance
        if index >= len(self.tokens):
            return _END
        kind, value = self.tokens[index]
        return value if kind in ("name", "op") else f"<{kind}>"

    def eat(self, value):
        if self.peek() != value:
            return False
        self.pos += 1
        return True

    def expect(self, value):
        if not self.eat(value):
            raise ValueError("Malformed chat template expression")

    def name(self):
        if self.pos >= len(self.tokens) or self.tokens[self.pos][0] != "name":
            raise ValueError("Expected chat template identifier")
        value = self.tokens[self.pos][1]
        if not value.isidentifier() or len(value.encode()) > 128:
            raise ValueError("Invalid chat template identifier")
        self.pos += 1
        return value

    def done(self):
        if self.pos != len(self.tokens):
            raise ValueError("Unexpected tokens in chat template tag")

    def expression(self, floor=0, conditional=True, *, filters=True):
        if self.depth == _MAX_DEPTH:
            raise ValueError("Chat template expression is too deeply nested")
        self.depth += 1
        try:
            return self._expression(floor, conditional, filters)
        finally:
            self.depth -= 1

    def _expression(self, floor, conditional, filters):
        node = self.primary(filters=filters)
        comparisons = []
        while True:
            op = self.peek()
            if op == "not" and self.peek(1) == "in":
                op = "not in"
            precedence = _PRECEDENCE.get(op, -1)
            if precedence < floor:
                break
            if comparisons and op not in _COMPARISONS:
                node = ChatNode("comparisons", children=(node, *comparisons))
                comparisons.clear()
            self.pos += 2 if op == "not in" else 1
            right = self.expression(precedence + 1, conditional=False)
            kind = "compare" if op in _COMPARISONS else "binary"
            if self.parser.rendering and kind == "compare":
                comparisons.append(ChatNode("compare", op, (right,)))
            else:
                node = ChatNode(kind, op, (node, right))
        if comparisons:
            node = ChatNode("comparisons", children=(node, *comparisons))
        if floor == 0 and conditional and self.eat("if"):
            check = self.expression(conditional=False)
            alternate = (self.expression(),) if self.eat("else") else ()
            node = ChatNode("conditional", children=(check, node, *alternate))
        return node

    def primary(self, *, filters=True):
        token = self.peek()
        if token == "not":
            self.pos += 1
            return ChatNode("unary", token, (self.expression(3, conditional=False),))
        if token in ("+", "-"):
            self.pos += 1
            operand = self.expression(8, conditional=False, filters=False)
            node = ChatNode("unary", token, (operand,))
        elif token in ("(", "[", "{"):
            self.pos += 1
            closing = {"(": ")", "[": "]", "{": "}"}[token]
            items, grouped = self.collection(closing)
            node = items[0] if token == "(" and grouped else ChatNode("collection", token, items)
        elif token == _STRING:
            parts = []
            while self.peek() == _STRING:
                raw = self.tokens[self.pos][1][1:-1]
                parts.append(raw.encode("ascii", "backslashreplace").decode("unicode_escape"))
                self.pos += 1
            node = ChatNode("string", "".join(parts))
        elif token == _NUMBER:
            value = self.tokens[self.pos][1]
            if _VALID_NUMBER.fullmatch(value) is None:
                raise ValueError("Invalid chat template number")
            self.pos += 1
            node = ChatNode("number", value)
        else:
            value = self.name()
            node = ChatNode("constant" if value in _SPECIAL else "name", value)
        return self.postfix(node, filters=filters)

    def postfix(self, node, *, filters):
        tested = False
        while True:
            if self.eat("."):
                if self.peek() == _NUMBER:
                    value = self.tokens[self.pos][1]
                    if not value.isascii() or not value.isdecimal():
                        raise ValueError("Invalid chat template numeric lookup")
                    self.pos += 1
                    node = ChatNode("item", children=(node, ChatNode("number", value)))
                else:
                    node = ChatNode("attribute", self.name(), (node,))
            elif self.eat("["):
                items = []
                if self.peek() != ":":
                    items.append(self.expression())
                if self.eat(":"):
                    if self.parser.rendering and not items:
                        items.append(ChatNode("constant", "none"))
                    items.extend(self.slice_tail())
                    key = ChatNode("slice", children=tuple(items))
                else:
                    has_comma = False
                    while self.eat(","):
                        has_comma = True
                        items.append(self.expression())
                    key = ChatNode("collection", "(", tuple(items)) if has_comma else items[0]
                self.expect("]")
                node = ChatNode("item", children=(node, key))
            elif self.eat("("):
                node = ChatNode("call", children=(node, *self.arguments()))
            elif filters and self.eat("|"):
                name = self.dotted_name()
                args = self.arguments() if self.eat("(") else ()
                node = ChatNode("filter", name, (node, *args))
            elif filters and self.eat("is"):
                if tested:
                    raise ValueError("Cannot chain chat template tests")
                tested = True
                negated = self.eat("not")
                name = self.dotted_name()
                if self.eat("("):
                    args = self.arguments()
                elif self.starts_test_argument():
                    args = (self.expression(8, conditional=False, filters=False),)
                else:
                    args = ()
                node = ChatNode("test", name, (node, *args))
                if negated:
                    node = ChatNode("unary", "not", (node,))
            else:
                return node

    def starts_test_argument(self):
        return self.peek() not in {
            _END, ")", "]", "}", ":", ",", "|", "and", "or", "not", "in", "if", "else", "is",
            "recursive", "as", "with", "without", "scoped", "required",
        } and self.peek() not in _PRECEDENCE

    def dotted_name(self):
        parts = [self.name()]
        while self.eat("."):
            parts.append(self.name())
        return ".".join(parts)

    def arguments(self):
        items = []
        named = set()
        unpacked = set()
        while not self.eat(")"):
            if self.peek() in ("*", "**"):
                flag = self.peek()
                if flag in unpacked or "**" in unpacked:
                    raise ValueError("Invalid argument expansion in chat template")
                unpacked.add(flag)
                self.pos += 1
                items.append(ChatNode("argument", flag, (self.expression(),)))
            elif self.peek(1) == "=":
                name = self.name()
                if name in named or "**" in unpacked:
                    raise ValueError("Invalid keyword argument in chat template")
                named.add(name)
                self.expect("=")
                items.append(ChatNode("argument", name, (self.expression(),)))
            else:
                if named or unpacked:
                    raise ValueError("Invalid positional argument in chat template")
                items.append(self.expression())
            if not self.eat(","):
                self.expect(")")
                break
        return tuple(items)

    def parameters(self):
        parameters = []
        default_seen = False
        while not self.eat(")"):
            name = self.name()
            if self.eat("="):
                parameters.append(ChatNode("argument", name, (self.expression(),)))
                default_seen = True
            elif default_seen:
                raise ValueError("Missing default in chat template parameter")
            else:
                parameters.append(ChatNode("parameter", name))
            if not self.eat(","):
                self.expect(")")
                break
        return tuple(parameters)

    def collection(self, closing):
        items = []
        comma = False
        while not self.eat(closing):
            item = self.expression()
            if closing == "}":
                self.expect(":")
                item = ChatNode("pair", children=(item, self.expression()))
            items.append(item)
            if not self.eat(","):
                self.expect(closing)
                break
            comma = True
        return tuple(items), len(items) == 1 and not comma

    def slice_tail(self):
        items = []
        if self.peek() not in (":", "]"):
            items.append(self.expression())
        elif self.parser.rendering:
            items.append(ChatNode("constant", "none"))
        if self.eat(":") and self.peek() != "]":
            items.append(self.expression())
        return items

    def expressions(self, conditional=True, *, preserve_singleton=False):
        items = [self.expression(conditional=conditional)]
        while self.eat(","):
            if self.peek() == _END:
                if preserve_singleton and len(items) == 1:
                    return (ChatNode("collection", "(", tuple(items)),)
                break
            items.append(self.expression(conditional=conditional))
        return tuple(items)

    def assignment(self, stop):
        targets = [self.primary()]
        while self.eat(",") and self.peek() not in (stop, _END):
            targets.append(self.primary())
        pending = targets.copy()
        if len(targets) == 1 and stop == "=" and self.peek() == _END:
            while pending[0].kind == "filter":
                pending[0] = pending[0].children[0]
        while pending:
            target = pending.pop()
            if target.kind == "collection" and target.value == "(" and target.children:
                pending.extend(target.children)
            elif target.kind != "name" and not (
                stop == "=" and target.kind == "attribute" and target.children[0].kind == "name"
            ):
                raise ValueError("Invalid chat template assignment target")
        return tuple(targets)


class _Parser:
    __slots__ = ("current", "depth", "rendering", "segments", "tokens")

    def __init__(self, segments, rendering=False):
        self.segments = iter(segments)
        self.current = next(self.segments, None)
        self.tokens = self.depth = 0
        self.rendering = rendering

    def take(self):
        current = self.current
        self.current = next(self.segments, None)
        return current

    def block(self, stops=()):
        if self.depth > _MAX_DEPTH:
            raise ValueError("Chat template block is too deeply nested")
        self.depth += 1
        result = []
        try:
            while self.current is not None:
                kind, text = self.take()
                if kind == 0:
                    result.append(ChatNode("text", text))
                    continue
                if kind == ord("#"):
                    continue
                tag = _Tag(text, self)
                if kind == ord("{"):
                    expressions = tag.expressions(preserve_singleton=True)
                    if self.rendering and len(expressions) > 1:
                        expressions = (ChatNode("collection", "(", expressions),)
                    result.append(ChatNode("output", children=expressions))
                    tag.done()
                    continue
                keyword = tag.name()
                if keyword in stops:
                    return tuple(result), keyword, tag
                result.append(self.statement(keyword, tag))
            if stops:
                raise ValueError("Unclosed chat template block")
            return tuple(result), None, None
        finally:
            self.depth -= 1

    def closed(self, end):
        body, _, tag = self.block((end,))
        tag.done()
        return ChatNode("body", children=body)

    def statement(self, name, tag):
        if name == "if":
            branches = []
            while True:
                test = tag.expressions(conditional=False, preserve_singleton=True)
                tag.done()
                body, end, tag = self.block(("elif", "else", "endif"))
                branches.append(ChatNode("if", children=(
                    ChatNode("condition", children=test), ChatNode("body", children=body),
                )))
                if end != "elif":
                    break
            tag.done()
            if end == "else":
                branches.append(self.closed("endif"))
            return ChatNode("branches", children=tuple(branches))
        if name == "for":
            targets = tag.assignment("in")
            tag.expect("in")
            iterable = tag.expressions(conditional=False, preserve_singleton=True)
            condition = (tag.expression(conditional=False),) if tag.eat("if") else ()
            recursive = tag.eat("recursive")
            tag.done()
            body, end, tag = self.block(("else", "endfor"))
            tag.done()
            alternate = (self.closed("endfor"),) if end == "else" else ()
            if self.rendering:
                return ChatNode("for", "recursive" if recursive else None, (
                    ChatNode("targets", children=targets),
                    ChatNode("iterable", children=iterable),
                    ChatNode("condition", children=condition),
                    ChatNode("body", children=body), *alternate,
                ))
            return ChatNode("for", children=(*targets, *iterable, *condition,
                                              ChatNode("body", children=body), *alternate))
        if name in ("include", "extends", "import", "from"):
            # Consumers can forbid external references without opening or
            # resolving them. Keep their operand expressions in the result.
            children = (tag.expression(conditional=False),)
            if name == "include" and tag.eat("ignore"):
                tag.expect("missing")
            elif name == "import":
                tag.expect("as")
                tag.name()
            elif name == "from":
                tag.expect("import")
                while True:
                    tag.name()
                    if tag.eat("as"):
                        tag.name()
                    if not tag.eat(","):
                        break
            if tag.eat("with") or tag.eat("without"):
                tag.expect("context")
            tag.done()
            return ChatNode("reference", name, children)
        if name == "set":
            targets = tag.assignment("=")
            if tag.eat("="):
                values = tag.expressions(preserve_singleton=True)
                tag.done()
                if self.rendering:
                    return ChatNode("set", children=(ChatNode("targets", children=targets), *values))
                return ChatNode("set", children=(*targets, *values))
            tag.done()
            if self.rendering:
                return ChatNode("set", children=(ChatNode("targets", children=targets), self.closed("endset")))
            return ChatNode("set", children=(*targets, self.closed("endset")))
        if name == "macro":
            identifier = tag.name()
            tag.expect("(")
            parameters = tag.parameters()
            tag.done()
            return ChatNode("macro", identifier, (*parameters, self.closed("endmacro")))
        if name == "call":
            parameters = tag.parameters() if tag.eat("(") else ()
            expression = tag.expression()
            tag.done()
            if expression.kind != "call":
                raise ValueError("Expected callable expression in chat template call block")
            return ChatNode("call_block", children=(*parameters, expression, self.closed("endcall")))
        if name == "filter":
            children = ()
            while True:
                name = tag.dotted_name()
                args = tag.arguments() if tag.eat("(") else ()
                if self.rendering:
                    children += (ChatNode("filter", name, args),)
                else:
                    children = (ChatNode("filter", name, (*children, *args)),)
                if not tag.eat("|"):
                    break
            tag.done()
            return ChatNode("filter_block", children=(*children, self.closed("endfilter")))
        if name == "with":
            assignments = []
            while tag.peek() != _END:
                target = tag.primary()
                tag.expect("=")
                assignments.extend((target, tag.expression()))
                if not tag.eat(","):
                    break
            tag.done()
            return ChatNode("with", children=(*assignments, self.closed("endwith")))
        if name in ("generation", "do", "autoescape", "print", "break", "continue"):
            children = tag.expressions() if name in ("do", "autoescape", "print") else ()
            tag.done()
            if name in ("generation", "autoescape"):
                children += (self.closed("end" + name),)
            return ChatNode(name, children=children)
        raise ValueError("Unsupported chat template statement")


def _source_segments(source, rendering=False):
    if type(source) is not str:
        raise TypeError("Chat template source must be a str")
    if len(source) > _MAX_SOURCE or len(source.encode()) > _MAX_SOURCE:
        raise ValueError("Chat template source exceeds 1 MiB")
    wire = source.replace("\r\n", "\n").replace("\r", "\n").removesuffix("\n").encode()
    spans = _segments(wire)
    strip_next = ""
    for index, (kind, start, end) in enumerate(spans):
        text = wire[start:end].decode()
        if kind == 0:
            if strip_next == "-":
                text = text.lstrip()
            elif strip_next == "\n":
                text = text.removeprefix("\n")
            if index + 1 < len(spans):
                next_kind, next_start, _ = spans[index + 1]
                prefix = wire[next_start:next_start + 1]
                if prefix == b"-":
                    text = text.rstrip()
                elif rendering and prefix != b"+" and next_kind != ord("{"):
                    line = text.rsplit("\n", 1)[-1]
                    original = wire[start:end]
                    if not line.strip(" \t") and (start == 0 or b"\n" in original):
                        text = text[:len(text) - len(line)]
            strip_next = ""
        else:
            if text.startswith(("-", "+")):
                text = text[1:]
            strip_next = "-" if text.endswith("-") else ""
            if strip_next or (kind != ord("{") and text.endswith("+")):
                text = text[:-1]
            elif rendering and kind != ord("{"):
                strip_next = "\n"
        yield kind, text


def _parse(source, *, rendering=False):
    body, _, _ = _Parser(_source_segments(source, rendering), rendering).block()
    return ChatNode("template", children=body)


def parse_chat_template(source):
    """Return an immutable syntax tree without evaluating or rendering the template.

    The parser supports the chat syntax documented for this API. Invalid or
    unsupported syntax and exceeded resource limits raise ValueError.
    """
    return _parse(source)


class ChatTemplate:
    """Compile a data-only chat template once for repeated rendering."""

    __slots__ = ("_tree",)

    def __init__(self, source: str):
        self._tree = _parse(source, rendering=True)

    def render(self, **data) -> str:
        """Render using a private snapshot of the supplied template variables."""
        from ._chat_render import render

        return render(self._tree, data)
