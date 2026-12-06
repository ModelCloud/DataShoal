# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

import random
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from datashoal._jit import native
from datashoal.chat_templates import _python_segments, parse_chat_template


def walk(node):
    stack = [node]
    while stack:
        node = stack.pop()
        yield node
        stack.extend(node.children)


class ChatParserTests(unittest.TestCase):
    source = (
        "{% macro label(m) %}{{ m['role'] | upper }}{% endmacro %}"
        "{% set ns = namespace(n=0) %}{% for m in messages if m.content is string %}"
        "{{ label(m) }}{% generation %}{{ m.content }}{% endgeneration %}"
        "{%- else %}empty{% endfor %}"
    )

    def test_chat_syntax_and_quoted_delimiters(self):
        source = "{{ {'x': '}}', 'y': \"%}\"} }}{# {% hidden #}" + self.source
        tree = parse_chat_template(source)
        self.assertEqual(tree.kind, "template")
        nodes = list(walk(tree))
        actual = {(node.kind, node.value) for node in nodes if node.kind != "text"}
        for expected in (
            ("macro", "label"), ("filter", "upper"), ("attribute", "content"),
            ("generation", None), ("string", "}}"), ("string", "%}"),
            ("test", "string"), ("name", "messages"),
        ):
            self.assertIn(expected, actual)
        self.assertEqual([node.value for node in nodes if node.kind == "string"].count("%}"), 1)

    def test_indirect_calls_and_comparisons_preserve_structure(self):
        source = "{% if 'sample text' in message['content'] %}{{ f[0:1]() }}{% endif %}"
        nodes = list(walk(parse_chat_template(source)))
        call = next(node for node in nodes if node.kind == "call")
        self.assertEqual(call.children[0].kind, "item")
        self.assertEqual(call.children[0].children[1].kind, "slice")
        branch = next(node for node in nodes if node.kind == "if")
        self.assertEqual(branch.children[0].children[0].kind, "compare")

    def test_limits_and_invalid_syntax(self):
        with self.assertRaises(TypeError):
            parse_chat_template(b"{{ item }}")
        self.assertEqual(parse_chat_template("x" * (1 << 20)).children[0].kind, "text")
        for source in (
            "é" * (1 + (1 << 19)), "{{ [) }}", "{{ 'unfinished }}", "{# unfinished",
            "{% if x %}{% endfor %}", "{% if x %}{% else %}{% else %}{% endif %}",
            "{% if x %}" * 65 + "{% endif %}" * 65, "{{ " + "(" * 65 + "x" + ")" * 65 + " }}",
            "{#x#}" * 32769, "{{ " + "x+" * 32768 + "x }}", "{{ }}",
            "{{ a+}}", "{{ 1__2 }}", "{{ f(x=1, 2) }}", "{{ f(*x, *y) }}", "{{ x is a is b }}",
            "{% for x.item in items %}{% endfor %}", "{% set f() = x %}",
        ):
            with self.subTest(prefix=source[:30]), self.assertRaises(ValueError):
                parse_chat_template(source)

    def test_native_segments_match_python_with_truncations(self):
        module = native()
        if module is None:
            self.skipTest("native accelerator unavailable")
        rng = random.Random(69107)
        seeds = [
            self.source.encode(), b'x{{{"a":"}","b":[1,2]}}}y', b'{{ "a\\"}}b" }}',
            b"a{# unmatched ' ) #}b", b"{% set ns.value = f(1, a=2) -%}\n",
        ]

        def outcome(scan, source):
            try:
                return scan(source)
            except ValueError:
                return None

        for _ in range(500):
            seed = rng.choice(seeds)
            cursor = rng.randrange(len(seed) + 1)
            for source in (seed, seed[:cursor], seed[:cursor] + rng.randbytes(3) + seed[cursor:]):
                self.assertEqual(outcome(_python_segments, source), outcome(module.chat_template_segments, source))

    def test_same_tree_without_native_acceleration(self):
        expected = parse_chat_template(self.source)
        with patch("datashoal._jit._module", None):
            self.assertEqual(parse_chat_template(self.source), expected)
        with ThreadPoolExecutor(4) as workers:
            self.assertEqual(list(workers.map(parse_chat_template, [self.source] * 32)), [expected] * 32)
