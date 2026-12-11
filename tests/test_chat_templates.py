# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

import random
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from datashoal._jit import native
from datashoal.chat_templates import ChatTemplate, _python_segments, parse_chat_template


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

    def test_non_ascii_tag_tokenizes_in_linear_time(self):
        # A non-ASCII character early in a long tag must not make each token
        # lookup rescan the tag from its start.
        def source(prefix):
            return "{{ " + prefix + (" " * 28 + "~ x") * 8000 + " }}"

        def elapsed(text):
            best = float("inf")
            for _ in range(2):
                start = time.perf_counter()
                tree = parse_chat_template(text)
                best = min(best, time.perf_counter() - start)
            return best, tree

        ascii_time, ascii_tree = elapsed(source('"a"'))
        unicode_time, unicode_tree = elapsed(source('"\u00e9"'))
        self.assertEqual(
            [node.value for node in walk(unicode_tree) if node.kind == "string"], ["\u00e9"]
        )
        self.assertEqual(len(list(walk(unicode_tree))), len(list(walk(ascii_tree))))
        self.assertLess(unicode_time, 3 * ascii_time + 0.05)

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


class ChatRendererTests(unittest.TestCase):
    def test_prompt_whitespace_macros_tools_and_generation(self):
        source = (
            "{% macro turn(m) %}<{{ m.role }}>{{ m.content|trim }}{% endmacro %}\n"
            "{% set ns = namespace(n=0) %}\n"
            "  {% for m in messages if m.content is string %}\n"
            "{{ turn(m) }}\n"
            "  {% set ns.n = ns.n + 1 %}\n"
            "  {% endfor %}\n"
            "{% if tools %}{{ tools|tojson(indent=0) }}\n{% endif %}"
            "{% if 0 < ns.n < 3 and add_generation_prompt %}"
            "{% generation %}<assistant>{% endgeneration %}{% endif %}\n"
        )
        data = {
            "messages": [{"role": "user", "content": "  你好  "}, {"role": "user", "content": []}],
            "tools": ["搜索"],
            "add_generation_prompt": True,
        }
        expected = '<user>你好\n[\n"搜索"\n]\n<assistant>'
        self.assertEqual(ChatTemplate(source).render(**data), expected)
        with patch("datashoal._jit._module", None):
            self.assertEqual(ChatTemplate(source).render(**data), expected)

    def test_unary_sign_precedence(self):
        for source, expected in (
            ("{{ -2 is number }}", "True"),
            ("{{ -2|string }}", "-2"),
            ("{{ --values[0]|string }}", "2"),
            ("{{ +values.0 is number }}", "True"),
            ("{{ -range(3)[2]|string }}", "-2"),
        ):
            with self.subTest(source=source):
                self.assertEqual(ChatTemplate(source).render(values=[2]), expected)

    def test_singleton_tuples_in_statements(self):
        for source, expected in (
            ("{% set roles = 'user', %}{{ roles|list }}", "['user']"),
            ("{% for x in 1, %}{{ x }}{% endfor %}", "1"),
            ("{% if false, %}yes{% else %}no{% endif %}", "yes"),
            ("{% set (a,) = ('Hello',) %}{{ a }}", "Hello"),
            ("{% for (a,) in [('Hello',)] %}{{ a }}{% endfor %}", "Hello"),
        ):
            with self.subTest(source=source):
                self.assertEqual(ChatTemplate(source).render(), expected)

        tree = parse_chat_template("{% set roles = 'user', %}")
        self.assertEqual(tree.children[0].children[-1].kind, "collection")

    def test_attr_filter_looks_up_attributes_without_dictionary_keys(self):
        source = (
            "{{ row.content }}|{{ row|attr('content') is defined }}|"
            "{{ (row|attr('get'))('content') }}|"
            "{% set ns = namespace(content='namespace') %}{{ ns|attr('content') }}|"
            "{{ row|attr('__class__') is defined }}"
        )
        row = {"content": "hello", "get": "mapping key"}
        self.assertEqual(
            ChatTemplate(source).render(row=row), "hello|False|hello|namespace|False"
        )

    def test_range_loop_stays_indexable_after_early_exit(self):
        template = ChatTemplate(
            "{% for item in range(262144) %}{{ loop.nextitem }}|{{ loop.length }}{% break %}{% endfor %}"
        )
        from datashoal import _chat_render

        initialize = _chat_render._Loop.__init__

        def checked_loop(loop, values, depth):
            self.assertIs(type(values), range)
            initialize(loop, values, depth)

        with patch.object(_chat_render._Loop, "__init__", checked_loop):
            self.assertEqual(template.render(), "1|262144")

    def test_namespace_is_distinct_from_mapping(self):
        template = ChatTemplate(
            "{% set ns = namespace(content='hello') %}"
            "{% if ns is mapping %}{{ ns.items()|list }}{% else %}{{ ns.content }}{% endif %}"
        )
        self.assertEqual(template.render(), "hello")

    def test_sameas_observes_aliases_in_snapshotted_input(self):
        template = ChatTemplate(
            "{{ value is sameas alias }}|{{ value is sameas equal }}|"
            "{{ value.data is sameas nested }}|{{ value is equalto equal }}"
        )
        for nested in (["user"], ("user",), {"role": "user"}):
            with self.subTest(nested=type(nested)):
                value = {"data": nested}
                self.assertEqual(template.render(value=value, alias=value, equal=dict(value), nested=nested),
                                 "True|False|True|True")

        with self.assertRaisesRegex(ValueError, "too many items"):
            shared = ["x"] * 131072
            template.render(value=shared, alias=shared)
        with self.assertRaisesRegex(ValueError, "nesting limit"):
            cyclic = []
            cyclic.append(cyclic)
            template.render(value=cyclic)

    def test_trim_accepts_jinja_chars_keyword(self):
        template = ChatTemplate("{{ '---user---'|trim(chars='-') }}|{{ ' ** ' | trim }}")
        self.assertEqual(template.render(), "user|**")

    def test_attr_binds_the_name_keyword(self):
        template = ChatTemplate("{{ obj|attr(name='items') is defined }}|{{ obj|attr(name='name') is defined }}")
        self.assertEqual(template.render(obj={"name": 1}), "True|False")
        with self.assertRaises(TypeError):
            ChatTemplate("{{ obj|attr('items', name='get') }}").render(obj={})

    def test_sequence_filters_are_lazy_and_single_pass(self):
        template = ChatTemplate(
            "{% set names = items | map(attribute='data.name') %}"
            "{{ names|first }}|{{ [1, none]|select('gt', 0)|first }}|"
            "{{ [1, 2]|select('gt', 3) and 'yes' or 'no' }}"
        )
        self.assertEqual(template.render(items=[{"data": {"name": "user"}}, {}]), "user|1|yes")
        chain = ChatTemplate("{% set seq = range(6)|select('odd')|map('string') %}{{ seq|first }}|{{ seq|join(',') }}")
        self.assertEqual(chain.render(), "1|3,5")

    def test_filtered_loop_does_not_evaluate_predicates_after_break(self):
        template = ChatTemplate("{% for item in [1,0] if 1/item > 0 %}{{ loop.index }}:{{ item }}{% break %}{% endfor %}")
        self.assertEqual(template.render(), "1:1")

    def test_lazy_loop_lookahead_and_length(self):
        template = ChatTemplate(
            "{% for outer in [1] %}{% for item in [0,1,2,3] if item > loop.index %}"
            "{{ item }}:{{ loop.previtem|default('-') }}:{{ loop.nextitem|default('-') }}:"
            "{{ loop.revindex }}:{{ loop.length }}:{{ loop.last }};"
            "{% endfor %}{% endfor %}"
        )
        self.assertEqual(template.render(), "2:-:3:2:2:False;3:2:-:1:2:True;")

    def test_slices_namespace_and_filter_blocks(self):
        template = ChatTemplate(
            "{% set snippet|trim %} {{ items[1:]|join(',') }} {% endset %}"
            "{{ items[:1]|join }}:{{ items[::-1]|join(',') }}|"
            "{% filter trim|upper %} {{ snippet }} {% endfilter %}"
        )
        self.assertEqual(template.render(items=["a", "b", "c"]), "a:c,b,a|B,C")

    def test_capture_blocks_keep_assignments_local(self):
        captures = (
            ("{% set captured|replace('a', x) %}", "{% endset %}{{ captured }}"),
            ("{% filter replace('a', x) %}", "{% endfilter %}"),
        )
        for start, end in captures:
            with self.subTest(start=start):
                template = ChatTemplate(
                    "{% set x = 'outer' %}" + start + "{% set x = 'inner' %}a" + end + ":{{ x }}"
                )
                self.assertEqual(template.render(), "inner:outer")

    def test_loop_alternate_keeps_assignments_local(self):
        for values, body in (("[]", ""), ("[0]", "{% continue %}"), ("[0]", "{% break %}")):
            with self.subTest(values=values, body=body):
                template = ChatTemplate(
                    "{% set x = 'outer' %}{% set ns = namespace(y=0) %}"
                    + "{% for y in " + values + " %}" + body
                    + "{% else %}{% set x = 'inner' %}{% set ns.y = 1 %}{{ x }}{% endfor %}"
                    + ":{{ x }}:{{ ns.y }}"
                )
                self.assertEqual(template.render(), "inner:outer:1")

    def test_filter_after_bare_test_argument(self):
        template = ChatTemplate(
            "{{ 7 is equalto 7|int }}:{{ 7 is not equalto 6|int }}:"
            "{{ 7 is equalto ('7'|int) }}:{{ 7 is equalto value.n|int }}"
        )
        self.assertEqual(template.render(value={"n": 7}), "1:1:True:1")

    def test_render_context_is_data_only_and_thread_local(self):
        template = ChatTemplate("{% set ns = namespace() %}{% set ns.value = row.value %}{{ ns.value }}")
        with ThreadPoolExecutor(4) as workers:
            self.assertEqual(
                list(workers.map(lambda value: template.render(row={"value": value}), range(64))),
                [str(i) for i in range(64)],
            )
        with self.assertRaises(TypeError):
            template.render(row=object())
        with self.assertRaises(ValueError) as failure:
            ChatTemplate("{% set row.value = 3 %}").render(row={"value": 2})
        self.assertIn("namespace", str(failure.exception))

    def test_first_and_last_read_only_the_endpoints(self):
        template = ChatTemplate("{{ value|first }}|{{ value|last }}")
        self.assertEqual(template.render(value="é" + "x" * 300_000 + "🦀"), "é|🦀")
        self.assertEqual(template.render(value={"z": 1, "a": 2}), "z|a")
        for value in ("", [], ()):
            self.assertEqual(template.render(value=value), "|")
        self.assertEqual(template.render(), "|")
        self.assertEqual(ChatTemplate("{{ range(5, 0, -2)|last }}").render(), "1")
        with self.assertRaisesRegex(TypeError, "iterable data value"):
            template.render(value=1)

    def test_render_limits(self):
        with self.assertRaises(ValueError) as failure:
            ChatTemplate("{{ 'x' * 17000000 }}").render()
        self.assertIn("size limit", str(failure.exception))
        cyclic = []
        cyclic.append(cyclic)
        with self.assertRaises(ValueError) as failure:
            ChatTemplate("{{ value }}").render(value=cyclic)
        self.assertIn("nesting limit", str(failure.exception))
        with patch("datashoal._chat_render._MAX_STEPS", 40):
            with self.assertRaises(ValueError) as failure:
                ChatTemplate("{% for x in range(50) %}{% endfor %}").render()
            self.assertIn("work limit", str(failure.exception))

    def test_loop_else_runs_only_when_no_iteration_completes(self):
        cases = (
            ("[]", "{{ item }}", "empty"),
            ("[1] if item == 0", "{{ item }}", "empty"),
            ("[1]", "{% break %}", "empty"),
            ("[1, 2]", "{{ item }}{% continue %}", "12empty"),
            ("[1, 2]", "{% if item == 2 %}{% break %}{% endif %}{{ item }}", "1"),
            ("[1, 2]", "{% if item == 1 %}{% continue %}{% endif %}{{ item }}", "2"),
        )
        for iterable, body, expected in cases:
            source = "{% for item in " + iterable + " %}" + body + "{% else %}empty{% endfor %}"
            with self.subTest(source=source):
                self.assertEqual(ChatTemplate(source).render(), expected)

    def test_macro_rejects_unconsumed_arguments(self):
        for source in (
            "{% macro m(a) %}{{ a }}{% endmacro %}{{ m(1, 2) }}",
            "{% macro m(a=1) %}{{ a }}{% endmacro %}{{ m(typo=2) }}",
            "{% macro m(varargs) %}{{ varargs }}{% endmacro %}{{ m(1, 2) }}",
            "{% macro m(kwargs='x') %}{{ kwargs }}{% endmacro %}{{ m(typo=2) }}",
            "{% macro m() %}{% set varargs = 1 %}{{ varargs }}{% endmacro %}{{ m(2) }}",
            "{% macro m() %}{% for kwargs in [1] %}{{ kwargs }}{% endfor %}{% endmacro %}{{ m(extra=2) }}",
            "{% macro m() %}{% macro n(kwargs='x') %}{{ kwargs }}{% endmacro %}"
            "{{ n() }}{% endmacro %}{{ m(extra=2) }}",
            "{% macro m() %}x{% endmacro %}{% call m() %}y{% endcall %}",
        ):
            with self.subTest(source=source), self.assertRaises(TypeError):
                ChatTemplate(source).render()

    def test_macro_binds_only_used_special_arguments(self):
        cases = (
            (
                "{% macro m(a) %}{{ a }}:{{ varargs|length }}:{{ kwargs|length }}{% endmacro %}"
                "{{ m(1) }};{{ m(2, 3, x=4) }}",
                "1:0:0;2:1:1",
            ),
            ("{% macro m(kwargs) %}{{ kwargs }}{% endmacro %}{{ m('x') }}", "x"),
            ("{% macro m() %}<{{ caller('x') }}>{% endmacro %}{% call(value) m() %}{{ value }}{% endcall %}", "<x>"),
            ("{% macro m(caller=none) %}{{ caller() }}{% endmacro %}{% call m() %}x{% endcall %}", "x"),
        )
        for source, expected in cases:
            with self.subTest(source=source):
                self.assertEqual(ChatTemplate(source).render(), expected)
