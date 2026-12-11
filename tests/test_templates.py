# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

import random
import tracemalloc
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from unittest.mock import patch

from datashoal._jit import native
from datashoal.templates import Template


def retained_by_render(render, text):
    """Bytes still allocated after rendering while the caller keeps ``text``."""
    # Warm interpreter free lists with ASCII text of the same shape, which
    # never carries a cached UTF-8 copy.
    render(text.encode("ascii", "replace").decode("ascii"))
    tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        render(text)
        return tracemalloc.get_traced_memory()[0] - before
    finally:
        tracemalloc.stop()


class TemplateTests(unittest.TestCase):
    def test_lookup_blocks_and_loop_metadata(self):
        template = Template(
            "{# C++ initializers #}\r\n"
            "{%- for row in rows %}"
            "{{ loop.index0 }}={{ row.value }}{% if row.active %}*{% endif %}"
            "{% if not loop.last %}, {% endif %}"
            "{% else %}empty{% endfor %}\r\n"
        )
        self.assertEqual(template.render(rows=[{"value": "λ", "active": True},
                                               {"value": 0, "active": False}]), "0=λ*, 1=0")
        self.assertEqual(template.render(rows=[]), "empty")
        self.assertEqual(Template("hé\x00llo\rworld\r\n").render(), "hé\x00llo\nworld")
        self.assertEqual(Template(" x \n {{- value -}} \n z ").render(value=True), " xTruez ")
        self.assertEqual(Template("{% if use %}{{ missing }}{% else %}ok{% endif %}").render(use=False), "ok")
        self.assertEqual(Template("{% for x in xs %}{% for x in x %}{{ x }}{% endfor %}{% endfor %}")
                         .render(xs=[[1, 2], [3]]), "123")

    def test_multibyte_source_across_tags_and_trims(self):
        body = "é😀 \r\n {{- x -}} \t {# λ {{ignored}} -#} \n 終"
        source = "{% if enabled %}" + body * 400 + "{% endif %}\r\n"
        self.assertEqual(Template(source).render(enabled=True, x="β"), "é😀β終" * 400)

    def test_unsupported_syntax_cannot_execute_or_load_code(self):
        for source in ("{{ value() }}", "{{ obj.__class__ }}", "{% include target %}", "{{ obj[0] }}",
                       "{{ obj | safe }}", "{{ a + b }}", "{% set a = b %}", "{% elif a %}",
                       "{% endif %}", "{% if a %}{% endfor %}", "{% if a %}{% else %}{% else %}{% endif %}",
                       "{% if a %}", "{% for loop in values %}{% endfor %}", "{{", "{# broken"):
            with self.subTest(source=source), self.assertRaises(ValueError):
                Template(source)
        with self.assertRaises(KeyError):
            Template("{{ undefined }}").render()
        with self.assertRaises(TypeError):
            Template("{{ item }}").render(item=[])
        with self.assertRaises(TypeError):
            Template("{% for n in n %}{% endfor %}").render(n="text")

    def test_data_conversion_does_not_use_custom_methods(self):
        class Handle:
            def __bool__(self):
                raise AssertionError("custom truth conversion")

            def __str__(self):
                raise AssertionError("custom string conversion")

            def __getattr__(self, _):
                raise AssertionError("custom attribute access")

        for source in ("{{ a }}", "{{ a.field }}", "{% if a %}yes{% endif %}"):
            with self.subTest(source=source), self.assertRaisesRegex(TypeError, "plain"):
                Template(source).render(a=Handle())
        with self.assertRaisesRegex(TypeError, "keys must be strings"):
            Template("").render(mapping={1: 0})

    def test_parser_and_output_limits(self):
        self.assertEqual(len(Template("a" * 1048576).render()), 1048576)
        for invalid in ("a" * 1048577, "é" * 524289, "{#x#}" * 32769,
                        "{% if x %}" * 65 + "{% endif %}" * 65, "{{ " + ("x" * 129) + " }}"):
            with self.assertRaises(ValueError):
                Template(invalid)
        self.assertEqual(Template("{% if x %}" * 64 + "ok" + "{% endif %}" * 64).render(x=True), "ok")
        repeat = Template("{% for row in rows %}{{ data }}{% endfor %}")
        self.assertEqual(len(repeat.render(rows=list(range(16)), data="a" * 1048576)), 16777216)
        with self.assertRaisesRegex(ValueError, "Rendered template exceeds"):
            repeat.render(rows=list(range(17)), data="a" * 1048576)
        with self.assertRaisesRegex(ValueError, "render step limit"):
            Template("{% for x in rows %}{% for y in rows %}{% endfor %}{% endfor %}").render(rows=list(range(1024)))

    def test_context_limits_include_cycles_and_nested_allocations(self):
        template = Template("")
        recursive = []
        recursive.append(recursive)
        with self.assertRaisesRegex(ValueError, "nesting"):
            template.render(recursive=recursive)
        with self.assertRaisesRegex(ValueError, "too many items"):
            template.render(rows=[None] * 262144)
        with self.assertRaisesRegex(ValueError, "too many items"):
            template.render(rows=[[None] * 200000] * 2)
        with self.assertRaisesRegex(ValueError, "16 MiB"):
            template.render(rows=["é" * (8 * 1024 * 1024)])
        with self.assertRaisesRegex(ValueError, "signed 64 bits"):
            template.render(value=2 ** 64)
        self.assertEqual(Template("{{ x }}").render(x=-(2 ** 63)), "-9223372036854775808")

    def test_render_does_not_attach_utf8_copies_to_caller_strings(self):
        # Counting and printing non-ASCII context text must not leave a cached
        # UTF-8 copy on the caller's strings after the render returns.
        template = Template("{{ text }}")
        text = "\u00e9\u4e2d" * (1 << 20)

        def render(value):
            self.assertEqual(template.render(text=value), value)

        self.assertLess(retained_by_render(render, text), 1 << 20)
        for value in ("\ud800", ["ok", "\udfff"]):
            with self.subTest(value=value), self.assertRaises(UnicodeEncodeError):
                Template("{{ text }}").render(text=value)

    def test_one_compiled_template_renders_in_parallel(self):
        template = Template("{% for x in rows %}{{ x }}{% if not loop.last %},{% endif %}{% endfor %}")
        barrier = Barrier(4, timeout=10)

        def render(start):
            barrier.wait()
            rows = list(range(start, start + 1000))
            return template.render(rows=rows), ",".join(map(str, rows))

        with ThreadPoolExecutor(4) as workers:
            for actual, expected in workers.map(render, range(4)):
                self.assertEqual(actual, expected)

    def test_seeded_template_and_truncation_corpus(self):
        rng = random.Random(48917)
        for _ in range(400):
            rows = [rng.randrange(100) for _ in range(rng.randrange(32))]
            prefix = "".join(rng.choice("xyz\nλ") for _ in range(rng.randrange(20)))
            source = prefix + "{% for row in rows %}{{ row }}{% if not loop.last %}|{% endif %}{% endfor %}"
            self.assertEqual(Template(source).render(rows=rows), prefix + "|".join(map(str, rows)))
            endpoint = rng.randrange(len(source))
            try:
                compiled = Template(source[:endpoint])
            except ValueError:
                continue
            expected = source[:endpoint]
            if endpoint > len(prefix):
                expected = prefix + "{"
            elif expected.endswith("\n"):
                expected = expected[:-1]
            self.assertEqual(compiled.render(rows=rows), expected)


class PythonTemplateTests(TemplateTests):
    def setUp(self):
        self.enterContext(patch("datashoal.templates.native", return_value=None))


class NativeTemplateApiTests(unittest.TestCase):
    def test_native_api_rejects_invalid_arguments(self):
        module = native()
        if module is None:
            self.skipTest("native accelerator unavailable")
        with self.assertRaises(TypeError):
            module.template_compile(b"untrusted")
        with self.assertRaises(ValueError):
            module.template_render(object(), {})
        capsule = module.template_compile("{{ x }}")
        with self.assertRaises(TypeError):
            module.template_render(capsule, [])
        self.assertEqual(module.template_render(capsule, {"x": 1}), "1")

    def test_native_render_does_not_attach_utf8_copies(self):
        module = native()
        if module is None:
            self.skipTest("native accelerator unavailable")
        capsule = module.template_compile("{{ text }}{% for row in rows %}{{ row }}{% endfor %}")

        def render(value):
            self.assertEqual(module.template_render(capsule, {"text": value, "rows": []}), value)

        self.assertLess(retained_by_render(render, "\u00e9" * (4 << 20)), 1 << 20)
        self.assertLess(retained_by_render(render, "\U0001f600" * (1 << 20)), 1 << 20)
        source = ("\u00e9" * 20 + "{{ text }}\r\n") * (1 << 14)
        self.assertLess(retained_by_render(module.template_compile, source),
                        1 << 16)
        self.assertEqual(module.template_render(capsule, {"text": "", "rows": ["\u00e9", "\u4e2d", 7]}),
                         "\u00e9\u4e2d7")
