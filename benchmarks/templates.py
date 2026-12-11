# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

"""Benchmark source-template compilation and warmed rendering."""

import platform
from random import Random
from statistics import median
from time import perf_counter_ns
from timeit import repeat
from unittest.mock import patch

from jinja2 import StrictUndefined
from jinja2 import Template as JinjaTemplate

from datashoal._jit import native
from datashoal._template_fallback import template_compile
from datashoal.templates import Template


def benchmark_compile(accelerator):
    compilers = (("C11", accelerator.template_compile), ("Python", template_compile))
    print("Compile source (median of 7 runs of 10, milliseconds per template)")
    for tags in (500, 4000):
        for label, literal in (("ASCII", "a"), ("UTF-8", "é")):
            source = (literal + "{{x}}") * tags
            times = {
                name: median(repeat(lambda: compile_source(source), number=10, repeat=7)) * 100
                for name, compile_source in compilers
            }
            print(f"{tags:5d} {label:5s}  C11 {times['C11']:.3f} ms  Python {times['Python']:.3f} ms")


def main():
    source = (
        "{% for kernel in kernels %}"
        "template void {{ kernel.name }}<{{ kernel.dtype }}, {{ kernel.tile }}, {{ kernel.stages }}>();"
        "{% if not loop.last %}\n{% endif %}"
        "{% endfor %}"
    )
    kernels = [
        {"name": "kernel", "dtype": "half" if index % 2 else "nv_bfloat16",
         "tile": 16 + index % 4 * 16, "stages": 1 + index % 5}
        for index in range(810)
    ]
    accelerator = native()
    if accelerator is None:
        raise SystemExit("The native accelerator is required for the renderer comparison")
    with patch("datashoal.templates.native", return_value=None):
        portable = Template(source)
    renderers = {
        "DataShoal C11": Template(source),
        "DataShoal Python": portable,
        "Jinja2": JinjaTemplate(source, undefined=StrictUndefined),
    }
    expected = renderers["Jinja2"].render(kernels=kernels)
    assert all(renderer.render(kernels=kernels) == expected for renderer in renderers.values())
    samples = {name: [] for name in renderers}
    random = Random(0)
    for _ in range(101):
        for name in random.sample(list(renderers), len(renderers)):
            start = perf_counter_ns()
            renderers[name].render(kernels=kernels)
            samples[name].append(perf_counter_ns() - start)
    print(f"{platform.machine()} Python {platform.python_version()} (101 warm renders)")
    for name, times in samples.items():
        print(f"{name}: {median(times) / 1e6:.2f} ms")
    benchmark_compile(accelerator)


if __name__ == "__main__":
    main()
