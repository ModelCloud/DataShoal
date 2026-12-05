# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

"""Data-only subset of Jinja2 templates for generating source and plain text."""

from functools import cache
from hashlib import sha256
from pathlib import Path

from ._jit import native


@cache
def renderer_fingerprint():
    """Return the native renderer's source digest for generated-artifact caches."""
    wrapper = Path(__file__)
    digest = sha256(wrapper.read_bytes())
    digest.update(b"\0")
    digest.update((wrapper.parent / "native" / "template.h").read_bytes())
    return digest.hexdigest()


class Template:
    """Compile a template once and render it with plain Python data."""

    __slots__ = ("_native", "_program")

    def __init__(self, source: str):
        self._native = native()
        if self._native is None:
            raise RuntimeError("DataShoal templates require a C11 compiler and CPython development headers")
        self._program = self._native.template_compile(source)

    def render(self, **data) -> str:
        return self._native.template_render(self._program, data)
