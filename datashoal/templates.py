# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

"""Data-only subset of Jinja2 templates for generating source and plain text."""

from functools import cache
from hashlib import sha256
from pathlib import Path

from ._jit import native


@cache
def renderer_fingerprint():
    """Return the renderer source digest for generated-artifact caches."""
    wrapper = Path(__file__)
    digest = sha256(wrapper.read_bytes())
    digest.update(b"\0")
    for source in ("native/template.h", "_template_fallback.py"):
        digest.update((wrapper.parent / source).read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


class Template:
    """Compile a template once and render it with plain Python data."""

    __slots__ = ("_backend", "_program")

    def __init__(self, source: str):
        backend = native()
        if backend is None:
            from . import _template_fallback as backend

        self._backend = backend
        self._program = backend.template_compile(source)

    def render(self, **data) -> str:
        return self._backend.template_render(self._program, data)
