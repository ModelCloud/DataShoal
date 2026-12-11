# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

"""Strict CSV shard parsing with an independent field limit on CPython."""

import csv
import sys
from importlib.util import module_from_spec


def _load_backend():
    if sys.implementation.name != "cpython":
        return csv

    import _csv

    # The multi-phase CPython module stores the field limit in module state.
    # Create a second instance without replacing the one used by plain csv.
    spec = _csv.__spec__
    backend = module_from_spec(spec)
    if backend is _csv:
        return csv
    spec.loader.exec_module(backend)
    backend.field_size_limit(16 << 20)
    return backend


_backend = _load_backend()


def read_rows(stream, path):
    reader = _backend.reader(stream, strict=True)
    try:
        fields = next((record for record in reader if record), None)
        if fields is None:
            return
        if len(set(fields)) != len(fields) or "" in fields:
            raise ValueError(f"{path}: expected distinct nonempty CSV headers")
        for row in reader:
            if not row:
                continue
            if len(row) != len(fields):
                raise ValueError(f"{path}:{reader.line_num}: incorrect CSV field count")
            yield dict(zip(fields, row))
    except _backend.Error as exc:
        raise ValueError(f"{path}:{reader.line_num}: {exc}") from exc
