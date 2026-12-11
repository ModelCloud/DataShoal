# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

"""Run DataShoal operations on the pure-Python reference oracles for differential tests.

The native extension is required at runtime. The Python implementations stay in the
package only as oracles: ``python_oracles()`` routes every ``native()`` call to them so
a test can compare a public operation's native result with the oracle result.
"""

from contextlib import contextmanager, nullcontext
from unittest.mock import patch

from datashoal import _jit, parquet


@contextmanager
def python_oracles():
    # Parquet's native row assembler (dense_lists/list_column) has no separate Python
    # twin; the streaming assembler that reads every non-simple column is its oracle.
    with patch.object(_jit, "_module", _jit.oracles), patch.object(parquet, "_simple_path", lambda path: False):
        yield


def backends():
    """Yield (label, context) for the native extension and the Python oracles."""
    _jit.native()
    yield "native", nullcontext()
    yield "oracle", python_oracles()
