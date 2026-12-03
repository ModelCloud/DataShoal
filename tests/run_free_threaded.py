# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

"""Run the source suite under a verified free-threaded interpreter."""

import sys
import sysconfig
import unittest
from pathlib import Path


def check_runtime():
    if sysconfig.get_config_var("Py_GIL_DISABLED") != 1 or sys._is_gil_enabled():
        raise SystemExit("DataShoal concurrency tests require free-threaded CPython with -X gil=0")


if __name__ == "__main__":
    check_runtime()
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))
    print(sys.version, "GIL disabled", flush=True)
    suite = unittest.defaultTestLoader.discover(str(root / "tests"))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    check_runtime()
    sys.exit(0 if result.wasSuccessful() else 1)
