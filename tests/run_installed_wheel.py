# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

"""Run the runtime suite against an installed distribution under Python -I."""

import sys
import unittest
from pathlib import Path

import datashoal


if __name__ == "__main__":
    tests = Path(__file__).resolve().parent
    if not sys.flags.isolated:
        raise SystemExit("Run installed-wheel tests with python -I")
    if Path(datashoal.__file__).resolve().is_relative_to(tests.parent / "datashoal"):
        raise SystemExit("Installed-wheel tests accidentally imported the source checkout")
    sys.path.insert(0, str(tests))
    names = sorted(path.stem for path in tests.glob("test_*.py") if path.stem != "test_build_backend")
    suite = unittest.defaultTestLoader.loadTestsFromNames(names)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
