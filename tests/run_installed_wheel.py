# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

"""Run the runtime suite against an installed distribution under Python -I."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import datashoal


def check_child_imports_installed(package):
    """Tests spawn `python -c` children, which put their working directory first on sys.path."""
    result = subprocess.run(
        [sys.executable, "-c", "import datashoal; print(datashoal.__file__)"],
        capture_output=True, text=True, timeout=120, check=True,
    )
    child = Path(result.stdout.strip()).resolve()
    if child != package:
        raise SystemExit(f"Installed-wheel test children import {child}, not {package}")


if __name__ == "__main__":
    tests = Path(__file__).resolve().parent
    if not sys.flags.isolated:
        raise SystemExit("Run installed-wheel tests with python -I")
    package = Path(datashoal.__file__).resolve()
    if package.is_relative_to(tests.parent / "datashoal"):
        raise SystemExit("Installed-wheel tests accidentally imported the source checkout")
    # Child interpreters must not import the source checkout through the working
    # directory or an inherited PYTHONPATH either.
    os.environ.pop("PYTHONPATH", None)
    with tempfile.TemporaryDirectory() as directory:
        os.chdir(directory)
        check_child_imports_installed(package)
        sys.path.insert(0, str(tests))
        names = sorted(path.stem for path in tests.glob("test_*.py") if path.stem != "test_build_backend")
        suite = unittest.defaultTestLoader.loadTestsFromNames(names)
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        os.chdir(tests)
    sys.exit(0 if result.wasSuccessful() else 1)
