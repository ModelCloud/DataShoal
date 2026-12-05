# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

import os
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import datashoal


class JitTests(unittest.TestCase):
    def run_process(self, script, cache, **env):
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=120,
            env={
                **os.environ,
                "PYTHONPATH": str(Path(datashoal.__file__).parents[1]),
                "DATASHOAL_JIT_CACHE": str(cache),
                **env,
            },
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout + result.stderr

    @unittest.skipUnless(sys.implementation.name == "cpython", "Compiler discovery requires CPython")
    def test_missing_compiler_warns_once_on_first_codec_use(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / "cache"
            self.run_process("import datashoal", cache)
            self.assertFalse(cache.exists())
            output = self.run_process(
                "from datashoal._parquet_codec import pack_arrays\n"
                "from datashoal.templates import Template\n"
                "for _ in range(4):\n"
                "    assert Template('{{ x }}').render(x='x') == 'x'\n"
                "    assert pack_arrays(['x'], True) == bytes.fromhex('0100000078')",
                cache,
                CC="datashoal-absent-c-compiler",
            )
            self.assertEqual(output.count("using slower Python fallbacks"), 1, output)
            self.assertIn("was not found on PATH", output)

    @unittest.skipUnless(sys.implementation.name == "cpython", "Compiler diagnostics require CPython")
    def test_broken_compiler_reports_diagnostic(self):
        with tempfile.TemporaryDirectory() as directory:
            script = (
                "from unittest.mock import patch\n"
                "from subprocess import CompletedProcess\n"
                "from datashoal._jit import native\n"
                "with patch('datashoal._jit.subprocess.run', return_value=CompletedProcess([], 1, '', 'broken toolchain')):\n"
                "    assert native() is None and native() is None"
            )
            output = self.run_process(script, Path(directory) / "cache", CC=sys.executable)
            self.assertIn("broken toolchain", output)
            self.assertEqual(output.count("using slower Python fallbacks"), 1)

    def test_python_only_rows_do_not_warn_or_build(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / "cache"
            script = (
                "from pathlib import Path\n"
                "from tempfile import TemporaryDirectory\n"
                "from datashoal import load\n"
                "with TemporaryDirectory() as tmp:\n"
                "    path = Path(tmp) / 'rows.txt'\n"
                "    path.write_text('hello\\n')\n"
                "    assert load(path, type='dataset').collect() == [{'text': 'hello'}]"
            )
            output = self.run_process(script, cache, CC="datashoal-absent-c-compiler")
            self.assertNotIn("using slower Python fallbacks", output)
            self.assertFalse(cache.exists())

    @unittest.skipUnless(sys.implementation.name == "cpython", "Header discovery requires CPython")
    def test_missing_headers_warn_once_when_falling_back(self):
        for include in ("/datashoal-missing-headers", None):
            script = (
                "import sysconfig\n"
                "from unittest.mock import patch\n"
                "from datashoal.templates import Template\n"
                "get_path = sysconfig.get_path\n"
                f"def path(name, *args, **kwargs): return {include!r} if name == 'include' else get_path(name, *args, **kwargs)\n"
                "with patch('datashoal._jit.sysconfig.get_path', side_effect=path):\n"
                "    for _ in range(4): assert Template('{{ x }}').render(x=7) == '7'"
            )
            with self.subTest(include=include), tempfile.TemporaryDirectory() as directory:
                output = self.run_process(script, Path(directory) / "cache", CC=sys.executable)
                self.assertEqual(output.count("using slower Python fallbacks"), 1, output)
                self.assertIn("Python.h is missing", output)

    def test_non_cpython_warns_once_when_falling_back(self):
        with tempfile.TemporaryDirectory() as directory:
            script = (
                "from types import SimpleNamespace\n"
                "from unittest.mock import patch\n"
                "from datashoal.templates import Template\n"
                "runtime = SimpleNamespace(implementation=SimpleNamespace(name='pypy'))\n"
                "with patch('datashoal._jit.sys', runtime):\n"
                "    for _ in range(4):\n"
                "        assert Template('{{ x }}').render(x=7) == '7'"
            )
            cache = Path(directory) / "cache"
            output = self.run_process(script, cache)
            self.assertEqual(output.count("using slower Python fallbacks"), 1, output)
            self.assertIn("requires CPython", output)
            self.assertFalse(cache.exists())

    def test_concurrent_first_use_and_disk_reuse(self):
        from datashoal._jit import native

        if native() is None:
            self.skipTest("local compiler unavailable")
        script = "from datashoal._jit import native; print(native().__file__)"
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / "cache"
            with ThreadPoolExecutor(3) as pool:
                paths = list(pool.map(lambda _: self.run_process(script, cache).strip(), range(3)))
            self.assertEqual(len(set(paths)), 1)
            library = Path(paths[0])
            self.assertTrue(library.is_relative_to(cache))
            timestamp = library.stat().st_mtime_ns
            self.assertEqual(self.run_process(script, cache).strip(), str(library))
            self.assertEqual(library.stat().st_mtime_ns, timestamp)

    @unittest.skipIf(os.name == "nt", "POSIX cache ownership and permissions")
    def test_cache_entry_type_and_permissions(self):
        import stat
        from datashoal._jit import _check_cache_entry

        with tempfile.TemporaryDirectory() as directory:
            library = Path(directory) / "codec"
            library.touch(mode=0o600)
            _check_cache_entry(library, stat.S_ISREG)
            link = library.with_suffix(".link")
            link.symlink_to(library)
            with self.assertRaises(PermissionError):
                _check_cache_entry(link, stat.S_ISREG)
            library.chmod(0o666)
            with self.assertRaises(PermissionError):
                _check_cache_entry(library, stat.S_ISREG)
