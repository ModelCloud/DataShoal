# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import datashoal

# Run in a subprocess: native() must raise the one actionable error, and keep raising it.
EXPECT_ERROR = """
from datashoal import NativeExtensionError
from datashoal._jit import native
for _ in range(2):
    try:
        native()
    except NativeExtensionError as exc:
        print(exc)
    else:
        raise SystemExit("native extension unexpectedly loaded")
"""


class JitTests(unittest.TestCase):
    def run_process(self, script, cache, *, cwd=None, stdout_only=False, **env):
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=120,
            cwd=cwd,
            env={
                **os.environ,
                "PYTHONPATH": str(Path(datashoal.__file__).parents[1]),
                "DATASHOAL_JIT_CACHE": str(cache),
                **env,
            },
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout if stdout_only else result.stdout + result.stderr

    @unittest.skipUnless(sys.implementation.name == "cpython", "Compiler discovery requires CPython")
    def test_missing_compiler_raises_on_first_native_use(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / "cache"
            self.run_process("import datashoal", cache)
            self.assertFalse(cache.exists())
            output = self.run_process(
                "from unittest.mock import patch\n"
                "from datashoal import NativeExtensionError, Parquet\n"
                "from datashoal._jit import _compile_or_load\n"
                "from datashoal._parquet_codec import pack_arrays\n"
                "with patch('datashoal._jit._compile_or_load', wraps=_compile_or_load) as build:\n"
                "    for call in (lambda: pack_arrays(['x'], True), lambda: Parquet.save('rows.parquet', [{'x': 1}], schema={'x': 'int32'})):\n"
                "        for _ in range(2):\n"
                "            try:\n"
                "                call()\n"
                "            except NativeExtensionError as exc:\n"
                "                print(exc)\n"
                "            else:\n"
                "                raise SystemExit('Python fallback ran')\n"
                "assert build.call_count == 1, build.call_count",
                cache,
                cwd=directory,
                CC="datashoal-absent-c-compiler",
            )
            self.assertEqual(output.count("DataShoal requires its C11 native extension"), 4, output)
            self.assertIn("C compiler 'datashoal-absent-c-compiler' was not found on PATH", output)
            self.assertIn("Python.h", output)
            self.assertFalse((Path(directory) / "rows.parquet").exists())
            self.assertFalse(any(path.name.startswith("_native") for path in cache.rglob("*")))

    @unittest.skipUnless(sys.implementation.name == "cpython", "Compiler diagnostics require CPython")
    def test_broken_compiler_reports_diagnostic(self):
        with tempfile.TemporaryDirectory() as directory:
            script = (
                "from unittest.mock import patch\n"
                "from subprocess import CompletedProcess\n"
                "from datashoal._jit import native\n"
                "with patch('datashoal._jit.subprocess.run', return_value=CompletedProcess([], 1, '', 'broken toolchain')) as run:\n"
                + EXPECT_ERROR.replace("\n", "\n    ")
                + "\nassert run.call_count == 1, run.call_count"
            )
            output = self.run_process(script, Path(directory) / "cache", CC=sys.executable)
            self.assertIn("exited with status 1: broken toolchain", output)
            self.assertEqual(output.count("DataShoal requires its C11 native extension"), 2, output)

    @unittest.skipUnless(
        os.name != "nt" and sys.implementation.name == "cpython",
        "POSIX compiler wrapper requires CPython and executable-file permissions",
    )
    def test_relative_compiler_uses_callers_working_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache"
            script = """
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import patch
from datashoal import NativeExtensionError
from datashoal._jit import native

def invoke(args, *, cwd, **kwargs):
    assert Path(args[0]) == Path.cwd() / "compiler", args
    assert args[1] == "-flag", args
    assert cwd != str(Path.cwd()), cwd
    return CompletedProcess(args, 1, "", "intentional compiler diagnostic")

with patch("datashoal._jit.subprocess.run", side_effect=invoke) as compiler:
    try:
        native()
    except NativeExtensionError as exc:
        print(exc)
    compiler.assert_called_once()
"""
            for name in ("first", "second"):
                caller = root / name
                caller.mkdir()
                wrapper = caller / "compiler"
                wrapper.write_text("#!/bin/sh\nexit 1\n", encoding="ascii")
                wrapper.chmod(0o700)
                output = self.run_process(script, cache, cwd=caller, CC="./compiler -flag")
                self.assertIn("intentional compiler diagnostic", output)
            self.assertEqual(len(list(cache.iterdir())), 2)

    @unittest.skipUnless(os.name != "nt" and sys.implementation.name == "cpython",
                         "POSIX executable wrappers require CPython")
    def test_path_selected_compilers_get_distinct_cache_entries(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache"
            script = EXPECT_ERROR
            for name in ("first", "second"):
                tools = root / name
                tools.mkdir()
                wrapper = tools / "local-cc"
                wrapper.write_text(f"#!/bin/sh\necho {name} >&2\nexit 9\n", encoding="ascii")
                wrapper.chmod(0o700)
                output = self.run_process(script, cache, CC="local-cc",
                                          PATH=str(tools) + os.pathsep + os.environ["PATH"])
                self.assertIn(name, output)
            self.assertEqual(len(list(cache.iterdir())), 2)

    @unittest.skipUnless(sys.implementation.name == "cpython", "Compiler arguments require CPython")
    def test_msvc_build_declares_the_interpreters_gil_abi(self):
        # Windows installs one pyconfig.h for both CPython builds and leaves
        # Py_GIL_DISABLED to the extension build. Without it, MSVC compiles the
        # GIL ABI and links python3XY.lib for a free-threaded interpreter.
        script = """
import os, sys, sysconfig
from subprocess import CompletedProcess
from types import SimpleNamespace
from unittest.mock import patch
from datashoal import _jit

disabled = int(sys.argv[1])
config = sysconfig.get_config_var
calls = []

class WindowsOS(SimpleNamespace):
    def __getattr__(self, name):
        return getattr(os, name)

def get_config_var(name):
    return disabled if name == "Py_GIL_DISABLED" else config(name)

def run(args, **kwargs):
    calls.append(args)
    return CompletedProcess(args, 1, "", "stop after recording arguments")

with patch.object(_jit, "os", WindowsOS(name="nt")), \\
        patch.object(_jit.sysconfig, "get_config_var", get_config_var), \\
        patch.object(_jit.subprocess, "run", run):
    try:
        _jit.native()
    except _jit.NativeExtensionError:
        pass
    else:
        raise SystemExit("native extension unexpectedly loaded")
args, = calls
print(args.count("/DPy_GIL_DISABLED=1"), args.index("/DPy_GIL_DISABLED=1") < args.index("/link") if disabled else None)
"""
        for disabled, expected in ((0, "0 None"), (1, "1 True")):
            with self.subTest(disabled=disabled), tempfile.TemporaryDirectory() as directory:
                result = subprocess.run(
                    [sys.executable, "-c", script, str(disabled)], capture_output=True, text=True, timeout=120,
                    env={**os.environ, "PYTHONPATH": str(Path(datashoal.__file__).parents[1]),
                         "DATASHOAL_JIT_CACHE": str(Path(directory) / "cache"), "CC": sys.executable},
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.strip(), expected)

    @unittest.skipUnless(sys.implementation.name == "cpython", "JIT build paths require CPython")
    def test_relative_cache_is_absolute_before_temporary_build(self):
        with tempfile.TemporaryDirectory() as directory:
            script = """
import os
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
from unittest.mock import patch
from datashoal import NativeExtensionError
from datashoal._jit import native

def build_directory(*, dir):
    # The cache root is resolved, which on Windows also expands 8.3 short names.
    assert Path(dir).parent == Path(os.path.realpath(Path.cwd() / "relative-cache")), dir
    return TemporaryDirectory(dir=dir)

def invoke(args, *, cwd, **kwargs):
    assert Path(cwd).is_absolute(), cwd
    assert (Path(cwd) / "gear.h").is_file(), cwd
    return CompletedProcess(args, 1, "", "intentional compiler diagnostic")

with patch("datashoal._jit.tempfile.TemporaryDirectory", side_effect=build_directory), \
     patch("datashoal._jit.subprocess.run", side_effect=invoke) as compiler:
    try:
        native()
    except NativeExtensionError as exc:
        print(exc)
    compiler.assert_called_once()
"""
            output = self.run_process(script, "relative-cache", cwd=directory, CC=sys.executable)
            self.assertIn("intentional compiler diagnostic", output)

    def test_text_rows_do_not_need_the_extension(self):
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
            self.assertNotIn("NativeExtensionError", output)
            self.assertFalse(cache.exists())

    @unittest.skipUnless(sys.implementation.name == "cpython", "Header discovery requires CPython")
    def test_missing_headers_raise_on_first_native_use(self):
        for include in ("/datashoal-missing-headers", None):
            script = (
                "import sysconfig\n"
                "from unittest.mock import patch\n"
                "get_path = sysconfig.get_path\n"
                f"def path(name, *args, **kwargs): return {include!r} if name == 'include' else get_path(name, *args, **kwargs)\n"
                "with patch('datashoal._jit.sysconfig.get_path', side_effect=path):\n"
                + EXPECT_ERROR.replace("\n", "\n    ")
            )
            with self.subTest(include=include), tempfile.TemporaryDirectory() as directory:
                output = self.run_process(script, Path(directory) / "cache", CC=sys.executable)
                self.assertEqual(output.count("DataShoal requires its C11 native extension"), 2, output)
                self.assertIn("Python.h is missing", output)

    def test_non_cpython_native_use_raises(self):
        with tempfile.TemporaryDirectory() as directory:
            script = (
                "from types import SimpleNamespace\n"
                "from unittest.mock import patch\n"
                "runtime = SimpleNamespace(implementation=SimpleNamespace(name='pypy'))\n"
                "with patch('datashoal._jit.sys', runtime):\n"
                + EXPECT_ERROR.replace("\n", "\n    ")
            )
            cache = Path(directory) / "cache"
            output = self.run_process(script, cache)
            self.assertEqual(output.count("DataShoal requires its C11 native extension"), 2, output)
            self.assertIn("the C11 extension requires CPython, not pypy", output)
            self.assertFalse(cache.exists())

    def test_non_cpython_import_fails(self):
        script = (
            "import sys, types\n"
            "sys.implementation = types.SimpleNamespace(**{**vars(sys.implementation), 'name': 'pypy'})\n"
            "try:\n"
            "    import datashoal\n"
            "except ImportError as exc:\n"
            "    print(exc)\n"
            "else:\n"
            "    raise SystemExit('imported on a non-CPython implementation')"
        )
        with tempfile.TemporaryDirectory() as directory:
            output = self.run_process(script, Path(directory) / "cache")
        self.assertIn("DataShoal requires CPython 3.11 or newer for its C11 native extension, not pypy", output)

    @unittest.skipIf(os.name == "nt", "POSIX executable wrapper")
    def test_compiler_replacement_invalidates_disk_cache(self):
        compiler = shutil.which("cc")
        if compiler is None:
            self.skipTest("local compiler unavailable")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            wrapper = root / "compiler"
            wrapper.write_text(f'#!/bin/sh\nexec {shlex.quote(compiler)} "$@"\n', encoding="utf-8")
            wrapper.chmod(0o700)
            cache = root / "cache"
            self.run_process("from datashoal._jit import native; assert native() is not None", cache, CC=str(wrapper))
            wrapper.write_text("#!/bin/sh\necho changed toolchain >&2\nexit 42\n", encoding="utf-8")
            output = self.run_process(EXPECT_ERROR, cache, CC=str(wrapper))
            self.assertIn("changed toolchain", output)
            self.assertEqual(len(list(cache.iterdir())), 2)

    def test_concurrent_first_use_and_disk_reuse(self):
        script = "import sys; from datashoal._jit import native; print(native().__file__); print('diagnostic', file=sys.stderr)"
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / "cache"
            with ThreadPoolExecutor(3) as pool:
                paths = list(pool.map(lambda _: self.run_process(script, cache, stdout_only=True).strip(), range(3)))
            self.assertEqual(len(set(paths)), 1)
            library = Path(paths[0])
            self.assertTrue(library.is_relative_to(os.path.realpath(cache)))
            timestamp = library.stat().st_mtime_ns
            self.assertEqual(self.run_process(script, cache, stdout_only=True).strip(), str(library))
            self.assertEqual(library.stat().st_mtime_ns, timestamp)

    @unittest.skipIf(os.name == "nt", "POSIX cache ownership and permissions")
    def test_cache_ancestor_another_user_can_modify_is_rejected(self):
        # Another user who can rename entries in an ancestor can swap the
        # checked cache tree for their own between the checks and the load.
        loads = "from datashoal._jit import native; print(native().__file__)"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            shared = root / "shared"
            shared.mkdir()
            alias = root / "alias"
            alias.symlink_to(shared, target_is_directory=True)
            cache = alias / "nested" / "jit"
            shared.chmod(0o777)
            output = self.run_process(EXPECT_ERROR, cache)
            self.assertEqual(output.count("Unsafe JIT cache ancestor " + str(shared) + ":"), 2, output)
            self.assertFalse(any(path.name.startswith("_native") for path in shared.rglob("*")))
            # Sticky directories such as /tmp keep other users from renaming our entries.
            shared.chmod(0o1777)
            library = Path(self.run_process(loads, cache, stdout_only=True).strip())
            self.assertTrue(library.is_relative_to(shared))
            if os.getuid() == 0:
                owned = root / "owned"
                owned.mkdir(mode=0o755)
                os.chown(owned, 65534, 65534)
                output = self.run_process(EXPECT_ERROR, owned / "jit")
                self.assertIn("Unsafe JIT cache ancestor " + str(owned) + ":", output)

    @unittest.skipIf(os.name == "nt", "POSIX cache ownership and permissions")
    def test_group_write_is_trusted_only_for_a_user_private_group(self):
        # umask 002 with user-private groups leaves the user's own cache parents
        # group-writable; only a group no other account belongs to is trusted.
        import grp
        import pwd
        from types import SimpleNamespace

        from datashoal import _jit

        me = SimpleNamespace(pw_name="me", pw_uid=1000, pw_gid=1000)
        other = SimpleNamespace(pw_name="other", pw_uid=1001, pw_gid=1001)

        def check(group, accounts):
            with patch.object(grp, "getgrgid", return_value=group), \
                    patch.object(pwd, "getpwuid", return_value=me), \
                    patch.object(pwd, "getpwall", return_value=accounts):
                return _jit._private_group(1000, 1000)

        private = SimpleNamespace(gr_name="me", gr_mem=[])
        self.assertTrue(check(private, [me, other]))
        self.assertTrue(check(SimpleNamespace(gr_name="me", gr_mem=["me"]), [me, other]))
        self.assertFalse(check(SimpleNamespace(gr_name="me", gr_mem=["other"]), [me, other]))
        self.assertFalse(check(SimpleNamespace(gr_name="staff", gr_mem=[]), [me, other]))
        self.assertFalse(check(private, [me, SimpleNamespace(pw_name="x", pw_uid=1002, pw_gid=1000)]))
        with patch.object(grp, "getgrgid", side_effect=KeyError(1000)):
            self.assertFalse(_jit._private_group(1000, 1000))

    @unittest.skipIf(os.name == "nt", "POSIX cache ownership and permissions")
    def test_cache_root_parents_are_created_private_and_resolved(self):
        script = "import os; os.umask(0o002); from datashoal._jit import native; print(native().__file__)"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "made" / "nested" / "jit"
            library = Path(self.run_process(script, cache, stdout_only=True).strip())
            self.assertTrue(library.is_relative_to(os.path.realpath(cache)))
            for path in (root / "made", root / "made" / "nested", cache):
                self.assertEqual(path.stat().st_mode & 0o777, 0o700, path)
            # Later steps use the resolved path, so a symlinked ancestor cannot be swapped afterwards.
            (root / "link").symlink_to(root / "made")
            library = Path(self.run_process(script, root / "link" / "nested" / "jit", stdout_only=True).strip())
            self.assertTrue(library.is_relative_to(os.path.realpath(cache)))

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
