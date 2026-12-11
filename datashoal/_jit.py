# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

"""Compile DataShoal's required native extension on first use and cache it per user and ABI.

The C11 extension is a hard runtime requirement. The first operation that needs it calls
:func:`native`, which builds or loads the extension once per process and raises
:class:`NativeExtensionError` with the compiler or loader reason when that fails. There is
no runtime fallback. The pure-Python implementations registered with :func:`oracle` or
:func:`native_call` are reference oracles for differential tests only; :data:`oracles`
exposes them under the native method names.
"""

import hashlib
import importlib.util
import os
import platform
import shlex
import shutil
import stat
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path
from threading import Lock

from ._file_lock import file_lock
from ._gear import TABLE

_UNSET = object()
_module = _UNSET
_lock = Lock()


class NativeExtensionError(RuntimeError):
    """DataShoal's required C11 extension could not be compiled or loaded."""


NativeExtensionError.__module__ = "datashoal"


def _after_fork():
    global _lock, _module
    _lock = Lock()
    if isinstance(_module, NativeExtensionError):
        _module = _UNSET


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


def _check_cache_entry(path, expected):
    if os.name != "nt":
        entry = path.lstat()
        if not expected(entry.st_mode) or entry.st_uid != os.getuid() or entry.st_mode & 0o022:
            raise PermissionError(f"Unsafe JIT cache entry: {path}")


def _private_group(gid, uid):
    """Return whether ``gid`` is a user-private group that only ``uid`` belongs to.

    With user-private groups and umask 002 (the default on many Linux distributions),
    the user's own directories are group-writable, but no other account can use
    that permission. Any other account in the group, as a listed member or by
    primary group, makes group write unsafe.
    """
    try:
        import grp
        import pwd

        group = grp.getgrgid(gid)
        user = pwd.getpwuid(uid)
        return (
            group.gr_name == user.pw_name
            and set(group.gr_mem) <= {user.pw_name}
            and not any(other.pw_gid == gid and other.pw_uid != uid for other in pwd.getpwall())
        )
    except (ImportError, KeyError, OSError):
        return False


def _check_cache_ancestors(path):
    # Every later step reaches the cache by path, so a user who can rename or
    # replace an entry in any ancestor could swap in their own tree after the
    # entry checks and have this process load their library. Only directories
    # that just the current user or root can modify, or sticky directories
    # such as /tmp where others cannot rename our entries, are trusted.
    if os.name != "nt":
        uid = os.getuid()
        for parent in path.parents:
            entry = parent.lstat()
            writable = entry.st_mode & 0o002 or (entry.st_mode & 0o020 and not _private_group(entry.st_gid, uid))
            unsafe = entry.st_uid not in (0, uid) or (writable and not entry.st_mode & stat.S_ISVTX)
            if unsafe or not stat.S_ISDIR(entry.st_mode):
                raise PermissionError(
                    f"Unsafe JIT cache ancestor {parent}: another user can replace entries in it; "
                    "use a DATASHOAL_JIT_CACHE whose parent directories only you or root can write"
                )


def _make_cache_root(path):
    # Path.mkdir(parents=True) creates missing parents with the umask's mode,
    # which may be group-writable; create each missing level private instead.
    for entry in (*reversed(path.parents), path):
        if not entry.is_dir():
            entry.mkdir(mode=0o700, exist_ok=True)


def _compiler_identity(path):
    info = Path(path).stat()
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _build_args(include, build, source, out, target):
    """Return compiler arguments targeting the running interpreter's ABI."""
    if os.name == "nt":
        args = ["/nologo", "/LD", "/MD", "/O2", "/std:c11"]
        # Windows installs one pyconfig.h for the default and free-threaded builds,
        # leaving the free-threaded ABI and its import library to the extension build.
        if sysconfig.get_config_var("Py_GIL_DISABLED"):
            args.append("/DPy_GIL_DISABLED=1")
        return [
            *args,
            "/I" + include,
            "/I" + str(build),
            str(source),
            "/link",
            "/OUT:" + str(out),
            "/LIBPATH:" + str(Path(sys.base_prefix) / "libs"),
        ]
    args = ["-std=c11", "-O3", "-fPIC", "-shared", "-I" + include, "-I" + str(build), str(source), "-o", str(out)]
    if sys.platform == "darwin":
        args.extend(["-undefined", "dynamic_lookup", "-arch", platform.machine()])
        if target:
            args.append("-mmacosx-version-min=" + target)
    return args


def _compile_or_load():
    if sys.implementation.name != "cpython":
        raise RuntimeError(f"the C11 extension requires CPython, not {sys.implementation.name}")
    sources = Path(__file__).with_name("native")
    gear = "static const uint64_t gear[256] = {" + ",".join(f"UINT64_C({v})" for v in TABLE) + "};"
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    if not suffix:
        raise RuntimeError("CPython did not report an extension suffix")
    cc = os.environ.get("CC") or ("cl" if os.name == "nt" else sysconfig.get_config_var("CC") or "cc")
    compiler = [cc] if Path(cc).is_file() else shlex.split(cc, posix=os.name != "nt")
    executable = shutil.which(compiler[0]) if compiler else None
    compiler_identity = None
    if executable is not None:
        # Resolve PATH and identify replacements at an existing compiler path.
        compiler[0] = str(Path(executable).absolute())
        compiler_identity = _compiler_identity(compiler[0])
    include = sysconfig.get_path("include")
    target = os.environ.get("MACOSX_DEPLOYMENT_TARGET") or sysconfig.get_config_var(
        "MACOSX_DEPLOYMENT_TARGET"
    )
    digest = hashlib.sha256()
    for part in (*sorted(sources.glob("*.h")), sources / "codec.c", Path(__file__)):
        digest.update(part.read_bytes())
    digest.update(
        repr(
            (gear, sys.version, suffix, platform.machine(), sysconfig.get_platform(), include,
             compiler, compiler_identity, target)
        ).encode()
    )
    default = Path(
        os.environ.get("LOCALAPPDATA" if os.name == "nt" else "XDG_CACHE_HOME") or Path.home() / ".cache"
    )
    # Keep the configured entry itself visible to the symlink and permission checks.
    root = Path(os.environ.get("DATASHOAL_JIT_CACHE") or default / "datashoal" / "jit").absolute()
    _make_cache_root(root)
    _check_cache_entry(root, stat.S_ISDIR)
    # Resolve symlinked ancestors once so later path walks cannot be redirected
    # through them. Recheck the resolved entry, since an ancestor may have been
    # swapped before resolution, then require that no other user can modify an
    # ancestor of it. The resolved path contains no symlinks.
    root = Path(os.path.realpath(root))
    _check_cache_entry(root, stat.S_ISDIR)
    _check_cache_ancestors(root)
    directory = root / digest.hexdigest()
    directory.mkdir(mode=0o700, exist_ok=True)
    _check_cache_entry(directory, stat.S_ISDIR)
    library = directory / ("_native" + suffix)
    if not library.is_file():
        with file_lock(directory / "build.lock"):
            if not library.is_file():
                if executable is None:
                    raise FileNotFoundError(f"C compiler {cc!r} was not found on PATH")
                if not include or not (Path(include) / "Python.h").is_file():
                    directory_name = include or "the configured include path"
                    raise FileNotFoundError(f"CPython development header Python.h is missing from {directory_name}")
                with tempfile.TemporaryDirectory(dir=directory) as tmp:
                    out = Path(tmp) / library.name
                    (Path(tmp) / "gear.h").write_text(gear, encoding="ascii")
                    args = _build_args(include, tmp, sources / "codec.c", out, target)
                    result = subprocess.run(
                        [*compiler, *args], cwd=tmp, capture_output=True, text=True, errors="replace"
                    )
                    if result.returncode:
                        detail = (result.stderr or result.stdout).strip()[-1200:]
                        raise RuntimeError(f"{cc} exited with status {result.returncode}: {detail}")
                    if _compiler_identity(compiler[0]) != compiler_identity:
                        raise RuntimeError("C compiler changed during native build")
                    out.chmod(0o700)
                    os.replace(out, library)
    _check_cache_entry(library, stat.S_ISREG)
    spec = importlib.util.spec_from_file_location("datashoal._native", library)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _failure(reason):
    return NativeExtensionError(
        "DataShoal requires its C11 native extension, which it compiles on first use, "
        f"but the extension could not be built or loaded: {reason}. "
        "Use CPython with its development headers (Python.h) and a C11 compiler on PATH "
        "(or name one in CC), then restart Python. Set DATASHOAL_JIT_CACHE to use a different build cache."
    )


def native():
    """Return the compiled extension, building it on first use, or raise NativeExtensionError."""
    global _module
    module = _module
    if module is _UNSET:
        with _lock:
            if _module is _UNSET:
                try:
                    _module = _compile_or_load()
                except (OSError, RuntimeError, ImportError, ValueError) as exc:
                    error = _failure(exc)
                    error.__cause__ = exc
                    _module = error
            module = _module
    if isinstance(module, NativeExtensionError):
        # Each caller gets its own exception; the build is not retried in this process.
        raise NativeExtensionError(*module.args) from module.__cause__
    return module


_ORACLES = {}


class _Oracles:
    """Pure-Python reference implementations, addressed by their native method names.

    Test-only: differential tests compare these with :func:`native`. Runtime code never
    dispatches here.
    """

    __slots__ = ()

    def __getattr__(self, name):
        try:
            return _ORACLES[name]
        except KeyError:
            raise AttributeError(f"no Python oracle registered for native {name!r}") from None

    def __dir__(self):
        return sorted(_ORACLES)


oracles = _Oracles()


def oracle(name):
    """Register a pure-Python reference implementation of native method ``name``."""

    def register(reference):
        _ORACLES[name] = reference
        return reference

    return register


def native_call(reference, name=None):
    """Return a function that always calls native method ``name``; register ``reference`` as its oracle."""
    name = name or reference.__name__
    oracle(name)(reference)

    def call(*args):
        return getattr(native(), name)(*args)

    call.__name__ = call.__qualname__ = name
    call.__doc__ = reference.__doc__
    call.oracle = reference
    return call
