# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

"""Compile DataShoal's bundled codec on first use and cache it per user and ABI."""

import hashlib
import importlib.util
import logging
import os
import platform
import shlex
import shutil
import stat
import subprocess
import sys
import sysconfig
import tempfile
from contextlib import contextmanager
from pathlib import Path
from threading import Lock

from ._gear import TABLE

_UNSET = object()
_module = _UNSET
_lock = Lock()


def _after_fork():
    global _lock, _module
    _lock = Lock()
    if _module is None:
        _module = _UNSET


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


@contextmanager
def _build_lock(path):
    with path.open("a+b") as handle:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        yield


def _check_cache_entry(path, expected):
    if os.name != "nt":
        entry = path.lstat()
        if not expected(entry.st_mode) or entry.st_uid != os.getuid() or entry.st_mode & 0o022:
            raise PermissionError(f"Unsafe JIT cache entry: {path}")


def _compile_or_load():
    if sys.implementation.name != "cpython":
        raise RuntimeError("the C11 accelerator requires CPython")
    sources = Path(__file__).with_name("native")
    gear = "static const uint64_t gear[256] = {" + ",".join(f"UINT64_C({v})" for v in TABLE) + "};"
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    if not suffix:
        raise RuntimeError("CPython did not report an extension suffix")
    cc = os.environ.get("CC") or ("cl" if os.name == "nt" else sysconfig.get_config_var("CC") or "cc")
    compiler = [cc] if Path(cc).is_file() else shlex.split(cc, posix=os.name != "nt")
    if compiler and os.path.dirname(compiler[0]):
        # Keep separately configured wrappers distinct even in a shared cache.
        compiler[0] = str(Path(compiler[0]).absolute())
    include = sysconfig.get_path("include")
    target = os.environ.get("MACOSX_DEPLOYMENT_TARGET") or sysconfig.get_config_var(
        "MACOSX_DEPLOYMENT_TARGET"
    )
    digest = hashlib.sha256()
    for part in (*sorted(sources.glob("*.h")), sources / "codec.c", Path(__file__)):
        digest.update(part.read_bytes())
    digest.update(
        repr(
            (gear, sys.version, suffix, platform.machine(), sysconfig.get_platform(), include, compiler, target)
        ).encode()
    )
    default = Path(
        os.environ.get("LOCALAPPDATA" if os.name == "nt" else "XDG_CACHE_HOME") or Path.home() / ".cache"
    )
    # Keep the configured entry itself visible to the symlink and permission checks.
    root = Path(os.environ.get("DATASHOAL_JIT_CACHE") or default / "datashoal" / "jit").absolute()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    _check_cache_entry(root, stat.S_ISDIR)
    directory = root / digest.hexdigest()
    directory.mkdir(mode=0o700, exist_ok=True)
    _check_cache_entry(directory, stat.S_ISDIR)
    library = directory / ("_native" + suffix)
    if not library.is_file():
        with _build_lock(directory / "build.lock"):
            if not library.is_file():
                executable = shutil.which(compiler[0]) if compiler else None
                if executable is None:
                    raise FileNotFoundError(f"C compiler {cc!r} was not found on PATH")
                compiler[0] = str(Path(executable).absolute())
                if not include or not (Path(include) / "Python.h").is_file():
                    directory_name = include or "the configured include path"
                    raise FileNotFoundError(f"CPython development header Python.h is missing from {directory_name}")
                with tempfile.TemporaryDirectory(dir=directory) as tmp:
                    out = Path(tmp) / library.name
                    (Path(tmp) / "gear.h").write_text(gear, encoding="ascii")
                    if os.name == "nt":
                        args = [
                            "/nologo",
                            "/LD",
                            "/MD",
                            "/O2",
                            "/std:c11",
                            "/I" + include,
                            "/I" + tmp,
                            str(sources / "codec.c"),
                            "/link",
                            "/OUT:" + str(out),
                            "/LIBPATH:" + str(Path(sys.base_prefix) / "libs"),
                        ]
                    else:
                        args = [
                            "-std=c11",
                            "-O3",
                            "-fPIC",
                            "-shared",
                            "-I" + include,
                            "-I" + tmp,
                            str(sources / "codec.c"),
                            "-o",
                            str(out),
                        ]
                        if sys.platform == "darwin":
                            args.extend(["-undefined", "dynamic_lookup", "-arch", platform.machine()])
                            if target:
                                args.append("-mmacosx-version-min=" + target)
                    result = subprocess.run(
                        [*compiler, *args], cwd=tmp, capture_output=True, text=True, errors="replace"
                    )
                    if result.returncode:
                        detail = (result.stderr or result.stdout).strip()[-1200:]
                        raise RuntimeError(f"{cc} exited with status {result.returncode}: {detail}")
                    out.chmod(0o700)
                    os.replace(out, library)
    _check_cache_entry(library, stat.S_ISREG)
    spec = importlib.util.spec_from_file_location("datashoal._native", library)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _warn(reason):
    message = (
        f"DataShoal is using slower Python fallbacks because the C11 accelerator is unavailable ({reason}). "
        "Use CPython with matching development headers and a C11 compiler on PATH, then restart Python."
    )
    try:
        from logbar import LogBar
    except ImportError:
        logging.getLogger("datashoal").warning(message)
    else:
        LogBar.shared().warning(message)


def native():
    global _module
    if _module is _UNSET:
        with _lock:
            if _module is _UNSET:
                try:
                    _module = _compile_or_load()
                except (OSError, RuntimeError, ImportError, ValueError) as exc:
                    _module = None
                    _warn(exc)
    return _module


def accelerate(fallback, name=None):
    def dispatch(*args):
        module = native()
        method = getattr(module, name or fallback.__name__) if module is not None else fallback
        return method(*args)

    return dispatch
