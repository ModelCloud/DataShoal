# SPDX-FileCopyrightText: 2026 ModelCloud.ai, qubitium@modelcloud.ai, and DataShoal contributors

"""Standard-library PEP 517 backend for DataShoal's CPython extension."""

import base64
import csv
import hashlib
import io
import os
import platform
import runpy
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import tarfile
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
DIST = f"{PROJECT['name']}-{PROJECT['version']}"


def _metadata():
    return (
        "Metadata-Version: 2.1\n"
        f"Name: {PROJECT['name']}\nVersion: {PROJECT['version']}\n"
        f"Summary: {PROJECT['description']}\nRequires-Python: {PROJECT['requires-python']}\n"
        "Description-Content-Type: text/markdown\n\n"
        + (ROOT / PROJECT["readme"]).read_text(encoding="utf-8")
    ).encode("utf-8")


def build_native(directory):
    """Compile against the running interpreter, including free-threaded ABIs."""
    with tempfile.TemporaryDirectory() as tmp:
        table = runpy.run_path(str(ROOT / "src/datashoal/_gear.py"))["TABLE"]
        constants = ",\n".join(f"UINT64_C(0x{value:x})" for value in table)
        (Path(tmp) / "gear.h").write_text("static const uint64_t gear[256] = {" + constants + "};")
        dest = Path(directory).resolve() / ("_native" + sysconfig.get_config_var("EXT_SUFFIX"))
        source = str(ROOT / "native/codec.c")
        include = sysconfig.get_path("include")
        if os.name == "nt":
            command = ["cl", "/nologo", "/LD", "/MD", "/O2", "/std:c11", "/I" + include, "/I" + tmp,
                       source, "/link", "/OUT:" + str(dest), "/LIBPATH:" + str(Path(sys.base_prefix) / "libs")]
        else:
            compiler = shlex.split(os.environ.get("CC") or sysconfig.get_config_var("CC"))
            command = compiler + ["-std=c11", "-O3", "-fPIC", "-shared", "-I" + include, "-I" + tmp,
                                  source, "-o", str(dest)]
            if sys.platform == "darwin":
                target = os.environ.get("MACOSX_DEPLOYMENT_TARGET") or sysconfig.get_config_var("MACOSX_DEPLOYMENT_TARGET")
                command += ["-undefined", "dynamic_lookup", "-arch", platform.machine(), "-mmacosx-version-min=" + target]
        subprocess.run(command, cwd=tmp, check=True)
        return dest


def wheel_tag():
    py = f"cp{sys.version_info.major}{sys.version_info.minor}"
    abi = py + ("t" if sysconfig.get_config_var("Py_GIL_DISABLED") else "")
    target = sysconfig.get_platform()
    if sys.platform == "darwin":
        version = os.environ.get("MACOSX_DEPLOYMENT_TARGET") or sysconfig.get_config_var("MACOSX_DEPLOYMENT_TARGET")
        major, minor, *_ = (version + ".0").split(".")
        if int(major) >= 11:
            minor = "0"
        target = f"macosx_{major}_{minor}_{platform.machine()}"
    return f"{py}-{abi}-{target.replace('-', '_').replace('.', '_')}"


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    compiler = "cl" if os.name == "nt" else shlex.split(os.environ.get("CC") or sysconfig.get_config_var("CC") or "cc")[0]
    pure = (sys.implementation.name != "cpython" or not shutil.which(compiler)
            or not (Path(sysconfig.get_path("include")) / "Python.h").exists()
            or (config_settings or {}).get("pure-python") == "true")
    tag = "py3-none-any" if pure else wheel_tag()
    filename = f"{DIST}-{tag}.whl"
    info = f"{DIST}.dist-info"
    files = {
        path.relative_to(ROOT / "src").as_posix(): path.read_bytes()
        for path in sorted((ROOT / "src").rglob("*.py"))
    }
    if not pure:
        with tempfile.TemporaryDirectory() as directory:
            extension = build_native(directory)
            files["datashoal/" + extension.name] = extension.read_bytes()
    files[f"{info}/METADATA"] = _metadata()
    files[f"{info}/WHEEL"] = f"Wheel-Version: 1.0\nGenerator: datashoal\nRoot-Is-Purelib: {str(pure).lower()}\nTag: {tag}\n".encode()
    record = io.StringIO(newline="")
    writer = csv.writer(record)
    for name, data in files.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
        writer.writerow((name, f"sha256={digest}", len(data)))
    writer.writerow((f"{info}/RECORD", "", ""))
    files[f"{info}/RECORD"] = record.getvalue().encode("utf-8")
    with zipfile.ZipFile(Path(wheel_directory) / filename, "w", zipfile.ZIP_DEFLATED) as wheel:
        for name, data in files.items():
            wheel.writestr(name, data)
    return filename


def build_sdist(sdist_directory, config_settings=None):
    filename = f"{DIST}.tar.gz"
    paths = [ROOT / name for name in ("pyproject.toml", "README.md", "build_backend.py")]
    paths.extend([ROOT / "native/codec.c", ROOT / "native/parquet.h"])
    paths.extend(sorted((ROOT / "src").rglob("*.py")))
    paths.extend(sorted((ROOT / "tests").rglob("*.py")))
    with tarfile.open(Path(sdist_directory) / filename, "w:gz") as archive:
        for path in paths:
            archive.add(path, arcname=f"{DIST}/{path.relative_to(ROOT).as_posix()}")
        metadata = _metadata()
        entry = tarfile.TarInfo(f"{DIST}/PKG-INFO")
        entry.size = len(metadata)
        archive.addfile(entry, io.BytesIO(metadata))
    return filename
