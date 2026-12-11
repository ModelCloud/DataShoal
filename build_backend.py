# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

"""Standard-library PEP 517 backend for source-only distributions."""

import base64
import csv
import gzip
import hashlib
import io
import os
import tarfile
import time
import tomllib
import zipfile
from pathlib import Path
from sys import implementation as _implementation

ROOT = Path(__file__).resolve().parent
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
DIST = f"{PROJECT['name']}-{PROJECT['version']}"


def _metadata():
    return (
        "Metadata-Version: 2.2\n"
        f"Name: {PROJECT['name']}\nVersion: {PROJECT['version']}\n"
        f"Summary: {PROJECT['description']}\nRequires-Python: {PROJECT['requires-python']}\n"
        + "".join(f"Requires-Dist: {dep}\n" for dep in PROJECT["dependencies"])
        + "".join(f"Classifier: {item}\n" for item in PROJECT["classifiers"])
        + "Description-Content-Type: text/markdown\n\n"
        + (ROOT / PROJECT["readme"]).read_text(encoding="utf-8")
    ).encode("utf-8")


PACKAGE = ROOT / "datashoal"


def _sources():
    """Package sources shipped in both distributions: Python modules and native C sources."""
    return sorted(
        path
        for pattern in ("*.py", "*.c", "*.h")
        for path in PACKAGE.rglob(pattern)
        if "__pycache__" not in path.parts
    )


def _check_runtime():
    if _implementation.name != "cpython":
        raise RuntimeError("Building DataShoal requires CPython 3.11 or newer")


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    _check_runtime()
    tag = "py3-none-any"
    filename = f"{DIST}-{tag}.whl"
    info = f"{DIST}.dist-info"
    files = {
        path.relative_to(ROOT).as_posix(): path.read_bytes()
        for path in _sources()
    }
    files[f"{info}/METADATA"] = _metadata()
    files[f"{info}/WHEEL"] = f"Wheel-Version: 1.0\nGenerator: datashoal\nRoot-Is-Purelib: true\nTag: {tag}\n".encode()
    record = io.StringIO(newline="")
    writer = csv.writer(record)
    for name, data in files.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
        writer.writerow((name, f"sha256={digest}", len(data)))
    writer.writerow((f"{info}/RECORD", "", ""))
    files[f"{info}/RECORD"] = record.getvalue().encode("utf-8")
    epoch = os.environ.get("SOURCE_DATE_EPOCH")
    timestamp = time.gmtime(max(315532800, int(epoch)))[:6] if epoch is not None else None
    with zipfile.ZipFile(Path(wheel_directory) / filename, "w", zipfile.ZIP_DEFLATED) as wheel:
        for name, data in files.items():
            member = name if timestamp is None else zipfile.ZipInfo(name, timestamp)
            wheel.writestr(member, data, compress_type=zipfile.ZIP_DEFLATED)
    return filename


def build_sdist(sdist_directory, config_settings=None):
    _check_runtime()
    filename = f"{DIST}.tar.gz"
    paths = [ROOT / name for name in ("pyproject.toml", "README.md", "build_backend.py")]
    paths.extend(_sources())
    epoch = os.environ.get("SOURCE_DATE_EPOCH")
    timestamp = int(epoch) if epoch is not None else None

    def normalize(member):
        if timestamp is not None:
            member.mtime = timestamp
            member.uid = member.gid = 0
            member.uname = member.gname = ""
            member.mode = 0o644
        return member

    with gzip.GzipFile(Path(sdist_directory) / filename, "wb", mtime=timestamp) as compressed, \
            tarfile.open(fileobj=compressed, mode="w") as archive:
        for path in paths:
            archive.add(path, arcname=f"{DIST}/{path.relative_to(ROOT).as_posix()}", filter=normalize)
        metadata = _metadata()
        entry = tarfile.TarInfo(f"{DIST}/PKG-INFO")
        entry.size = len(metadata)
        archive.addfile(normalize(entry), io.BytesIO(metadata))
    return filename
