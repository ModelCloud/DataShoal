# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

import os
import shutil
import subprocess
import sys
from email.parser import BytesParser
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from build_backend import ROOT, build_sdist, build_wheel


class BuildTests(unittest.TestCase):
    def test_sdist_declares_current_core_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            with tarfile.open(output / build_sdist(output)) as archive:
                path, = (member for member in archive.getmembers() if member.name.endswith("/PKG-INFO"))
                metadata = BytesParser().parsebytes(archive.extractfile(path).read())
        self.assertEqual(metadata["Metadata-Version"], "2.2")
        self.assertEqual(metadata["Requires-Python"], ">=3.11")
        # The required native extension uses the CPython C API.
        classifiers = metadata.get_all("Classifier")
        self.assertIn("Programming Language :: Python :: Implementation :: CPython", classifiers)
        self.assertFalse([c for c in classifiers if "Implementation ::" in c and not c.endswith(":: CPython")])

    def test_source_builds_reject_unsupported_interpreters(self):
        with tempfile.TemporaryDirectory() as directory, patch("build_backend._implementation", SimpleNamespace(name="pypy")):
            for build in (build_sdist, build_wheel):
                with self.subTest(build=build.__name__):
                    with self.assertRaisesRegex(RuntimeError, "requires CPython"):
                        build(directory)
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_distribution_uses_configured_build_epoch(self):
        epoch = 1700000000
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            source = output / "source"
            source.mkdir()
            for name in ("README.md", "pyproject.toml", "build_backend.py"):
                shutil.copyfile(ROOT / name, source / name)
            shutil.copytree(ROOT / "datashoal", source / "datashoal")
            with patch.dict("os.environ", {"SOURCE_DATE_EPOCH": str(epoch)}), patch.multiple(
                "build_backend", ROOT=source, PACKAGE=source / "datashoal"
            ):
                sdist = output / build_sdist(output)
                wheel = output / build_wheel(output)
            with tarfile.open(sdist) as archive:
                self.assertTrue(all(member.mtime == epoch for member in archive))
                self.assertEqual(int.from_bytes(sdist.read_bytes()[4:8], "little"), epoch)
            with zipfile.ZipFile(wheel) as archive:
                self.assertEqual({entry.date_time for entry in archive.infolist()}, {(2023, 11, 14, 22, 13, 20)})
                metadata = next(name for name in archive.namelist() if name.endswith("/METADATA"))
                self.assertIn(b"https://raw.githubusercontent.com/ModelCloud/DataShoal/main/assets/", archive.read(metadata))

    def test_failed_build_keeps_previous_distribution_and_leaves_no_partial_file(self):
        # A frontend rebuilding into dist/ (same version) must not lose the previous
        # artifact or publish a truncated one when writing fails part-way, for example
        # when the disk fills. A truncated sdist is still a readable gzip/tar stream.
        def fail_on_third(owner, method):
            real = getattr(owner, method)
            calls = []

            def flaky(self, *args, **kwargs):
                calls.append(None)
                if len(calls) == 3:
                    raise OSError(28, "No space left on device")
                return real(self, *args, **kwargs)

            return patch.object(owner, method, flaky)

        for build, failure in (
            (build_sdist, fail_on_third(tarfile.TarFile, "addfile")),
            (build_wheel, fail_on_third(zipfile.ZipFile, "writestr")),
        ):
            with self.subTest(build=build.__name__), tempfile.TemporaryDirectory() as directory:
                output = Path(directory)
                name = build(output)
                previous = (output / name).read_bytes()
                with failure, self.assertRaisesRegex(OSError, "No space left"):
                    build(output)
                self.assertEqual([path.name for path in output.iterdir()], [name])
                self.assertEqual((output / name).read_bytes(), previous)

    def _source_copy(self, output):
        source = output / "source"
        source.mkdir()
        for name in ("README.md", "pyproject.toml", "build_backend.py"):
            shutil.copyfile(ROOT / name, source / name)
        shutil.copytree(ROOT / "datashoal", source / "datashoal", ignore=shutil.ignore_patterns("__pycache__"))
        return source

    @unittest.skipIf(os.name == "nt", "POSIX symlinks")
    def test_hidden_editor_files_are_not_shipped(self):
        # Emacs marks a modified buffer with a dangling `.#<name>` symlink whose target
        # is user@host.pid. Such entries must neither break the wheel build nor put the
        # developer's user and host names into the sdist.
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            source = self._source_copy(output)
            (source / "datashoal" / "native" / ".#codec.c").symlink_to("dev@workstation.4242:1700000000")
            (source / "datashoal" / ".scratch.py").write_text("SECRET = 1\n")
            with patch.multiple("build_backend", ROOT=source, PACKAGE=source / "datashoal"):
                sdist = output / build_sdist(output)
                wheel = output / build_wheel(output)
            with tarfile.open(sdist) as archive, zipfile.ZipFile(wheel) as w:
                for names in (archive.getnames(), w.namelist()):
                    self.assertFalse([n for n in names if "/." in n], names)
                self.assertFalse([m.name for m in archive.getmembers() if not m.isfile()])

    @unittest.skipIf(os.name == "nt", "POSIX symlinks")
    def test_symlinked_sources_are_rejected_by_both_builds(self):
        # A symlink would ship the target's bytes in the wheel but a link in the sdist,
        # so the two distributions disagree and the wheel can carry any file the
        # builder can read. Both builds refuse it and publish nothing.
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            source = self._source_copy(output)
            outside = output / "credentials.txt"
            outside.write_text("token\n")
            (source / "datashoal" / "native" / "extra.h").symlink_to(outside)
            dist = output / "dist"
            dist.mkdir()
            with patch.multiple("build_backend", ROOT=source, PACKAGE=source / "datashoal"):
                for build in (build_sdist, build_wheel):
                    with self.subTest(build=build.__name__):
                        with self.assertRaisesRegex(ValueError, "symlink.*extra.h"):
                            build(dist)
            self.assertEqual(list(dist.iterdir()), [])

    @unittest.skipIf(os.name == "nt", "POSIX permission bits")
    def test_distributions_are_created_with_umask_permissions(self):
        with tempfile.TemporaryDirectory() as directory:
            for build in (build_sdist, build_wheel):
                with self.subTest(build=build.__name__):
                    mode = (Path(directory) / build(directory)).stat().st_mode & 0o777
                    umask = os.umask(0o022)
                    os.umask(umask)
                    self.assertEqual(mode, 0o666 & ~umask)


# Runs in a fresh interpreter whose only DataShoal is the unpacked distribution: it must
# compile the native extension from the shipped C sources and round-trip real data.
_SMOKE = """
import sys
from pathlib import Path
root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root))
import datashoal
assert Path(datashoal.__file__).resolve().is_relative_to(root), datashoal.__file__
from datashoal import Parquet, SafeTensors
from datashoal._jit import native
assert Path(native().__file__).resolve().is_relative_to(Path(sys.argv[2]).resolve())
rows = [{"id": 1, "text": "a", "tags": ["x", None]}, {"id": 2, "text": None, "tags": []}]
out = Path(sys.argv[2]) / "rows.parquet"
Parquet.save(out, rows, schema={"id": "int32", "text": "string", "tags": ["string"]})
assert Parquet.load(out).collect() == rows
weights = Path(sys.argv[2]) / "w.safetensors"
SafeTensors.save(weights, {"w": SafeTensors.wire.TensorData("U8", (3,), b"abc")})
with SafeTensors.load(weights) as archive:
    assert archive.read("w") == b"abc"
print("ok")
"""


class DistributionSmokeTests(unittest.TestCase):
    """Install-equivalent checks: the suites import the source checkout, never a built distribution."""

    def run_unpacked(self, package_root, work):
        cache = Path(work) / "jit"
        cache.mkdir()
        env = {**os.environ, "DATASHOAL_JIT_CACHE": str(cache)}
        result = subprocess.run(
            [sys.executable, "-I", "-c", _SMOKE, str(package_root), str(cache)],
            cwd=work, env=env, capture_output=True, text=True, timeout=300,
        )
        self.assertEqual(result.returncode, 0, result.stderr[-3000:])
        self.assertEqual(result.stdout.strip().splitlines()[-1], "ok")

    def test_wheel_installs_builds_native_extension_and_round_trips(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            with zipfile.ZipFile(output / build_wheel(output)) as wheel:
                wheel.extractall(output / "site")
            self.run_unpacked(output / "site", directory)

    def test_sdist_rebuilds_a_working_wheel(self):
        # Frontends such as `python -m build` and pip build the wheel from the sdist.
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            with tarfile.open(output / build_sdist(output)) as archive:
                # CPython 3.11.0-3.11.3 predate extraction filters.
                safe = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
                archive.extractall(output / "src", **safe)
            source, = (output / "src").iterdir()
            dist = output / "dist"
            dist.mkdir()
            result = subprocess.run(
                [sys.executable, "-I", "-c",
                 "import sys; sys.path.insert(0, '.'); import build_backend; "
                 "print(build_backend.build_wheel(sys.argv[1]))", str(dist)],
                cwd=source, capture_output=True, text=True, timeout=300,
            )
            self.assertEqual(result.returncode, 0, result.stderr[-3000:])
            with zipfile.ZipFile(dist / result.stdout.strip().splitlines()[-1]) as wheel:
                wheel.extractall(output / "site")
            self.run_unpacked(output / "site", directory)
