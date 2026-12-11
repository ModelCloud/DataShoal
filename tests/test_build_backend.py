# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

import shutil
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
