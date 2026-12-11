# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

import io
import os
import subprocess
import sys
import sysconfig
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch


class _FinishedChild:
    pid = os.getpid()
    returncode = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def poll(self):
        return 0

    def wait(self):
        return 0

    def kill(self):
        pass


@unittest.skipIf(os.name == "nt", "the fuzz runner uses POSIX resource limits")
class FuzzHarnessTests(unittest.TestCase):
    def test_worker_allocates_python_objects_where_asan_sees_them(self):
        import fuzz_codecs
        from datashoal._jit import native

        # Build the extension first: Popen is replaced process-wide below.
        native()
        launched = []

        def popen(cmd, **kwargs):
            launched.append((cmd, kwargs))
            return _FinishedChild()

        argv = ["fuzz_codecs.py", "--cases", "1", "--seed", "0"]
        with patch.object(sys, "argv", argv), patch.object(fuzz_codecs.subprocess, "Popen", popen), \
                redirect_stdout(io.StringIO()):
            fuzz_codecs.main()
        (cmd, kwargs), = launched
        self.assertIn("--worker", cmd)
        # Start an interpreter exactly as the runner starts its worker.
        probe = subprocess.run(
            [sys.executable, "-c", "import sys; print(sys.getallocatedblocks())"],
            env=kwargs.get("env"), capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(probe.returncode, 0, probe.stderr)
        if sysconfig.get_config_var("Py_GIL_DISABLED"):
            # Free-threaded CPython always allocates objects with mimalloc and
            # rejects PYTHONMALLOC=malloc; the worker must still start.
            return
        # pymalloc serves objects up to 512 bytes from arenas that AddressSanitizer
        # sees as one allocation, hiding native over-reads of small fuzz inputs.
        self.assertEqual(int(probe.stdout), 0, "fuzz worker allocates Python objects with pymalloc")


if __name__ == "__main__":
    unittest.main()
