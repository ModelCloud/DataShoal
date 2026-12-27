# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

import io
import os
import subprocess
import sys
import sysconfig
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch


@unittest.skipIf(os.name == "nt", "the fuzz runner uses POSIX resource limits")
class FuzzHarnessTests(unittest.TestCase):
    def test_worker_allocates_python_objects_where_asan_sees_them(self):
        import fuzz_codecs
        from datashoal._jit import native

        # Build the extension first: Popen is replaced process-wide below.
        native()
        launched = []
        real_popen = subprocess.Popen

        def popen(cmd, **kwargs):
            # macOS also calls Popen through subprocess.run to sample RSS with ps.
            if "--worker" not in cmd:
                return real_popen(cmd, **kwargs)
            launched.append((cmd, kwargs))
            # A worker that exits at once, so the runner reaps a real child.
            return real_popen([sys.executable, "-c", ""])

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

    def test_memory_budget_counts_a_transient_peak(self):
        import fuzz_codecs
        from datashoal._jit import native

        native()
        # A worker that touches 48 MiB above its baseline for a few milliseconds,
        # unmaps it and exits cleanly. Sampling its current RSS between sleeps
        # misses that peak; the budget must judge the worker's peak RSS.
        spike = (
            "import mmap, time\n"
            "m = mmap.mmap(-1, 48 << 20)\n"
            "for i in range(0, len(m), mmap.PAGESIZE): m[i] = 1\n"
            "m.close()\n"
            "time.sleep(0.2)\n"
        )
        real_popen = subprocess.Popen

        def popen(cmd, **kwargs):
            return real_popen([sys.executable, "-c", spike], **kwargs)

        argv = ["fuzz_codecs.py", "--cases", "1", "--seed", "0", "--memory-mib", "40"]
        with patch.object(sys, "argv", argv), patch.object(fuzz_codecs.subprocess, "Popen", popen), \
                redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as raised:
            fuzz_codecs.main()
        self.assertIn("RSS budget", str(raised.exception))

        # The same worker within the budget passes.
        argv[-1] = "512"
        with patch.object(sys, "argv", argv), patch.object(fuzz_codecs.subprocess, "Popen", popen), \
                redirect_stdout(io.StringIO()):
            fuzz_codecs.main()


if __name__ == "__main__":
    unittest.main()
