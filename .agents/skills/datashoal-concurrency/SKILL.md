---
# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors
name: datashoal-concurrency
description: Implement or review DataShoal dataset and cache operations under free-threaded CPython, and verify them with the GIL disabled.
---

Read the [project contract](../../../AGENTS.md) first.

1. Trace where each mutable object originates and who retains it after return. For streams, distinguish separate passes from consumers advancing one cursor. For transforms, consider callbacks that mutate their inputs or the original split mapping.
2. Reproduce an overlap with a barrier or event. Assert row identity, count, order within each batch, or complete cache contents. Use timeouts so a lock regression fails the test. For a storage change, exercise the same cache key from concurrent clients and check offline replay after publication.
3. Run both suites from the repository root with the runtime dependencies installed. Substitute your interpreter paths. The native extension is required, so first confirm that it builds and loads; a `NativeExtensionError` here means the compiler or headers are missing, not that tests may run without it. The free-threaded runner checks the build flag and actual GIL state before and after the suite. Both suites include the native-versus-oracle differential tests.

```sh
python3 -c "from datashoal._jit import native; native()"
python3 -m unittest discover -s tests
python3.14t -X gil=0 tests/run_free_threaded.py
```

When adding a new import or decoder, exercise its active path under that interpreter. Keep fixtures and CI independent of third-party packages and network services.
