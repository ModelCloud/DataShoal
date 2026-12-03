---
name: datashoal-native-safety
description: Review DataShoal native extensions and the Python entry points that calculate sizes, allocate memory, or pass files and buffers to them.
---
<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors -->

# Native extension safety

For each affected entry point, trace sizes and ownership from external input to the last access, including direct calls to the JIT module.

- Check signedness, representability and limits before casts, shifts, pointer arithmetic, multiplication or allocation. Check spans as `start <= capacity && length <= capacity - start` after ruling out negatives. Handle zero-length buffers explicitly.
- Bound real work and output before performing it. Cover declared and actual sizes, expanded bytes, item counts, recursion and cumulative budgets across chunks. Apply bounds on encoding and decoding. Use bounded streaming for legitimate large data. Document defaults and explicit overrides. Preserve existing destinations when validation or writing fails.
- Check every allocation and fallible CPython call. Initialize before reading or publishing. Keep each owner or buffer export alive until the final access. Match allocator families and release each acquisition exactly once on success, failure and cancellation.
- Hold strong references to mutable-container elements or snapshot the container. Across a GIL release use only pinned, stable input and private output under construction, or explicit synchronization protecting every accessor. A read-only view of writable storage alone provides no such guarantee. Pin the descriptor across I/O and coordinate close with active readers.
- Exercise boundary values on either side of each limit, truncated and inconsistent input, early exits and concurrency. Test direct native entry points as well as the public Python API. Use tiny limits and sparse fixtures for size tests. Confirm valid results in native and fallback paths.
- Run affected paths under AddressSanitizer and UndefinedBehaviorSanitizer with the JIT accelerator positively verified, and run the free-threaded suite with the GIL disabled. Record platform, coverage and unverified paths. Keep sanitizer findings and performance measurements separate.
- Extend the [seeded fuzz runner](../../../tests/fuzz_codecs.py) when changing a binary format or its limits. Include valid generated input, mutations, an independent result check and a replayable seed. A crash, size-budget breach or timeout fails the run. Keep a minimized fixed regression for each confirmed failure.
