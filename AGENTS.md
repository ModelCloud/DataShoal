<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors -->

# DataShoal project contract

DataShoal ingests and processes LLM datasets, checkpoints and model artifacts.
Preserve text, chat, token IDs, attention masks and shard order. Tokenicer renders
source and chat templates. GPT-QModel owns tokenization, padding, packing, tensor
creation and quantization.

Credit ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors
in every tracked file's copyright header. Use format-specific comments and
preserve opening delimiters.

## Loading and storage

Follow [the API and storage rules](.agents/loading.md) for loaders, providers,
downloads, cache, HF compatibility, streaming, sampling and checkpoints.
Keep providers offline by default, validate before publishing and protect credentials.
Never execute checkpoint code. Raw SafeTensors I/O stays independent of PyTorch.

## Build and runtime

- Standard-library build backend. Only LogBar and PyPcre runtime dependencies.
  Retain stdlib logging for source tests. Exclude NumPy, Arrow, pandas, PyTorch
  and HF clients. Separate interoperability tests may use reference packages.
- Use only PyPcre throughout code, tests and tools (`import pcre` or native ABI).
  Exclude `re`, `regex`, direct PCRE2 bindings and other engines. Upstream gaps.
- CPython only. Ship C API sources in universal wheels and sdists, never binaries.
  Compile on first use with C11 and interpreter headers, then cache locally.
- Public operations must use available native entries via `_jit.native()` or
  `_jit.native_call()`. On failure, `native()` raises `NativeExtensionError`
  with compiler/loader details. No Python fallback or selection switch, including
  environment variables. Guard OS-specific entries such as POSIX `wire_read`.
- Preserve pure Python test oracles. Register each new native entry's oracle
  via `_jit.oracle()` or `_jit.native_call()`. Differentially test all oracles
  via `_jit.oracles` or public operations in `tests/oracles.py`. Fuzz binary
  formats with `tests/fuzz_codecs.py`.

## Native safety

Follow [native safety](.agents/skills/datashoal-native-safety/SKILL.md) for every
native or wrapper change. Audit both entry paths for overflow, underflow, bounds,
allocation, initialization, borrowed lifetimes, use after free and error cleanup.
Charge cumulative memory and work before parsing, snapshotting, encoding, decoding
or expanding untrusted sizes. Segment mappings and release consumed regions
as soon as the last cursor advances.

## Free-threaded CPython

Every supported operation must work with the GIL disabled. A change that requires enabling the GIL violates this contract.

- Datasets can be read concurrently. Independent passes have independent cursors. Consumers sharing a DataShoal row or batch cursor divide the entries between them exactly once as they advance it. Scheduling determines which consumer receives each entry.
- Materialized datasets own their nested input values and return detached rows. A split-wide transform takes a snapshot of its split membership before invoking callbacks.
- Keep iteration, decoding, and sampling state local to the operation. Synchronize compound updates to shared mutable state explicitly. Scope synchronization to the cursor or resource involved. Independent pipelines must be able to progress in parallel.
- Cache files may be shared by threads, processes, and other HF clients. Publish complete, validated data atomically. A thread lock alone cannot protect the on-disk cache across processes.
- A custom source factory supplies a fresh iterable per pass. Callers synchronize mutable state in their own callbacks and factories, and coordinate writes to caller-owned arguments during a call. Treat returned ordinary Python collections according to their Python concurrency semantics.

## Documentation and verification

- Follow [wiki maintenance](.agents/skills/datashoal-wiki/SKILL.md) in the same
  change for new or changed documented behavior, defaults, names, removals,
  limits and workflows. Verify pages, navigation, examples and README. Publish
  every benchmark workload in a README comparison table with operations,
  implementations and units.
- Apply [concurrency checks](.agents/skills/datashoal-concurrency/SKILL.md)
  to dataset execution, storage, caching and CI. Test new contracts publicly.
  Run regular and GIL-disabled suites with native and oracle coverage.
  Report interpreter and unverified paths.
