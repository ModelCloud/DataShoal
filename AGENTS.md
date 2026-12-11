<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors -->

# DataShoal project contract

DataShoal provides low-level ingestion and processing for LLM datasets, checkpoints, and model artifacts. Template rendering (source and chat templates) belongs to Tokenicer, not DataShoal. Preserve text, chat, token IDs, attention masks, and input shard order. GPT-QModel owns tokenization, padding, packing, tensor creation, and quantization.

Every tracked file carries the project copyright header crediting ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors. Use a comment appropriate to the format and preserve required opening delimiters.

## Scope and dependencies

- Keep the build backend standard-library only. LogBar and PyPcre are the only allowed runtime dependencies. Keep the standard-library logging fallback for source tests. Do not add NumPy, Arrow, pandas, PyTorch, or Hugging Face client libraries. Build native data processing with the CPython C API and a C11 compiler. Ship C sources in the universal wheel and sdist. Never distribute DataShoal's compiled extensions. A developer may use reference packages separately to test interoperability.
- **The native extension is a required runtime dependency.** DataShoal supports CPython only and needs a C11 compiler and the interpreter's development headers when it first uses the extension. Compile on first use and cache locally. Every public operation with a native implementation calls it through `_jit.native()` or `_jit.native_call()`. When the build or load fails, `native()` raises `NativeExtensionError` with the compiler or loader reason. Never add a runtime fallback, a switch or an environment variable that selects Python paths. Platform guards for native entries absent on an OS are allowed, such as POSIX-only `wire_read`.
- **Python implementations are test oracles.** Keep a pure-Python reference for every native entry point that has one, registered with `_jit.oracle()` or `_jit.native_call()`. Do not delete an oracle. Compare it with the native result in differential tests, either directly through `_jit.oracles` or through public operations under `tests/oracles.py`. Add an oracle and its differential test when adding a native entry point. Use `tests/fuzz_codecs.py` for binary formats.
- **PyPcre is the only regular-expression engine.** Use `pypcre` (`import pcre`) in Python and PyPcre's ABI in native code. This applies to runtime code, tests, and tools. Do not use Python's `re`, the `regex` package, direct PCRE2 bindings, or another regex engine. Upstream missing capabilities to PyPcre.
- Own the native API. `load(..., type="model"|"dataset"|"safetensors", download=False)` checks local paths and the shared HF cache first. A load must never contact any server without explicit permission. Passing `DownloadConfig()` permits cache fills. Passing `DownloadConfig(force=True)` refreshes remote data and still respects offline mode. Route new loading modes through this shared API. Name abstract operations `load()`/`save()` (`loads()`/`dumps()` for in-memory bytes), with one namespace per format. Keep file-style `read()`, `write()` and `readinto()` for low-level byte I/O. Group checkpoint operations under `SafeTensors`. Its `load()` uses the shared resolver and its `save()` writes local archives. A SafeTensors load returns an archive context manager for one shard. A model load only resolves artifacts; never execute checkpoint code.
- Implement current Xet CAS transfers directly, including reconstruction, content-defined chunking, keyed BLAKE3, xorbs, shard registration and Hub commits. Ordinary Git metadata files coexist with Xet objects. Do not add an old Git LFS transfer client or silently fall back to the HTTP Xet bridge.
- Support native ModelScope model and dataset downloads in its own cache and credential scope. Keep every provider offline by default.
- Keep HF spellings and opt-in import overrides in the compatibility namespace. Never replace installed modules on an ordinary import.
- Keep the native API small and streaming. A prefix read stops early. Seeded sampling uses a private RNG and memory proportional to the requested sample. Document operations that materialize a split.
- Implement current HF-style operations needed by consumers in `datashoal.hf_compat`. Keep legacy aliases, historical-version branches and unused upstream machinery out of the project.
- Use the existing Hugging Face cache layouts and revision semantics. Pinned reads resolve to one commit. Offline reads perform zero network requests. Validate downloaded content before publishing it. Keep credentials out of cache files and cross-origin redirects.

## Native memory and resource safety

All native extensions and their Python callers must guard against overflow, underflow, out-of-bounds access, use before allocation or initialization, and use after free. Enforce resource limits before encoding, decoding or expanding untrusted sizes. Every change to these paths must follow the [native safety skill](.agents/skills/datashoal-native-safety/SKILL.md). Audit both the Python wrapper and direct native entry points. Charge cumulative memory and work before parsing, snapshotting, or decoding. Treat borrowed pointer lifetimes, initialization, integer bounds, and failure cleanup as review requirements. Keep file mappings segmented and release consumed regions as soon as their last cursor moves on. Keep reusable checkpoint indexing, range mapping, row slicing and shard copying in DataShoal. Consumers own model naming, placement and quantization policy. Group SafeTensors header fields, encoded payload descriptors, byte offsets and format helpers under the Python `.wire` namespace. Use short field names inside that namespace. On indexed tensor references, plain `dtype` and `shape` describe the PyTorch result. Preserve the standard SafeTensors JSON keys when serializing files. SafeTensors raw I/O must work independently of PyTorch. Detect optional PyTorch integration without importing the framework on the raw path.

## Free-threaded CPython

Every supported operation must work with the GIL disabled. A change that requires enabling the GIL violates this contract.

- Datasets can be read concurrently. Independent passes have independent cursors. Consumers sharing a DataShoal row or batch cursor divide the entries between them exactly once as they advance it. Scheduling determines which consumer receives each entry.
- Materialized datasets own their nested input values and return detached rows. A split-wide transform takes a snapshot of its split membership before invoking callbacks.
- Keep iteration, decoding, and sampling state local to the operation. Synchronize compound updates to shared mutable state explicitly. Scope synchronization to the cursor or resource involved. Independent pipelines must be able to progress in parallel.
- Cache files may be shared by threads, processes, and other HF clients. Publish complete, validated data atomically. A thread lock alone cannot protect the on-disk cache across processes.
- A custom source factory supplies a fresh iterable per pass. Callers synchronize mutable state in their own callbacks and factories, and coordinate writes to caller-owned arguments during a call. Treat returned ordinary Python collections according to their Python concurrency semantics.

## Wiki maintenance

Every code change that alters what the docs describe must update the [GitHub wiki](https://github.com/ModelCloud/DataShoal/wiki) as part of the same change. This includes new features, changed defaults or behavior, renames, removals and changes to documented limits or workflows. Follow the [wiki maintenance skill](.agents/skills/datashoal-wiki/SKILL.md) to update and verify the affected pages, navigation, examples and README.

Publish every benchmark workload in a readable README comparison table with labeled operations, implementations and units. Follow the benchmark presentation rules in the wiki maintenance skill.

## Verification

Follow the [concurrency skill](.agents/skills/datashoal-concurrency/SKILL.md) when changing dataset execution, storage, caching, or CI. Test new contracts at the public API. Run the regular suite and the free-threaded suite with the native extension loaded; both include the oracle differential tests. Record the interpreter and any unverified paths when reporting results.
