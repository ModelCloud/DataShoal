<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors -->

# Loading and storage

## Public API

Route every mode through `load(..., type="model"|"dataset"|"safetensors", download=False)`.
Check local paths and shared HF cache first. Require explicit permission for
network access. `DownloadConfig()` allows fills and `DownloadConfig(force=True)`
refreshes while respecting offline mode. Model loads resolve artifacts only.
Never execute checkpoint code.

Use one namespace per format. Use `load()`/`save()` for abstract operations,
`loads()`/`dumps()` for bytes and `read()`, `write()`, `readinto()` for raw I/O.
`SafeTensors.load()` uses the shared resolver and returns a single-shard
archive context manager. `SafeTensors.save()` writes local archives.

## Providers and compatibility

- Implement current Xet CAS transfers directly, including reconstruction, content-defined chunking, keyed BLAKE3, xorbs, shard registration and Hub commits. Ordinary Git metadata files coexist with Xet objects. Do not add an old Git LFS transfer client or silently fall back to the HTTP Xet bridge.
- Support native ModelScope model and dataset downloads in its own cache and credential scope. Keep every provider offline by default.
- Keep HF spellings and opt-in import overrides in the compatibility namespace. Never replace installed modules on an ordinary import.
- Keep the native API small and streaming. A prefix read stops early. Seeded sampling uses a private RNG and memory proportional to the requested sample. Document operations that materialize a split.
- Implement current HF-style operations needed by consumers in `datashoal.hf_compat`. Keep legacy aliases, historical-version branches and unused upstream machinery out of the project.
- Use the existing Hugging Face cache layouts and revision semantics. Pinned reads resolve to one commit. Offline reads perform zero network requests. Validate downloaded content before publishing it. Keep credentials out of cache files and cross-origin redirects.

## Checkpoints

Keep reusable checkpoint indexing, range mapping, row slicing and shard copying in DataShoal. Consumers own model naming, placement and quantization policy. Group SafeTensors header fields, encoded payload descriptors, byte offsets and format helpers under the Python `.wire` namespace. Use short field names inside that namespace. On indexed tensor references, plain `dtype` and `shape` describe the PyTorch result. Preserve the standard SafeTensors JSON keys when serializing files. SafeTensors raw I/O must work independently of PyTorch. Detect optional PyTorch integration without importing the framework on the raw path.
