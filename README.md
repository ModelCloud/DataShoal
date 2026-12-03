<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors -->

<h1 align="center"><img src="https://raw.githubusercontent.com/ModelCloud/DataShoal/main/assets/datashoal.png" width="520" alt="DataShoal"></h1>

DataShoal is a small Python library for loading datasets and model files. Use it to read a local shard, sample calibration data for GPT-QModel, or open a checkpoint from your Hugging Face or ModelScope cache. **A default `load()` call makes zero network requests.**

[Documentation wiki](https://github.com/ModelCloud/DataShoal/wiki) · [Quickstart](https://github.com/ModelCloud/DataShoal/wiki/Installation-and-Quickstart)

## Features

- **Stream and sample.** Read JSON, JSONL, CSV, text, Parquet and supported Arrow streams. Filter, transform, batch or sample rows while keeping nested chat messages and token IDs intact.
- **Stay offline by default.** Reuse completed files from your existing cache. Pass `download=True` to allow a fetch. DataShoal verifies new artifact downloads before publishing them to the cache.
- **Keep the install small.** LogBar is the only required package. DataShoal handles calibration and artifact transfers without installing NumPy, pandas, PyArrow, HF Datasets or the Hub SDK.
- **Read and write Parquet directly.** Select just the columns you need. Frequently used codecs compile locally on first use; a Python fallback runs when a compiler is unavailable.
- **Read and write SafeTensors.** Inspect a checkpoint, stream individual weights as bytes, or load tensors into an installed PyTorch runtime. [SafeTensors guide](https://github.com/ModelCloud/DataShoal/wiki/SafeTensors)
- **Use threads with the GIL disabled.** Independent readers can run concurrently on free-threaded CPython. Threads sharing one iterator divide its rows between them.
- **Work with model hubs.** Download files or snapshots from Hugging Face and ModelScope, upload to Hugging Face using native Xet support, or opt into HF-compatible imports for supported downstream consumers.

## Usage

Install from GitHub with Python 3.11 or newer:

```sh
python -m pip install git+https://github.com/ModelCloud/DataShoal.git
```

### 1. Preview a local dataset

Given a local JSONL file with one record per line, read its first three rows:

```python
from datashoal import load

rows = load("train.jsonl", type="dataset")
print(rows.take(3))
```

### 2. Write and read a SafeTensors checkpoint

Save two weights from a Python buffer, then read them back. PyTorch is optional.

```python
from struct import pack, unpack
from datashoal import TensorData, open_safetensors, write_safetensors

scale = TensorData("F32", (2,), pack("<2f", 1.25, 2.5))
write_safetensors("example.safetensors", {"scale": scale})

with open_safetensors("example.safetensors") as archive:
    assert archive.tensors["scale"].shape == (2,)
    assert unpack("<2f", archive.read("scale")) == (1.25, 2.5)
```

For large weights, iterate over `archive.chunks("scale")`. With PyTorch installed, `archive.torch("scale")` returns a writable tensor. [SafeTensors guide](https://github.com/ModelCloud/DataShoal/wiki/SafeTensors)

### 3. Sample across several shards

Read your training files in a stable order. Filter out blank text, then select up to 128 examples with a repeatable seed. Sampling scans every shard and keeps only the selected rows in memory.

```python
from pathlib import Path
from datashoal import read

shards = sorted(Path("calibration").glob("train-*.jsonl.gz"))
train = read(*shards).filter(lambda row: row["text"].strip())
calibration_rows = train.sample(128, seed=42)
```

### 4. Fetch once and calibrate offline

Pin a public calibration dataset to a specific revision. Run the first call on a connected machine to populate its cache. Later runs using that cache can omit download permission entirely.

```python
from datashoal import load

repo = "neuralmagic/calibration"
shard = dict(type="dataset", file="llm.parquet",
             revision="fb6bc2f8c66543876fb31613f5872b9030220e15")
load(repo, **shard, download=True)

calibration_rows = load(repo, **shard).sample(128, seed=42)
```

With a loaded GPT-QModel `model`, pass those rows directly to quantization:

```python
from gptqmodel.quantization import CalibrationConfig

model.quantize(CalibrationConfig(dataset=calibration_rows, batch_size=1))
```

For checkpoints, `load("org/model", type="model")` returns a cached snapshot directory. Add `file="config.json"` to get one file, or `provider="modelscope"` to select ModelScope. See the wiki for [loading options](https://github.com/ModelCloud/DataShoal/wiki/Loading-Reference), [Hub uploads](https://github.com/ModelCloud/DataShoal/wiki/Xet-and-Uploads) and [HF compatibility](https://github.com/ModelCloud/DataShoal/wiki/Hugging-Face-Compatibility).

## Parquet benchmarks

Each cell shows **elapsed time / peak process memory** for the same Python chat records. Streaming consumed 1,024 rows at a time.

| Rows | Mode | DataShoal | PyArrow | HF Datasets |
| ---: | --- | ---: | ---: | ---: |
| 10,000 | Collect | **7.55 ms / 92 MiB** | 9.24 ms / 257 MiB | 9.29 ms / 187 MiB |
| 10,000 | Stream | **7.66 ms / 75 MiB** | 11.72 ms / 119 MiB | 9.83 ms / 203 MiB |
| 100,000 | Collect | 90.97 ms / **433 MiB** | 92.91 ms / 1,065 MiB | **88.98 ms** / 723 MiB |
| 100,000 | Stream | **70.81 ms / 95 MiB** | 117.81 ms / 240 MiB | 72.44 ms / 343 MiB |

DataShoal used the least memory in all four cases. HF Datasets reopened a prepared local cache for collection. The 100,000-row fixture repeats the smaller chat corpus ten times. Each library ran in separate processes on an Apple M5 Ultra. [Benchmark methods and reproduction](https://github.com/ModelCloud/DataShoal/wiki/Runtime-and-Performance#reproduce-the-comparison)

## SafeTensors benchmarks

For a 64 MiB integer tensor, DataShoal read the payload into owned bytes in **2.89 ms** and streamed owned 1 MiB chunks in **2.34 ms**. The Rust-backed SafeTensors 0.8.0 NumPy interface took **5.16 ms** and **7.67 ms** for the same outputs. Writing the file took **5.29 ms** with DataShoal and **4.83 ms** with SafeTensors. DataShoal publishes writes atomically. [Benchmark details](https://github.com/ModelCloud/DataShoal/wiki/Runtime-and-Performance#safetensors-file-io)

## Native extension op benchmarks

Speedup of the current native CPython extension ops over the previous release on identical inputs. Each cell is the median ratio of 15 alternating rounds with both builds loaded in one process.

| Op | Used by | Small | Medium | Large |
| --- | --- | ---: | ---: | ---: |
| LZ4 frame decode | Xet downloads | **2.00x** | **3.49x** | **4.12x** |
| Keyed BLAKE3 (64 B / 4 KiB / 64 KiB) | Xet hashing | 1.26x | **1.94x** | **3.23x** |
| Content-defined chunking | Xet uploads | **1.48x** | **1.98x** | **2.10x** |
| Positional tensor read (1 / 64 / 256 MiB) | SafeTensors | 1.00x | **1.51x** | **2.56x** |
| Level encoding | Parquet writes | **1.59x** | **1.79x** | **1.71x** |
| Repetition levels | Parquet reads | **1.54x** | **1.66x** | **1.41x** |
| Snappy page decode | Parquet reads | **1.32x** | 1.18x | 1.17x |
| Page and footer metadata | Parquet reads | 1.18x | 1.18x | 1.19x |

String, dictionary and record assembly spend their time creating Python objects and stay within 5% of the previous release. Text packing no longer attaches a cached UTF-8 copy to every non-ASCII input string. That copy previously kept 15.3 MiB alive after writing a 15.7 MiB file. Measured on x86-64 with CPython 3.14.4. [Reproduce with `benchmarks/native.py`](https://github.com/ModelCloud/DataShoal/wiki/Runtime-and-Performance#native-extension-ops)

## Attributions and citations 📚

DataShoal implements the Xet protocol for uploads to and downloads from the
Hugging Face Hub. Please credit Hugging Face’s Xet team when citing the protocol.

| Work | Authors / project | Reference |
| --- | --- | --- |
| DataShoal | ModelCloud.ai, [@qubitiium](https://x.com/qubitium), and DataShoal contributors | [Project](https://github.com/ModelCloud/DataShoal) |
| Xet | Hugging Face’s Xet team and contributors | [Protocol specification](https://huggingface.co/docs/xet/en/index) · [Reference implementation](https://github.com/huggingface/xet-core) |

### Cite DataShoal and the Xet protocol (BibTeX)

```bibtex
@misc{modelcloud_datashoal,
  author = {{ModelCloud.ai} and {@qubitiium} and {DataShoal contributors}},
  title  = {{DataShoal}},
  url    = {https://github.com/ModelCloud/DataShoal}
}

@misc{huggingface_xet_protocol,
  author = {{Hugging Face}},
  title  = {{Xet Protocol Specification}},
  url    = {https://huggingface.co/docs/xet/en/index}
}
```
