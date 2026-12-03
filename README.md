<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors -->

<h1 align="center"><img src="https://raw.githubusercontent.com/ModelCloud/DataShoal/main/assets/datashoal.png" width="520" alt="DataShoal"></h1>

DataShoal is a small Python library for loading datasets and model files. Use it to read a local shard, sample calibration data for GPT-QModel, or open a checkpoint from your Hugging Face or ModelScope cache. **A default `load()` call makes zero network requests.**

[Documentation wiki](https://github.com/ModelCloud/DataShoal/wiki) · [Quickstart](https://github.com/ModelCloud/DataShoal/wiki/Installation-and-Quickstart)

## Features

- **Stream and sample.** Read JSON, JSONL, CSV, text, Parquet and supported Arrow streams. Filter, transform, batch or sample rows while keeping nested chat messages and token IDs intact.
- **Stay offline by default.** Reuse completed files from your existing cache. Pass `download=True` to allow a fetch. DataShoal verifies new artifact downloads before publishing them to the cache.
- **Keep the install small.** LogBar is the only required package. DataShoal handles calibration and artifact transfers without installing NumPy, pandas, PyArrow, HF Datasets or the Hub SDK.
- **Read and write Parquet directly.** Select just the columns you need. Frequently used codecs compile locally on first use; a Python fallback runs when a compiler is unavailable.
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

### 2. Sample across several shards

Read your training files in a stable order. Filter out blank text, then select up to 128 examples with a repeatable seed. Sampling scans every shard and keeps only the selected rows in memory.

```python
from pathlib import Path
from datashoal import read

shards = sorted(Path("calibration").glob("train-*.jsonl.gz"))
train = read(*shards).filter(lambda row: row["text"].strip())
calibration_rows = train.sample(128, seed=42)
```

### 3. Fetch once and calibrate offline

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

DataShoal read 10,000 chat records in **7.61 ms**. It finished ahead of PyArrow and HF Datasets streaming on every measured read. Reopening an already prepared HF Datasets cache was fastest for the full chat records.

| Workload | DataShoal | PyArrow | HF Datasets streaming | HF Datasets cached |
| --- | ---: | ---: | ---: | ---: |
| Read 10,000 chat records | 7.61 ms | 8.09 ms | 13.76 ms | **7.40 ms** |
| Read only their text | **3.03 ms** | 3.33 ms | 9.22 ms | 3.52 ms |
| Read 250,000 IDs as Python rows | **8.54 ms** | 10.62 ms | 12.39 ms | 12.03 ms |
| Read those IDs into a NumPy array | **0.47 ms** | 0.87 ms | 2.04 ms | 2.05 ms |
| Write 10,000 chat records | **7.22 ms** | 7.72 ms | — | — |

Medians of 51 warm runs on an Apple M5 Ultra. The cached Datasets timings exclude initial cache preparation. [Benchmark setup and reproduction](https://github.com/ModelCloud/DataShoal/wiki/Runtime-and-Performance#reproduce-the-comparison)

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
