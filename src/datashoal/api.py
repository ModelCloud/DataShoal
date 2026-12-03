# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

"""Cache-first model artifacts and calibration datasets."""

import json
import re
from importlib.util import find_spec
from dataclasses import dataclass
from pathlib import Path

from . import hub
from .dataset import read
from .tensor_layout import wire_layout as _tensor_layout
from .safetensors import TensorData, TensorLimits, _DEFAULT_LIMITS, _load_archive, _save_archive, wire_encode_header


@dataclass(frozen=True, slots=True, kw_only=True)
class DownloadConfig:
    """Permit remote downloads and optionally refresh already cached content."""

    force: bool = False

    def __post_init__(self):
        if not isinstance(self.force, bool):
            raise TypeError("force must be a boolean")


def _cached_split(repo, split, config, commit, token, force):
    """Recognize unambiguous, conventional source shards in a complete cached tree."""
    root = hub._repo_dir(repo)
    manifest = root / "trees" / f"{commit}.json"
    if not manifest.is_file():
        return None
    listing = json.loads(manifest.read_bytes())
    if listing.get("format_version") != 1:
        return None
    groups = {}
    pattern = re.compile(re.escape(split) + r"(?:-(\d+)-of-(\d+))?\.(parquet|jsonl|json|csv|txt)(?:\.(gz|zst))?$")
    for name, meta in listing["files"].items():
        path = Path(hub._relative(name))
        match = pattern.fullmatch(path.name)
        directories = {config, f"{config}/data", f"data/{config}"}
        if config == "default":
            directories.update({".", "data"})
        if not match or path.parent.as_posix() not in directories or (match[3] == "parquet" and match[4]):
            continue
        key = (path.parent, match[2], match[3], match[4])
        local = root / "snapshots" / commit / path
        if not force and (not local.is_file() or local.stat().st_size != meta["size"]):
            return None
        groups.setdefault(key, []).append((int(match[1] or 0), local))
    if len(groups) == 1:
        key, files = next(iter(groups.items()))
        files.sort()
        if len(files) == int(key[1] or 1) and all(i == index for index, (i, _) in enumerate(files)):
            paths = [path for _, path in files]
            if force:
                for path in paths:
                    name = path.relative_to(root / "snapshots" / commit).as_posix()
                    hub._snapshot_file(repo, "dataset", root, commit, name, listing["files"][name], token, force=True)
            return read(*paths)
    return None


def load(source, *, type, file=None, split=None, config="default", revision=None, download: bool | DownloadConfig = False, token=None, provider="hf", limits: TensorLimits | None = None):
    """Open a local path, a cached repository, an individual file, or a dataset split.

    Whole repositories and model files return paths. Dataset files and named
    splits return repeatable row streams. SafeTensors files return an archive context manager. Pass True or a DownloadConfig to permit network access.
    """
    if not isinstance(download, (bool, DownloadConfig)):
        raise TypeError("download must be a boolean or DownloadConfig")
    force = isinstance(download, DownloadConfig) and download.force
    allow_download = download is not False
    offline = hub._offline(not allow_download)
    if type not in ("model", "dataset", "safetensors"):
        raise ValueError("type must be model, dataset or safetensors")
    if limits is not None:
        if type != "safetensors":
            raise ValueError("limits applies to SafeTensors archives")
        if not isinstance(limits, TensorLimits):
            raise TypeError("limits must be a TensorLimits instance")
    repo_type = "model" if type == "safetensors" else type
    if split is not None and (file is not None or type != "dataset"):
        raise ValueError("split applies to a dataset and cannot be combined with file")
    if provider not in ("hf", "modelscope"):
        raise ValueError("provider must be hf or modelscope")
    if revision is None:
        revision = "master" if provider == "modelscope" else "main"
    local = Path(source).expanduser()
    if local.exists() or isinstance(source, Path):
        if split is not None:
            raise ValueError("choose a local split by supplying its shard path")
        path = local / hub._relative(file) if file is not None else local
        if not path.exists():
            raise FileNotFoundError(path)
        if type == "safetensors" and path.is_dir():
            raise ValueError("Select a SafeTensors shard by filename")
    elif type == "safetensors" and file is None:
        raise ValueError("Select a SafeTensors repository shard with file=")
    elif force and offline:
        raise PermissionError("HF_HUB_OFFLINE disables forced downloads")
    elif provider == "modelscope":
        from . import modelscope
        if split is not None:
            raise ValueError("Select a ModelScope dataset shard by filename")
        path = modelscope._artifact(source, repo_type, file, revision, token, not offline, force=force)
    elif split is not None:
        commit = hub._resolve_commit(source, revision, offline, token, force=force)
        cached = _cached_split(source, split, config, commit, token, force)
        return cached if cached is not None else hub._split_rows(source, config, split, commit, token, offline, force=force)
    else:
        path = hub._artifact(source, repo_type, file, revision, token, allow_download, force=force)
    if type == "safetensors":
        return _load_archive(path, limits=_DEFAULT_LIMITS if limits is None else limits)
    return read(path) if type == "dataset" and path.is_file() else path


class _TorchRangeOperation:
    """Resolve optional PyTorch operations only when requested."""

    def __init__(self, name):
        self.name = name

    def __get__(self, instance, owner):
        if find_spec("torch") is None:
            raise AttributeError(f"{self.name} requires PyTorch")
        from . import torch_ranges
        return getattr(torch_ranges, self.name)


class SafeTensors:
    """Load and save tensor archives using DataShoal's cache and resource policies."""

    wire_encode_header = staticmethod(wire_encode_header)
    wire_layout = staticmethod(_tensor_layout)
    TensorData = TensorData
    TensorLimits = TensorLimits

    @staticmethod
    def load(source, *, file=None, revision=None, download: bool | DownloadConfig = False,
             token=None, provider="hf", limits: TensorLimits | None = None):
        """Return a context manager for one local or repository checkpoint shard."""
        return load(source, type="safetensors", file=file, revision=revision, download=download,
                    token=token, provider=provider, limits=limits)

    index = _TorchRangeOperation("CheckpointIndex")
    read_tensors = _TorchRangeOperation("read_tensors")

    @staticmethod
    def save(path, tensors, *, wire_metadata=None, limits=_DEFAULT_LIMITS, durable=False):
        """Atomically write named raw buffers or PyTorch tensors to a local archive."""
        return _save_archive(Path(path), tensors, metadata=wire_metadata, limits=limits, durable=durable)

    @staticmethod
    def dumps(tensors, *, wire_metadata=None, limits=_DEFAULT_LIMITS):
        """Encode a complete archive into owned bytes within the materialization budget."""
        return _save_archive(None, tensors, metadata=wire_metadata, limits=limits)

    @staticmethod
    def loads(data, *, limits=_DEFAULT_LIMITS):
        """Open an archive from immutable bytes without temporary files."""
        if not isinstance(data, bytes):
            raise TypeError("data must be bytes")
        return _load_archive(data, limits=limits)


def upload(source, repo, *, type, file=None, revision="main", message="Upload with DataShoal", token=None):
    """Upload a file or directory into an existing repository in one Hub commit."""
    import base64
    import os
    from urllib.parse import quote

    from ._xet_upload import store
    from .xet import _request, _Session

    hub._repo_dir(repo, type)
    hub._relative(revision)
    if hub._offline(False):
        raise PermissionError("HF_HUB_OFFLINE disables uploads")
    token = token or os.getenv("HF_TOKEN")
    if not token:
        raise ValueError("Uploading requires a Hub write token")
    if file is not None:
        hub._relative(file)
    path = Path(source)
    if path.is_symlink():
        raise ValueError("Upload requires an explicit regular file or directory")
    if path.is_dir():
        files = []
        for directory, dirs, names in os.walk(path):
            dirs[:] = sorted(d for d in dirs if d not in {".git", ".cache"} and not (Path(directory) / d).is_symlink())
            for name in sorted(names):
                item = Path(directory) / name
                if item.is_symlink() or not item.is_file():
                    raise ValueError(f"Expected a regular file: {item}")
                relative = item.relative_to(path).as_posix()
                files.append((item, hub._relative(f"{file}/{relative}" if file else relative)))
    elif path.is_file():
        files = [(path, hub._relative(file or path.name))]
    else:
        raise FileNotFoundError(path)
    if not files:
        raise ValueError("Upload source is empty")
    parent = hub._info(repo, revision, token, kind=type)["sha"]
    base = f"{hub._HUB}/api/{type}s/{quote(repo)}"
    ref = quote(revision, safe="")
    session = _Session(repo, type, revision, "write", token)
    ops = [{"key": "header", "value": {"summary": message, "description": "", "parentCommit": parent}}]
    for item, remote in files:
        with item.open("rb") as reader:
            size = os.fstat(reader.fileno()).st_size
            sample = base64.b64encode(reader.read(512)).decode("ascii")
            reader.seek(0)
            query = {"files": [{"path": remote, "sample": sample, "size": size}]}
            with _request(f"{base}/preupload/{ref}", token=token, body=json.dumps(query).encode(),
                          headers={"Content-Type": "application/json"}) as response:
                decision, = json.load(response)["files"]
            if decision["path"] != remote:
                raise ValueError("Unexpected path in Hub preupload response")
            if decision.get("shouldIgnore"):
                continue
            if decision["uploadMode"] == "regular" or size == 0:
                content = base64.b64encode(reader.read()).decode("ascii")
                op = {"key": "file", "value": {"path": remote, "encoding": "base64", "content": content}}
            elif decision["uploadMode"] == "lfs":
                digest, count = store(reader, session)
                op = {"key": "lfsFile", "value": {"path": remote, "algo": "sha256", "oid": digest, "size": count}}
            else:
                raise ValueError("Unknown Hub upload mode")
            ops.append(op)
    if len(ops) == 1:
        raise ValueError("All files were ignored by the Hub")
    body = b"".join(json.dumps(op).encode() + b"\n" for op in ops)
    with _request(f"{base}/commit/{ref}", token=token, body=body,
                  headers={"Content-Type": "application/x-ndjson"}) as response:
        return json.load(response)["commitOid"]
