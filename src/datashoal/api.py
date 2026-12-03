"""Cache-first model artifacts and calibration datasets."""

import json
import re
from pathlib import Path

from . import hub
from .dataset import read


def _cached_split(repo, split, config, commit):
    """Recognize unambiguous, conventional source shards in a complete cached tree."""
    root = hub._repo_dir(repo)
    manifest = root / "trees" / f"{commit}.json"
    if not manifest.is_file():
        return None
    listing = json.loads(manifest.read_bytes())
    if listing.get("format_version") != 1:
        return None
    groups = {}
    pattern = re.compile(re.escape(split) + r"(?:-(\d+)-of-(\d+))?\.(jsonl|csv|txt)(?:\.(gz|zst))?$")
    for name, meta in listing["files"].items():
        path = Path(hub._relative(name))
        match = pattern.fullmatch(path.name)
        directories = {config, f"{config}/data", f"data/{config}"}
        if config == "default":
            directories.update({".", "data"})
        if not match or path.parent.as_posix() not in directories:
            continue
        key = (path.parent, match[2], match[3], match[4])
        local = root / "snapshots" / commit / path
        if not local.is_file() or local.stat().st_size != meta["size"]:
            return None
        groups.setdefault(key, []).append((int(match[1] or 0), local))
    if len(groups) == 1:
        key, files = next(iter(groups.items()))
        files.sort()
        if len(files) == int(key[1] or 1) and all(i == index for index, (i, _) in enumerate(files)):
            return read(*(path for _, path in files))
    return None


def load(source, *, type, file=None, split=None, config="default", revision=None, download=False, token=None, provider="hf"):
    """Open a local path, a cached repository, an individual file, or a dataset split.

    Whole repositories and model files return paths. Dataset files and named
    splits return repeatable row streams. Network access requires download=True.
    """
    if not isinstance(download, bool):
        raise TypeError("download must be a boolean")
    if type not in ("model", "dataset"):
        raise ValueError("type must be model or dataset")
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
    elif provider == "modelscope":
        from . import modelscope
        if split is not None:
            raise ValueError("Select a ModelScope dataset shard by filename")
        path = modelscope._artifact(source, type, file, revision, token, not hub._offline(not download))
    elif split is not None:
        offline = hub._offline(not download)
        commit = hub._resolve_commit(source, revision, offline, token)
        cached = _cached_split(source, split, config, commit)
        return cached if cached is not None else hub._split_rows(source, config, split, commit, token, offline)
    else:
        path = hub._artifact(source, type, file, revision, token, download)
    return read(path) if type == "dataset" and path.is_file() else path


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
