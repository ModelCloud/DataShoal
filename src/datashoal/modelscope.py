# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

"""Native ModelScope model and dataset downloads using its repository API."""

import hashlib
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

from . import hub

_ENDPOINT = "https://www.modelscope.cn"


def _get(url, token):
    request = Request(url)
    if token:
        request.add_unredirected_header("Authorization", f"Bearer {token}")
        request.add_unredirected_header("Cookie", f"m_session_id={token}")
    return urlopen(request, timeout=90)


def _entries(base, kind, revision, token):
    def page(endpoint, **params):
        query = urlencode({"Revision": revision, **params})
        with _get(f"{base}/{endpoint}?{query}", token) as response:
            payload = json.load(response)
        if payload.get("Code") != 200:
            raise ValueError(f"ModelScope listing failed: {payload.get('Message')}")
        return payload["Data"]["Files"]

    if kind == "dataset":
        number = 1
        while True:
            files = page("tree", Recursive="True", PageNumber=number, PageSize=100)
            yield from files
            if len(files) < 100:
                return
            number += 1
    else:
        files = page("files", Recursive="True")
        if len(files) < 3000:
            yield from files
            return
        pending = [""]
        while pending:
            root = pending.pop()
            children = page("files", Recursive="False", Root=root)
            if len(children) >= 3000:
                raise ValueError("ModelScope truncated a directory listing")
            for item in children:
                path = hub._relative(item["Path"])
                if path.rpartition("/")[0] != root:
                    raise ValueError("Invalid ModelScope directory listing")
                if item["Type"] == "tree":
                    pending.append(path)
                else:
                    yield item


def _inventory(base, kind, revision, token):
    files = {}
    seen = set()
    for item in _entries(base, kind, revision, token):
        path = hub._relative(item["Path"])
        if path in seen:
            raise ValueError("ModelScope returned a duplicate entry")
        seen.add(path)
        if item["Type"] == "tree":
            continue
        if item["Type"] != "blob":
            raise ValueError("Unexpected ModelScope file listing")
        size, digest, commit = item["Size"], item["Sha256"], item["Revision"]
        if (type(size) is not int or size < 0 or not re.fullmatch("[0-9a-f]{64}", digest or "")
                or not re.fullmatch("[0-9a-f]{40}", commit or "")):
            raise ValueError(f"Incomplete ModelScope integrity metadata for {path}")
        files[path] = [size, digest, commit]
    return files


def _identity(stat):
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def _matches(path, entry, checks):
    try:
        stat = path.stat()
    except FileNotFoundError:
        return False
    if stat.st_size != entry[0] or not path.is_file():
        return False
    # Reuse a successful SHA check only for the identical filesystem object.
    marker = checks / hashlib.sha256(os.fsencode(path)).hexdigest()
    identity = _identity(stat)
    try:
        if json.loads(marker.read_bytes()) == [entry[1], identity]:
            return True
    except (FileNotFoundError, ValueError):
        pass
    with path.open("rb") as cached:
        if (identity != _identity(os.fstat(cached.fileno()))
                or hashlib.file_digest(cached, "sha256").hexdigest() != entry[1]
                or identity != _identity(os.fstat(cached.fileno()))):
            return False
    try:
        hub._write(marker, json.dumps([entry[1], identity]).encode())
    except PermissionError:
        pass  # Read-only shared caches still work.
    return True


def _artifact(repo, kind, filename, revision, token, download, cache_dir=None, endpoint=None, *, force=False):
    hub._repo_dir(repo, kind)
    if repo.count("/") != 1:
        raise ValueError("ModelScope requires an owner/repository ID")
    hub._relative(revision)
    if filename is not None:
        hub._relative(filename)
    cache = cache_dir or os.getenv("MODELSCOPE_CACHE") or os.getenv("MS_CACHE_HOME") or "~/.cache/modelscope"
    root = Path(cache).expanduser() / (kind + "s") / repo.replace("/", "--")
    snapshot = root / "snapshots" / revision
    manifest = root / "datashoal-trees" / (hashlib.sha256(revision.encode()).hexdigest() + ".json")
    checks = root / "datashoal-verified"
    files = json.loads(manifest.read_bytes()) if not force and manifest.is_file() else None
    if filename is not None and not force:
        path = snapshot / filename
        if path.is_file() and (files is None or filename in files and _matches(path, files[filename], checks)):
            return path
    elif files is not None and snapshot.is_dir() and all(
        _matches(snapshot / hub._relative(name), entry, checks)
        for name, entry in files.items()
    ):
        return snapshot
    if not download:
        raise FileNotFoundError(f"No complete cached ModelScope {kind} {repo}@{revision} for {filename or 'snapshot'}")
    token = token or os.getenv("MODELSCOPE_API_TOKEN")
    endpoint = (endpoint or os.getenv("MODELSCOPE_ENDPOINT") or _ENDPOINT).rstrip("/")
    if endpoint not in {"https://modelscope.cn", _ENDPOINT, "https://modelscope.ai", "https://www.modelscope.ai"}:
        raise ValueError("Expected an official HTTPS ModelScope endpoint")
    base = f"{endpoint}/api/v1/{kind}s/{quote(repo)}/repo"
    if files is None or filename is not None and filename not in files:
        files = _inventory(base, kind, revision, token)
        if not force:
            hub._write(manifest, json.dumps(files).encode())
    if filename is not None and filename not in files:
        raise FileNotFoundError(f"{repo}@{revision} has no {filename!r}")
    def fetch(name):
        target = snapshot / hub._relative(name)
        size, digest, commit = files[name]
        if not force and _matches(target, files[name], checks):
            return
        query = urlencode({"Revision": commit, "FilePath": name})
        checksum = hashlib.sha256()
        with _get(f"{base}?{query}", token) as response, hub._atomic(target) as output:
            while block := response.read(1 << 20):
                output.write(block)
                checksum.update(block)
            if output.tell() != size or checksum.hexdigest() != digest:
                raise ValueError(f"Invalid ModelScope download for {name}")
    if filename is not None:
        fetch(filename)
    else:
        with ThreadPoolExecutor(max_workers=4) as pool:
            for _ in pool.map(fetch, files):
                pass
    if force:
        hub._write(manifest, json.dumps(files).encode())
    snapshot.mkdir(parents=True, exist_ok=True)
    return snapshot / filename if filename is not None else snapshot


def _resolve(repo, kind, file, revision, cache_dir, token, local_files_only, endpoint):
    return str(_artifact(repo, kind, file, revision or "master", token,
                         not hub._offline(local_files_only), cache_dir, endpoint))


def model_file_download(model_id, file_path, revision=None, *, cache_dir=None, token=None, local_files_only=True, endpoint=None):
    return _resolve(model_id, "model", file_path, revision, cache_dir, token, local_files_only, endpoint)


def dataset_file_download(dataset_id, file_path, *, revision=None, cache_dir=None, token=None, local_files_only=True, endpoint=None):
    return _resolve(dataset_id, "dataset", file_path, revision, cache_dir, token, local_files_only, endpoint)


def snapshot_download(model_id=None, revision=None, *, repo_id=None, repo_type="model", cache_dir=None,
                      token=None, local_files_only=True, endpoint=None):
    return _resolve(repo_id or model_id, repo_type, None, revision, cache_dir, token, local_files_only, endpoint)


def dataset_snapshot_download(dataset_id, revision=None, *, cache_dir=None, token=None, local_files_only=True, endpoint=None):
    return _resolve(dataset_id, "dataset", None, revision, cache_dir, token, local_files_only, endpoint)
