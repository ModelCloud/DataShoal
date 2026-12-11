# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

"""Native ModelScope model and dataset downloads using its repository API."""

import hashlib
import json
import os
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

import pcre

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
        if (type(size) is not int or size < 0 or not pcre.fullmatch("[0-9a-f]{64}", digest or "")
                or not pcre.fullmatch("[0-9a-f]{40}", commit or "")):
            raise ValueError(f"Incomplete ModelScope integrity metadata for {path}")
        files[path] = [size, digest, commit]
    return files


def _identity(stat):
    return list(hub._file_identity(stat))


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


def _read_ref(path):
    try:
        return json.loads(path.read_bytes())
    except FileNotFoundError:
        return None


def _generation_path(generations, name):
    if "/" in hub._relative(name):
        raise ValueError("Invalid ModelScope snapshot reference")
    return generations / name


def _download_files(base, token, snapshot, files, names, checks, *, force):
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

    if len(names) == 1:
        fetch(next(iter(names)))
    elif names:
        with ThreadPoolExecutor(max_workers=4) as pool:
            for _ in pool.map(fetch, names):
                pass


def _publish_generation(base, token, generations, ref, entries, checks):
    generations.mkdir(parents=True, exist_ok=True)
    snapshot = Path(tempfile.mkdtemp(dir=generations))
    try:
        _download_files(base, token, snapshot, entries, entries, checks, force=True)
    except BaseException:
        shutil.rmtree(snapshot, ignore_errors=True)
        raise
    # Publish only after every worker has validated its file. Once reference
    # publication starts, the directory can be visible to other processes.
    hub._write(ref, json.dumps({"snapshot": snapshot.name, "files": entries}).encode())
    return snapshot


def _artifact(repo, kind, filename, revision, token, download, cache_dir=None, endpoint=None, *, force=False):
    hub._repo_key(repo, kind)
    if repo.count("/") != 1:
        raise ValueError("ModelScope requires an owner/repository ID")
    hub._relative(revision)
    if filename is not None:
        hub._relative(filename)
    cache = cache_dir or os.getenv("MODELSCOPE_CACHE") or os.getenv("MS_CACHE_HOME") or "~/.cache/modelscope"
    root = Path(cache).expanduser() / (kind + "s") / repo.replace("/", "--")
    revision_key = hashlib.sha256(revision.encode()).hexdigest()
    manifest = root / "datashoal-trees" / (revision_key + ".json")
    current = root / "datashoal-current" / (revision_key + ".json")
    generations = root / "datashoal-snapshots"
    checks = root / "datashoal-verified"
    state = None if force and filename is None else _read_ref(current)
    generation = state["snapshot"] if state is not None else None
    snapshot = _generation_path(generations, generation) if state is not None else root / "snapshots" / revision
    files = state["files"] if state is not None else None
    if files is None and not force:
        files = _read_ref(manifest)
    if filename is not None:
        file_key = hashlib.sha256(filename.encode()).hexdigest()
        file_ref = root / "datashoal-files" / revision_key / (generation or "legacy") / (file_key + ".json")
        refreshed = None if force else _read_ref(file_ref)
        if refreshed is not None:
            file_snapshot = _generation_path(generations, refreshed["snapshot"])
            file_entries = refreshed["files"]
        else:
            file_snapshot, file_entries = snapshot, files
        path = file_snapshot / filename
        if not force and path.is_file() and (
            file_entries is None or filename in file_entries and _matches(path, file_entries[filename], checks)
        ):
            return path
    elif not force and files is not None and snapshot.is_dir() and all(
        _matches(snapshot / hub._relative(name), entry, checks) for name, entry in files.items()
    ):
        return snapshot
    if not download:
        raise FileNotFoundError(f"No complete cached ModelScope {kind} {repo}@{revision} for {filename or 'snapshot'}")
    token = token or os.getenv("MODELSCOPE_API_TOKEN")
    endpoint = (endpoint or os.getenv("MODELSCOPE_ENDPOINT") or _ENDPOINT).rstrip("/")
    if endpoint not in {"https://modelscope.cn", _ENDPOINT, "https://modelscope.ai", "https://www.modelscope.ai"}:
        raise ValueError("Expected an official HTTPS ModelScope endpoint")
    base = f"{endpoint}/api/v1/{kind}s/{quote(repo)}/repo"
    if force:
        entries = _inventory(base, kind, revision, token)
        if filename is not None and filename not in entries:
            raise FileNotFoundError(f"{repo}@{revision} has no {filename!r}")
        if filename is not None:
            refreshed = _publish_generation(base, token, generations, file_ref,
                                            {filename: entries[filename]}, checks)
            return refreshed / filename
        return _publish_generation(base, token, generations, current, entries, checks)

    if filename is not None and file_entries is not None and filename in file_entries:
        _download_files(base, token, file_snapshot, file_entries, (filename,), checks, force=False)
        return file_snapshot / filename

    if files is None or filename is not None and filename not in files:
        entries = _inventory(base, kind, revision, token)
        if filename is not None:
            if filename not in entries:
                raise FileNotFoundError(f"{repo}@{revision} has no {filename!r}")
            # Preserve any established snapshot inventory, including one in an SDK-style cache.
            if files is not None:
                refreshed = _publish_generation(base, token, generations, file_ref,
                                                {filename: entries[filename]}, checks)
                return refreshed / filename
        files = entries
        hub._write(manifest, json.dumps(files).encode())

    snapshot.mkdir(parents=True, exist_ok=True)
    _download_files(base, token, snapshot, files, (filename,) if filename is not None else files, checks, force=False)
    return snapshot / filename if filename is not None else snapshot
