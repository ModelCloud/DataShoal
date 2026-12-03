# SPDX-FileCopyrightText: 2026 ModelCloud.ai, @qubitiium (https://x.com/qubitium), and DataShoal contributors

"""ModelScope SDK spellings over DataShoal's offline-first ModelScope cache."""

from . import hub
from .modelscope import _artifact

__all__ = ["dataset_file_download", "dataset_snapshot_download", "model_file_download", "snapshot_download"]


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
