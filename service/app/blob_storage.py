"""Blob storage abstraction.

The local adapter stores objects under ``service/data``.  A production
deployment can add an OSS/S3 adapter implementing the same protocol without
changing API or worker orchestration.
"""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Protocol

from .config import BLOB_BACKEND, DATA_DIR


class BlobStorage(Protocol):
    def save_bytes(self, key: str, data: bytes) -> None: ...
    def read_bytes(self, key: str) -> bytes: ...
    def exists(self, key: str) -> bool: ...
    def local_path(self, key: str) -> Path: ...
    def delete_prefix(self, prefix: str) -> None: ...
    def public_url(self, key: str) -> str: ...


class LocalBlobStorage:
    def __init__(self, root: Path = DATA_DIR) -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _resolve(self, key: str) -> Path:
        normalized = str(key or "").replace("\\", "/").lstrip("/")
        if not normalized:
            raise ValueError("blob key 不能为空")
        path = (self.root / normalized).resolve()
        try:
            path.relative_to(self.root)
        except ValueError as exc:
            raise ValueError(f"非法 blob key: {key}") from exc
        return path

    def save_bytes(self, key: str, data: bytes) -> None:
        path = self._resolve(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def read_bytes(self, key: str) -> bytes:
        return self._resolve(key).read_bytes()

    def exists(self, key: str) -> bool:
        return self._resolve(key).exists()

    def local_path(self, key: str) -> Path:
        return self._resolve(key)

    def delete_prefix(self, prefix: str) -> None:
        path = self._resolve(prefix.rstrip("/"))
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
        elif path.exists():
            path.unlink(missing_ok=True)

    def public_url(self, key: str) -> str:
        normalized = str(key or "").replace("\\", "/").lstrip("/")
        return f"/media/{normalized}"


_BLOB_STORAGE: BlobStorage | None = None


def get_blob_storage() -> BlobStorage:
    global _BLOB_STORAGE
    if _BLOB_STORAGE is None:
        if BLOB_BACKEND == "local":
            _BLOB_STORAGE = LocalBlobStorage(DATA_DIR)
        else:
            raise RuntimeError(
                f"不支持的 JSXST_BLOB_BACKEND={BLOB_BACKEND!r}；生产对象存储适配器尚未配置"
            )
    return _BLOB_STORAGE