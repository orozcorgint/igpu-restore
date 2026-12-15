"""Asset store: where pinned tools and weights live, and how they are fetched."""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

from .manifest import Asset, human_size


class AssetError(RuntimeError):
    """An asset is missing, could not be downloaded or failed verification."""


class AssetMissing(AssetError):
    """An asset is not installed and downloads are disabled."""


def default_home() -> Path:
    """Root folder of the local asset cache.

    Override with the ``IGPU_RESTORE_HOME`` environment variable.
    """
    override = os.environ.get("IGPU_RESTORE_HOME")
    if override:
        return Path(override).expanduser()
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "igpu-restore"
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / "igpu-restore"


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def is_installed(asset: Asset, home: Path | None = None, verify: bool = False) -> bool:
    target = (home or default_home()) / asset.path
    if not target.is_file():
        return False
    if target.stat().st_size != asset.target_size:
        return False
    if verify and sha256_file(target) != asset.target_sha256:
        return False
    return True


def _download(url: str, destination: Path, expected_size: int | None, log) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "igpu-restore"})
    with urllib.request.urlopen(request, timeout=60) as response, open(destination, "wb") as out:
        total = expected_size or int(response.headers.get("Content-Length") or 0)
        done = 0
        next_report = 0.0
        while True:
            block = response.read(1 << 18)
            if not block:
                break
            out.write(block)
            done += len(block)
            if total:
                fraction = done / total
                if fraction >= next_report:
                    log(f"  {human_size(done)} / {human_size(total)} ({fraction * 100:.0f}%)")
                    next_report = fraction + 0.2


def ensure(
    asset: Asset,
    home: Path | None = None,
    allow_download: bool = True,
    verify_existing: bool = True,
    log=None,
) -> Path:
    """Return the local path of ``asset``, downloading and verifying it if needed."""
    log = log or (lambda _msg: None)
    home = home or default_home()
    target = home / asset.path
    if target.is_file() and target.stat().st_size == asset.target_size:
        if not verify_existing or sha256_file(target) == asset.target_sha256:
            return target
        log(f"Checksum mismatch for {asset.path}; downloading it again.")
    if not allow_download:
        raise AssetMissing(
            f"Missing asset '{asset.key}' ({asset.path}). Run 'igpu-restore install' first "
            f"or drop --offline."
        )

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = home / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    download_path = tmp_dir / (asset.filename + ".download")
    try:
        log(f"Downloading {asset.filename} ({human_size(asset.size)}) from {asset.url}")
        _download(asset.url, download_path, asset.size, log)
        actual_size = download_path.stat().st_size
        actual_sha = sha256_file(download_path)
        if actual_size != asset.size or actual_sha != asset.sha256:
            raise AssetError(
                f"Verification failed for {asset.filename}: expected {asset.size} bytes "
                f"with sha256 {asset.sha256}, got {actual_size} bytes with sha256 {actual_sha}."
            )
        staged = tmp_dir / (asset.filename + ".staged")
        if asset.is_archive:
            try:
                with zipfile.ZipFile(download_path) as archive:
                    data = archive.read(asset.member)
            except KeyError as exc:
                raise AssetError(f"{asset.member} not found inside {asset.filename}") from exc
            staged.write_bytes(data)
        else:
            shutil.copyfile(download_path, staged)
        if staged.stat().st_size != asset.target_size or sha256_file(staged) != asset.target_sha256:
            raise AssetError(f"Verification failed for extracted {asset.path}.")
        os.replace(staged, target)
        if asset.executable:
            try:
                target.chmod(target.stat().st_mode | 0o111)
            except OSError:
                pass
        log(f"Installed {asset.path} ({human_size(asset.target_size)})")
        return target
    finally:
        for leftover in (download_path, tmp_dir / (asset.filename + ".staged")):
            try:
                if leftover.exists():
                    leftover.unlink()
            except OSError:
                pass
