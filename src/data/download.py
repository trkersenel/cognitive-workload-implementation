"""Downloads the dataset of Kosch et al. (2018) and the face model, and verifies every file.

The original repository (github.com/TKosch/your-eyes-tell) is offline. Software Heritage archived it
completely, at the author's last commit, and publishes its archive as open data. Files are addressed
by their SHA-1, so ``data/manifest.csv`` fixes the exact content.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import logging
import ssl
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import certifi

logger = logging.getLogger(__name__)

ARCHIVE_URL = "https://softwareheritage.s3.amazonaws.com/content/"
COMMIT = "4a786e195b091b904d085ebc67b3d4263dd772b8"


@dataclass(frozen=True)
class ManifestEntry:
    """Expected location and content of one dataset file."""

    path: str
    size_bytes: int
    sha1: str


def read_manifest(path: Path) -> list[ManifestEntry]:
    """Read the list of expected files."""
    with path.open(newline="", encoding="utf-8") as file:
        return [
            ManifestEntry(row["path"], int(row["size_bytes"]), row["sha1"])
            for row in csv.DictReader(file)
        ]


def is_intact(entry: ManifestEntry, folder: Path) -> bool:
    """Return True if the file exists with exactly the expected content."""
    file = folder / entry.path
    if not file.is_file() or file.stat().st_size != entry.size_bytes:
        return False
    return hashlib.sha1(file.read_bytes()).hexdigest() == entry.sha1


def _fetch(entry: ManifestEntry, folder: Path, context: ssl.SSLContext) -> None:
    url = ARCHIVE_URL + entry.sha1
    with urllib.request.urlopen(url, timeout=60, context=context) as response:
        content = gzip.decompress(response.read())
    if hashlib.sha1(content).hexdigest() != entry.sha1:
        raise OSError(f"Checksum mismatch for {entry.path}")
    target = folder / entry.path
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    partial.write_bytes(content)
    partial.replace(target)


def download_face_model(url: str, sha256: str, path: Path) -> bool:
    """Fetch MediaPipe's face model unless an intact copy exists. Returns True if fetched."""
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == sha256:
        return False
    context = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(url, timeout=60, context=context) as response:
        content = response.read()
    if hashlib.sha256(content).hexdigest() != sha256:
        raise OSError(f"Checksum mismatch for {url}")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    partial.write_bytes(content)
    partial.replace(path)
    return True


def download_dataset(manifest_path: Path, folder: Path, workers: int = 4) -> int:
    """Fetch every missing or damaged file.

    Interrupted downloads can be resumed by calling this again.

    Returns:
        The number of files fetched.
    """
    entries = read_manifest(manifest_path)
    # Python from python.org has no root certificates until the user installs them.
    context = ssl.create_default_context(cafile=certifi.where())
    with ThreadPoolExecutor(workers) as pool:
        intact = pool.map(lambda entry: is_intact(entry, folder), entries)
        missing = [entry for entry, ok in zip(entries, intact) if not ok]
        logger.info("%d of %d files to download", len(missing), len(entries))
        fetches = pool.map(lambda entry: _fetch(entry, folder, context), missing)
        for done, _ in enumerate(fetches, start=1):
            if done % 50 == 0:
                logger.info("%d of %d done", done, len(missing))
    return len(missing)
