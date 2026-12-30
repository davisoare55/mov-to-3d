"""Pinned model files: fixed address, size and SHA-256. Nothing is loaded before it matches."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import urllib.request

from .engine import models_dir

CHUNK = 1 << 20


def catalog(system=sys.platform):
    """Files this system uses. macOS reads bodies and hands with Vision and skips the replacements."""
    rows = json.loads(Path(__file__).with_name("models.json").read_text())
    return [m for m in rows if m.get("skip") != system]


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(CHUNK):
            h.update(block)
    return h.hexdigest()


def status(deep=False):
    """Missing or wrong files. deep also recomputes every hash."""
    bad = []
    for m in catalog():
        path = models_dir() / m["path"]
        if not path.is_file() or path.stat().st_size != m["size"] or (deep and digest(path) != m["sha256"]):
            bad.append(m["path"])
    return bad


def fetch(m, folder, opener=urllib.request.urlopen):
    """Download one file next to its destination and move it only if size and hash match."""
    if not m["url"].startswith("https://"):
        raise ValueError("Only HTTPS model addresses are accepted")
    dest = folder / m["path"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    handle, tmp = tempfile.mkstemp(dir=dest.parent, prefix=".download-")
    h, size = hashlib.sha256(), 0
    try:
        request = urllib.request.Request(m["url"], headers={"User-Agent": "mov-to-3d"})  # noqa: S310
        with os.fdopen(handle, "wb") as out, opener(request, timeout=60) as source:
            while block := source.read(CHUNK):
                size += len(block)
                if size > m["size"]:
                    break
                h.update(block)
                out.write(block)
        if size != m["size"] or h.hexdigest() != m["sha256"]:
            raise ValueError(f"{m['path']} does not match the expected file. Nothing was installed.")
        os.replace(tmp, dest)
    finally:
        Path(tmp).unlink(missing_ok=True)


def install(log=print):
    folder, missing = models_dir(), set(status(deep=True))
    for m in catalog():
        if m["path"] in missing:
            log(f"{m['path']} ({m['size'] / 1e6:.0f} MB, {m['license']})")
            fetch(m, folder)
    log(f"Models ready in {folder}")
