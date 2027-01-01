"""Pinned model files: fixed address, size and SHA-256. Nothing is loaded before it matches."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import urllib.request

from .engine import ROOT, engine_python, environment, models_dir, python_in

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


def forms(m):
    """(size, SHA-256) accepted on disk: the published file and, on macOS, its compact copy."""
    return [(x["size"], x["sha256"]) for x in (m, m.get("compact") if sys.platform == "darwin" else None) if x]


def selected(groups=None):
    rows = catalog()
    if groups is None:
        return rows
    wanted = set(groups)
    if not wanted or wanted - {m["path"].split("/")[0] for m in rows}:
        raise ValueError("Unknown or empty model selection")
    return [m for m in rows if m["path"].split("/")[0] in wanted]


def status(deep=False, groups=None):
    """Missing or wrong files. deep also recomputes every hash."""
    bad = []
    for m in selected(groups):
        path = models_dir() / m["path"]
        size = path.stat().st_size if path.is_file() else -1
        if size not in [s for s, _ in forms(m)] or (deep and (size, digest(path)) not in forms(m)):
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


def shrink(m, folder, log=print, run=subprocess.run):
    """Swap a published file for the compact copy with the same results, made here. Any failure keeps the published file."""
    path = folder / m["path"]
    if len(forms(m)) < 2 or path.stat().st_size != m["size"]:
        return False
    python = os.environ.get("MOV_TO_3D_SAM31_PYTHON") or python_in(ROOT / ".venv-sam31") if path.suffix == ".safetensors" else engine_python()
    handle, tmp = tempfile.mkstemp(dir=path.parent, prefix=".compact-")
    os.close(handle)
    try:
        run([str(python), str(ROOT / "src/mov_to_3d_engine/areas_compact.py"), m["path"], str(path), tmp],
            env=environment(), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, check=True, timeout=900)
        if (Path(tmp).stat().st_size, digest(tmp)) != forms(m)[1]:
            raise ValueError("the compact copy is not the expected one")
        os.chmod(tmp, path.stat().st_mode & 0o777)
        os.replace(tmp, path)
    except (OSError, ValueError, subprocess.SubprocessError) as e:
        why = (getattr(e, "stderr", None) or str(e)).strip().splitlines()[-1:]
        log(f"{m['path']}: kept in its original size ({' '.join(why)})")
        return False
    finally:
        Path(tmp).unlink(missing_ok=True)
    log(f"{m['path']}: {m['size'] / 1e6:.0f} MB, now {m['compact']['size'] / 1e6:.0f} MB")
    return True


def install(log=print, compact=False, groups=None):
    """Install the selected models, optionally compacting them on macOS."""
    folder, missing = models_dir(), set(status(deep=True, groups=groups))
    for m in selected(groups):
        if m["path"] in missing:
            log(f"{m['path']} ({m['size'] / 1e6:.0f} MB, {m['license']})")
            fetch(m, folder)
        if compact:
            shrink(m, folder, log)
    log(f"Models ready in {folder}")
