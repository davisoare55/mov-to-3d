"""Private Mac document I/O. Never invoke an archive member or extract arbitrary paths."""
import json
import os
from pathlib import Path
import shutil
import stat
import sys
import tempfile
import zipfile

MB = 1024**2
LIMIT = {"project.json": 4*MB, "result.json": 512*MB, "reference.json": 128*MB,
         "full.ta4d": 4096*MB, "light.ta4d": 4096*MB}


class WindowsProject(Exception):
    pass


def require(ok):
    if not ok:
        raise ValueError("Invalid document")


def metadata(raw):
    obj = json.loads(raw.decode("utf-8-sig"))
    require(isinstance(obj, dict))
    if obj.get("system", "windows") == "windows":
        raise WindowsProject
    require(obj.get("system") == "mac" and obj.get("format") == "mov3d" and
            type(obj.get("version")) is int and obj["version"] == 1)
    video = obj["session"]["video"]
    relative = obj["relative"]
    require(all(isinstance(v, str) and 0 < len(v) < 4096 and "\0" not in v for v in (video, relative)))
    require(Path(video).is_absolute() and not Path(relative).is_absolute())
    require(obj["session"].get("result") in (None, "result.json"))
    return obj


def mesh_name(raw):
    data = json.loads(raw)
    require(data["formato"] == "mov-to-3d-areas/1" and type(data["quadros"]) is int and 0 < data["quadros"] <= 10_000_000)
    mesh = data["areas"].get("Corpo", {}).get("mhr")
    if mesh is None:
        return None
    name = mesh["arquivo"]
    require(isinstance(name, str) and name.endswith(".npz") and len(name.encode()) <= 255
            and Path(name).name == name and not any(c in name for c in "\0:\\"))
    return name


def save(dest, request):
    obj = request["document"]
    video = Path(obj["session"]["video"])
    require(video.is_file() and dest.suffix.lower() == ".mov3d" and not dest.is_symlink())
    obj.update(format="mov3d", version=1, system="mac", relative=os.path.relpath(video, dest.parent))
    files = {k: Path(v) for k,v in request["files"].items()}
    require(files.keys() <= LIMIT.keys()-{"project.json"})
    obj["session"]["result"] = "result.json" if "result.json" in files else None
    if "result.json" in files:
        result = files["result.json"]
        require(result.stat().st_size <= LIMIT["result.json"])
        if name := mesh_name(result.read_bytes()):
            files[name] = result.with_name(name)
    obj["members"] = sorted(files)
    raw = json.dumps(obj, ensure_ascii=False, allow_nan=False).encode()
    metadata(raw)
    require(len(raw) <= LIMIT["project.json"])
    for k,p in files.items():
        require(p.is_file() and not p.is_symlink() and 0 < p.stat().st_size <= LIMIT.get(k, 2048*MB))
        require(not dest.exists() or not dest.samefile(p))
    require(not dest.exists() or not dest.samefile(video))
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
        name = Path(tmp.name)
    try:
        with zipfile.ZipFile(name, "w") as z:
            z.writestr("project.json", raw)
            for k,p in files.items():
                z.write(p, k, compress_type=zipfile.ZIP_DEFLATED if k.endswith(".json") else zipfile.ZIP_STORED)
        with name.open("rb") as f:
            os.fsync(f.fileno())
        os.replace(name, dest)
    finally:
        name.unlink(missing_ok=True)


def read(src, work):
    with zipfile.ZipFile(src) as z:
        header = z.getinfo("project.json")
        require(header.file_size <= LIMIT["project.json"])
        raw = z.read(header)
        doc = metadata(raw)
        names = z.namelist()
        require(len(names) <= 6 and len(names) == len(set(names)) and sorted(names) == sorted(["project.json", *doc["members"]]))
        limits = LIMIT.copy()
        require(("result.json" in names) == bool(doc["session"].get("result")))
        if "result.json" in names:
            require(z.getinfo("result.json").file_size <= LIMIT["result.json"])
            if name := mesh_name(z.read("result.json")):
                require(name in names)
                limits[name] = 2048*MB
        for item in z.infolist():
            require(item.filename in limits and item.orig_filename == item.filename and
                    stat.S_IFMT(item.external_attr >> 16) in (0, stat.S_IFREG) and
                    item.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED) and
                    0 < item.file_size <= limits[item.filename])
        work.mkdir(mode=0o700)
        try:
            for item in z.infolist():
                with z.open(item) as source, (work/item.filename).open("xb") as target:
                    shutil.copyfileobj(source, target, MB)
                    require(target.tell() == item.file_size)
        except Exception:
            shutil.rmtree(work)
            raise
    return doc


if __name__ == "__main__":
    action, path, aux = sys.argv[1:]
    try:
        if action == "save":
            save(Path(path), json.loads(Path(aux).read_bytes()))
        elif action == "read":
            read(Path(path), Path(aux))
        else:
            raise ValueError
    except WindowsProject:
        sys.exit(42)
    except Exception:
        sys.exit(1)
