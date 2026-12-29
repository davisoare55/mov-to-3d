"""Build or verify an offline, ad-hoc-signed MOV.3D macOS bundle, or pack the same engine for the Windows installer, from a clean source tree. Initial engine setup downloads locked Python dependencies."""

import argparse
import hashlib
import io
import json
import os
import plistlib
import re
import stat
import subprocess
import tempfile
import tomllib
import unicodedata
from pathlib import Path
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile, ZipInfo

PREFIX = "mov-to-3d/"
DIRECTORIES = ("src", "scripts", "envs", "examples", "app")
PUBLIC_FILES = ("LICENSE", "THIRD_PARTY.md", "README.md", "pyproject.toml", "uv.lock")
REQUIRED = {
    *PUBLIC_FILES, "app/AppIcon.icns", "app/Studio.swift", "src/mov_to_3d/__init__.py",
    "src/mov_to_3d_engine/__init__.py", "src/mov_to_3d_engine/areas.py", "src/mov_to_3d_engine/areas_place.py",
    "src/mov_to_3d_engine/areas_ui.py", "scripts/setup.sh", "scripts/export_after.py", "scripts/export_studio.py", "scripts/export_fusion.py",
    "src/mov_to_3d/studio.py", "src/mov_to_3d/studio.html", "src/mov_to_3d/scene_view.py", "src/mov_to_3d/jobs.py",
    "scripts/export_splats.py", "scripts/blender_scene.py", "src/mov_to_3d_engine/areas_geometry.py",
    "src/mov_to_3d_engine/jobs.py", "app/BundleBootstrap.swift",
    "src/mov_to_3d_engine/areas_quality.py", "src/mov_to_3d_engine/areas_ball.py",
    "src/mov_to_3d_engine/areas_recovery.py", "src/mov_to_3d_engine/areas_manual_recovery.py",
    "src/mov_to_3d_engine/areas_maps.py", "src/mov_to_3d_engine/areas_options.py",
    "src/mov_to_3d_engine/areas_evidence.py", "src/mov_to_3d_engine/areas_continuity.py",
    "envs/sam31/pyproject.toml", "envs/sam31/uv.lock", "examples/demo.areas.json",
}
WINDOWS = ("windows/engine-setup.ps1", "windows/cuda-engine.txt", "windows/cuda-vision.txt")  # Only in the Windows package.
SKIP = {"__pycache__", "node_modules", "build", "dist", "target", "cache", "models", "AGENTS.md", "CLAUDE.md"}
TEXT = {".py", ".swift", ".json", ".toml", ".sh", ".lock", ".txt", ".md", ".yaml", ".yml", ".html", ".ps1"}
EXCLUDED = {".pyc", ".pyo", ".pem", ".key", ".p12", ".pfx", ".pt", ".pth", ".safetensors", ".sqlite", ".zip", ".dmg", ".app"}
PRIVATE_PATH = re.compile(rb"/(?:Users|home)/[A-Za-z0-9_][A-Za-z0-9._-]*/")
CREDENTIAL = re.compile(rb"(?:github_pat_[a-zA-Z0-9_]{22,}|gh[pousr]_[a-zA-Z0-9]{30,}|sk-(?:proj-)?[a-zA-Z0-9_-]{24,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)")
MAX_BYTES = 128 * 1024**2
# The locked Apple-silicon OpenCV and MLX wheels support macOS 15 or later.
MINIMUM_MACOS = "15.0"
BUILD5_UV = "8557061248ca621dbb848a007bedfec72484b8d16aa55dada6e197700393b463"
BUILD5_LICENSES = {
    "LICENSE-APACHE": "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
    "LICENSE-MIT": "860e3d7a86b84e6a7012c7a635fc64df475cebc6cce34dfeb73a5982ec58176c",
}



def digest(contents):
    return hashlib.sha256(contents).hexdigest()


def source_version(raw):
    version = tomllib.loads(raw.decode("utf8"))["project"]["version"]
    if not isinstance(version, str) or not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise ValueError("The source needs a three-part numeric version")
    return version


def validate_build(build):
    if not isinstance(build, str) or not re.fullmatch(r"[1-9][0-9]{0,5}", build):
        raise ValueError("Pass an explicit positive integer build number")
    return build


def portable(name):
    return all(part and part not in (".", "..") and not any(c in part for c in ":\\\x00\r\n") for part in name.split("/"))


def snapshot(root):
    root = root.resolve(strict=True)
    files = {}
    total = 0

    def read(path):
        nonlocal total
        if path.name.startswith(".") or path.name in SKIP or path.suffix.lower() in EXCLUDED:
            return
        name = path.relative_to(root).as_posix()
        if not portable(name):
            raise ValueError(f"Invalid source path: {name!r}")
        info = path.lstat()
        if stat.S_ISDIR(info.st_mode):
            for child in sorted(path.iterdir()):
                read(child)
        elif stat.S_ISREG(info.st_mode):
            total += info.st_size
            if total > MAX_BYTES:
                raise ValueError("Source exceeds 128 MiB; check for models, renders or caches")
            contents = path.read_bytes()
            if path.suffix.lower() in TEXT and (PRIVATE_PATH.search(contents) or CREDENTIAL.search(contents)):
                raise ValueError(f"Possible private path or credential in {name}")
            files[name] = (contents, 0o755 if info.st_mode & 0o111 or path.suffix == ".sh" else 0o644)
        else:
            raise ValueError(f"Expected a regular file or directory: {name}")

    for name in (*DIRECTORIES, *PUBLIC_FILES):
        if not os.path.lexists(root / name):
            raise ValueError(f"Missing source path: {name}")
        read(root / name)
    if missing := REQUIRED - files.keys():
        raise ValueError("Missing release source files: " + ", ".join(sorted(missing)))
    folded = [unicodedata.normalize("NFD", name).casefold() for name in files]
    if len(set(folded)) != len(folded):
        raise ValueError("Source names collide on macOS")
    return files


def source_zip(files):
    target = io.BytesIO()
    with ZipFile(target, "w") as zipped:
        for name, (contents, mode) in sorted(files.items()):
            row = ZipInfo(PREFIX + name, date_time=(1980, 1, 1, 0, 0, 0))
            row.create_system = 3
            row.external_attr = (stat.S_IFREG | mode) << 16
            zipped.writestr(row, contents, compress_type=ZIP_DEFLATED, compresslevel=9)
    return target.getvalue()


def windows_zip(root):
    """The same source files as the Mac bundle, without the Mac app, plus what installs them on Windows."""
    files = {name: row for name, row in snapshot(root).items() if not name.startswith("app/")}
    for name in WINDOWS:
        contents = checked_bytes(root / name, 1024**2)
        if PRIVATE_PATH.search(contents) or CREDENTIAL.search(contents):
            raise ValueError(f"Possible private path or credential in {name}")
        files[name] = contents, 0o644
    return source_zip(files)


def checked_bytes(path, max_bytes=MAX_BYTES):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= max_bytes:
        raise ValueError(f"Invalid bundle resource: {path.name}")
    return path.read_bytes()


def verify_bundle(bundle):
    contents = bundle / "Contents"
    res = contents / "Resources"
    plist = plistlib.loads(checked_bytes(contents / "Info.plist", 1024**2))
    archive = checked_bytes(res / "source.zip")
    manifest = checked_bytes(res / "source-manifest.json", 1024**2)
    expected = json.loads(manifest)
    if "MOVto3DRoot" in plist or plist.get("MOV3DEngineManifestSHA256") != digest(manifest):
        raise ValueError("Unexpected development root or incorrect manifest digest")
    build = validate_build(plist["CFBundleVersion"])
    if expected["format"] != 2 or expected["build"] != build or expected["version"] != plist["CFBundleShortVersionString"]:
        raise ValueError("Bundle and manifest versions differ")
    if not expected["archive_sha256"] == digest(archive) == plist["MOV3DEngineSHA256"]:
        raise ValueError("Source archive digest mismatch")
    uv = contents / "MacOS/uv"
    if digest(checked_bytes(uv)) != expected["uv_sha256"] or not os.access(uv, os.X_OK):
        raise ValueError("Bundled uv digest or permissions mismatch")
    actual_licenses = {path.name: digest(checked_bytes(path, 1024**2)) for path in (res / "licenses").iterdir()}
    if actual_licenses != expected["licenses"] or actual_licenses.keys() != BUILD5_LICENSES.keys():
        raise ValueError("Bundled uv license inventory or digests mismatch")
    with ZipFile(io.BytesIO(archive)) as zipped:
        rows = zipped.infolist()
        if len(rows) != len(expected["files"]) or sum(row.file_size for row in rows) > MAX_BYTES:
            raise ValueError("Source archive inventory mismatch")
        for row, (name, checksum) in zip(rows, sorted(expected["files"].items()), strict=True):
            if row.filename != PREFIX + name or not portable(name) or not stat.S_ISREG(row.external_attr >> 16):
                raise ValueError("Invalid source member")
            if digest(zipped.read(row)) != checksum:
                raise ValueError(f"Source member digest mismatch: {name}")
        if not REQUIRED.issubset(expected["files"]) or source_version(zipped.read(PREFIX + "pyproject.toml")) != expected["version"]:
            raise ValueError("The archive lacks required files or declares a different version")
        for name in ("app/AppIcon.icns", "LICENSE", "THIRD_PARTY.md"):
            if (res / Path(name).name).read_bytes() != zipped.read(PREFIX + name):
                raise ValueError(f"Stale bundle resource: {name}")
    return expected


def uv_resources(uv, sha256, licenses):
    if uv is None or not isinstance(sha256, str) or not re.fullmatch(r"[a-fA-F0-9]{64}", sha256):
        raise ValueError("Provide the local uv binary and its known SHA-256")
    contents = checked_bytes(uv)
    if digest(contents) != sha256.lower():
        raise ValueError("uv digest mismatch")
    notices = {}
    for path in licenses:
        if path.name not in BUILD5_LICENSES or path.name in notices:
            raise ValueError("Use distinct original LICENSE-APACHE and LICENSE-MIT files")
        notices[path.name] = checked_bytes(path, 1024**2)
    if notices.keys() != BUILD5_LICENSES.keys():
        raise ValueError("Both original uv licenses are required")
    return contents, notices


def build5_resources(app):
    contents = app / "Contents"
    uv = contents / "MacOS/uv"
    notices = [contents / "Resources/licenses" / name for name in BUILD5_LICENSES]
    if {path.name: digest(checked_bytes(path, 1024**2)) for path in notices} != BUILD5_LICENSES:
        raise ValueError("The Build 5 uv licenses do not match the verified copies")
    subprocess.run(["/usr/bin/codesign", "--verify", "--strict", str(app)], check=True, timeout=30)
    return uv, BUILD5_UV, notices


def build_bundle(root, destination, *, build, version, uv=None, uv_sha256=None, uv_licenses=(), qa=False):
    validate_build(build)
    destination = destination.absolute()
    if destination.suffix != ".app" or not destination.parent.is_dir() or os.path.lexists(destination):
        raise ValueError("Choose a new .app path in an existing output folder")
    files = snapshot(root)
    if source_version(files["pyproject.toml"][0]) != version:
        raise ValueError("Requested version does not match pyproject.toml")
    studio = files["app/Studio.swift"][0]
    bootstrap = files["app/BundleBootstrap.swift"][0]
    if b"PackagedEngine.load(" not in studio or b"Welcome(" not in studio:
        raise ValueError("Studio.swift must call the packaged runtime and show setup before building a wired bundle")
    uv_binary, notices = uv_resources(uv, uv_sha256, uv_licenses)
    archive = source_zip(files)
    expected = {
        "format": 2, "version": version, "build": build, "archive_sha256": digest(archive),
        "files": {name: digest(row[0]) for name, row in files.items()},
        "uv_sha256": digest(uv_binary), "licenses": {name: digest(raw) for name, raw in notices.items()},
    }
    manifest = json.dumps(expected, sort_keys=True, separators=(",", ":")).encode("ascii") + b"\n"

    with tempfile.TemporaryDirectory(prefix=".mov3d-build-", dir=destination.parent) as temp:
        stage = Path(temp)
        bundle = stage / destination.name
        res, binaries = bundle / "Contents/Resources", bundle / "Contents/MacOS"
        res.mkdir(parents=True)
        binaries.mkdir()
        for name in ("app/AppIcon.icns", "LICENSE", "THIRD_PARTY.md"):
            (res / Path(name).name).write_bytes(files[name][0])
        (res / "source.zip").write_bytes(archive)
        (res / "source-manifest.json").write_bytes(manifest)
        (binaries / "uv").write_bytes(uv_binary)
        (binaries / "uv").chmod(0o755)
        (res / "licenses").mkdir()
        for name, contents in notices.items():
            (res / "licenses" / name).write_bytes(contents)
        plist = {
            "CFBundleDevelopmentRegion": "en", "CFBundleLocalizations": ["en", "pt", "pt-BR"],
            "CFBundleIconFile": "AppIcon.icns", "CFBundleExecutable": "MOVto3D",
            "CFBundleIdentifier": "local.mov3d.bundle.qa" if qa else "io.github.davisoare55.mov-to-3d",
            "CFBundleName": "MOV.3D", "CFBundlePackageType": "APPL", "CFBundleVersion": build,
            "CFBundleShortVersionString": version, "NSHighResolutionCapable": True,
            "LSMinimumSystemVersion": MINIMUM_MACOS,
            "MOV3DEngineManifestSHA256": digest(manifest), "MOV3DEngineSHA256": expected["archive_sha256"],
        }
        (bundle / "Contents/Info.plist").write_bytes(plistlib.dumps(plist))
        (stage / "Studio.swift").write_bytes(studio)
        (stage / "BundleBootstrap.swift").write_bytes(bootstrap)
        env = {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "TMPDIR": temp, "HOME": temp}

        def run(args, limit):
            subprocess.run(args, cwd=stage, env=env, check=True, timeout=limit)

        run(["/usr/bin/xcrun", "swiftc", "-parse-as-library", "-O", "-target", f"arm64-apple-macosx{MINIMUM_MACOS}",
             "-module-cache-path", str(stage / "modules"), "Studio.swift", "BundleBootstrap.swift", "-o", str(binaries / "MOVto3D")], 180)
        run(["/usr/bin/codesign", "--verify", "--strict", str(binaries / "uv")], 30)
        run(["/usr/bin/codesign", "--sign", "-", str(bundle)], 30)
        run(["/usr/bin/codesign", "--verify", "--strict", str(bundle)], 30)
        verify_bundle(bundle)
        destination.mkdir()
        try:
            (bundle / "Contents").rename(destination / "Contents")
        except OSError:
            destination.rmdir()
            raise
    return expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    verify = actions.add_parser("verify")
    verify.add_argument("bundle", type=Path)
    engine = actions.add_parser("windows-engine", help="Write engine.zip for windows/build.cmd")
    engine.add_argument("source", type=Path)
    engine.add_argument("destination", type=Path)
    build = actions.add_parser("build")
    build.add_argument("source", type=Path, help="Root of an extracted, trusted source ZIP")
    build.add_argument("destination", type=Path)
    build.add_argument("--build", required=True, dest="build_number")
    build.add_argument("--version", required=True)
    build.add_argument("--uv", type=Path)
    build.add_argument("--uv-sha256")
    build.add_argument("--uv-license", type=Path, action="append", default=[])
    build.add_argument("--build5-app", type=Path, help="Reuse the verified uv and licenses from the local Build 5 app")
    build.add_argument("--qa", action="store_true", help="Use a separate bundle identifier for local testing")
    args = parser.parse_args()
    try:
        if args.action == "windows-engine":
            archive = windows_zip(args.source)
            with args.destination.open("xb") as f:
                f.write(archive)
            print(f"{len(archive)} bytes | {digest(archive)}")
            return
        if args.action == "verify":
            meta = verify_bundle(args.bundle)
            subprocess.run(["/usr/bin/codesign", "--verify", "--strict", str(args.bundle)], check=True, timeout=30)
        else:
            uv, checksum, licenses = args.uv, args.uv_sha256, args.uv_license
            if args.build5_app:
                if uv or checksum or licenses:
                    raise ValueError("Choose either --build5-app or individual uv resources")
                uv, checksum, licenses = build5_resources(args.build5_app)
            meta = build_bundle(args.source, args.destination, build=args.build_number, version=args.version,
                                qa=args.qa, uv=uv, uv_sha256=checksum, uv_licenses=licenses)
        print(f"MOV.3D {meta['version']} ({meta['build']}) | {len(meta['files'])} source files | {meta['archive_sha256']}")
    except (BadZipFile, ValueError, KeyError, TypeError, AttributeError, OSError, subprocess.SubprocessError) as exc:
        parser.exit(1, str(exc)[:500] + "\n")


if __name__ == "__main__":
    main()
