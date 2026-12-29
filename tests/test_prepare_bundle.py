import json
import os
import plistlib
import shutil
import subprocess
import sys
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pytest

APP = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP))
import prepare_bundle as package  # noqa: E402


@pytest.fixture
def source(tmp_path):
    root = tmp_path / "source"
    for directory in package.DIRECTORIES:
        (root / directory).mkdir(parents=True)
    for name in package.REQUIRED:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('[project]\nversion = "0.5.0"\n' if name == "pyproject.toml" else "test source\n")
    (root / "app/Studio.swift").write_text("PackagedEngine.load()\nWelcome(studio: studio)\n")
    return root


@pytest.fixture
def uv_resources(tmp_path):
    uv = tmp_path / "uv"
    uv.write_bytes(b"local fake binary")
    licenses = []
    for name in package.BUILD5_LICENSES:
        path = tmp_path / name
        path.write_text(f"{name} fixture\n")
        licenses.append(path)
    return {"uv": uv, "uv_sha256": package.digest(uv.read_bytes()), "uv_licenses": licenses}


def mock_compiler(monkeypatch, error=None):
    commands = []

    def run(args, *, cwd, env, **kwargs):
        commands.append(args[0])
        assert env["HOME"] == str(cwd)
        assert env["TMPDIR"] == str(cwd)
        assert "MOV_TO_3D_ROOT" not in env
        if args[0] == "/usr/bin/xcrun":
            assert args[args.index("-target") + 1] == f"arm64-apple-macosx{package.MINIMUM_MACOS}"
            if error:
                raise error
            Path(args[-1]).write_text("isolated binary")
        return None

    monkeypatch.setattr(package.subprocess, "run", run)
    return commands


def test_every_runtime_module_packaged_and_archive_reproducible(source):
    (source / "src/mov_to_3d_engine/new_rigid.py").write_text("test = True\n")
    junk = source / "src/mov_to_3d_engine/__pycache__"
    junk.mkdir()
    (junk / "leak.pyc").write_bytes(b"cache")
    (source / ".env").write_bytes(b"private environment")
    (source / "app/AGENTS.md").write_bytes(b"instructions")
    first = package.source_zip(package.snapshot(source))
    (source / "scripts/export_fusion.py").touch()
    assert package.source_zip(package.snapshot(source)) == first
    with ZipFile(BytesIO(first)) as archive:
        names = {name.removeprefix(package.PREFIX) for name in archive.namelist()}
        assert package.REQUIRED <= names
        assert "src/mov_to_3d_engine/new_rigid.py" in names
        assert not any("__pycache__" in item or "AGENTS" in item or ".env" in item for item in names)


def test_refuse_links_private_paths_and_missing_runtime(source, tmp_path):
    outside = tmp_path / "private.py"
    outside.touch()
    link = source / "scripts/linked.py"
    link.symlink_to(outside)
    with pytest.raises(ValueError, match="regular file"):
        package.snapshot(source)
    link.unlink()
    local = source / "app/old.swift"
    local.write_text('let root = "' + "/Users/" + 'fixture/code"')
    with pytest.raises(ValueError, match="private path"):
        package.snapshot(source)
    local.unlink()
    (source / "scripts/setup.sh").unlink()
    with pytest.raises(ValueError, match="scripts/setup.sh"):
        package.snapshot(source)


def test_bundle_refuses_stale_version_existing_output_and_substituted_archive(source, uv_resources, tmp_path, monkeypatch):
    commands = mock_compiler(monkeypatch)
    app = tmp_path / "MOV.3D.app"
    with pytest.raises(ValueError, match="Requested version"):
        package.build_bundle(source, app, build="6", version="0.4.0", **uv_resources)
    result = package.build_bundle(source, app, build="6", version="0.5.0", qa=True, **uv_resources)
    assert package.verify_bundle(app) == result
    assert commands == ["/usr/bin/xcrun", "/usr/bin/codesign", "/usr/bin/codesign", "/usr/bin/codesign"]
    plist = plistlib.loads((app / "Contents/Info.plist").read_bytes())
    assert "MOVto3DRoot" not in plist and plist["CFBundleIdentifier"] == "local.mov3d.bundle.qa"
    assert plist["LSMinimumSystemVersion"] == package.MINIMUM_MACOS
    with pytest.raises(ValueError, match="new"):
        package.build_bundle(source, app, build="6", version="0.5.0", **uv_resources)
    (app / "Contents/Resources/source.zip").write_bytes(b"other archive")
    with pytest.raises(ValueError, match="archive digest"):
        package.verify_bundle(app)


@pytest.mark.parametrize("error", [subprocess.TimeoutExpired("swiftc", 180), subprocess.CalledProcessError(1, "swiftc")])
def test_compiler_failure_cleans_staging_and_allows_retry(source, uv_resources, tmp_path, monkeypatch, error):
    mock_compiler(monkeypatch, error)
    app = tmp_path / "MOV.3D.app"
    with pytest.raises(type(error)):
        package.build_bundle(source, app, build="6", version="0.5.0", **uv_resources)
    assert not app.exists()
    assert not list(tmp_path.glob(".mov3d-build-*"))
    mock_compiler(monkeypatch)
    package.build_bundle(source, app, build="6", version="0.5.0", **uv_resources)
    meta = json.loads((app / "Contents/Resources/source-manifest.json").read_bytes())
    assert meta["version"] == "0.5.0"
    assert meta["build"] == "6"


def test_reject_unverified_or_incomplete_uv_input(source, uv_resources, tmp_path):
    app = tmp_path / "MOV.3D.app"
    with pytest.raises(ValueError, match="uv digest mismatch"):
        package.build_bundle(source, app, build="6", version="0.5.0", **dict(uv_resources, uv_sha256="0" * 64))
    with pytest.raises(ValueError, match="Both original"):
        package.build_bundle(source, app, build="6", version="0.5.0", **dict(uv_resources, uv_licenses=uv_resources["uv_licenses"][:1]))
    assert not app.exists()


@pytest.mark.parametrize(("path", "match"), [
    ("MacOS/uv", "Bundled uv"),
    ("Resources/licenses/LICENSE-APACHE", "license inventory"),
])
def test_verify_rejects_bundled_uv_or_license_changes(source, uv_resources, tmp_path, monkeypatch, path, match):
    mock_compiler(monkeypatch)
    app = tmp_path / "MOV.3D.app"
    package.build_bundle(source, app, build="6", version="0.5.0", **uv_resources)
    (app / "Contents" / path).write_bytes(b"changed")
    with pytest.raises(ValueError, match=match):
        package.verify_bundle(app)


@pytest.fixture(scope="module")
def bootstrap_executable(tmp_path_factory):
    if sys.platform != "darwin" or not shutil.which("xcrun") or not os.environ.get("MOV3D_TEST_SWIFT"):
        pytest.skip("Set MOV3D_TEST_SWIFT=1 on macOS to compile the offline engine fixture.")
    folder = tmp_path_factory.mktemp("swift-engine-bootstrap")
    main = folder / "main.swift"
    main.write_text(r'''
import Foundation

let args = CommandLine.arguments
let home = URL(fileURLWithPath: args[3], isDirectory: true)
do {
    if args[1] == "timeout" {
        try PackagedEngine.run(URL(fileURLWithPath: "/bin/bash"), ["-c", "sleep 2 && touch timeout-descendant"],
                               from: home, environment: ["PATH": "/bin:/usr/bin"], step: "Fixture", timeout: 0.2)
        exit(3)
    }
    let bundle = Bundle(url: URL(fileURLWithPath: args[2], isDirectory: true))!
    guard let engine = try PackagedEngine.load(bundle) else { print("development"); exit(0) }
    print(engine.root(in: home).path)
    if args[1] == "prepare" { try engine.prepare(in: home) }
    if args[1] == "simulate-model-download" { try engine.prepare(in: home, models: true) }
    print(engine.installed(in: home) ? "ready" : "pending")
} catch { print(error.localizedDescription); exit(1) }
''')
    binary = folder / "bootstrap"
    subprocess.run(["/usr/bin/nice", "-n", "15", "/usr/bin/xcrun", "swiftc", str(APP / "BundleBootstrap.swift"), str(main), "-o", str(binary)],
                   check=True, timeout=120, capture_output=True)
    return binary


def shell_fixture(source):
    path = source / "scripts/setup.sh"
    path.write_text("""#!/bin/bash
set -eu
test -x "$(command -v uv)"
test "$UV_NO_DEV" = "1"
test -z "${MOV_TO_3D_ROOT+x}"
if [ ! -e .failed-once ]; then touch .failed-once; exit 42; fi
mkdir -p .venv/bin .venv-sam31/bin
cp /usr/bin/true .venv/bin/python
cp /usr/bin/true .venv-sam31/bin/python
cat > .venv/bin/mov-to-3d <<'FIXTURE_CLI'
#!/bin/bash
set -eu
if [ "$1" = summary ]; then exit 0; fi
test "$1" = models
test "$2" = --accept-licenses
test "$MOV_TO_3D_MODELS" = "$(cd ../.. && pwd)/models"
if [ ! -e .fixture-models-available ]; then exit 47; fi
touch .fixture-models-invoked
FIXTURE_CLI
chmod +x .venv/bin/mov-to-3d
if [ -e .force-failure ]; then exit 43; fi
""")


def test_swift_offline_setup_retries_reinstalls_and_keeps_user_work(bootstrap_executable, source, uv_resources, tmp_path, monkeypatch):
    shell_fixture(source)
    real_run = subprocess.run
    first_app, next_app = tmp_path / "First.app", tmp_path / "Next.app"
    with monkeypatch.context() as patch:
        mock_compiler(patch)
        package.build_bundle(source, first_app, build="6", version="0.5.0", **uv_resources)
        package.build_bundle(source, next_app, build="7", version="0.5.0", **uv_resources)
    shutil.rmtree(source)
    support = tmp_path / "Support With Spaces"
    monkeypatch.setenv("MOV_TO_3D_ROOT", str(source))

    def call(action, app=first_app):
        return real_run([str(bootstrap_executable), action, str(app), str(support)], check=False, text=True, capture_output=True, timeout=22)

    check = call("check")
    assert check.returncode == 0 and check.stdout.splitlines()[-1] == "pending"
    assert not support.exists()
    failed = call("prepare")
    assert failed.returncode == 1 and "status 42" in failed.stdout
    root = Path(failed.stdout.splitlines()[0])
    assert not (root / ".ready").exists()
    assert not list(root.parent.glob(".stage-*"))
    saved = support / "Results.noindex"
    saved.mkdir()
    work = saved / "project.json"
    work.write_text("user project")
    retry = call("prepare")
    assert retry.returncode == 0 and retry.stdout.splitlines()[-1] == "ready"
    (root / ".venv/bin/python").unlink()
    assert call("check").stdout.splitlines()[-1] == "pending"
    (root / ".force-failure").touch()
    failed_repair = call("prepare")
    assert failed_repair.returncode == 1 and "status 43" in failed_repair.stdout
    assert (root / ".venv/bin/python").exists()
    assert call("check").stdout.splitlines()[-1] == "pending"
    (root / ".force-failure").unlink()
    assert call("prepare").returncode == 0
    upgrade = call("prepare", next_app)
    upgrade_root = Path(upgrade.stdout.splitlines()[0])
    assert upgrade.returncode == 1 and upgrade_root != root
    assert not (root / ".fixture-models-invoked").exists()
    assert not (support / "models").exists()
    unavailable_models = call("simulate-model-download", next_app)
    assert unavailable_models.returncode == 1 and "status 47" in unavailable_models.stdout
    assert (root / ".ready").is_file() and (upgrade_root / ".ready").is_file()
    assert call("check", next_app).stdout.splitlines()[-1] == "ready"
    (upgrade_root / ".fixture-models-available").touch()
    assert call("simulate-model-download", next_app).returncode == 0
    assert (upgrade_root / ".fixture-models-invoked").is_file()
    assert not (support / "models").exists()
    assert work.read_text() == "user project"
    changed = root / "scripts/setup.sh"
    changed.write_bytes(b"local copy")
    damaged_install = call("prepare")
    assert damaged_install.returncode == 1 and "Engine files changed" in damaged_install.stdout
    assert changed.read_bytes() == b"local copy"
    timeout = call("timeout")
    assert timeout.returncode == 1 and "Fixture timed out" in timeout.stdout
    assert not (support / "timeout-descendant").exists()
    (first_app / "Contents/Resources/source.zip").write_bytes(b"broken archive")
    assert call("check").returncode == 1


def test_development_bundle_is_recognized_without_packages(bootstrap_executable, tmp_path):
    app = tmp_path / "Dev.app"
    resources = app / "Contents/Resources"
    resources.mkdir(parents=True)
    (app / "Contents/Info.plist").write_bytes(plistlib.dumps({"MOVto3DRoot": str(tmp_path / "development")}))
    result = subprocess.run([str(bootstrap_executable), "check", str(app), str(tmp_path)], check=True, capture_output=True, text=True, timeout=5)
    assert result.stdout.strip() == "development"


def test_windows_engine_has_the_same_source_and_its_own_setup(source):
    (source / "windows").mkdir()
    for name in package.WINDOWS:
        (source / name).write_text("test\n")
    names = {name.removeprefix(package.PREFIX) for name in ZipFile(BytesIO(package.windows_zip(source))).namelist()}
    assert names == {name for name in package.snapshot(source) if not name.startswith("app/")} | set(package.WINDOWS)
    (source / package.WINDOWS[0]).write_text("token = ghp_" + "a" * 36)
    with pytest.raises(ValueError, match="credential"):
        package.windows_zip(source)
