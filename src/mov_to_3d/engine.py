"""Builds engine commands. Every value is checked here, and no shell is ever used."""
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
SUPPORT = Path.home() / "Library/Application Support/MOVto3D"
AREAS = {"camera": "camera", "face": "rosto", "hands": "maos", "body": "corpo", "depth": "profundidade"}
QUALITY = {"light": "leve", "standard": "padrao", "maximum": "maxima"}
FORMAT = "mov-to-3d-areas/1"
OLD_FORMAT = "track-anything-areas/1"  # Results saved before the project was renamed.
VIDEO = {".mp4", ".mov", ".m4v"}
MAX_FRAMES = 600
KEEP = ("PATH", "HOME", "TMPDIR", "LANG", "LC_ALL", "USER", "LOGNAME", "BLENDER",
        "MOV_TO_3D_MODELS", "MOV_TO_3D_SAM31_PYTHON", "MOV_TO_3D_PYTHON")


def models_dir():
    return Path(os.environ.get("MOV_TO_3D_MODELS") or SUPPORT / "models").expanduser()


def engine_python():
    return os.environ.get("MOV_TO_3D_PYTHON") or str(ROOT / ".venv/bin/python")


def environment():
    """Only what the engine needs: keys and tokens of the caller never reach the workers."""
    env = {k: os.environ[k] for k in KEEP if k in os.environ}
    env.update(PYTHONUNBUFFERED="1", TRACK_STUDIO_PROGRESS="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    return env


def video_file(path):
    path = Path(path).expanduser().resolve(strict=True)
    if not path.is_file() or path.suffix.lower() not in VIDEO:
        raise ValueError("Use an MP4, MOV or M4V file")
    return path


def new_file(path, suffix):
    path = Path(path).expanduser().absolute()
    if path.suffix != suffix or not path.parent.is_dir():
        raise ValueError(f"The output must end in {suffix}, in a folder that exists")
    if path.exists() or path.is_symlink():
        raise ValueError(f"{path.name} already exists. Existing files are never replaced")
    return path


def load_result(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("formato") not in (FORMAT, OLD_FORMAT):
        raise ValueError("This is not a MOV to 3D result")
    return data


def _numbers(row, count, what):
    row = [float(v) for v in row]
    if len(row) != count or not all(math.isfinite(v) and v >= 0 for v in row):
        raise ValueError(f"Each {what} needs {count} positive numbers")
    return [f"{v:g}" for v in row]


def track_command(video, output, start_frame=0, frames=0, areas=("camera", "depth"), people=1, names=(), quality="light",
                  automatic=False, surfaces=(), points=(), focal_px=None, ground="auto"):
    """surfaces: [frame, x, y, width, height]; points: [frame, x, y]; frame 0 is the start of the range."""
    if not 0 <= start_frame <= 10_000_000 or not 0 <= frames <= MAX_FRAMES or frames in (1, 2):
        raise ValueError(f"Use 3 to {MAX_FRAMES} frames (0 reads to the end of a short video)")
    if not 1 <= people <= 6:
        raise ValueError("Use 1 to 6 people")
    if unknown := set(areas) - set(AREAS):
        raise ValueError(f"Unknown areas: {', '.join(sorted(unknown))}. Use {', '.join(AREAS)}")
    if quality not in QUALITY:
        raise ValueError(f"Quality is one of {', '.join(QUALITY)}")
    names = [n.strip() for n in names]
    if len(names) > 20 or any(not re.fullmatch(r"\w[\w '\-]{0,59}", n) for n in names):
        raise ValueError("Use up to 20 plain names, such as cup or red car")
    if not re.fullmatch(r"auto|nao|none|Superficie_[1-9]\d?", ground):
        raise ValueError("Ground is auto, none or a marked surface such as Superficie_1")
    if not (areas or names or surfaces or points or automatic):
        raise ValueError("Ask for at least one area, name or mark")
    if len(surfaces) + len(points) > 40:
        raise ValueError("Use up to 40 marks")
    cmd = [engine_python(), "-u", str(ROOT / "src/mov_to_3d_engine/areas.py"), str(video), str(output), "--inicio", str(int(start_frame)),
           "--quadros", str(int(frames)), "--pessoas", str(int(people)), "--qualidade", QUALITY[quality],
           "--chao", "nao" if ground == "none" else ground, "--areas", *(AREAS[a] for a in areas)]
    if names:
        cmd += ["--nomes", *names]
    if automatic:
        cmd.append("--automatico")
    if focal_px is not None:
        if not 1 <= focal_px <= 1e6:
            raise ValueError("Focal length is in pixels, above 1")
        cmd += ["--focal", f"{focal_px:g}"]
    for flag, rows, size, what in (("--superficie", surfaces, 4, "surface"), ("--ponto", points, 2, "point")):
        for frame, *row in rows:
            if int(frame) != frame or not 0 <= frame < MAX_FRAMES:
                raise ValueError("Marks use whole frame numbers inside the range")
            cmd += [flag, f"{int(frame)}:" + ",".join(_numbers(row, size, what))]
    return cmd


def splats_command(video, result, output, light=False):
    return [engine_python(), "-u", str(ROOT / "src/mov_to_3d_engine/areas_splats.py"), str(video), str(result), str(output)] + (["--leve"] if light else [])


def blender_command(video, result, output, splats=None):
    return [engine_python(), "-u", str(ROOT / "scripts/export_studio.py"), str(result), str(video), str(output)] + ([str(splats)] if splats else [])


def inspect_video(path):
    import cv2
    path = video_file(path)
    cap = cv2.VideoCapture(str(path))
    try:
        fps, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        size = [int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))]
        if not cap.isOpened() or not cap.read()[0] or fps <= 0:
            raise ValueError("This video could not be read")
    finally:
        cap.release()
    return dict(video=str(path), width=size[0], height=size[1], fps=round(fps, 3), frames=n, seconds=round(n / fps, 2),
                max_frames_per_run=MAX_FRAMES)


def summarize(path):
    """Small, honest overview: how much was measured in the image and how much was only estimated."""
    data = load_result(path)
    rows = {}
    for name, a in data["areas"].items():
        states = a.get("estado") or []
        errors = sorted(v for v in a.get("erro_px") or [] if isinstance(v, (int, float)))
        rows[name] = dict(type=a["tipo"], measured=sum(s in ("medida", "textura", "marcada") for s in states),
                          detected=states.count("detectada"), estimated=states.count("estimada"), absent=states.count("ausente"),
                          median_error_px=round(errors[len(errors) // 2], 3) if errors else None)
        if a["tipo"] == "cenario":
            rows[name] = dict(type="cenario", points=len(a.get("pontos") or []))
    return dict(format=FORMAT, width=data["tamanho"][0], height=data["tamanho"][1], fps=data["fps"], first_frame=data["primeiro_quadro"],
                frames=data["quadros"], scale="estimated: one camera cannot measure real size", areas=rows, notes=data.get("avisos") or [])


def read_track(path, name, start=0, count=30):
    """Per-frame position and rotation in camera space (x right, y down, z forward), already scaled to the scene."""
    if start < 0 or not 1 <= count <= 120:
        raise ValueError("Read 1 to 120 frames at a time")
    sys.path.insert(0, str(ROOT / "src/mov_to_3d_engine"))
    try:
        from areas_place import place
    finally:
        sys.path.pop(0)
    data = place(load_result(path))
    if name not in data["areas"]:
        raise ValueError("Unknown track. Available: " + ", ".join(data["areas"]))
    a, world = data["areas"][name], data.get("mundo")
    if a["tipo"] == "cenario":
        raise ValueError("The scene is a point cloud, not a track")
    if a["tipo"] == "camera" and not world:
        raise ValueError("This result has no solved camera path")
    offset, rows = a.get("inicio") or 0, []
    plain = lambda v: v.tolist() if hasattr(v, "tolist") else v
    for i in range(start, min(start + count, data["quadros"])):
        k = i - offset
        states = a.get("estado") or []
        row = dict(frame=data["primeiro_quadro"] + i, state=states[k] if 0 <= k < len(states) else "ausente")
        if a["tipo"] == "camera":
            row.update(position=plain(world["origem_camera"][i]), rotation=plain(world["rotacao_camera"][i]), focal_px=float(world["focal_px"][i]))
        elif row["state"] != "ausente":
            for source, target in (("t", "position"), ("centro", "position"), ("R", "rotation"), ("pontos3d", "points"), ("pontos_vivos", "points")):
                if target not in row and a.get(source) is not None and k < len(a[source]):
                    row[target] = plain(a[source][k])
        rows.append(row)
    return dict(name=name, type=a["tipo"], total_frames=data["quadros"], space="world" if a["tipo"] == "camera" else "camera", frames=rows)


def doctor():
    """What is installed. Read only."""
    from .models import status
    sam31 = Path(os.environ.get("MOV_TO_3D_SAM31_PYTHON") or ROOT / ".venv-sam31/bin/python")
    blender = os.environ.get("BLENDER") or "/Applications/Blender.app/Contents/MacOS/Blender"
    version = None
    if found := shutil.which(blender) or shutil.which("blender"):
        out = subprocess.run([found, "--version"], capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL).stdout
        version = out.splitlines()[0] if out else None
    missing = status()
    return dict(ready=Path(engine_python()).is_file() and sam31.is_file() and not missing, apple_silicon=os.uname().machine == "arm64",
                engine_environment=Path(engine_python()).is_file(), vision_environment=sam31.is_file(), missing_models=missing,
                models_folder=str(models_dir()), blender=version)
