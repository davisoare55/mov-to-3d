"""Builds engine commands. Every value is checked here, and no shell is ever used."""
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
WINDOWS = os.name == "nt"
# MOV_TO_3D_HOME is the folder chosen in the Windows installer.
SUPPORT = Path(os.environ["MOV_TO_3D_HOME"]) if os.environ.get("MOV_TO_3D_HOME") else (
    Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData/Local") if WINDOWS
    else Path.home() / "Library/Application Support") / "MOVto3D"
AREAS = {"camera": "camera", "face": "rosto", "hands": "maos", "body": "corpo", "depth": "profundidade"}
QUALITY = {"light": "leve", "standard": "padrao", "maximum": "maxima"}
PROFILES = ("auto", "product", "sports", "organic", "street")
RECOVERY = ("auto", "dense", "off")
FORMAT = "mov-to-3d-areas/1"
OLD_FORMAT = "track-anything-areas/1"  # Results saved before the project was renamed.
VIDEO = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi", ".mts", ".m2ts", ".ts", ".mpg", ".mpeg", ".mxf", ".wmv", ".flv", ".3gp", ".vob"}
JOINTS = dict(corpo=("nariz", "ombro", "cotovelo", "punho", "quadril", "joelho", "tornozelo"),
              mao=("punho", "polegar", "indicador", "medio", "anelar", "minimo"))
# LD_LIBRARY_PATH: some Linux machines only find the NVIDIA driver through it. Without it the work falls to the processor.
KEEP = ("PATH", "LD_LIBRARY_PATH", "HOME", "TMPDIR", "LANG", "LC_ALL", "USER", "LOGNAME", "BLENDER",
        "MOV_TO_3D_HOME", "MOV_TO_3D_MODELS", "MOV_TO_3D_SAM31_PYTHON", "MOV_TO_3D_PYTHON",
        "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC", "PATHEXT", "TEMP", "TMP", "USERPROFILE", "USERNAME",
        "LOCALAPPDATA", "APPDATA", "PROGRAMDATA", "PROGRAMFILES", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE")


def models_dir():
    return Path(os.environ.get("MOV_TO_3D_MODELS") or SUPPORT / "models").expanduser()


def python_in(folder):
    return Path(folder) / ("Scripts/python.exe" if WINDOWS else "bin/python")


def engine_python():
    return os.environ.get("MOV_TO_3D_PYTHON") or str(python_in(ROOT / ".venv"))


def environment():
    """Only what the engine needs: keys and tokens of the caller never reach the workers."""
    env = {k: os.environ[k] for k in KEEP if k in os.environ}
    env.update(PYTHONUNBUFFERED="1", PYTHONUTF8="1", TRACK_STUDIO_PROGRESS="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    return env


def quiet():
    """Keeps Windows from flashing a console for every worker."""
    return dict(creationflags=subprocess.CREATE_NO_WINDOW) if WINDOWS else {}


def background():
    """Long work on Windows gives way to whatever the person is using. Its workers inherit this."""
    return dict(creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS) if WINDOWS else {}


def find_blender():
    """BLENDER, then the installed app, then PATH."""
    if named := os.environ.get("BLENDER"):
        return shutil.which(named)
    app = Path("/Applications/Blender.app/Contents/MacOS/Blender")
    if WINDOWS:
        found = Path(os.environ.get("PROGRAMFILES") or "C:/Program Files").glob("Blender Foundation/Blender */blender.exe")
        app = max(found, key=lambda p: [int(n) for n in re.findall(r"\d+", p.parent.name)], default=app)
    return str(app) if app.is_file() else shutil.which("blender")


def video_kind(path):
    if path.suffix.lower() not in VIDEO:
        raise ValueError("Use a video file: " + ", ".join(sorted(e[1:].upper() for e in VIDEO)))


def video_file(path):
    path = Path(path).expanduser().resolve(strict=True)
    video_kind(path)
    if not path.is_file():
        raise ValueError("This video is not a file")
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


def _target(row, index, frames):
    """One target to measure, exactly as the engine reads it. Only known fields with plain values pass."""
    known = {"id", "tipo", "quadro", "clique", "lado", "articulacao", "plano", "interage_com"}
    if not isinstance(row, dict) or set(row) - known or not (row.get("id") or row.get("clique")):
        raise ValueError("A target needs an ID or a click")
    row = {k: v for k, v in row.items() if v is not None}
    if any(not isinstance(row[k], str) or not re.fullmatch(r"\w{1,80}", row[k]) for k in ("id", "tipo", "plano") if k in row):
        raise ValueError("Target names are plain, such as Corpo or Box_1")
    if row.get("lado", "esquerda") not in ("esquerda", "direita") or row.get("articulacao", "nariz") not in {j for v in JOINTS.values() for j in v}:
        raise ValueError("Unknown side or joint")
    if "clique" in row:
        row["clique"] = [float(v) for v in _numbers(row["clique"], 2, "click")]
        if type(row.get("quadro")) is not int or row["quadro"] < 0 or (frames and row["quadro"] >= frames):
            raise ValueError("A click needs its frame, inside the range")
    if "interage_com" in row and (type(row["interage_com"]) is not int or not 0 <= row["interage_com"] < 20 or row["interage_com"] == index):
        raise ValueError("The distance goes to another target of the list")
    return json.dumps(row, ensure_ascii=False)


def track_command(video, output, start_frame=0, frames=0, areas=("camera", "depth"), people=1, names=(), quality="light",
                  automatic=False, surfaces=(), points=(), focal_px=None, ground="auto", *, profile="auto", recovery="auto",
                  focal_mm=None, solids=True, deformable=True, flexible=(), share=True, maps=True, reference=None,
                  anchor_check=False, fine_depth=False, motion=None, targets=()):
    """surfaces: [frame, x, y, width, height]; points: [frame, x, y]; frame 0 is the start of the range."""
    if start_frame < 0 or frames < 0 or frames in (1, 2):
        raise ValueError("Use at least 3 frames (0 reads to the end)")
    if not 1 <= people <= 6:
        raise ValueError("Use 1 to 6 people")
    if unknown := set(areas) - set(AREAS):
        raise ValueError(f"Unknown areas: {', '.join(sorted(unknown))}. Use {', '.join(AREAS)}")
    if quality not in QUALITY:
        raise ValueError(f"Quality is one of {', '.join(QUALITY)}")
    names = [n.strip() for n in names]
    flexible = [n.strip() for n in flexible]
    if len(names) + len(flexible) > 20 or any(not re.fullmatch(r"\w[\w '\-]{0,59}", n) for n in [*names, *flexible]):
        raise ValueError("Use up to 20 plain names, such as cup or red car")
    if not re.fullmatch(r"auto|nao|none|Superficie_[1-9]\d?", ground):
        raise ValueError("Ground is auto, none or a marked surface such as Superficie_1")
    if profile not in PROFILES or recovery not in RECOVERY:
        raise ValueError("Unknown profile or recovery mode")
    if flexible and not deformable:
        raise ValueError("Flexible targets require deformable tracking")
    if focal_mm is not None and (focal_px is not None or not 4 <= focal_mm <= 1200):
        raise ValueError("Use pixels or a single equivalent focal length from 4 to 1200 mm")
    if reference is not None:
        if not maps or "camera" not in areas:
            raise ValueError("Map alignment needs a solved camera and mapping enabled")
        source = Path(reference).expanduser()
        if (source.is_symlink() or source.suffix.lower() != ".json" or not source.is_file()
                or not 0 < source.stat().st_size <= 128 * 1024**2):
            raise ValueError("Select an existing local MOV.3D map")
        reference = source.resolve(strict=True)
    if not (areas or names or surfaces or points or automatic or flexible or profile != "auto"):
        raise ValueError("Ask for at least one area, name or mark")
    motion = {k: v for k, v in (motion or {}).items() if v != "auto"}
    if len(motion) > 100 or any(not re.fullmatch(r"\w{1,80}", k) or v not in ("fixo", "movel") for k, v in motion.items()):
        raise ValueError("Motion is auto, fixo or movel for each tracked name")
    if len(targets) > 20:
        raise ValueError("Use up to 20 targets")
    targets = [_target(row, i, frames) for i, row in enumerate(targets)]
    if len(surfaces) + len(points) > 40:
        raise ValueError("Use up to 40 marks")
    cmd = [engine_python(), "-u", str(ROOT / "src/mov_to_3d_engine/areas.py"), str(video), str(output), "--inicio", str(int(start_frame)),
           "--quadros", str(int(frames)), "--pessoas", str(int(people)), "--qualidade", QUALITY[quality],
           "--chao", "nao" if ground == "none" else ground, "--areas", *(AREAS[a] for a in areas)]
    if names:
        cmd += ["--nomes", *names]
    if automatic:
        cmd.append("--automatico")
    for name in flexible:
        cmd.extend(["--flexivel", name])
    for enabled, flag in ((not solids, "--sem-solidos"), (not deformable, "--sem-deformaveis"),
                          (not share, "--sem-apoios"), (not maps, "--sem-mapas"), (fine_depth, "--refinar-distancias")):
        if enabled:
            cmd.append(flag)
    if profile != "auto":
        cmd.extend(["--perfil", profile])
    if recovery != "auto":
        cmd.extend(["--recuperacao", recovery])
    if reference is not None:
        cmd.extend(["--referencia", str(reference)])
    if anchor_check:
        cmd.extend(["--ciclo", "auto"])
    if focal_mm is not None:
        cmd.extend(["--focal-mm", str(float(focal_mm))])
    if focal_px is not None:
        if not 1 <= focal_px <= 1e6:
            raise ValueError("Focal length is in pixels, above 1")
        cmd += ["--focal", f"{focal_px:g}"]
    for flag, rows, size, what in (("--superficie", surfaces, 4, "surface"), ("--ponto", points, 2, "point")):
        for frame, *row in rows:
            if int(frame) != frame or frame < 0 or (frames and frame >= frames):
                raise ValueError("Marks use whole frame numbers inside the range")
            cmd += [flag, f"{int(frame)}:" + ",".join(_numbers(row, size, what))]
    for name in sorted(motion):
        cmd += ["--movimento", f"{name}={motion[name]}"]
    for row in targets:
        cmd += ["--alvo", row]
    return cmd


def splats_command(video, result, output, light=False):
    return [engine_python(), "-u", str(ROOT / "src/mov_to_3d_engine/areas_splats.py"), str(video), str(result), str(output)] + (["--leve"] if light else [])


def blender_command(video, result, output, splats=None):
    return [engine_python(), "-u", str(ROOT / "scripts/export_studio.py"), str(result), str(video), str(output)] + ([str(splats)] if splats else [])


COMPOSITORS = {"after": ".jsx", "fusion": ".setting"}


def compositor_command(editor, result, output, video=None, estimates=None):
    """Generate an editable file. Neither editor is launched. estimates: whether Fusion also gets the predicted positions."""
    if editor not in COMPOSITORS:
        raise ValueError("Choose after or fusion")
    args = [engine_python(), "-u", str(ROOT / "scripts" / f"export_{editor}.py"), str(result)]
    if editor == "after":
        if video is None:
            raise ValueError("The After Effects composition needs the original video")
        args.append(str(video_file(video)))
    args.append(str(new_file(output, COMPOSITORS[editor])))
    if editor == "fusion" and estimates is not None:
        args.append("--with-estimates" if estimates else "--observations-only")
    return args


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
                max_frames_per_run=None)


def summarize(path):
    """Small, honest overview: how much was measured in the image and how much was only estimated."""
    data = load_result(path)
    rows = {}
    for name, a in data["areas"].items():
        from mov_to_3d_engine.areas_quality import audit
        q = audit(a)
        rows[name] = dict(type=a["tipo"], measured=q["medidos"], detected=q["deteccoes"],
                          estimated=q["estimados"], absent=q["ausentes"],
                          median_error_px=q["residuos"]["medidos"]["mediana_px"])
        if q["retomados"] or q["reobservados"] or q["incertos"] or a.get("validacao"):
            rows[name].update(return_frames=q["retomados"], unverified_reappearances=q["reobservados"], uncertain=q["incertos"],
                              offscreen_estimates=q["fora_da_tela"], hand_estimates=q["apoio_mao"],
                              measured_error_samples=q["residuos"]["medidos"]["amostras"],
                              measured_p90_px=q["residuos"]["medidos"]["p90_px"],
                              return_median_px=q["residuos"]["retomados"]["mediana_px"],
                              detected_median_px=q["residuos"]["deteccoes"]["mediana_px"])
        if "observacoes_2d" in q:
            rows[name]["image_observations"] = q["observacoes_2d"]
        if recovery := a.get("recuperacao"):
            rows[name].update(gaps=recovery.get("lacunas", 0), recovered=recovery.get("ligadas", 0))
        if solid := a.get("geometria"):
            rows[name].update(geometry=solid["metodo"], estimated_shape=True,
                              edge_fits=len(solid.get("quadros_ajustados", [])), inferred_fits=len(solid.get("quadros_interpolados", [])))
        if a.get("movimento") == "organico":
            rows[name]["visible_points"] = [sum(v) for v in a.get("visivel", [])]
        if a["tipo"] == "cenario":
            rows[name] = dict(type="cenario", points=len(a.get("pontos") or []))
    return dict(format=FORMAT, width=data["tamanho"][0], height=data["tamanho"][1], fps=data["fps"], first_frame=data["primeiro_quadro"],
                frames=data["quadros"], map_links=len((data.get("mundo") or {}).get("mapas_unidos", [])), scale="estimated: one camera cannot measure real size", areas=rows, notes=data.get("avisos") or [])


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
        if row["state"] in ("ausente", "incerta", "incerto", "perdida", "perdido"):
            rows.append(row)
            continue
        if a["tipo"] == "camera":
            row.update(position=plain(world["origem_camera"][i]), rotation=plain(world["rotacao_camera"][i]), focal_px=float(world["focal_px"][i]))
        else:
            for source, target in (("t", "position"), ("centro", "position"), ("R", "rotation"), ("pontos3d", "points"), ("pontos_vivos", "points")):
                if target not in row and a.get(source) is not None and k < len(a[source]):
                    row[target] = plain(a[source][k])
                    if source == "pontos_vivos":
                        visible = a.get("visivel") or []
                        flags = visible[k] if k < len(visible) else []
                        ids = [j for j, flag in enumerate(flags) if flag and j < len(row[target])]
                        row.update(points=[row[target][j] for j in ids], point_ids=ids, depth_estimated=True)
            if a.get("tamanho_quadro") and k < len(a["tamanho_quadro"]):
                row["scale"] = a["tamanho_quadro"][k]
            if a.get("geometria"):
                row["geometry_estimated"] = True
                row["edge_evidence"] = ("temporal" if i in a["geometria"].get("quadros_interpolados", []) else
                                        "edges" if i in a["geometria"].get("quadros_ajustados", []) else "original")
        rows.append(row)
    return dict(name=name, type=a["tipo"], total_frames=data["quadros"], space="world" if a["tipo"] == "camera" else "camera", frames=rows)


def doctor():
    """What is installed. Read only."""
    from .models import status
    sam31 = Path(os.environ.get("MOV_TO_3D_SAM31_PYTHON") or python_in(ROOT / ".venv-sam31"))
    version = None
    if found := find_blender():
        out = subprocess.run([found, "--version"], capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL, **quiet()).stdout
        version = out.splitlines()[0] if out else None
    missing = status()
    return dict(ready=Path(engine_python()).is_file() and sam31.is_file() and not missing, apple_silicon=platform.system() == "Darwin" and platform.machine() == "arm64",
                engine_environment=Path(engine_python()).is_file(), vision_environment=sam31.is_file(), missing_models=missing,
                models_folder=str(models_dir()), blender=version)
