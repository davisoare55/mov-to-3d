"""Exporta câmera, alvos, malha e gaussianos para uma cena .blend nova, com o Blender em segundo plano.

Uso: export_studio.py areas.json video saida.blend [cena.ta4d]
Nunca substitui arquivos nem toca em um Blender já aberto.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_splats


def find_blender():
    """BLENDER, depois o aplicativo instalado, depois o PATH."""
    named = os.environ.get("BLENDER")
    if named:
        return shutil.which(named)
    app = Path("/Applications/Blender.app/Contents/MacOS/Blender")
    if os.name == "nt":
        found = Path(os.environ.get("PROGRAMFILES") or "C:/Program Files").glob("Blender Foundation/Blender */blender.exe")
        app = max(found, key=lambda p: [int(n) for n in p.parent.name.split()[-1].split(".") if n.isdigit()], default=app)
    return str(app) if app.is_file() else shutil.which("blender")


def export(result, video, dest, splats=None, timeout=900):
    result, video, dest = (Path(p).resolve() if i < 2 else Path(p).absolute() for i, p in enumerate((result, video, dest)))
    if dest.suffix != ".blend" or dest.exists() or dest.is_symlink() or not dest.parent.is_dir():
        raise ValueError("Escolha um nome novo terminado em .blend, em uma pasta que existe.")
    data = json.loads(result.read_text(encoding="utf-8"))
    if data.get("formato") not in ("mov-to-3d-areas/1", "track-anything-areas/1") or not video.is_file() or "Camera" not in data["areas"]:
        raise ValueError("Confira o vídeo e o resultado: a cena precisa da câmera rastreada.")
    blender = find_blender()
    if not blender:
        raise ValueError("Blender não encontrado. Instale em Aplicativos ou informe a variável BLENDER.")
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".mov-to-3d-") as tmp:
        pack = ""
        if splats:
            pack = Path(tmp) / "gaussians.npz"
            export_splats.npz(pack, *export_splats.read(Path(splats), result, data["quadros"]))
        made = Path(tmp) / "scene.blend"
        run = subprocess.run([blender, "--background", "--factory-startup", "--disable-autoexec", "--python-exit-code", "1",
                              "--python", str(ROOT / "scripts/blender_scene.py"), "--", str(result), str(video), str(made), str(pack)],
                             capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
        if run.returncode or "TA_SCENE_OK" not in run.stdout or not made.is_file():
            raise RuntimeError("O Blender não montou a cena: " + (run.stderr or run.stdout).strip()[-400:])
        os.link(made, dest)    # falha se alguém criou o destino no meio do caminho
    if splats and "TA_SEM_GAUSSIANOS" in run.stdout:
        return "Este Blender não abre gaussianos nativos. A cena saiu sem eles."
    return "" if splats else "Cena sem Gaussian 4D: ele não foi informado."


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5):
        sys.exit(__doc__)
    try:
        print(export(*sys.argv[1:]))
    except (ValueError, OSError, KeyError, RuntimeError, subprocess.TimeoutExpired) as e:
        sys.exit(str(e)[:400])
