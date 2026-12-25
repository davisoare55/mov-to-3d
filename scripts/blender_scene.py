"""Roda dentro do Blender: monta o resultado em uma cena vazia e salva. Chamado por export_studio.py."""
from pathlib import Path
import sys

import bpy

result, video, dest, pack = sys.argv[sys.argv.index("--") + 1:]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
bpy.ops.wm.read_factory_settings(use_empty=True)
from track_anything.areas_splats_ui import montar_gaussianos
from track_anything.areas_ui import montar

scene = bpy.context.scene
scene.name = "Track Anything 3D"
group, camera = montar(result, video, scene)
if pack:
    montar_gaussianos(pack, group, list(range(scene.frame_start, scene.frame_end + 1)))
assert scene.camera and len(group.objects) > 1
bpy.ops.wm.save_as_mainfile(filepath=dest, compress=True, relative_remap=False)
print("TA_SCENE_OK")
