"""Roda dentro do Blender: monta o resultado em uma cena vazia e salva. Chamado por export_studio.py."""
from pathlib import Path
import sys
import os

import bpy

result, video, dest, pack = sys.argv[sys.argv.index("--") + 1:]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
bpy.ops.wm.read_factory_settings(use_empty=True)
from mov_to_3d_engine.areas_splats_ui import montar_gaussianos
from mov_to_3d_engine.areas_ui import montar

scene = bpy.context.scene
scene.name = "MOV to 3D"
group, camera = montar(result, video, scene)
if os.getenv("MOV3D_MAC_HUD") == "1":
    from mov_to_3d_engine.areas_visual import particles
    particles(group)
if pack:
    montar_gaussianos(pack, group, list(group["instantes"]))
assert scene.camera and len(group.objects) > 1
bpy.ops.wm.save_as_mainfile(filepath=dest, compress=True, relative_remap=False)
print("TA_SCENE_OK")
