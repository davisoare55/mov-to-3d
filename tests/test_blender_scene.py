"""The committed demo result becomes a real Blender scene. Skipped where Blender is not installed."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
BLENDER = shutil.which(os.environ.get("BLENDER") or "/Applications/Blender.app/Contents/MacOS/Blender") or shutil.which("blender")
LOOK = """
import bpy, json
s = bpy.context.scene
s.frame_set(1); a = list(s.camera.matrix_world.translation)
s.frame_set(90); b = list(s.camera.matrix_world.translation)
print("LOOK" + json.dumps([s.frame_start, s.frame_end, s.render.resolution_x, a, b, sorted(o.type for o in s.objects)]))
"""


@pytest.mark.skipif(not BLENDER, reason="Blender is not installed")
def test_demo_result_opens_as_an_editable_scene(tmp_path):
    scene, script = tmp_path / "scene.blend", tmp_path / "look.py"
    script.write_text(LOOK)
    subprocess.run([sys.executable, str(ROOT / "scripts/export_studio.py"), str(ROOT / "examples/demo.areas.json"),
                    str(ROOT / "examples/demo.mp4"), str(scene)], check=True, timeout=120, env=dict(os.environ, BLENDER=BLENDER))
    out = subprocess.run([BLENDER, "-b", "--factory-startup", str(scene), "--python", str(script)], capture_output=True, text=True, timeout=120).stdout
    start, end, width, first, last, kinds = json.loads(next(line for line in out.splitlines() if line.startswith("LOOK"))[4:])
    assert (start, end, width) == (1, 90, 960)
    assert sum((p - q) ** 2 for p, q in zip(first, last)) > .01
    assert "CAMERA" in kinds and kinds.count("MESH") >= 2
