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


PACE = """
import bpy, json, sys
sys.path.insert(0, {src!r})
from mov_to_3d_engine.areas_ui import curves_of, key, montar
made = []
for path in {paths!r}:
    scene = bpy.data.scenes.new("test")
    group, cam = montar(path, {video!r}, scene)
    curve = next(c for c in curves_of(cam.animation_data.action) if c.data_path == "location")
    rate = scene.render.fps / scene.render.fps_base
    made.append([[(p.co.x - 1) / rate for p in curve.keyframe_points], scene.frame_end, list(group["instantes"])])
tree = bpy.data.node_groups.new("clock", "GeometryNodeTree")
key(tree, tree.nodes.new("ShaderNodeValue").outputs[0].path_from_id("default_value"), made[1][2], range(90))
print("PACE" + json.dumps(made))
"""


@pytest.mark.skipif(not BLENDER, reason="Blender is not installed")
def test_variable_frame_rate_puts_each_key_on_the_real_moment(tmp_path):
    data = json.loads((ROOT / "examples/demo.areas.json").read_text())
    steady = [i / 30 for i in range(90)]
    jumpy = [i / 30 if i < 40 else 40 / 30 + (i - 40) / 10 for i in range(90)]
    paths = []
    for name, times in (("steady", steady), ("jumpy", jumpy)):
        data["tempo"] = dict(segundos=times)
        paths.append(str(tmp_path / f"{name}.json"))
        Path(paths[-1]).write_text(json.dumps(data))
    script = tmp_path / "pace.py"
    script.write_text(PACE.format(src=str(ROOT / "src"), paths=paths, video=str(ROOT / "examples/demo.mp4")))
    run = subprocess.run([BLENDER, "-b", "--factory-startup", "--python", str(script)], capture_output=True, text=True, timeout=120)
    assert "PACE" in run.stdout, run.stderr[-600:]
    a, b = json.loads(next(line for line in run.stdout.splitlines() if line.startswith("PACE"))[4:])
    assert max(abs(x - y) for x, y in zip(a[0], steady, strict=True)) < .001 and a[1] == 90
    assert max(abs(x - y) for x, y in zip(b[0], jumpy, strict=True)) < .001 and b[1] == round(jumpy[-1] * 30 + 1)
