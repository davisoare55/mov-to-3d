"""Builds the synthetic demo clip, so nobody needs private footage to try the project.

blender -b --factory-startup --python-exit-code 1 --python examples/make_demo.py -- /new/folder
ffmpeg -framerate 30 -i /new/folder/%04d.png -c:v libx264 -crf 16 -pix_fmt yuv420p /new/folder/demo.mp4
"""
import math
from pathlib import Path
import sys

import bpy
from mathutils import Euler, Vector

FRAMES = 90
folder = Path(sys.argv[sys.argv.index("--") + 1]).absolute()
folder.mkdir(parents=True, exist_ok=True)
bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete()
scene = bpy.context.scene


def paint(name, dark, light, scale, kind="ShaderNodeTexNoise"):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nodes, links = m.node_tree.nodes, m.node_tree.links
    shader = next(n for n in nodes if n.type == "BSDF_PRINCIPLED")
    shader.inputs["Roughness"].default_value = .7
    where, tex, ramp = nodes.new("ShaderNodeTexCoord"), nodes.new(kind), nodes.new("ShaderNodeValToRGB")
    tex.inputs["Scale"].default_value = scale
    if kind == "ShaderNodeTexNoise":
        tex.inputs["Detail"].default_value = 8
    ramp.color_ramp.interpolation = "CONSTANT" if kind != "ShaderNodeTexNoise" else "LINEAR"
    ramp.color_ramp.elements[0].position, ramp.color_ramp.elements[1].position = .42, .56
    ramp.color_ramp.elements[0].color, ramp.color_ramp.elements[1].color = (*dark, 1), (*light, 1)
    links.new(where.outputs["Object"], tex.inputs["Vector"])
    links.new(tex.outputs[0], ramp.inputs[0])
    links.new(ramp.outputs["Color"], shader.inputs["Base Color"])
    return m


def box(name, at, size, material):
    bpy.ops.mesh.primitive_cube_add(size=1, location=at)
    o = bpy.context.object
    o.name, o.scale = name, size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    o.data.materials.append(material)
    return o


box("Floor", (0, 0, -.05), (8, 8, .1), paint("floor", (.05, .07, .10), (.30, .34, .38), 5))
box("Wall", (0, 2.2, 1.5), (8, .1, 3.4), paint("wall", (.10, .16, .20), (.38, .52, .55), 3))
box("Table", (0, 0, .7), (1.9, 1.0, .06), paint("wood", (.16, .07, .03), (.55, .32, .16), 9))
for x in (-.85, .85):
    box("Leg", (x, 0, .34), (.07, .8, .68), bpy.data.materials["wood"])
books = [((.02, .14, .12), (.10, .50, .42)), ((.25, .10, .02), (.90, .55, .10)), ((.10, .03, .18), (.52, .30, .75))]
for i, (dark, light) in enumerate(books):
    b = box("Book", (-.55, .15, .755 + i * .055), (.42 - i * .04, .30, .05), paint(f"book{i}", dark, light, 14))
    b.rotation_euler.z = .25 * i - .2

bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=.10, depth=.24, location=(0, 0, 0))
cup = bpy.context.object
cup.name = "Cup"
bpy.ops.mesh.primitive_torus_add(major_radius=.065, minor_radius=.016, location=(.115, 0, 0), rotation=(math.pi / 2, 0, 0))
handle = bpy.context.object
handle.parent = cup
for o in (cup, handle):
    bpy.context.view_layer.objects.active = o
    o.data.materials.append(bpy.data.materials.get("cup") or paint("cup", (.45, .02, .02), (.95, .85, .75), 13))
    for p in o.data.polygons:
        p.use_smooth = len(p.vertices) == 4

for at, power, size, color in (((-2.2, -2, 3.4), 190, 1.6, (1, .82, .66)), ((2.6, -1, 2.6), 90, 2, (.6, .78, 1))):
    light = bpy.data.objects.new("Light", bpy.data.lights.new("Light", "AREA"))
    light.data.energy, light.data.size, light.data.color, light.location = power, size, color, at
    light.rotation_euler = (Vector((0, 0, .8)) - Vector(at)).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(light)

camera = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
camera.data.lens = 32
scene.collection.objects.link(camera)
scene.camera = camera
for f in range(FRAMES):
    u = f / (FRAMES - 1)
    turn = math.radians(-24 + 48 * u)
    camera.location = (2.5 * math.sin(turn), -2.5 * math.cos(turn), 1.45 + .15 * math.sin(3 * u))
    camera.rotation_euler = (Vector((0, 0, .88)) - camera.location).to_track_quat("-Z", "Y").to_euler()
    cup.location = (.05 + .45 * u, -.22 + .10 * math.sin(math.pi * u), .85)
    cup.rotation_euler = Euler((0, 0, 1.2 * u))
    for o in (camera, cup):
        o.keyframe_insert("location", frame=f + 1)
        o.keyframe_insert("rotation_euler", frame=f + 1)

scene.frame_start, scene.frame_end = 1, FRAMES
scene.render.fps = 30
scene.render.resolution_x, scene.render.resolution_y = 960, 540
scene.eevee.taa_render_samples = 16
scene.render.image_settings.file_format = "PNG"
scene.render.filepath = str(folder) + "/"
bpy.ops.render.render(animation=True)
