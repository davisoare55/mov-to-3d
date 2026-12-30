"""Gaussian 4D como nuvem nativa do Blender (5.x com PointCloud GAUSSIAN_SPLAT)."""
import json

import bpy

from .areas_ui import key


def montar_gaussianos(path, group, frames):
    """Gaussianos nativos do Blender, no mesmo espaço do cenário. Os móveis são animados por Geometry Nodes."""
    import numpy as np
    if "type" not in bpy.types.PointCloud.bl_rna.properties:
        print("TA_SEM_GAUSSIANOS")
        return
    static = next(o for o in group.objects if o.name.startswith("Cenário fixo"))
    z = np.load(path, allow_pickle=False)
    for o in group.objects:    # a malha vira guia: em render ela taparia a pessoa dos gaussianos
        if o.name.startswith("MHR | Corpo"):
            data = o.animation_data
            for curve in list(getattr(data.action, "fcurves", [])) if not getattr(data.action, "layers", None) else []:
                if curve.data_path == "hide_render": data.action.fcurves.remove(curve)
            for layer in getattr(data.action, "layers", []):
                for bag in layer.strips[0].channelbags:
                    for curve in [c for c in bag.fcurves if c.data_path == "hide_render"]: bag.fcurves.remove(curve)
            o.hide_render, o.display_type = True, "WIRE"
    for k, (label, a, b) in enumerate(json.loads(str(z["nomes"]))):
        d = bpy.data.pointclouds.new("Gaussianos | " + label)
        d.resize(len(z["p%d" % k]))
        d.type = "GAUSSIAN_SPLAT"
        def put(name, kind, values, field):
            at = d.attributes.get(name) or d.attributes.new(name, kind, "POINT")
            at.data.foreach_set(field, np.ascontiguousarray(values, np.float32).ravel())
        put("position", "FLOAT_VECTOR", z["p%d" % k], "vector")
        put("radiance:base", "FLOAT_COLOR", z["c%d" % k], "color")
        put("scale", "FLOAT_VECTOR", z["s%d" % k], "vector")
        put("rotation", "QUATERNION", z["r%d" % k], "value")
        o = bpy.data.objects.new(d.name, d)
        group.objects.link(o)
        o.parent = static
        if a > 0 or b < len(frames):
            for path_ in ("hide_viewport", "hide_render"):
                key(o, path_, frames, [not a <= i < b for i in range(len(frames))], step=True)
        if label != "Movimento":
            continue
        put("instante", "FLOAT", z["t%d" % k][:, 0], "value")
        put("duracao", "FLOAT", z["t%d" % k][:, 1], "value")
        put("velocidade", "FLOAT_VECTOR", z["v%d" % k], "vector")
        g = bpy.data.node_groups.new("Gaussianos em movimento", "GeometryNodeTree")
        for way in ("INPUT", "OUTPUT"):
            g.interface.new_socket("Geometry", in_out=way, socket_type="NodeSocketGeometry")
        new, link = g.nodes.new, g.links.new
        def named(name, kind):
            q = new("GeometryNodeInputNamedAttribute")
            q.data_type = kind
            q.inputs["Name"].default_value = name
            return next(s for s in q.outputs if s.enabled and s.name == "Attribute")
        def math_(op, *args):
            q = new("ShaderNodeMath")
            q.operation = op
            for s, v in zip(q.inputs, args):
                if isinstance(v, (int, float)): s.default_value = v
                else: link(v, s)
            return q.outputs[0]
        if all(b - a == 1 for a, b in zip(frames, frames[1:])):
            now = math_("SUBTRACT", new("GeometryNodeInputSceneTime").outputs["Frame"], frames[0])
        else:       # passo variável: o relógio dos gaussianos conta quadros do vídeo, não da cena
            clock = new("ShaderNodeValue")
            clock.name = "Relógio"
            key(g, clock.outputs[0].path_from_id("default_value"), frames, range(len(frames)))
            now = clock.outputs[0]
        dt = math_("SUBTRACT", now, named("instante", "FLOAT"))
        x = math_("DIVIDE", dt, math_("MAXIMUM", named("duracao", "FLOAT"), 1e-4))
        fade = math_("EXPONENT", math_("MULTIPLY", math_("MULTIPLY", x, x), -.5))
        split, join = new("FunctionNodeSeparateColor"), new("FunctionNodeCombineColor")
        link(named("radiance:base", "FLOAT_COLOR"), split.inputs[0])
        alpha = math_("MULTIPLY", split.outputs[3], fade)
        for i in range(3): link(split.outputs[i], join.inputs[i])
        link(alpha, join.inputs[3])
        store = new("GeometryNodeStoreNamedAttribute")
        store.data_type, store.domain = "FLOAT_COLOR", "POINT"
        store.inputs["Name"].default_value = "radiance:base"
        link(join.outputs[0], next(s for s in store.inputs if s.enabled and s.name == "Value"))
        step = new("ShaderNodeVectorMath")
        step.operation = "SCALE"
        link(named("velocidade", "FLOAT_VECTOR"), step.inputs[0])
        link(dt, step.inputs["Scale"])
        move = new("GeometryNodeSetPosition")
        link(step.outputs[0], move.inputs["Offset"])
        drop = new("GeometryNodeDeleteGeometry")
        drop.domain = "POINT"
        low = new("FunctionNodeCompare")
        low.data_type, low.operation = "FLOAT", "LESS_THAN"
        low.inputs[1].default_value = .02
        link(alpha, low.inputs[0])
        link(low.outputs[0], drop.inputs["Selection"])
        link(new("NodeGroupInput").outputs[0], store.inputs["Geometry"])
        link(store.outputs[0], move.inputs["Geometry"])
        link(move.outputs[0], drop.inputs["Geometry"])
        link(drop.outputs[0], new("NodeGroupOutput").inputs[0])
        o.modifiers.new("Movimento", "NODES").node_group = g
