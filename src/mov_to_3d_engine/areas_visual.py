"""Optional body HUD, imported only for Blender exports from the Mac app."""


def particles(group):
    import bpy
    models = [obj for obj in group.objects if obj.type == "MESH" and obj.name.startswith("MHR | Corpo")]
    if not models:
        raise ValueError("HUD precisa de uma malha corporal rastreada")
    layer = bpy.data.collections.new("HUD | Corpo")
    group.children.link(layer)
    material = bpy.data.materials.new("HUD | Luz fria")
    material.use_nodes = True
    nodes = material.node_tree.nodes
    emission = nodes.new("ShaderNodeEmission")
    emission.inputs["Color"].default_value = (.67, .84, 1., 1.)
    emission.inputs["Strength"].default_value = 2.
    material.node_tree.links.new(emission.outputs[0], next(n for n in nodes if n.type == "OUTPUT_MATERIAL").inputs["Surface"])
    tree = bpy.data.node_groups.new("MOV 3D | Nuvem corporal", "GeometryNodeTree")
    tree.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    tree.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    radius = tree.interface.new_socket(name="Raio", in_out="INPUT", socket_type="NodeSocketFloat")
    radius.min_value, radius.max_value, radius.default_value = .0001, .05, .002
    def node(kind, x, y=0):
        n = tree.nodes.new(kind)
        n.location = x, y
        return n
    source = node("NodeGroupInput", -650)
    sphere = node("GeometryNodeMeshIcoSphere", -400, -170)
    sphere.inputs["Subdivisions"].default_value = 1
    shaded = node("GeometryNodeSetMaterial", -160, -170)
    shaded.inputs["Material"].default_value = material
    instances = node("GeometryNodeInstanceOnPoints", 70)
    dest = node("NodeGroupOutput", 320)
    link = tree.links.new
    link(source.outputs["Raio"], sphere.inputs["Radius"])
    link(source.outputs["Geometry"], instances.inputs["Points"])
    link(sphere.outputs["Mesh"], shaded.inputs["Geometry"])
    link(shaded.outputs["Geometry"], instances.inputs["Instance"])
    link(instances.outputs["Instances"], dest.inputs["Geometry"])
    for body in models:
        cloud = body.copy()
        cloud.name = "HUD | Pontos de superfície"
        layer.objects.link(cloud)
        cloud.modifiers.new("HUD | Pontos", "NODES").node_group = tree
