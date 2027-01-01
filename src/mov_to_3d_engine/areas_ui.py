"""Áreas no Blender: o mesmo motor do comando areas.py, com painel e montagem editável.

Agentes: montar(caminho_json, video) dentro do Blender. Pessoas: painel MOV to 3D > Áreas.
"""
import json
import math
from pathlib import Path
import tempfile

import bpy
from mathutils import Matrix, Vector

from .areas_place import physical_rigid_pose, place
from .jobs import Job, engine_root, worker_python

HAND = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12), (9, 13),
        (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]
TIPS = {0: "punho", 4: "polegar", 8: "indicador", 12: "médio", 16: "anelar", 20: "mínimo"}


def curves_of(action):
    if getattr(action, "layers", None):
        return [c for layer in action.layers for strip in layer.strips for bag in strip.channelbags for c in bag.fcurves]
    return list(action.fcurves)


def moments(data, clip_fps):
    """Lugar de cada quadro na linha do tempo do Blender, que toca o vídeo em passo fixo. None quando o passo já é fixo."""
    t = (data.get("tempo") or {}).get("segundos") or []
    first = data["primeiro_quadro"]
    if len(t) != data["quadros"] or not clip_fps > 0:
        return None
    at = [1 + s * clip_fps for s in t]
    if any(b <= a for a, b in zip(at, at[1:])) or max(abs(x - first - 1 - i) for i, x in enumerate(at)) < .5:
        return None
    return {first + 1 + i: x for i, x in enumerate(at)}


def retime(actions, at):
    """Vídeo de passo variável: leva cada chave ao instante real do seu quadro."""
    for action in actions:
        for c in curves_of(action):
            co = [0.] * (2 * len(c.keyframe_points))
            c.keyframe_points.foreach_get("co", co)
            co[::2] = [at.get(round(f), f) for f in co[::2]]
            c.keyframe_points.foreach_set("co", co)
            c.update()


def key(obj, path, frames, values, step=False, breaks=()):
    """Grava uma curva inteira de uma vez. values: lista de números ou de vetores."""
    rows = [v if hasattr(v, "__len__") else (v,) for v in values]
    obj.keyframe_insert(path, frame=frames[0])
    data = obj.animation_data
    if hasattr(data.action, "layers") and data.action.layers:
        slot = data.action_slot
        bag = next(b for b in data.action.layers[0].strips[0].channelbags if b.slot_handle == slot.handle)
        curves = bag.fcurves
    else:
        curves = data.action.fcurves
    for i in range(len(rows[0])):
        c = curves.find(path, index=i)
        c.keyframe_points.clear()
        c.keyframe_points.add(len(frames))
        c.keyframe_points.foreach_set("co", [x for f, v in zip(frames, rows) for x in (f, v[i])])
        for frame, k in zip(frames, c.keyframe_points):
            k.interpolation = "CONSTANT" if step or frame + 1 in breaks else "LINEAR"
        c.update()


def measured(obj, frames, state):
    """Propriedade animada: 1 = medido, 0.75 = retomado, 0.5 = detecção, 0 = estimado. Ausente some da vista."""
    obj["medido"] = 1.
    key(obj, '["medido"]', frames, [dict(medida=1., textura=1., marcada=1., recuperada=.75, detectada=.5, reobservada=.5).get(s, 0.) for s in state], step=True)
    if "ausente" in state:
        key(obj, "hide_viewport", frames, [s == "ausente" for s in state], step=True)


def quats(R):
    out = []
    for r in R:
        q = Matrix(r).to_quaternion()
        if out and out[-1].dot(q) < 0:
            q.negate()
        out.append(q)
    return out


def mhr_rig(path, scene, add, shape, camera, frames):
    import numpy as np
    from mathutils import Quaternion
    with np.load(path,allow_pickle=False) as z:
        pose,origin,verts,faces,ids=[z[k] for k in ("pose","origin","malha","faces","linhas")]
        size=z["escala"]/z["escala"][0] if "escala" in z else np.ones(len(ids))     # muda só entre tomadas
        keys=("joint_parents","vert_indices","skin_indices","skin_weights")
        if "joint_parents" not in z:
            raise ValueError("Malha corporal de versão antiga. Rastreie o trecho de novo")
        parents,indices,joints,weights=[z[k] for k in keys]
    names=["MHR_%03d"%i for i in range(127)]
    fr=[frames[int(i)] for i in ids[:,0]]
    rig=add("MHR | Pose",bpy.data.armatures.new("MHR"),camera)
    rig.data.display_type='STICK'
    rig.rotation_euler.x=math.pi
    mesh=shape("MHR | Corpo",verts[0],[],faces,rig,False)
    mesh.hide_render=False
    mesh.data.polygons.foreach_set("use_smooth",np.ones(len(faces),dtype=bool))
    def transform(p,o,s):
        x,y,z,qx,qy,qz,qw,_=p
        return Matrix.LocRotScale(Vector(o)+Vector((x,-y,-z))*.01,Quaternion((0,1,0,0)) @ Quaternion((qw,qx,qy,qz)).normalized(),Vector((s,s,s)))
    mats=[[transform(p,o[0],float(s)) for p in row] for row,o,s in zip(pose,origin,size)]
    window=bpy.context.window    # sem janela, a cena ativa já é a de destino
    prev=window and window.scene
    if window:window.scene=scene
    try:
        bpy.context.view_layer.objects.active=rig
        rig.select_set(True)
        bpy.ops.object.mode_set(mode="EDIT")
        try:
            for i,name in enumerate(names):
                bone=rig.data.edit_bones.new(name)
                bone.tail=(0,.045,0)
                bone.matrix=mats[0][i]
                if parents[i]>=0:bone.parent=rig.data.edit_bones[names[int(parents[i])]]
        finally:bpy.ops.object.mode_set(mode="OBJECT")
        groups=[mesh.vertex_groups.new(name=n) for n in names]
        for v,j,w in zip(indices,joints,weights):
            groups[int(j)].add([int(v)],float(w),'REPLACE')
        mesh.modifiers.new("MHR","ARMATURE").object=rig
        for i,name in enumerate(names):
            b=rig.pose.bones[name]
            par=int(parents[i])
            rest=b.bone.matrix_local.copy()
            if par>=0:rest=b.parent.bone.matrix_local.inverted() @ rest
            inv=rest.inverted()
            local=[inv @ (m[par].inverted() @ m[i] if par>=0 else m[i]) for m in mats]
            key(rig,b.path_from_id("location"),fr,[m.translation for m in local])
            key(rig,b.path_from_id("rotation_quaternion"),fr,quats(local))
            if par<0 and np.ptp(size)>1e-6:key(rig,b.path_from_id("scale"),fr,[(float(s),)*3 for s in size])
        measured(mesh,frames,["estimada" if f in fr else "ausente" for f in frames])
        key(mesh,"hide_render",frames,[f not in fr for f in frames],step=True)
        scene.frame_set(fr[0])
    finally:
        if window:window.scene=prev


def montar(path, video=None, scene=None):
    """Cria uma coleção editável a partir do JSON. Não mexe no que já existe na cena."""
    scene = scene or bpy.context.scene
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("formato") not in ("mov-to-3d-areas/1", "track-anything-areas/1"):
        raise ValueError("Este arquivo não é um resultado de Áreas")
    data = place(data)
    areas, n = data["areas"], data["quadros"]
    w, h = data["tamanho"]
    frames = [data["primeiro_quadro"] + 1 + i for i in range(n)]
    old = set(bpy.data.actions)
    clip = None
    name = Path(video).stem[:30] if video else Path(path).stem
    group = bpy.data.collections.new(f"Áreas | {name}")
    scene.collection.children.link(group)

    def add(label, content=None, parent=None, size=.01, shape="PLAIN_AXES"):
        o = bpy.data.objects.new(label, content)
        group.objects.link(o)
        o.parent = parent
        if content is None:
            o.empty_display_size, o.empty_display_type = size, shape
        return o

    def shape(label, verts, edges=(), faces=(), parent=None, wire=True):
        m = bpy.data.meshes.new(label)
        m.from_pydata([tuple(v) for v in verts], [tuple(e) for e in edges], [tuple(f) for f in faces])
        o = add(label, m, parent)
        if wire:
            o.display_type = "WIRE"
        o.hide_render = True    # guia de rastreio, não aparece no render
        return o

    breaks = {frames[i] for i in data.get("cortes", ()) if 0 <= i < n}

    def pose(o, a, physical=False):
        first, m = int(a.get("inicio") or 0), len(a["estado"])
        fr = frames[first:first + m]
        rotation, translation = physical_rigid_pose(a, zoom[first:first + m]) if physical else (a["R"], a["t"])
        o.rotation_mode = "QUATERNION"
        key(o, "location", fr, translation, breaks=breaks)
        key(o, "rotation_quaternion", fr, quats(rotation), breaks=breaks)
        size = a.get("tamanho_quadro")
        if size:
            key(o, "scale", fr, [(k, k, k) for k in size], breaks=breaks)
        measured(o, fr, a["estado"])
        if m < n:
            available = set(fr)
            absent = {f for f, st in zip(fr, a["estado"]) if st == "ausente"}
            key(o, "hide_viewport", frames, [f not in available or f in absent for f in frames], step=True)

    root = add(f"Raiz | {name}", size=.1)
    root.rotation_euler.x = math.pi / 2
    cam_data = bpy.data.cameras.new(f"Câmera | {name}")
    cam = add(cam_data.name, cam_data, root)
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.sensor_width, cam_data.clip_start = 36, .01
    base = data["focal_px"] * 36 / w
    cam_data.lens = base
    zoom = [1.] * n
    flip = Matrix(((1, 0, 0), (0, -1, 0), (0, 0, -1)))
    c = areas.get("Camera")
    if c:
        zoom = c["zoom"]
        cam.rotation_mode = "QUATERNION"
        key(cam, "rotation_quaternion", frames, quats([flip @ Matrix(r).transposed() @ flip for r in c["R"]]))
        if "t" in c:    # a câmera também anda pela cena
            key(cam, "location", frames, [flip @ -(Matrix(r).transposed() @ Vector(t)) for r, t in zip(c["R"], c["t"])])
        key(cam_data, "lens", frames, [base * z for z in zoom])
        measured(cam, frames, c["estado"])
    cam["escala"] = "estimada, uma só câmera não mede tamanho real"
    cam["focal"] = data.get("focal_origem", "")
    # Espaço da câmera. A profundidade acompanha o zoom, então a projeção fica exata em cada quadro.
    space = add(f"Espaço da câmera | {name}", parent=cam, size=.02)
    space.rotation_euler.x = math.pi
    key(space, "scale", frames, [(1, 1, z) for z in zoom])
    static = add(f"Cenário fixo | {name}", parent=root, size=.02)
    static.rotation_euler.x = math.pi

    def skeleton(label, a, bones, names):
        first = a.get("inicio", 0)
        m = len(a["pontos3d"])
        fr = frames[first:first + m]
        body = shape(label, a["pontos3d"][0], bones, parent=space)
        body["ta_area"] = 1
        for j in range(len(a["pontos3d"][0])):
            e = add(f"{label} {names.get(j, j)}", parent=space, size=.006, shape="SPHERE")
            key(e, "location", fr, [p[j] for p in a["pontos3d"]])
            if j in names:
                e["ta_area"] = 1
            mod = body.modifiers.new(str(j), "HOOK")
            mod.object = e
            mod.vertex_indices_set([j])
            mod.matrix_inverse = Matrix.Translation(-Vector(a["pontos3d"][0][j]))
        measured(body, fr, a["estado"])
        if m < n:
            key(body, "hide_viewport", frames, [not first <= i < first + m for i in range(n)], step=True)

    rigid_space = None
    for label, a in areas.items():
        kind = a["tipo"]
        title = label.replace("_", " ")
        if kind == "rosto" or kind == "superficie":
            panel = a.get("planar") if kind == "superficie" else None
            if panel and rigid_space is None:
                rigid_space = add(f"Espaço rígido | {name}", parent=cam, size=.02)
                rigid_space.rotation_euler.x = math.pi
            o = shape(title, a["vertices"], faces=a["faces"], parent=rigid_space if panel else space)
            pose(o, a, physical=bool(panel))
            o["ta_area"] = 1
            if panel:
                # The camera-space transform already includes the parent's motion.
                # Preserve the link as metadata to avoid applying it twice.
                o["plano_escala"] = panel.get("escala", "relativa")
                if panel.get("pai"):
                    o["plano_pai"] = panel["pai"]
                    o["plano_vinculo"] = panel.get("relacao", "visual")
        elif kind == "mao":
            skeleton(title, a, HAND, TIPS)
        elif kind == "corpo":
            skeleton(title, a, a["ossos"], {0: "cabeça", 11: "ombro esq", 12: "ombro dir", 13: "cotovelo esq", 14: "cotovelo dir",
                                            15: "pulso esq", 16: "pulso dir", 23: "quadril esq", 24: "quadril dir"})
        elif kind == "ponto":
            o = add(title, parent=space, size=.015, shape="ARROWS")
            o.rotation_mode = "QUATERNION"
            key(o, "location", frames, a["pontos3d"])
            qs = []
            for v in a["normal"]:
                q = Vector(v).to_track_quat("Z", "Y")
                if qs and qs[-1].dot(q) < 0:
                    q.negate()
                qs.append(q)
            key(o, "rotation_quaternion", frames, qs)
            measured(o, frames, a["estado"])
            o["ta_area"] = 1
        elif kind == "cenario":
            pts = [p for p in a["pontos"] if all(v == v and abs(v) < 1e3 for v in p)]
            shape(title, pts, parent=static)
        elif kind == "objeto" and "R" in a:
            solid = a.get("geometria") or {}
            if solid and rigid_space is None:
                rigid_space = add(f"Espaço rígido | {name}", parent=cam, size=.02)
                rigid_space.rotation_euler.x = math.pi
            o = shape(title, solid.get("vertices") or a["pontos"], faces=solid.get("faces", ()),
                      parent=rigid_space if solid else space)
            pose(o, a, physical=bool(solid))
            o["ta_area"] = 1
            if solid:
                o["geometria"] = solid["metodo"]
                o["geometria_estimada"] = solid.get("estimada", True)
        elif kind == "objeto" and "pontos_vivos" in a:
            live = a["pontos_vivos"]
            first, m = int(a.get("inicio") or 0), len(live)
            fr = frames[first:first + m]
            if not fr:
                continue
            mask = a.get("visivel") or [[True] * len(row) for row in live]
            visible = [[pt for pt, ok in zip(row, flags) if ok] for row, flags in zip(live, mask)]
            mid = a.get("centro") or [[sorted(p[k] for p in row)[len(row) // 2] for k in range(3)]
                                      if row else [0., 0., 0.] for row in visible]
            o = add(f"{title} centro", parent=space, size=.03, shape="CUBE")
            key(o, "location", fr, mid, breaks=breaks)
            measured(o, fr, a["estado"])
            o["ta_area"] = 1
            for j in range(0, len(live[0]), max(1, len(live[0]) // 16)):
                usable = {f: row[j] for f, row, flags, st in zip(fr, live, mask, a["estado"])
                          if flags[j] and st != "ausente"}
                if not usable:
                    continue
                e = add(f"{title} ponto {j}", parent=space, size=.006, shape="SPHERE")
                key(e, "location", list(usable), list(usable.values()), step=True)
                key(e, "hide_viewport", frames, [f not in usable for f in frames], step=True)
                key(e, "hide_render", frames, [f not in usable for f in frames], step=True)
        elif kind == "objeto":
            o = add(title, parent=space, size=.03, shape="CUBE")
            key(o, "location", frames, a["centro"])
            measured(o, frames, a["estado"])
            o["ta_area"] = 1
    if video and Path(video).is_file():
        clip = bpy.data.movieclips.load(str(video), check_existing=True)
        bg = cam_data.background_images.new()
        bg.source, bg.clip, bg.alpha = "MOVIE_CLIP", clip, 1
        cam_data.show_background_images = True
    ours = scene.camera is None
    if ours:
        scene.camera = cam
        r = scene.render
        r.resolution_x, r.resolution_y, r.resolution_percentage = int(w), int(h), 100
        fps = data["fps"]
        r.fps = max(1, round(fps))
        r.fps_base = r.fps / fps
        scene.frame_start, scene.frame_end = frames[0], frames[-1]
        scene.frame_set(frames[0])
    info=areas.get("Corpo",{}).get("mhr")
    if info:
        src=Path(path).with_name(Path(info["arquivo"]).name)
        mhr_rig(src,scene,add,shape,cam,frames)
    at = moments(data, clip.fps if clip else data["fps"])
    if at:
        retime([a for a in bpy.data.actions if a not in old], at)
        if ours:
            if clip:
                scene.render.fps = max(1, round(clip.fps))
                scene.render.fps_base = scene.render.fps / clip.fps
            scene.frame_end = math.ceil(at[frames[-1]])
            scene.frame_set(frames[0])
    group["instantes"] = [at[f] for f in frames] if at else frames
    group["resultado"] = str(path)
    return group, cam


def _targets(self, context):
    # A lista precisa continuar viva enquanto o menu existe.
    _targets.items = [(o.name, o.name, "") for o in context.scene.objects if "ta_area" in o] or [("", "Rastreie primeiro", "")]
    return _targets.items


class MOVTO3D_PG_areas(bpy.types.PropertyGroup):
    video: bpy.props.StringProperty(name="Vídeo", subtype="FILE_PATH", description="Vídeo a rastrear. Vazio usa o vídeo de fundo da câmera")
    first: bpy.props.IntProperty(name="Do quadro", default=1, min=1, description="Quadro do vídeo em que o trecho começa")
    count: bpy.props.IntProperty(name="Quadros", default=0, min=0, description="0 até o fim, ou pelo menos 3 quadros")
    camera: bpy.props.BoolProperty(name="Câmera", default=True, description="Giro, zoom e deslocamento da câmera pelo cenário")
    rosto: bpy.props.BoolProperty(name="Rosto", default=True, description="Volume 3D do rosto em cada quadro")
    maos: bpy.props.BoolProperty(name="Mãos", default=True, description="Esqueleto 3D de cada mão")
    corpo: bpy.props.BoolProperty(name="Corpo", default=False, description="Esqueleto 3D do corpo")
    profundidade: bpy.props.BoolProperty(name="Profundidade", default=True, description="Distâncias e cenário em pontos 3D")
    names: bpy.props.StringProperty(name="Encontrar", description="O que identificar, separado por vírgula: árvore, pássaro, carro. Cada nome novo leva alguns segundos")
    masks: bpy.props.StringProperty(name="Máscaras", subtype="DIR_PATH", description="Opcional: pasta com recorte das mãos, uma imagem por quadro do vídeo")
    focal: bpy.props.FloatProperty(name="Focal (px)", min=0, description="Zero estima pela imagem. Informe se souber a lente")
    quality: bpy.props.EnumProperty(name="Qualidade", items=(("leve", "Leve", "Recomendada"), ("padrao", "Média", ""), ("maxima", "Máxima", "Detalhes pequenos em 4K")))
    marks: bpy.props.StringProperty(default="[]")
    target: bpy.props.EnumProperty(name="Prender em", items=_targets, description="Rastreio que vai carregar os objetos selecionados")
    status: bpy.props.StringProperty()


def source_video(scene):
    cfg = scene.mov_to_3d_areas
    if cfg.video:
        return Path(bpy.path.abspath(cfg.video)).expanduser()
    if scene.camera and scene.camera.type == "CAMERA":
        for bg in scene.camera.data.background_images:
            if bg.source == "MOVIE_CLIP" and bg.clip:
                return Path(bpy.path.abspath(bg.clip.filepath))
    return None


def command(scene, output):
    cfg = scene.mov_to_3d_areas
    video = source_video(scene)
    if video is None or not video.is_file():
        raise ValueError("Escolha um vídeo")
    python = worker_python("")
    if not python:
        raise ValueError("Ambiente Python do rastreio não encontrado")
    on = [a for a in ("camera", "rosto", "maos", "corpo", "profundidade") if getattr(cfg, a)]
    names = [x.strip() for x in cfg.names.split(",") if x.strip()]
    marks = json.loads(cfg.marks)
    if not on and not names and not marks:
        raise ValueError("Escolha ao menos uma área")
    cmd = [python, str(engine_root() / "src/mov_to_3d_engine/areas.py"), str(video), str(output), "--inicio", str(cfg.first - 1),
           "--quadros", str(cfg.count), "--qualidade", cfg.quality, "--areas", *on]
    if names:
        cmd += ["--nomes", *names]
    if cfg.masks:
        cmd += ["--mascaras", bpy.path.abspath(cfg.masks)]
    if cfg.focal:
        cmd += ["--focal", str(cfg.focal)]
    for m in marks:
        f = m["f"] - cfg.first
        if f < 0 or (cfg.count and f >= cfg.count):
            raise ValueError(f"A marca do quadro {m['f']} está fora do trecho")
        cmd += ["--superficie" if len(m["v"]) == 4 else "--ponto", f"{f}:" + ",".join(f"{v:.1f}" for v in m["v"])]
    return cmd, video


class MOVTO3D_OT_areas(bpy.types.Operator):
    bl_idname = "mov_to_3d_engine.areas"
    bl_label = "Rastrear áreas"
    bl_description = "Lê o vídeo uma vez e monta em 3D as áreas escolhidas. Repetir reaproveita a leitura. Esc cancela"
    bl_options = {"REGISTER", "UNDO"}
    running = False

    @classmethod
    def poll(cls, context):
        return not cls.running

    def execute(self, context):
        self.cfg = context.scene.mov_to_3d_areas
        self.scene = context.scene
        self.tmp = tempfile.TemporaryDirectory()
        self.output = Path(self.tmp.name) / "areas.json"
        try:
            cmd, self.video = command(context.scene, self.output)
            self.job = Job(cmd, float("inf"))
        except (OSError, ValueError) as exc:
            self.tmp.cleanup()
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.__class__.running = True
        self.cfg.status = "Rastreando. Esc cancela."
        if bpy.app.background:   # agentes sem janela: espera terminar
            self.job.process.wait()
            return self.done(context)
        wm = context.window_manager
        self.timer = wm.event_timer_add(.25, window=context.window)
        wm.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def close(self, status):
        self.cfg.status = status
        self.__class__.running = False
        self.job.close()
        self.tmp.cleanup()

    def done(self, context):
        try:
            if self.job.process.returncode:
                lines = self.job.message().splitlines()
                raise ValueError(lines[-1] if lines else "O rastreio falhou")
            folder = Path(tempfile.gettempdir()) if not bpy.data.filepath else Path(bpy.data.filepath).parent
            saved = folder / f"areas_{self.video.stem[:30]}_{self.cfg.first}.json"
            saved.write_bytes(self.output.read_bytes())
            notes = json.loads(saved.read_text(encoding="utf-8"))["avisos"]
            montar(saved, self.video, self.scene)
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            self.close(str(exc)[-110:])
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.close(" · ".join(["Pronto", *notes])[:110])
        return {"FINISHED"}

    def modal(self, context, event):
        if event.type == "ESC":
            context.window_manager.event_timer_remove(self.timer)
            self.job.cancel()
            self.close("Cancelado")
            return {"CANCELLED"}
        if event.type != "TIMER":
            return {"PASS_THROUGH"}
        try:
            if self.job.poll() is None:
                return {"RUNNING_MODAL"}
        except TimeoutError as exc:
            context.window_manager.event_timer_remove(self.timer)
            self.close(str(exc))
            return {"CANCELLED"}
        context.window_manager.event_timer_remove(self.timer)
        for a in context.screen.areas:
            a.tag_redraw()
        return self.done(context)


def to_pixel(context, x, y):
    """Clique na vista da câmera para pixel do vídeo."""
    from bpy_extras.view3d_utils import location_3d_to_region_2d
    cam = context.scene.camera
    pts = [location_3d_to_region_2d(context.region, context.region_data, cam.matrix_world @ v)
           for v in cam.data.view_frame(scene=context.scene)]
    if None in pts:
        return None
    x0, x1 = min(p.x for p in pts), max(p.x for p in pts)
    y0, y1 = min(p.y for p in pts), max(p.y for p in pts)
    u, v = (x - x0) / (x1 - x0), (y1 - y) / (y1 - y0)
    r = context.scene.render
    return (u * r.resolution_x, v * r.resolution_y) if 0 <= u <= 1 and 0 <= v <= 1 else None


class MOVTO3D_OT_areas_mark(bpy.types.Operator):
    bl_idname = "mov_to_3d_engine.areas_mark"
    bl_label = "Marcar no vídeo"
    bl_description = "Na vista da câmera: um clique marca um ponto; dois cliques, em cantos opostos, marcam uma superfície"
    bl_options = {"REGISTER", "UNDO"}
    kind: bpy.props.EnumProperty(items=(("PONTO", "Ponto", ""), ("SUPERFICIE", "Superfície", "")))

    @classmethod
    def poll(cls, context):
        return context.scene.camera is not None and context.region_data is not None

    def invoke(self, context, event):
        context.region_data.view_perspective = "CAMERA"
        self.clicks = []
        context.workspace.status_text_set("Clique no ponto. Esc cancela" if self.kind == "PONTO" else "Clique em dois cantos opostos. Esc cancela")
        context.window.cursor_modal_set("CROSSHAIR")
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type in {"ESC", "RIGHTMOUSE"}:
            return self.end(context, {"CANCELLED"})
        if event.type == "LEFTMOUSE" and event.value == "PRESS":
            r = context.region
            p = to_pixel(context, event.mouse_x - r.x, event.mouse_y - r.y)
            if p is None:
                self.report({"WARNING"}, "Clique dentro do vídeo")
                return {"RUNNING_MODAL"}
            self.clicks.append(p)
            if len(self.clicks) == (1 if self.kind == "PONTO" else 2):
                a, b = self.clicks[0], self.clicks[-1]
                v = list(a) if self.kind == "PONTO" else [min(a[0], b[0]), min(a[1], b[1]), abs(a[0] - b[0]), abs(a[1] - b[1])]
                cfg = context.scene.mov_to_3d_areas
                cfg.marks = json.dumps([*json.loads(cfg.marks), dict(f=context.scene.frame_current, v=v)])
                return self.end(context, {"FINISHED"})
            return {"RUNNING_MODAL"}
        return {"PASS_THROUGH"} if event.type in {"MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE"} else {"RUNNING_MODAL"}

    def end(self, context, result):
        context.workspace.status_text_set(None)
        context.window.cursor_modal_restore()
        return result


class MOVTO3D_OT_areas_clear(bpy.types.Operator):
    bl_idname = "mov_to_3d_engine.areas_clear"
    bl_label = "Limpar marcas"
    bl_description = "Remove os pontos e superfícies marcados. Os rastreios já feitos continuam na cena"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        context.scene.mov_to_3d_areas.marks = "[]"
        return {"FINISHED"}


class MOVTO3D_OT_areas_attach(bpy.types.Operator):
    bl_idname = "mov_to_3d_engine.areas_attach"
    bl_label = "Prender selecionados"
    bl_description = "Os objetos selecionados passam a seguir o rastreio, sem sair de onde estão neste quadro"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return bool(context.selected_objects)

    def execute(self, context):
        target = context.scene.objects.get(context.scene.mov_to_3d_areas.target)
        if target is None:
            self.report({"ERROR"}, "Escolha onde prender")
            return {"CANCELLED"}
        context.view_layer.update()
        done = 0
        for o in context.selected_objects:
            if o == target or "ta_area" in o:
                continue
            old = o.matrix_world.copy()
            o.parent, o.parent_type = target, "OBJECT"
            o.matrix_parent_inverse = target.matrix_world.inverted()
            o.matrix_basis = old
            done += 1
        if not done:
            self.report({"ERROR"}, "Selecione o objeto que vai seguir o rastreio")
            return {"CANCELLED"}
        return {"FINISHED"}


class MOVTO3D_PT_areas(bpy.types.Panel):
    bl_label = "Áreas"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MOV to 3D"
    bl_parent_id = "MOVTO3D_PT_main"

    def draw(self, context):
        cfg, col = context.scene.mov_to_3d_areas, self.layout.column()
        col.prop(cfg, "video")
        row = col.row(align=True)
        row.prop(cfg, "first"); row.prop(cfg, "count")
        grid = col.grid_flow(columns=2, align=True, even_columns=True)
        for a in ("camera", "rosto", "maos", "corpo", "profundidade"):
            grid.prop(cfg, a, toggle=True)
        col.prop(cfg, "names")
        row = col.row(align=True)
        row.operator(MOVTO3D_OT_areas_mark.bl_idname, text="Marcar ponto").kind = "PONTO"
        row.operator(MOVTO3D_OT_areas_mark.bl_idname, text="Marcar superfície").kind = "SUPERFICIE"
        marks = json.loads(cfg.marks)
        if marks:
            row = col.row()
            row.label(text=f"{len(marks)} marca(s)")
            row.operator(MOVTO3D_OT_areas_clear.bl_idname, text="", icon="X")
        big = col.row(); big.scale_y = 1.5
        big.operator(MOVTO3D_OT_areas.bl_idname, icon="PLAY")
        if cfg.status:
            col.label(text=cfg.status)
        if any("ta_area" in o for o in context.scene.objects):
            box = col.box()
            box.prop(cfg, "target")
            box.operator(MOVTO3D_OT_areas_attach.bl_idname)


class MOVTO3D_PT_areas_more(bpy.types.Panel):
    bl_label = "Ajustes"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MOV to 3D"
    bl_parent_id = "MOVTO3D_PT_areas"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        cfg, col = context.scene.mov_to_3d_areas, self.layout.column()
        for p in ("quality", "focal", "masks"):
            col.prop(cfg, p)


CLASSES = (MOVTO3D_PG_areas, MOVTO3D_OT_areas, MOVTO3D_OT_areas_mark, MOVTO3D_OT_areas_clear,
           MOVTO3D_OT_areas_attach, MOVTO3D_PT_areas, MOVTO3D_PT_areas_more)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Scene.mov_to_3d_areas = bpy.props.PointerProperty(type=MOVTO3D_PG_areas)


def unregister():
    del bpy.types.Scene.mov_to_3d_areas
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
