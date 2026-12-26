"""MOV to 3D por áreas. Uma leitura do vídeo, várias soluções 3D.

Exemplos:
  python areas.py video.mov saida.json
  python areas.py video.mov saida.json --inicio 1575 --quadros 90 --areas camera rosto maos
  python areas.py video.mov saida.json --areas camera corpo profundidade --nomes arvore passaro pessoa
  python areas.py video.mov saida.json --superficie 0:120,400,300,200
  python areas.py video.mov saida.json --ponto "30:480,900;70:500,880"
Quadros começam em 0. --focal em pixels, quando conhecida. Repetir usa a leitura guardada.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from areas_people import joint_links


def body_evidence(data):
    visible = (data["body_score"] > .5) & np.isfinite(data["body"]).all(axis=2)
    # Um rosto ou uma mão isolada não comprovam a presença de um tronco.
    trunk = visible[:, [11,12,23,24]].sum(axis=1) >= 2
    return np.count_nonzero(trunk & (visible.sum(axis=1)>=6)) >= max(3, int(np.ceil(.4*len(visible))))


def clean(v):
    if isinstance(v, np.ndarray):
        if v.dtype.kind != "f":
            return v.tolist()
        arr = np.round(v.astype(float), 9)
        if np.isfinite(arr).all():
            return arr.tolist()
        return np.where(np.isfinite(arr), arr, None).tolist()
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, np.generic):
        return clean(v.item())
    if isinstance(v, float) and not np.isfinite(v):
        return None
    if isinstance(v, dict):
        return {k: clean(a) for k, a in v.items()}
    return v


def camera_key(background, lens, depth, start=None):
    import areas_solve as S
    import areas_static as Q
    from areas_sensor import digest
    parts = [getattr(depth, k, None) for k in ("f", "D", "E", "scale")]
    code = hashlib.sha256(Path(S.__file__).read_bytes() + Path(Q.__file__).read_bytes()).hexdigest()
    return digest(code, lens.f, lens.c, [int(c) for c in lens.cuts], int(background["n"]),
                 *(background[k] for k in ("tracks", "cls", "size")), *parts, *([start["R"], start["t"], start["zoom"]] if start else []))


def focal_once(background, lens, depth, cache, log=print):
    import areas_solve as S
    from areas_sensor import load_part, save_part
    if cache is None or getattr(depth, "E", None) is None:
        return S.proven_focal(background, lens, depth, log=log)
    key = camera_key(background, lens, depth)
    path = Path(cache) / f"focal-{key}.npz"
    saved = load_part(path) if path.is_file() else None
    if saved and "focal" in saved:
        value = saved["focal"]
        if value.shape == () and value.dtype.kind == "f" and (value == 0 or .3 * lens.f < value < 3.4 * lens.f):
            log("Prova da lente reaproveitada")
            return float(value) or None
    result = S.proven_focal(background, lens, depth, log=log)
    save_part(path, {"focal": result or 0.})
    return result


def camera_once(background, lens, depth, cache, log=print, start=None):
    """Reaproveita a câmera quando trilhas, lente, profundidade e contas são exatamente as mesmas."""
    import areas_solve as S
    if cache is None:
        return S.choose_camera(background, lens, depth, start)
    from areas_sensor import load_part, save_part
    key = camera_key(background, lens, depth, start)
    path = Path(cache) / f"camera-{key}.npz"
    z = load_part(path) if path.is_file() else None
    if z is not None:
        log("Câmera reaproveitada")
        return {**json.loads(str(z.pop("resto"))), **z}
    c = S.choose_camera(background, lens, depth, start)
    if c:
        arrays = {k: v for k, v in c.items() if isinstance(v, np.ndarray)}
        save_part(path, dict(arrays, resto=np.array(json.dumps({k: v for k, v in c.items() if k not in arrays}))), fast=True)
    return c


def steady_ground(background, dense, world, cuts, notes):
    """Fundo sem gente e preso por trilhas religadas entre momentos distantes."""
    from areas_link import merge
    from areas_target import movers
    people = [d for _, d in (world or {}).get("gente") or ()]
    background = movers(background, people, cuts, notes)
    links = dense[2] if len(dense) > 2 else []
    if not len(links):
        return background
    links = movers(dict(background, tracks=links, cls=np.zeros(len(links), int)), people, cuts, notes)["tracks"]
    return merge(background, links[np.isfinite(links[..., 0]).any(1)])


def second_look(camera, background, dense, world, lens, known, cache, read, log=print):
    """Quando a câmera comum não fecha o trecho, relê o fundo de outro jeito. Só vale se fechar mais quadros."""
    held = lambda states: sum(x == "medida" for x in states)
    n = int(background["n"])
    if not (read and world and world.get("gente") and "depth_K" in world) or camera and held(camera["estado"]) >= .95 * n:
        return None
    from areas_back import camera as back_camera, rescue
    found = rescue(read, background, dense[2] if dense and len(dense) > 2 else (), world, lens, known, cache, log)
    if not found:
        return None
    new = back_camera(found, lens, None)
    before = held(camera["estado"]) if camera else 0
    log(f"Câmera: {before} quadros medidos na leitura comum, {held(new['estado'])} no fundo difícil")
    return found if held(new["estado"]) > before + .02 * n and new["tomadas"][0]["apoio"] >= .6 else None


def solve(data, areas=("camera", "rosto", "maos"), focal=None, surfaces=(), points=(), world=None, log=print, cache=None, ground=None, modes=None, fine=None, control=None, auto=False, cuts=None, dense=None, scene=None, read=None):
    import areas_solve as S
    given = dict(focal=focal, surfaces=surfaces, points=points, world=world, log=log, cache=cache, ground=ground, modes=modes,
                 fine=fine, control=control, auto=auto, cuts=cuts, dense=dense, read=read)
    source = "informada" if focal else "padrão"
    if not focal and world and "depth_K" in world:
        focal, source = S.image_focal(world, data["size"]), "imagem"
    if scene:
        focal, source = scene["focal"], "cena"
    lens = S.Lens(data["size"], focal)
    lens.provisional = source != "informada"
    lens.cuts = S.find_cuts(data) if cuts is None else list(cuts)
    out, notes = {}, []
    n = int(data["n"])
    for f in [b[0] for b in surfaces] + [q[0] for p in points for q in p]:
        if not 0 <= int(f) < n:
            raise ValueError(f"O quadro {f} está fora do trecho (0 a {n-1})")
    face = S.solve_face(data, lens) if {"rosto", "maos", "corpo"} & set(areas) or world or points or surfaces else None
    if "rosto" in areas:
        if face:
            out["Rosto"] = face
        else:
            notes.append("Rosto não localizado")
    depth = S.Depth(world, lens, n, face) if world and "depth" in world else None
    if "camera" in areas:
        from areas_space import static_only
        background = static_only(data, world if dense is None else None, lens.cuts, notes)
        if dense:
            from areas_target import without
            background = without(background, dense[0], notes)
            background = steady_ground(background, dense, world, lens.cuts, notes)
        found = (scene or {}).get("fundo")
        right = focal_once(background, lens, depth, cache, log) if source == "imagem" else None
        if right:
            log(f"Lente corrigida pela prova: {lens.f:.0f} para {right:.0f} px")
            return solve(data, areas, scene=dict(focal=right, vez=1), **given)
        if found:
            from areas_back import camera as back_camera
            c = back_camera(found, lens, depth)
            background = dict(background, tracks=found["tracks"], cls=np.zeros(len(found["tracks"]), int))
        else:
            c = camera_once(background, lens, depth, cache, log, (scene or {}).get("camera"))
            found = second_look(c, background, dense, world, lens, source == "informada", cache, read, log)
            if found:
                return solve(data, areas, scene=dict(focal=found["focal"], vez=2, fundo=found), **given)
        better = S.hidden_focal(c, lens) if source != "informada" else None
        if better and (scene or {}).get("vez", 0) < 2:
            # A foto não disse a distância focal certa, mas o passeio da câmera disse: refaz tudo com ela.
            log(f"Lente corrigida pela cena: {lens.f:.0f} para {better:.0f} px")
            return solve(data, areas, scene=dict(focal=better, vez=(scene or {}).get("vez", 0) + 1,
                                                 camera=None if found else S.relens(c, better / lens.f, lens.cuts)), **given)
        if c and dense and "t" in c:
            from areas_target import still
            more = still(dense[0], lens, c, log)
            again = S.reinforce(background, lens, depth, c, more) if len(more) else None
            if again:
                c, background = again
        if c:
            out["Camera"] = c
            for take in c.get("tomadas", []):
                if take.get("ressalva"):
                    notes.append(f"Câmera {take['quadros']}: {take['ressalva']}")
        else:
            notes.append("Câmera: cenário visível insuficiente")
    if ground and len(ground) > 2 and hasattr(ground[2], "early") and "Camera" in out:    # o horizonte é lido enquanto os objetos são resolvidos
        ground[2].early.ask(np.searchsorted(lens.cuts, np.arange(n), "right"), np.asarray(out["Camera"].get("zoom", np.ones(n)), float) * lens.f)
    # Lente que aproxima: as poses saem de uma imagem sem zoom e depois voltam ao contrato.
    import areas_zoom as Z
    raw_rows = dense[0] if dense else ()
    seen, _seen_depth, zoom = data, depth, None
    if Z.moves(out.get("Camera")):
        zoom = np.asarray(out["Camera"]["zoom"], float)
        far, depth = Z.flat_depth(depth, out["Camera"], zoom, lens, background["tracks"][background["cls"] == 0])
        data, plain_depth = Z.flat_data(data, zoom, lens.c), depth
        depth = far
        if dense:
            dense = (Z.flat_rows(dense[0], zoom, lens.c), *dense[1:])
        if face:
            face = S.solve_face(data, lens) or face
            if "Rosto" in out:
                out["Rosto"] = face
    if "maos" in areas:
        hands = S.solve_hands(data, lens)
        if face and "faces_extra" not in data:
            S.link_hands(face, hands, lens, float(data["fps"]))
        if depth:
            S.hand_depth(hands, depth)
        for i, h in enumerate(hands):
            out[f"Mao_{i+1}"] = h
        if not hands:
            notes.append("Mãos não localizadas")
    for i, (f, *box) in enumerate(surfaces):
        near = float(np.median(face["t"][:, 2])) if face else None
        out[f"Superficie_{i+1}"] = S.solve_surface(data, lens, int(f), box, near)
    for i, anchors in enumerate(points):
        out[f"Ponto_{i+1}"] = S.solve_point(data, lens, anchors, face)
    if "corpo" in areas:
        body = S.solve_body(data, lens, depth, None if "faces_extra" in data else face)
        if body:
            out["Corpo"] = body
        else:
            notes.append("Corpo não localizado")
    if "faces_extra" in data:
        notes.append("Numeração por duração. Vínculos candidatos apenas nos intervalos indicados")
        for i, f in enumerate(data["faces_extra"], 2):
            if "rosto" in areas:
                other = S.solve_face(dict(data, face=f), lens)
                if other:
                    out[f"Rosto_{i}"] = other
        if "corpo" in areas:
            for i, (b, w, sc) in enumerate(zip(data["bodies_extra"], data["worlds_extra"], data["scores_extra"]), 2):
                other = S.solve_body(dict(data, body=b, body_world=w, body_score=sc), lens, depth)
                if other:
                    out[f"Corpo_{i}"] = other
    if depth and "Camera" in out:
        out["Cenario"] = S.solve_scene(background, lens, out["Camera"], depth)
    object_tracks = {}
    firmed = {}
    if dense:
        from areas_hand import NAMES as HANDS
        from areas_firm import firm
        from areas_target import solve_target
        faces = [a for k, a in out.items() if a["tipo"] == "rosto"] or [face] * bool(face)
        count, plan, done = {}, [], []
        for row in dense[0]:
            name = row["nome"]
            count[name] = count.get(name, 0) + 1
            plan.append((f"{name.replace(' ', '_').capitalize()}_{count[name]}", row))
        object_tracks = {key: raw.get("trilhas") for (key, _), raw in zip(plan, raw_rows)}
        for key, row in sorted(plan, key=lambda p: p[1]["nome"] in HANDS):      # a mão usa o objeto que ela segura
            out[key] = solve_target(row, lens, depth, faces, out.get("Camera"), done)
            check = firm(out[key], lens, row, log)      # antes das mãos: elas usam a distância do objeto que seguram
            if check:
                firmed[key] = check
            done.append((row, out[key]))
        if "Rosto" in out and "faces_extra" not in data:
            from areas_target import follow_head
            follow_head(out["Rosto"], [a for k, a in out.items() if a.get("origem_rotacao") and a["origem_rotacao"].count("rosto")])
        notes += dense[1]
    elif world and world["names"]:
        count = {}
        groups, extra = S.world_objects(data, world, lens)
        if extra:
            notes.append(f"{extra} itens menores ficaram de fora")
        for g in groups:
            name = g[0]["nome"]
            count[name] = count.get(name, 0) + 1
            obj = S.solve_object(data, lens, g, depth)
            obj["associacoes"] = [dict(quadro=int(a["f"]), metodo=a.get("associacao", "inicial")) for a in g]
            if any(a.get("associacao") == "ambigua" for a in g):
                notes.append(f"{name}: nova identidade por associação ambígua")
            out[f"{name.replace(' ', '_').capitalize()}_{count[name]}"] = obj
        empty = [x for x, _ in world["names"] if x not in count]
        if empty:
            notes.append("Não apareceu no trecho: " + ", ".join(empty))
    if zoom is not None:
        out = {k: Z.to_contract(a, zoom, lens.c) for k, a in out.items()}
        data, depth = seen, plain_depth
        if fine:
            notes.append("Distâncias extras não usadas: a lente muda de zoom")
            fine = None
    if world and world.get("compartilhar"):
        from areas_support import share
        share(out, lens.f, lens.cuts)
        from areas_polish import refine
        changes=refine(out,lens,background if "Camera" in out else None)
    from areas_space import space
    from areas_static import classify, anchor_camera, apply_fixed, calibrate
    result = classify(space(dict(vinculos=joint_links(out, data, lens.cuts), formato="mov-to-3d-areas/1", tamanho=data["size"].tolist(), fps=float(data["fps"]),
                primeiro_quadro=int(data["first"]), quadros=int(data["n"]), focal_px=lens.f,
                focal_origem=source, focal_provisoria=lens.provisional, escala="estimada", cortes=lens.cuts, avisos=notes, areas=out), data, depth), modes, object_tracks)
    if modes and any(k not in out or "fixo" not in out[k] for k in modes):
        raise ValueError("Escolha uma superfície, ponto ou objeto rastreado")
    if control is None and surfaces and "Camera" in out and anchor_camera(result,background):
        classify(space(result,data,depth),modes,object_tracks)
    distance_depth=S.Depth(fine,lens,n) if fine else depth
    def place():
        if auto and "Camera" in out:
            from areas_cycle import changing_targets
            changing_targets(result)
        apply_fixed(result)
        calibrate(result,distance_depth)
    place()
    if control is not None and "Camera" in out:
        from areas_cycle import cycle
        def accepted(camera):
            out["Camera"]=camera
            if depth:
                out["Cenario"]=S.solve_scene(background,lens,camera,depth)
            for area in out.values():
                area.pop("ajuste_cenario",None)
            classify(space(result,data,depth),modes,object_tracks)
            place()
        out["Camera"]=cycle(background,out["Camera"],lens,control,auto,accepted)
    if ground is not None:
        from areas_align import align
        pick, look, *plumb = ground
        result["mundo"]["alinhamento"] = align(result, data, depth if "Camera" in out else None,
                                              pick=pick, lookup=look, level_lookup=look, plane_lookup=look and (lambda frames: look(frames, True)), gravity=plumb[0] if plumb else None)
        from areas_static import refine_feet
        refine_feet(result)
    if world and world.get("compartilhar"):
        result["polimento"]={"correcoes":changes,"objetos":firmed}
    return result


def save(result, path):
    slim = {**result, "areas": {k: {a: b for a, b in v.items() if a not in ("obs", "X", "d")}
                                for k, v in result["areas"].items()}}
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(clean(slim), ensure_ascii=False, allow_nan=False, separators=(",", ":")))
    os.replace(tmp, path)


def summary(result):
    rows = []
    for name, a in result["areas"].items():
        e = [v for v in a.get("erro_px", []) if v is not None]
        if a["tipo"] == "cenario":
            rows.append(f"{name}: {len(a['pontos'])} pontos em 3D")
            continue
        rows.append(f"{name}{' (' + a['movimento'] + ')' if 'movimento' in a else ''}: {sum(s in ('medida', 'textura', 'marcada') for s in a['estado'])}/{sum(s != 'ausente' for s in a['estado'])} quadros medidos"
                    + (f", {k} só pela detecção" if (k := a['estado'].count('detectada')) else "")
                    + (f", giro estimado em {k}" if (k := sum(o in ("ligacao", "corpo") and s_ == "detectada" for o, s_ in zip(a.get("origem_rotacao", []), a["estado"]))) else "")
                    + (f", erro mediano {np.nanmedian(np.array(e, float)):.2f} px" if e else ""))
    for a in result["mundo"].get("alinhamento", []):
        rows.append(f"Chão, tomada {a['tomada'] + 1}: {a['estado']}" + (f". {a['aviso']}" if a["aviso"] else ""))
    return rows + result["avisos"]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video"); p.add_argument("saida")
    p.add_argument("--inicio", type=int, default=0); p.add_argument("--quadros", type=int, default=0)
    p.add_argument("--areas", nargs="*", default=["camera", "rosto", "maos"], choices=["camera", "rosto", "maos", "corpo", "profundidade"])
    p.add_argument("--pessoas", type=int, default=1, choices=range(1,7), help="máximo de trajetórias de rosto e corpo")
    p.add_argument("--automatico", action="store_true")
    p.add_argument("--nomes", nargs="*", default=[], help="o que identificar: pessoa arvore passaro... ou comuns")
    p.add_argument("--superficie", action="append", default=[], help="quadro:x,y,largura,altura em pixels; quadro 0 = início do trecho")
    p.add_argument("--ponto", action="append", default=[], help="quadro:x,y; mais marcas do mesmo ponto separadas por ;")
    p.add_argument("--qualidade", default="leve", choices=["leve", "padrao", "maxima"])
    p.add_argument("--mascaras"); p.add_argument("--focal", type=float); p.add_argument("--cache")
    p.add_argument("--alvo", action="append", type=json.loads, default=[],
                   help='JSON repetível, ex. {"id":"Corpo","lado":"esquerda","articulacao":"punho"} ou {"tipo":"objeto","quadro":0,"clique":[120,80]}')
    p.add_argument("--ciclo",choices=["nao","controle","auto"],default="nao",
                   help="Controle e auto separam as mesmas trilhas antes do cálculo. Só auto refina.")
    p.add_argument("--refinar-distancias",action="store_true",help="Mais amostras de profundidade para aparições curtas")
    p.add_argument("--movimento", action="append",default=[],help="ID=auto|fixo|movel, repetível")
    p.add_argument("--chao", default="auto", help="auto, nao ou o nome de uma superfície marcada, ex. Superficie_1")
    a = p.parse_args(argv)
    modes={}
    for item in a.movimento:
        name,_,mode=item.rpartition("=")
        if not name or mode not in ("auto","fixo","movel"):
            p.error("Use --movimento ID=auto|fixo|movel")
        modes[name]=mode
    from areas_sensor import read_once
    boxes = []
    for s in a.superficie:
        f, b = s.split(":")
        boxes.append([int(f), *map(float, b.split(","))])
    points = [[(int(m.split(":")[0]), *map(float, m.split(":")[1].split(","))) for m in s.split(";")] for s in a.ponto]
    t = time.time()
    def stage(number):
        if os.getenv("TRACK_STUDIO_PROGRESS") == "1":
            print(f"STUDIO_STAGE={number}", flush=True)
    stage(1)
    discover = a.automatico and not a.nomes
    data = read_once(a.video, a.inicio, a.quadros, a.qualidade, a.mascaras, a.cache, people=a.pessoas,
                     body=discover or "corpo" in a.areas, defer_keys=True, retain_keys=bool(a.automatico or a.nomes or {"camera","profundidade"} & set(a.areas)))
    control=None
    if a.ciclo!="nao":
        from areas_cycle import split
        data,control=split(data)
    stage(2)
    u = time.time()
    world = None
    import areas_solve
    cuts = areas_solve.find_cuts(data)
    deep = a.automatico or control is not None or "profundidade" in a.areas or bool(a.nomes)
    if "camera" in a.areas and not deep:
        # Giro e zoom não explicam o fundo? Então a câmera anda, e a profundidade é necessária.
        lens = areas_solve.Lens(data["size"], a.focal)
        lens.cuts = cuts
        c = areas_solve.solve_camera(data, lens)
        e = [v for v in c["erro_px"] if v is not None] if c else []
        deep = not e or np.median(e) > .6
    if deep:
        from areas_sensor import world_once, COMMON
        names = [x for y in a.nomes for x in (COMMON if y == "comuns" else [y])]
        if a.automatico and not names:
            names = ["can","cell phone","hand","head","person","bottle","cup","ball","book","laptop","box","bag","microphone","car","animal","toy","tool"]
        from areas_sensor import SAM_NAMES, plain
        from areas_target import look_at, PEOPLE
        # Quem se mexe não pode firmar a câmera: gente é procurada junto, sem virar área.
        asked = {SAM_NAMES.get(plain(x), x.strip()) for x in names}
        world = world_once(data, a.video, cuts, [*names, *(PEOPLE if names else ())], cache=a.cache, look_frames=look_at(int(data["n"]), cuts) if names else None)
        world["gente"] = [(x, d) for x, d in world["names"] if x in PEOPLE]
        world["names"] = [(x, d) for x, d in world["names"] if x in asked]
        if a.automatico and not a.nomes:
            world["compartilhar"] = True
            # Evitar rastrear ruído de uma única busca e duplicar braço/pessoa.
            def reliable(d):
                hits = {int(r[0]) for r in d["obj"] if r[2] >= .75}
                return len(hits) >= min(2,len(d["frames"]))
            found = [(x,d) for x,d in world["names"] if reliable(d)]
            if body_evidence(data):
                a.areas = list(dict.fromkeys([*a.areas,"corpo","rosto","maos"]))
                print("Automático: esqueleto com refinamento de partes e objetos independentes")
                world["names"] = [(x,d) for x,d in found if x!="person"]
            else:
                world["names"] = [(x,d) for x,d in found if x!="person" or not any(k in ("head","hand") for k,_ in found)]
    def look(frames=None, floor=False):
        """Consulta a imagem só quando a geometria já achou um plano. Com quadros, procura piso e mesa neles; floor: todo tipo de piso."""
        from areas_align import GROUND, LEVEL
        try:
            return world_once(data, a.video, cuts, ("floor", *LEVEL) if frames and not floor else GROUND, depth=False, cache=a.cache, looks=1, look_frames=frames)["names"]
        except (RuntimeError, ValueError, OSError) as e:    # sem o modelo de imagem o chão fica indefinido
            print(f"Chão não consultado na imagem: {e}")
            return []
    def plumb(result):
        from areas_gravity import up_by_shot
        try:
            return up_by_shot(result, a.video, plumb.early)
        except (RuntimeError, ValueError, OSError) as e:    # sem o modelo o chão segue como antes
            print(f"Horizonte não medido na imagem: {e}")
    from areas_gravity import Early
    plumb.early = Early(a.video, data["first"])
    ground = None if a.chao == "nao" else (None if a.chao == "auto" else a.chao, look if world else None, plumb)
    fine = world_once(data,a.video,cuts,cache=a.cache,depth_samples=32) if a.refinar_distancias and deep else None
    dense = None
    if world and world["names"]:
        from areas_target import prepare
        dense = prepare(a.video, int(data["first"]), int(data["n"]), world["names"], a.cache or Path.home() / "Library/Caches/MOVto3D", cuts, people=world["gente"],
                        body=(data["body"], data["body_world"], data["body_score"]) if "corpo" in a.areas else None,
                        way=(data["tracks"], data["cls"], data["size"]), alone=a.pessoas == 1)
        if dense[3] is not None:        # o corpo sem as leituras de outra pessoa
            data["body"], data["body_world"], data["body_score"] = (x.astype(np.float32) for x in dense[3])
    def read():
        from areas_sensor import load_frames
        return load_frames(a.video, int(data["first"]), int(data["n"]), 1280)[:2]
    stage(3)
    result = solve(data, a.areas, a.focal, boxes, points, world, ground=ground, modes=modes, fine=fine, control=control, cuts=cuts, auto=a.ciclo=="auto", cache=a.cache or Path.home() / "Library/Caches/MOVto3D", dense=dense, read=read)
    stage(4)
    if discover and "Corpo" in result["areas"]:
        from areas_mesh import capture_body
        try:
            capture_body(result,a.video,a.saida,a.cache or Path.home() / "Library/Caches/MOVto3D", data, world.get("gente") if world else None)
        except Exception as e:
            result["avisos"].append(f"Malha 3D indisponível: {e}")
            print(result["avisos"][-1])
    if discover and "Camera" in result["areas"]:
        from areas_polish import partial_depth
        partial_depth(result)
    if a.alvo:
        from areas_targets import select_targets
        result["alvos"] = select_targets(result, a.alvo, data["tracks"], data["cls"])
        if a.ciclo=="auto" and "Camera" in result["areas"]:
            from areas_cycle import target_states
            target_states(result,result["alvos"])
    from areas_align import camera_distance
    camera_distance(result)
    save(result, a.saida)
    print("\n".join(summary(result)))
    print(f"Leitura {u-t:.1f} s, solução {time.time()-u:.1f} s")


if __name__ == "__main__":
    # Deixa subprocess.run recolher o leitor de profundidade e fechar temporários.
    import signal, sys
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(130))
    main()
