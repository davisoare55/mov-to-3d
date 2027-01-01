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

import areas_host

sys.path.insert(0, str(Path(__file__).parent))
from areas_people import joint_links
from areas_options import PROFILES, Options, file_lens, focal_pixels, image_lens, labels


def body_evidence(data):
    visible = (data["body_score"] > .5) & np.isfinite(data["body"]).all(axis=2)
    # Um rosto ou uma mão isolada não comprovam a presença de um tronco.
    trunk = visible[:, [11,12,23,24]].sum(axis=1) >= 2
    return np.count_nonzero(trunk & (visible.sum(axis=1)>=6)) >= max(3, int(np.ceil(.4*len(visible))))


def body_unseen(data, found):
    """O esqueleto apareceu, mas a busca na imagem procurou gente e nunca viu quem ele diz ver.

    O leitor de esqueleto sempre devolve um corpo inteiro, mesmo diante de um notebook ou de um braço.
    Vale como prova a cabeça vista sobre o rosto do esqueleto, ou o tronco dentro de uma pessoa que
    não seja só braço, mão ou pé. Sem busca por gente não há o que contestar.
    """
    found = dict(found or ())
    if not {"person", "head"} <= set(found):
        return False

    def masks(name, f):
        d = found.get(name)
        if d is None or f not in d["frames"]:
            return []
        h, w = map(int, d["shape"])
        at = list(d["frames"]).index(f)
        return [np.unpackbits(m)[:h*w].reshape(h, w) > 0 for r, m in zip(d["obj"], d["obj_masks"]) if int(r[0]) == at and r[2] >= .5]
    # Reject an intermittent skeleton between detector frames only when all
    # head detections belong to an animal and there is no detected person.
    frames = set(map(int, found["person"]["frames"]))
    if len(frames) >= 2 and not len(found["person"]["obj"]) and all(
        masks("head", f) and all(any(
            a.shape == h.shape and (h & a).sum() >= .8 * h.sum()
            for name in ("dog", "cat", "bird", "horse", "camel", "goat")
            for a in masks(name, f)) for h in masks("head", f)) for f in frames
    ):
        return True
    size, looked = np.asarray(data["size"], float), 0
    for f in map(int, found["person"]["frames"]):
        near = slice(max(0, f-3), f+4)          # o esqueleto pisca: vale o melhor quadro em volta da busca
        ok = (data["body_score"][near] > .5) & np.isfinite(data["body"][near]).all(2)
        i = int(ok.sum(1).argmax())
        ok, p = ok[i], np.nan_to_num(data["body"][near][i]) / size
        ok &= ((p >= 0) & (p < 1)).all(1)
        if ok.sum() < 5:
            continue
        looked += 1
        inside = lambda m, js: sum(bool(ok[j] and m[int(p[j, 1]*m.shape[0]), int(p[j, 0]*m.shape[1])]) for j in js)
        # An animal's head cannot corroborate a human skeleton. Keep independent
        # human heads and the separate torso test below, including riders.
        animals = [mask for name in ("dog", "cat", "bird", "horse", "camel", "goat")
                   for mask in masks(name, f)]
        for head in masks("head", f):
            if inside(head, range(11)) >= 3 and not any(
                a.shape == head.shape and (a & head).sum() >= .8 * head.sum() for a in animals
            ):
                return False
        limbs = [m for x in ("arm", "hand", "foot") for m in masks(x, f)]
        for m in masks("person", f):
            rest = m & ~np.any(limbs, axis=0) if limbs else m
            if rest.sum() >= .3*m.sum() and inside(rest, (11, 12, 23, 24)) >= 2:
                return False
    return looked > 0


def hand_only_pose(body, areas):
    """Reject a pose clustered on a foreground hand without independent body support."""
    hands = [a for a in areas.values() if a.get("tipo") == "mao"]
    if not hands or "visivel" not in body:
        return False
    p = np.asarray(body["pontos2d"], float)
    vis = np.asarray(body["visivel"], bool)
    measured = np.isin(body["estado"], ["medida", "detectada"]) & (vis.sum(1) >= 5)
    if measured.sum() < 3:
        return False
    # Keep genuine limb chains and faces, even during temporary occlusions.
    limbs = vis[:, [13,14,25,26]].sum(1)
    if (measured & (limbs >= 2)).any():
        return False
    for area in areas.values():
        if area.get("tipo") == "rosto" and np.any(measured & np.isin(area["estado"], ["medida","detectada"])):
            return False
    shoulders = p[:, 11:13]
    width = np.linalg.norm(shoulders[:, 0]-shoulders[:, 1], axis=1)
    overlap = np.zeros(len(p), bool)
    for hand in hands:
        h = np.asarray(hand["pontos2d"], float)
        start = hand.get("inicio", 0)
        region = slice(start, start+len(h))
        span = np.ptp(h, axis=1).max(1)
        distance = np.linalg.norm(shoulders[region].mean(1)-h.mean(1), axis=1)
        overlap[region] |= (np.isin(hand["estado"], ["medida","detectada"]) &
                            (span > 0) & (span >= .7*width[region]) & (distance <= 1.5*span))
    return np.count_nonzero(overlap & measured) >= .6*measured.sum()


def partial_sheet(mask, size, focal, z, center):
    """Camera-space relief constrained to foreground pixels, no hidden back surface."""
    import cv2
    if not np.isfinite(z) or z <= 0 or focal <= 0:
        return None
    image = np.asarray(mask, np.uint8)
    x,y,w,h = cv2.boundingRect(image)
    if min(w,h)<6:
        return None
    crop = image[y:y+h,x:x+w]
    step = max(1, int(np.ceil(max(w,h)/32)))
    ny,nx = max(3,h//step), max(3,w//step)
    coverage = cv2.resize(crop.astype(np.float32),(nx,ny),interpolation=cv2.INTER_AREA)
    valid = coverage > .82
    # Only complete foreground cells, never join separate fingers across an occluder.
    yy,xx = np.where(valid[:-1,:-1]&valid[1:,:-1]&valid[:-1,1:]&valid[1:,1:])
    if len(xx)<3:
        return None
    quads = (yy*nx+xx)[:,None]+[0,1,nx+1,nx]
    ids, indices = np.unique(quads.ravel(),return_inverse=True)
    v,u = np.divmod(ids,nx)
    uv = np.column_stack((x+(u+.5)*w/nx,y+(v+.5)*h/ny))*np.asarray(size)/image.shape[::-1]
    dist = cv2.distanceTransform(np.pad(valid.astype(np.uint8),1),cv2.DIST_L2,3)[1:-1,1:-1]
    depth = z*(1-.06*dist[v,u]/max(1.,float(dist.max())))
    xyz = np.column_stack(((uv-center)*depth[:,None]/focal,depth))
    return dict(vertices=xyz.round(7).tolist(),faces=indices.reshape(-1,4).tolist())


def partial_parts(result, pairs):
    hands = []
    pairs = sorted(pairs, key=lambda pair: pair[1].get("nome") == "arm")
    for key,raw in pairs:
        area = result["areas"][key]
        if raw.get("nome") not in ("arm","hand","foot","left hand","right hand") or "m" not in raw:
            continue
        if "centro" not in area:
            continue
        frames = []
        for i,(m,c,state) in enumerate(zip(raw["m"],area["centro"],area["estado"])):
            sheet = None
            if state in ("medida","detectada","textura","recuperada") and c is not None and c[2] is not None:
                z = c[2]
                if raw["nome"] == "arm":
                    for hand, masks in hands:
                        if i >= len(hand["malha_parcial"]) or not hand["malha_parcial"][i]:
                            continue
                        palm = np.asarray(masks[i], bool)
                        if palm.shape != m.shape or not palm.any():
                            continue
                        if np.count_nonzero(m & palm) > .55*np.count_nonzero(palm):
                            m = m & ~palm
                            z = hand["centro"][i][2]
                sheet = partial_sheet(m,result["tamanho"],result["focal_px"],z,
                                      np.asarray(result["tamanho"])*.5)
            if sheet and "hand" in raw["nome"]:
                from areas_oblique import contours
                sheet["visivel_2d"] = contours(m.astype(np.uint8), epsilon=1.)
            frames.append(sheet)
        if any(frames):
            area["malha_parcial"] = frames
            area["superficie_estimada"] = True
            if "hand" in raw["nome"]:
                hands.append((area,raw["m"]))


def partial_scales(data):
    """Preview-only depth links. Never replace sensor observations or their quality flags."""
    parts = data["areas"]
    shots = (data.get("mundo") or {}).get("tomada") or []
    def factor(a,i):
        if not 0 <= i < len(shots): return 1.
        shot = shots[i]
        return next((r["fator"] for r in a.get("ajuste_cenario",[]) if r["tomada"]==shot and r["aplicado"]),1.)
    hands = [a for a in parts.values() if a.get("nome") in ("hand","left hand","right hand") and a.get("malha_parcial")]
    for a in parts.values():
        if a.get("tipo")!="mao" and a.get("nome")!="arm":
            continue
        scales=[]
        for j,state in enumerate(a.get("estado") or []):
            i=j+(a.get("inicio") or 0)
            scales.append(1.)
            if state not in ("detectada","medida","textura","recuperada") or (j<len(a.get("ajustada") or []) and a["ajustada"][j]):
                continue
            arm=a.get("nome")=="arm"
            surface=(a.get("malha_parcial") or [])[j] if arm and a.get("malha_parcial") else None
            if arm and not surface:
                continue
            if not arm and j >= len(a.get("pontos3d") or []): continue
            points=np.asarray(surface["vertices"] if arm else a["pontos3d"][j],float)
            if points.ndim!=2 or points.shape[1]!=3 or not len(points) or not np.isfinite(points).all() or points[:,2].min()<=0:
                continue
            xy=points[:,:2]/points[:,2:]
            links=[]
            for hand in hands:
                if not 0 <= i < len(hand["malha_parcial"]): continue
                sample=hand["malha_parcial"][i]
                if not sample:
                    continue
                v=np.asarray(sample["vertices"])
                uv=v[:,:2]/v[:,2:]
                lo,hi=uv.min(0),uv.max(0)
                pad=.18*(hi-lo)
                if np.count_nonzero(((xy>=lo-pad)&(xy<=hi+pad)).all(1)) < (2 if arm else 10):
                    continue
                z=np.median(points[:,2])
                if arm and abs(np.max(points[:,2])/np.max(v[:,2])-1)>.04:
                    continue
                links.append(float(np.median(v[:,2])*factor(hand,i)/(z*factor(a,i))))
            if len(links)==1 and .25<links[0]<4:
                scales[-1]=links[0]
        if any(s!=1 for s in scales):
            a["escala_previa"]=scales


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
                 *(background[k] for k in ("tracks", "cls", "size")), *parts, *([background["zoom_digital"]] if "zoom_digital" in background else []),
                 *([start["R"], start["t"], start["zoom"]] if start else []))


def focal_once(background, lens, depth, cache, log=print, known=None):
    import areas_solve as S
    from areas_sensor import load_part, save_part
    if cache is None or getattr(depth, "E", None) is None:
        return S.proven_focal(background, lens, depth, log=log, known=known)
    key = camera_key(background, lens, depth) + (f"-{known:.0f}" if known else "")
    path = Path(cache) / f"focal-{key}.npz"
    saved = load_part(path) if path.is_file() else None
    if saved and "focal" in saved:
        value = saved["focal"]
        if value.shape == () and value.dtype.kind == "f" and (value == 0 or .3 * lens.f < value < 3.4 * lens.f):
            log("Prova da lente reaproveitada")
            return float(value) or None
    result = S.proven_focal(background, lens, depth, log=log, known=known)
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
    from areas_target import movers, without, exclude_arms
    people = [d for _, d in (world or {}).get("gente") or ()]
    background = exclude_arms(movers(background, people, cuts, notes))
    links = dense[2] if len(dense) > 2 else []
    if not len(links):
        return background
    linked = without(dict(background, tracks=links, cls=np.zeros(len(links), int)), dense[0], notes)
    links = exclude_arms(movers(linked, people, cuts, notes))["tracks"]
    return merge(background, links[np.isfinite(links[..., 0]).any(1)])


def second_look(camera, background, dense, world, lens, known, cache, read, log=print, kit=None):
    """Quando a câmera comum não fecha o trecho, relê o fundo de outro jeito. Só vale se fechar mais quadros."""
    held = lambda states: sum(x == "medida" for x in states)
    n = int(background["n"])
    if not (read and world and world.get("gente") and "depth_K" in world) or camera and held(camera["estado"]) >= .95 * n:
        return None
    from areas_back import camera as back_camera, rescue
    links = dense[2] if dense and len(dense)>2 else ()
    if len(links):
        from areas_target import without, exclude_arms
        linked=without(dict(background,tracks=links,cls=np.zeros(len(links),int)),dense[0],[])
        links=exclude_arms(linked)["tracks"]
    found = rescue(read, background, links, world, lens, known, cache, log, kit=kit)
    if not found:
        return None
    new = back_camera(found, lens, None)
    before = held(camera["estado"]) if camera else 0
    log(f"Câmera: {before} quadros medidos na leitura comum, {held(new['estado'])} no fundo difícil")
    return found if held(new["estado"]) > before + .02 * n and new["tomadas"][0]["apoio"] >= .6 else None


def solve(data, areas=("camera", "rosto", "maos"), focal=None, surfaces=(), points=(), world=None, log=print, cache=None, ground=None, modes=None, fine=None, control=None, auto=False, cuts=None, dense=None, scene=None, read=None, options=Options(), reference=(), preliminary=None):
    import areas_solve as S
    given = dict(focal=focal, surfaces=surfaces, points=points, world=world, log=log, cache=cache, ground=ground, modes=modes,
                 fine=fine, control=control, auto=auto, cuts=cuts, dense=dense, read=read, options=options, reference=reference)
    source = "informada" if focal else "padrão"
    if not focal and world and "depth_K" in world:
        focal = image_lens(world, data["size"])
        if focal:
            source = "imagem"
    if scene and source != "informada":
        focal, source = scene["focal"], "cena"
    lens = S.Lens(data["size"], focal)
    lens.provisional = source != "informada"
    lens.cuts = S.find_cuts(data) if cuts is None else list(cuts)
    out, notes = {}, []
    n = int(data["n"])
    for f in [b[0] for b in surfaces] + [q[0] for p in points for q in p]:
        if not 0 <= int(f) < n:
            raise ValueError(f"O quadro {f} está fora do trecho (0 a {n-1})")
    face = S.solve_face(data, lens, recovery=options.recovery) if {"rosto", "maos", "corpo"} & set(areas) or world or points or surfaces else None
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
        found, firm = (scene or {}).get("fundo"), None
        right = focal_once(background, lens, depth, cache, log, data.get("lente_arquivo")) if source == "imagem" else None
        if right:
            log(f"Lente corrigida pela prova: {lens.f:.0f} para {right:.0f} px")
            return solve(data, areas, scene=dict(focal=right, vez=1), **given)
        if found:
            from areas_back import camera as back_camera
            c = back_camera(found, lens, depth)
            background = dict(background, tracks=found["tracks"], cls=np.zeros(len(found["tracks"]), int))
            background.pop("indice_original", None)
        else:
            if (preliminary is not None and scene is None and depth is None and background is data
                    and preliminary[0]==lens.f and preliminary[1]==tuple(lens.cuts)
                    and S.camera_background(data,lens,None) is data):
                c = preliminary[2]
                log("Câmera simples: ajuste inicial reaproveitado")
            else:
                c = camera_once(background, lens, depth, cache, log, (scene or {}).get("camera"))
            from areas_anchor import anchor
            kit = {}
            firm = anchor(c, background, dense, world, lens, depth, read, kit, cache, log)
            if firm:
                c, background = firm
            else:
                found = second_look(c, background, dense, world, lens, source == "informada", cache, read, log, kit)
            if "crowd" in kit:
                from areas_seat import pack
                world["recorte"] = pack(kit["crowd"])
            kit.clear()
            if found:
                return solve(data, areas, scene=dict(focal=found["focal"], vez=2, fundo=found), **given)
        better = S.hidden_focal(c, lens) if source != "informada" else None
        if better and (scene or {}).get("vez", 0) < 2:
            # A foto não disse a distância focal certa, mas o passeio da câmera disse: refaz tudo com ela.
            log(f"Lente corrigida pela cena: {lens.f:.0f} para {better:.0f} px")
            return solve(data, areas, scene=dict(focal=better, vez=(scene or {}).get("vez", 0) + 1,
                                                 camera=None if found or firm else S.relens(c, better / lens.f, lens.cuts)), **given)
        if c and dense and "t" in c:
            from areas_target import still
            more = still(dense[0], lens, c, log)
            again = S.reinforce(background, lens, depth, c, more) if len(more) and not firm else None
            if again:
                c, background = again
        if c:
            from areas_joint_view import when_supported
            c = when_supported(c,background,lens,options,world,auto,log)
            if auto and sys.platform == "darwin" and getattr(read,"marker_source",None):
                from areas_markers import refine as check_plates
                c=check_plates(c,background,lens,options,read.marker_source,log)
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
            face = S.solve_face(data, lens, recovery=options.recovery) or face
            if "Rosto" in out:
                out["Rosto"] = face
    if "maos" in areas:
        hands = S.solve_hands(data, lens, recovery=options.recovery)
        if face and "faces_extra" not in data:
            S.link_hands(face, hands, lens, float(data["fps"]))
        if depth:
            S.hand_depth(hands, depth)
        for i, h in enumerate(hands):
            out[f"Mao_{i+1}"] = h
        if not hands:
            notes.append("Mãos não localizadas")
    manual = None
    if read and options.recovery != "off" and (surfaces or points):
        from areas_manual_recovery import ManualRecovery
        frames, scale = read()
        if len(frames) != n:
            raise ValueError("A leitura das marcas não corresponde ao trecho")
        manual = ManualRecovery(frames, scale, lens.cuts)

    for i, (f, *box) in enumerate(surfaces):
        f = int(f)
        near = float(np.median(face["t"][:, 2])) if face else None
        proof = manual.surface(f, box) if manual is not None else None
        if proof is not None and zoom is not None:
            proof.tracks = Z.flat(proof.tracks, zoom[None,:,None], lens.c)
            box = [*Z.flat(box[:2],zoom[f],lens.c), *list(np.asarray(box[2:])/zoom[f])]
        out[f"Superficie_{i+1}"] = S.solve_surface(data, lens, f, box, near, evidence=proof)
    for i, anchors in enumerate(points):
        proof = manual.point(anchors) if manual is not None else None
        if proof is not None and zoom is not None:
            proof.position = Z.flat(proof.position, zoom[:,None], lens.c)
        out[f"Ponto_{i+1}"] = S.solve_point(data, lens, anchors, face, evidence=proof)
    if "corpo" in areas:
        body = S.solve_body(data, lens, depth, None if "faces_extra" in data else face, recovery=options.recovery)
        if body and hand_only_pose(body, out):
            notes.append("Mão em primeiro plano sem confirmação do corpo")
        elif body:
            out["Corpo"] = body
        else:
            notes.append("Corpo não localizado")
    if "faces_extra" in data:
        notes.append("Numeração por duração. Vínculos candidatos apenas nos intervalos indicados")
        for i, f in enumerate(data["faces_extra"], 2):
            if "rosto" in areas:
                other = S.solve_face(dict(data, face=f), lens, recovery=options.recovery)
                if other:
                    out[f"Rosto_{i}"] = other
        if "corpo" in areas:
            for i, (b, w, sc) in enumerate(zip(data["bodies_extra"], data["worlds_extra"], data["scores_extra"]), 2):
                other = S.solve_body(dict(data, body=b, body_world=w, body_score=sc), lens, depth, recovery=options.recovery)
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
        from areas_static import static_target
        originals = dict(zip((key for key,_ in plan), raw_rows))
        object_tracks = {key: raw.get("trilhas") for (key, _), raw in zip(plan, raw_rows)}
        for key, row in sorted(plan, key=lambda p: p[1]["nome"] in HANDS):      # a mão usa o objeto que ela segura
            fixed = None
            from areas_interaction import mixed, CORD, PAGE, ROD
            if (options.solids and row["nome"] not in options.flexible and (modes or {}).get(key,"auto")=="auto"
                    and not mixed(row) and row["nome"] not in CORD | PAGE | ROD):
                fixed = static_target(originals[key], row, out.get("Camera"), lens)
            out[key] = fixed or solve_target(row, lens, depth, faces, out.get("Camera"), done,
                                    solids=options.solids, deformable=options.deformable,
                                    force_deformable=row["nome"] in options.flexible, recovery=options.recovery)
            if "recuperacao" in row:
                out[key]["recuperacao"] = row["recuperacao"]
            if row["nome"] in PAGE | {"book"} and "m" in originals[key]:
                from areas_interaction import planar_sections
                out[key]["planos_observados"]=planar_sections(originals[key]["m"],originals[key]["escala"],lens.cuts)
            if "fases" in row:
                out[key]["fases_movimento"]=row["fases"]
            check = None if fixed or out[key].get("eixo_estimado") else firm(out[key], lens, row, log)      # antes das mãos: elas usam a distância do objeto que seguram
            if check:
                firmed[key] = check
            if options.solids and not fixed and options.recovery != "off" and row["nome"] not in HANDS | CORD | PAGE | {"person","head","face"}:
                from areas_interaction import protect_occlusion
                protect_occlusion(out[key],row,[r["m"] for name,r in originals.items() if name!=key and "m" in r],lens,float(data["fps"]))
                from areas_continuity import stabilize_rigid, fit_visible_axis
                stabilize_rigid(out[key],row,lens)
                fit_visible_axis(out[key],row,lens)
            done.append((row, out[key]))
        if "Rosto" in out and "faces_extra" not in data:
            from areas_target import follow_head
            follow_head(out["Rosto"], [a for k, a in out.items() if a.get("origem_rotacao") and a["origem_rotacao"].count("rosto")], recovery=options.recovery)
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
    if options.recovery != "off":
        from areas_continuity import ease_anatomy
        for area in out.values():
            ease_anatomy(area, lens.cuts, lens.f)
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
        if "Camera" in out and (auto or options.recovery != "off"):
            from areas_cycle import changing_targets
            if auto:
                changing_targets(result)
            else:
                selected = {k: a for k, a in out.items() if k in ("Camera", "Cenario") or
                            (a.get("movimento") == "rigido" and (a.get("recuperacao") or {}).get("ligadas"))}
                changing_targets(dict(result, areas=selected))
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
    if options.maps and ("Camera" in out or reference):
        from areas_maps import combine, landmarks
        views = landmarks(result, data, depth, raw_rows)
        combine(result, views, reference)
    if manual is not None:
        from areas_continuity import bridge_marks
        planes = [(key,a) for key,a in out.items() if a.get("tipo")=="superficie"]
        for _,area in planes:
            bridge_marks(result, area)
        for area in out.values():
            if area.get("tipo")=="ponto":
                bridge_marks(result, area, planes=planes if options.share else ())
    if dense and options.recovery != "off" and options.share and options.solids:
        from areas_continuity import bridge_ball
        for (key, _), raw in zip(plan, raw_rows):
            if out[key].get("forma_rigida") == "esfera":
                bridge_ball(result, out[key], raw)
    if dense and options.solids:
        from areas_static import local_anchors
        for (key, _), raw in zip(plan, raw_rows):
            area = out[key]
            if (area.get("modelo_cenario") or raw["nome"] in options.flexible
                    or (modes or {}).get(key,"auto") != "auto"
                    or any(x.get("estado")=="fixo" for x in area.get("fixo",[]) )):
                continue
            anchors = local_anchors(raw, out.get("Camera"), lens)
            if anchors:
                area["ancoras_locais"] = anchors
        partial_parts(result, ((key,raw) for (key,_),raw in zip(plan,raw_rows)))
        if sys.platform == "darwin" and auto and options.recovery != "off":
            grouped = {k:r for (k,_),r in zip(plan,raw_rows)
                       if r.get("classificacao_conjunta") and (modes or {}).get(k,"auto") == "auto"}
            if grouped:
                from areas_outline3d import BAD, depth_keys
                try:
                    keys = depth_keys(result, distance_depth, grouped)
                    for name in grouped:
                        out[name]["classificacao_conjunta"] = True
                        if name in keys:
                            out[name]["medidas_profundidade"] = keys[name]
                except BAD as exc:
                    notes.append("Profundidade dos recortes indisponível · "+type(exc).__name__)
    return result


def save(result, path, *, solids=True, cache=None, video=None):
    from areas_place import bake_solids
    from areas_quality import audit
    slim = {**result, "areas": {k: {a: b for a, b in v.items() if a not in ("obs", "X", "d")}
                                for k, v in result["areas"].items()}}
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    payload = bake_solids(clean(slim), enabled=solids)
    if solids and cache:
        import areas_profiles
        areas_profiles.attach(payload,cache)
        if video:
            import areas_perspective, cv2
            try:
                areas_perspective.refine(payload,cache,video)
                import areas_oblique
                areas_oblique.apply(payload,cache)
            except (ValueError, KeyError, IndexError, OSError, cv2.error) as exc:
                payload.setdefault("avisos", []).append("Linhas indisponíveis · "+type(exc).__name__)
    if solids:
        from areas_static import ease_anchor_edges
        ease_anchor_edges(payload)
        if cache and payload.get("opcoes",{}).get("recuperacao") != "off":
            from areas_static import recover_entry, refine_anchor_views
            recover_entry(payload,cache)
            refine_anchor_views(payload,cache)
    if cache:
        from areas_unite import off_feet
        off_feet(payload, cache)
    if solids and cache and video:
        import areas_grip
        hand_jobs=areas_grip.together(payload,cache,video)
    if any(a.get("malha_parcial") for a in payload["areas"].values()):
        partial_scales(payload)
        from areas_skin import attach
        from areas_sensor import MODELS
        attach(payload, MODELS / "sam3d-body-6bit" / "model.safetensors")
        import areas_handstable
        areas_handstable.stabilize(payload)
    if solids and payload.get("mundo"):
        from areas_recheck import retain
        from areas_recheck import refine_resting_cans
        refine_resting_cans(payload,cache)
        from areas_rest import refine_resting_solids
        refine_resting_solids(payload,cache)
        if cache:
            from areas_still import refine_still
            from areas_held import refine_held
            mesh = path.with_suffix(".mhr.npz")
            for step in (refine_still, refine_held):
                try:
                    step(payload, cache, mesh)
                except (ValueError, IndexError, KeyError, TypeError, OSError, np.linalg.LinAlgError) as exc:
                    payload.setdefault("avisos", []).append("Objeto no lugar indisponível · "+type(exc).__name__)
        retain(payload)
        if video and cache and payload.get("opcoes",{}).get("recuperacao") != "off":
            import areas_support_flow
            try:
                areas_support_flow.refine_support(payload, video)
            except (ValueError, IndexError, KeyError, TypeError, OSError, np.linalg.LinAlgError, areas_support_flow.cv.error) as exc:
                payload.setdefault("avisos", []).append("Apoio local indisponível · "+type(exc).__name__)
    if payload.get("opcoes",{}).get("recuperacao") != "off":
        from areas_interaction import reconnect_scene
        reconnect_scene(payload)
        if solids and cache:
            from areas_continuity import refine_memory
            refine_memory(payload,cache)
    if solids and cache and video and sys.platform == "darwin" and payload.get("opcoes", {}).get("recuperacao") != "off":
        from areas_cuboid import refine
        refine(payload, cache, video)
        if any(a.get("classificacao_conjunta") for a in payload["areas"].values()):
            from areas_outline3d import apply as fit_shared_shape
            improved = fit_shared_shape(payload, cache, video)
            if improved:
                payload["formas_por_contorno"] = improved
        from areas_tabletop import apply as scale_on_surface
        scale_on_surface(payload)
    if cache and sys.platform == "darwin" and payload.get("opcoes",{}).get("automatico"):
        if solids:
            from areas_hidden import apply as continue_hidden
            hidden=continue_hidden(payload)
            if hidden:
                payload["previsao_3d"]=hidden
        if video:
            import areas_organic_flow
            try:
                areas_organic_flow.apply(payload,cache,video)
            except areas_organic_flow.ERRORS as exc:
                payload.setdefault("avisos", []).append("Fluxo orgânico adicional indisponível · "+type(exc).__name__)
        import areas_visible
        try:
            detail = areas_visible.preserve(payload, cache)
            if detail and (detail["incorporadas"] or detail["quadros_oclusao"] or detail["limite"]):
                payload["cobertura_2d"] = detail
        except (ValueError, IndexError, KeyError, TypeError, OSError, OverflowError, areas_visible.cv2.error) as exc:
            payload.setdefault("avisos", []).append("Cobertura adicional indisponível · "+type(exc).__name__)
    if solids and sys.platform == "darwin" and payload.get("opcoes",{}).get("recuperacao") != "off":
        from areas_continuity import stabilize_rods, recover_supported_rods
        stabilize_rods(payload)
        recover_supported_rods(payload,cache)
        if cache and video and payload.get("opcoes",{}).get("apoios",True):
            areas_grip.finish_rods(payload,hand_jobs)
    if sys.platform == "darwin" and video and payload.get("opcoes"):
        from areas_panels import attach as attach_panels
        attach_panels(payload,video,cache)
    for area in payload["areas"].values():
        if "estado" in area and area.get("tipo") not in (None, "cenario"):
            area["validacao"] = audit(area)
    tmp.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
    os.replace(tmp, path)
    return payload


def confirm_round(items, explicit, n, cuts, detect):
    """Retry sparse round proposals once. Preserve the original two-hit rule."""
    if n < 6 or any(0 < c < n for c in cuts):
        return items
    names = []
    for name, d in items:
        if name in ("ball", "can") and name not in explicit and 2 <= len(d["frames"]) <= 5:
            if len({int(r[0]) for r in d["obj"] if r[2] >= .75}) == 1:
                names.append(name)
    if not names:
        return items
    count = min(n, max(5, 2 * max(len(d["frames"]) for name, d in items if name in names) - 1))
    frames = [round(i * (n - 1) / (count-1)) for i in range(count)]
    try:
        extra = dict(detect(names, frames))
    except (RuntimeError, OSError, ValueError) as exc:
        print("Revisão de formas redondas indisponível:", type(exc).__name__)
        return items
    return [(name, extra.get(name, d) if name in names else d) for name, d in items]


def summary(result):
    rows = []
    for name, a in result["areas"].items():
        if a["tipo"] == "cenario":
            rows.append(f"{name}: {len(a['pontos'])} pontos em 3D")
            continue
        from areas_quality import audit
        q = a.get("validacao") or audit(a)
        e = q["residuos"]["medidos"]
        pieces = [f"{q['medidos']} medidos em {q['total']} quadros"]
        if e["amostras"]:
            pieces.append(f"erro mediano das medidas {e['mediana_px']:.2f} px (n={e['amostras']})")
        for field, label in (("deteccoes", "só detecção"), ("retomados", "retomados"), ("reobservados", "reaparecimentos sem identidade confirmada"),
                             ("estimados", "estimados"), ("ausentes", "ausentes"), ("incertos", "incertos")):
            if q.get(field):
                pieces.append(f"{q[field]} {label}")
        if q.get("apoio_mao"):
            pieces.append(f"{q['apoio_mao']} das estimativas apoiadas na mão")
        if q["fora_da_tela"]:
            pieces.append(f"{q['fora_da_tela']} das estimativas fora do quadro")
        if a.get("movimento") == "organico":
            pieces.append("profundidade estimada")
        rows.append(f"{name}: " + ", ".join(pieces))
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
    p.add_argument("--mascaras"); p.add_argument("--cache")
    lens = p.add_mutually_exclusive_group()
    lens.add_argument("--focal", type=float)
    lens.add_argument("--focal-mm", type=float, help="Equivalente em sensor de 36 mm no lado maior")
    p.add_argument("--perfil", choices=tuple(PROFILES), default="auto")
    p.add_argument("--recuperacao", choices=["auto", "dense", "off"], default="auto")
    p.add_argument("--flexivel", action="append", default=[])
    p.add_argument("--sem-solidos", action="store_true")
    p.add_argument("--sem-deformaveis", action="store_true")
    p.add_argument("--sem-apoios", action="store_true")
    maps = p.add_mutually_exclusive_group()
    maps.add_argument("--sem-mapas", action="store_true")
    maps.add_argument("--referencia", help="JSON de um tracking de outra câmera")
    p.add_argument("--alvo", action="append", type=json.loads, default=[],
                   help='JSON repetível, ex. {"id":"Corpo","lado":"esquerda","articulacao":"punho"} ou {"tipo":"objeto","quadro":0,"clique":[120,80]}')
    p.add_argument("--ciclo",choices=["nao","controle","auto"],default="nao",
                   help="Controle e auto separam as mesmas trilhas antes do cálculo. Só auto refina.")
    p.add_argument("--refinar-distancias",action="store_true",help="Mais amostras de profundidade para aparições curtas")
    p.add_argument("--movimento", action="append",default=[],help="ID=auto|fixo|movel, repetível")
    p.add_argument("--chao", default="auto", help="auto, nao ou o nome de uma superfície marcada, ex. Superficie_1")
    p.add_argument("--camera-extra",action="append",default=[])
    p.add_argument("--somente-cenario",action="store_true")
    a = p.parse_args(argv)
    if a.camera_extra and ("camera" not in a.areas or a.sem_mapas):
        p.error("Multicâmera requer câmera e mapas ativos")
    discover = a.automatico or a.perfil != "auto"
    names, explicit, forced = labels(a.nomes, a.perfil, discover, a.flexivel)
    options = Options(not a.sem_solidos, not a.sem_deformaveis, forced, a.recuperacao,
                      not a.sem_apoios, not a.sem_mapas)
    reference = ()
    if a.referencia:
        from areas_maps import reference as load_reference
        if "camera" not in a.areas:
            p.error("Inclua a câmera para unir mapas")
        reference = load_reference(a.referencia)
    focal_pixels((1, 1), a.focal, a.focal_mm)  # valida antes da leitura cara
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
    from areas_progress import report
    stage(1)
    ahead = None
    if names:
        from areas_ahead import Ahead, roomy
        from areas_target import PEOPLE
        if roomy():
            ahead = Ahead(a.video, [*names, *PEOPLE], a.cache, map_views=options.maps and "camera" in a.areas)
    data = read_once(a.video, a.inicio, a.quadros, a.qualidade, a.mascaras, a.cache, people=a.pessoas,
                     body=discover or "corpo" in a.areas, defer_keys=True, ahead=ahead, retain_keys=bool(names or {"camera","profundidade"} & set(a.areas)))
    a.focal = focal_pixels(data["size"], a.focal, a.focal_mm)
    control=None
    if a.ciclo!="nao":
        from areas_cycle import split
        data,control=split(data)
    data["lente_arquivo"] = file_lens(a.video, data["size"])
    report("Leituras disponíveis · quadros|Available · frames",int(data["n"]),int(data["n"]))
    stage(2)
    u = time.time()
    world = None
    import areas_solve
    cuts, punch = areas_solve.digital_zooms(data, areas_solve.find_cuts(data))
    if punch is not None:
        data["zoom_digital"], data["cortes"] = punch, np.array(cuts, int)
        jumps = [int(f) for f in np.flatnonzero(np.diff(punch)) + 1]
        print("Zoom digital: " + ", ".join(f"quadro {f}, {punch[f] / punch[f - 1]:.2f}x" for f in jumps), flush=True)
    preliminary = None
    deep = bool(names or reference or control is not None or "profundidade" in a.areas)
    if "camera" in a.areas and not deep:
        # Giro e zoom não explicam o fundo? Então a câmera anda, e a profundidade é necessária.
        lens = areas_solve.Lens(data["size"], a.focal)
        lens.cuts = cuts
        flat, _, punch = areas_solve.undigital(data)
        c = areas_solve.digital(areas_solve.solve_camera(flat, lens), punch)
        e = [v for v in c["erro_px"] if v is not None] if c else []
        deep = not e or np.median(e) > .6
        if not deep:
            preliminary = (lens.f,tuple(cuts),c)
    if deep:
        from areas_sensor import world_once
        from areas_target import look_at, PEOPLE
        # Quem se mexe não pode firmar a câmera: gente é procurada junto, sem virar área.
        asked = set(names)
        if ahead is not None:
            report("Identificação|Detection")
            ahead.settle(cuts)
        world = world_once(data, a.video, cuts, [*names, *(PEOPLE if names else ())], cache=a.cache, look_frames=look_at(int(data["n"]), cuts) if names else None, map_views=options.maps and "camera" in a.areas)
        world["gente"] = [(x, d) for x, d in world["names"] if x in PEOPLE]
        world["names"] = [(x, d) for x, d in world["names"] if x in asked]
        world["compartilhar"] = options.share and bool(names)
        if discover:
            # Evitar rastrear ruído de uma única busca e duplicar braço/pessoa.
            from areas_interaction import proposals, thin_seed
            if sys.platform == "darwin" and options.solids:
                world["names"] = confirm_round(
                    world["names"], explicit, int(data["n"]), cuts,
                    lambda labels, frames: world_once(data, a.video, cuts, labels, depth=False, cache=a.cache, look_frames=frames)["names"],
                )
            found = proposals(world["names"], explicit)
            if sys.platform == "darwin" and a.perfil == "auto":
                from areas_visual_set import review
                found = review(
                    found, world["gente"], explicit, cuts,
                    lambda queries: world_once(
                        data, a.video, cuts, queries, depth=False, cache=a.cache,
                        look_frames=look_at(int(data["n"]), cuts),
                    )["names"] if options.solids and options.deformable else (),
                )
            if options.solids and a.perfil=="auto":
                thin_seed(world["names"],found)
            if any(x in ("hand", "left hand", "right hand") for x,_ in found) and "maos" not in a.areas:
                # A mão que segura o objeto não depende de haver tronco em quadro.
                if any(np.isfinite(p[:,0,0]).sum() >= 3 for p in data.get("hands", ())):
                    a.areas = [*a.areas,"maos"]
            unseen = body_unseen(data, [*world["names"], *world["gente"]])
            if unseen:
                print("Automático: esqueleto descartado, a imagem não mostra cabeça nem tronco")
                a.areas = [x for x in a.areas if x != "corpo"]      # a tela pede corpo sempre; sem ninguém à vista, não há o que montar
            if body_evidence(data) and not unseen:
                a.areas = list(dict.fromkeys([*a.areas,"corpo","rosto","maos"]))
                print("Automático: esqueleto com refinamento de partes e objetos independentes")
                world["names"] = [(x,d) for x,d in found if x!="person" or x in explicit]
            else:
                world["names"] = [(x,d) for x,d in found if x!="person" or x in explicit or not any(k in ("head","hand") for k,_ in found)]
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
            from areas_gravity import segments
            from areas_perspective import background_lines
            def stationary(video,frames):
                return background_lines(result,a.cache or areas_host.cache(),frames,segments(video,frames))
            return up_by_shot(result, a.video, plumb.early, lines=stationary)
        except (RuntimeError, ValueError, OSError) as e:    # sem o modelo o chão segue como antes
            print(f"Horizonte não medido na imagem: {e}")
    from areas_gravity import Early
    plumb.early = Early(a.video, data["first"])
    ground = None if a.chao == "nao" else (None if a.chao == "auto" else a.chao, look if world else None, plumb)
    fine = world_once(data,a.video,cuts,cache=a.cache,depth_samples=32) if a.refinar_distancias and deep else None
    dense = None
    actor_verification = None
    if world and world["names"]:
        from areas_target import prepare
        report("Segmentação e trajetórias|Segmentation and trajectories")
        dense = prepare(a.video, int(data["first"]), int(data["n"]), world["names"], a.cache or areas_host.cache(), cuts, people=world["gente"],
                        body=(data["body"], data["body_world"], data["body_score"]) if "corpo" in a.areas else None,
                        way=(data["tracks"], data["cls"], data["size"]), alone=a.pessoas == 1, recovery=options.recovery)
        if dense[3] is not None:        # o corpo sem as leituras de outra pessoa
            data["body"], data["body_world"], data["body_score"] = (x.astype(np.float32) for x in dense[3])
        if (sys.platform == "darwin" and discover and options.share and options.recovery != "off"
                and options.deformable and a.perfil == "auto" and a.pessoas == 1 and "corpo" in a.areas
                and not a.alvo and not boxes and not points and not modes):
            from areas_actor_mask import improve
            import cv2 as actor_cv
            try:
                revised=improve(a.video,data,world["gente"],world.get("recorte"),
                                dense[0],cuts,a.cache or areas_host.cache())
                if revised is not None:
                    (data["body"],data["body_world"],data["body_score"]),actor_verification=revised
                    if actor_verification.get("extremos_por_fluxo"):
                        # A texture correspondence supplies pixels, never a world-space landmark.
                        image_only=np.zeros_like(data["body_score"],dtype=bool)
                        for i,j in actor_verification["extremos_por_fluxo"]:
                            image_only[i,j]=True
                        data["body_image_only"]=image_only
                    print(f"Corpo verificado na máscara: {len(actor_verification['recortes_confirmados'])} novas leituras, "
                          f"{len(actor_verification['conflitos'])} conflitos isolados")
            except (TypeError,ValueError,RuntimeError,OverflowError,ImportError,IndexError,KeyError,OSError,actor_cv.error) as exc:
                print("Conferência independente da pessoa indisponível",type(exc).__name__)
    def read():
        from areas_sensor import load_frames
        return load_frames(a.video, int(data["first"]), int(data["n"]), 1280)[:2]
    if discover and options.share and "camera" in a.areas:
        read.marker_source=(a.video,int(data["first"]))
        from areas_interaction import prior_path, filter_background
        from areas_sensor import load_part
        try:
            prior=prior_path(a.cache or areas_host.cache(),a.video,data["first"],data["n"])
            if prior.is_file():
                entry=load_part(prior)
                if entry and "grid" in entry:
                    data=filter_background(data,entry["grid"],cuts)
        except (ValueError,OSError,KeyError,TypeError,IndexError) as exc:
            print("Apoio regional 4D indisponível",type(exc).__name__)
    stage(3)
    report("Câmera, lente e movimentos|Camera, lens and motion")
    result = solve(data, a.areas, a.focal, boxes, points, world, ground=ground, modes=modes, fine=fine, control=control, cuts=cuts, auto=a.ciclo=="auto", cache=a.cache or areas_host.cache(), dense=dense, read=read, options=options, reference=reference, preliminary=preliminary)
    result["opcoes"] = dict(perfil=a.perfil, automatico=discover, nomes=names, flexiveis=forced,
                            solidos=options.solids, deformaveis=options.deformable, mapas=options.maps,
                            recuperacao=options.recovery, apoios=options.share, focal_mm=a.focal_mm)
    if discover and "Corpo" in result["areas"]:
        from areas_mesh import capture_body
        if actor_verification is not None:
            result["areas"]["Corpo"]["identidade_visual"]=actor_verification
        try:
            report("Reconstrução corporal|Body reconstruction")
            capture_body(result,a.video,a.saida,a.cache or areas_host.cache(), data, world.get("gente") if world else None, world.get("recorte") if world else None)
        except Exception as e:
            result["avisos"].append(f"Malha 3D indisponível: {e}")
            print(result["avisos"][-1])
        from areas_unite import redundant
        keep = {k for k in result["areas"] if k.split("_")[0].lower() in explicit} | set(modes)
        if not a.alvo and (extra := redundant(result["areas"], keep)):
            for name in extra:
                del result["areas"][name]
            print("Já no corpo, sem repetir: " + ", ".join(extra))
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
    if a.camera_extra:
        from areas_multicam import integrate
        integrate(result, a, a.cache or areas_host.cache(), report)
    stage(4)
    report("Geometria e gravação|Geometry and saving")
    payload = save(result, a.saida, video=a.video, solids=options.solids, cache=a.cache or areas_host.cache())
    print("\n".join(summary(payload)))
    print(f"Leitura {u-t:.1f} s, solução {time.time()-u:.1f} s")


if __name__ == "__main__":
    # Deixa subprocess.run recolher o leitor de profundidade e fechar temporários.
    import signal, sys
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(130))
    main()
