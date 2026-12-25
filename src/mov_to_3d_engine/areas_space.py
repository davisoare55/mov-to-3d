"""Saída independente. Convenção óptica X direita, Y baixo, Z frente."""
import numpy as np


def space(result, data, depth=None):
    n = result["quadros"]
    areas = result["areas"]
    cam = areas.get("Camera", {})
    rot = np.asarray(cam.get("R", np.broadcast_to(np.eye(3), (n, 3, 3)))).transpose(0, 2, 1)
    origin = -(rot @ np.asarray(cam.get("t", np.zeros((n, 3))))[..., None])[..., 0]
    zoom = np.asarray(cam.get("zoom", np.ones(n)), float)
    if not (np.isfinite(zoom).all() and (zoom > 0).all()):
        raise ValueError("Zoom inválido")
    # A mesma transformação usada pelo importador, inclusive na mudança de zoom.
    basis = rot.copy()
    basis[:, :, 2] *= zoom[:, None]
    fallback = (result["primeiro_quadro"] + np.arange(n)) / result["fps"]
    flags = {k: np.flatnonzero(data[k]).tolist() for k in
             ("repeated", "flash", "blur", "black", "white") if k in data}
    invalid = set(flags.get("black", []) + flags.get("white", []) + flags.get("repeated", []))
    shot = np.searchsorted(result["cortes"], np.arange(n), side="right")
    result["tempo"] = dict(segundos=data.get("timestamps_s", fallback),
                          medido=data.get("timestamp_measured", np.zeros(n, bool)), alertas=flags)
    result["mundo"] = dict(retornos=revisits(data,result["cortes"],depth,result["focal_px"]), referencial="por tomada" if cam else "camera local",
                           eixos=["direita", "baixo", "frente"], tomada=shot,
                           origem_camera=origin, rotacao_camera=rot, focal_px=zoom * result["focal_px"],
                           centro_px=np.array(result["tamanho"]) / 2, escala="estimada")
    for a in areas.values():
        if a["tipo"] == "cenario":
            continue
        start = int(a.get("inicio", 0))
        states = list(a["estado"])
        for i in range(len(states)):
            if i + start in invalid and states[i] not in ("ausente", "marcada"):
                states[i] = "estimada"
        a["estado"] = states
        if a["tipo"] == "camera":
            continue
        sl = slice(start, start + len(states))
        B, C = basis[sl], origin[sl]
        w = {}
        if "R" in a:
            w["base"] = B @ a["R"]
            w["origem"] = C + (B @ np.asarray(a["t"])[..., None])[..., 0]
        for k in ("pontos3d", "centro", "pontos_vivos"):
            if k in a:
                p = np.asarray(a[k])
                w[k] = ((B @ p[..., None])[..., 0] + C if p.ndim == 2
                        else p @ B.transpose(0, 2, 1) + C[:, None])
        if "normal" in a:
            v = np.asarray(a["normal"], float).copy()
            v[:, 2] /= zoom[sl]
            v = (rot[sl] @ v[..., None])[..., 0]
            w["normal"] = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
        a["mundo"] = w
    result["mundo"]["planos_origem"] = reference_planes(areas, shot) if cam else []
    return result


def reference_planes(areas, shots):
    """Uma guia fixa por tomada, na primeira superfície válida. Não infere chão."""
    planes = {}
    for name, area in areas.items():
        if area["tipo"] != "superficie" or "vertices" not in area:
            continue
        vertices = np.asarray(area["vertices"], float)
        if vertices.shape != (4, 3) or not np.isfinite(vertices).all():
            continue
        world = area["mundo"]
        for i, state in enumerate(area["estado"]):
            frame = int(area.get("inicio", 0)) + i
            shot = int(shots[frame])
            if state not in ("medida", "marcada") or (shot in planes and planes[shot]["quadro"] <= frame):
                continue
            points = vertices @ world["base"][i].T + world["origem"][i]
            if np.isfinite(points).all() and np.linalg.matrix_rank(points - points[0]) >= 2:
                planes[shot] = dict(tomada=shot, quadro=frame, area=name, vertices=points)
    return [planes[k] for k in sorted(planes)]


def static_only(data, world, cuts, notes):
    """Exclui trilhas que cruzam máscaras de reflexo ou movimento na mesma tomada."""
    if not world or not world.get("names"):
        return data
    excluded = {"water","sea","river","cloud","mirror","reflection","glass","shadow",
                "person","hand","animal","bird","text","logo","screen","hippopotamus"}
    tracks = data["tracks"]
    bg = np.flatnonzero(data["cls"] == 0)
    shots = np.searchsorted(cuts, np.arange(int(data["n"])), side="right")
    output = None
    for name, d in world["names"]:
        if name not in excluded:
            continue
        h,w = d["shape"]
        for obj, packed in zip(d["obj"],d["obj_masks"]):
            if obj[2] < .45:
                continue
            f = int(d["frames"][int(obj[0])])
            p = tracks[bg,f] / data["size"] * [w,h]
            valid = np.isfinite(p).all(1) & (p>=0).all(1) & (p<[w,h]).all(1)
            x,y = p[valid].astype(int).T
            ids = bg[valid][np.unpackbits(packed, count=int(h*w)).reshape(h,w)[y,x].astype(bool)]
            if not len(ids):
                continue
            if output is None:
                output = tracks.copy()
            output[np.ix_(ids,shots==shots[f])] = np.nan
    if output is None:
        return data
    old = np.isfinite(tracks[bg,:,0]).sum(0)
    new = np.isfinite(output[bg,:,0]).sum(0)
    if np.any((new<12)&(new<old)):
        notes.append("Câmera com pouco fundo após excluir reflexos ou movimento")
    return dict(data, tracks=output)


def revisits(data, cuts, depth=None, focal=None):
    """Hipóteses 2D entre planos. Nunca alinhar escala ou origem só pela homografia."""
    import cv2
    if not cuts or "place_gray" not in data:
        return []
    orb = cv2.ORB_create(nfeatures=450, fastThreshold=10, edgeThreshold=10)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    shots = np.searchsorted(cuts, data["place_frames"], side="right")
    features, best = [], {}
    for i,(frame,img,mask) in enumerate(zip(data["place_frames"],data["place_gray"],data["place_mask"])):
        pts, desc = orb.detectAndCompute(img, mask)
        if desc is None or len(desc)<24:
            continue
        xy = np.float32([p.pt for p in pts])
        for j,old,prior in features[-12:]:
            key = (int(shots[j]),int(shots[i]))
            if key[0]==key[1]:
                continue
            pairs = [a for a,b in bf.knnMatch(prior,desc,k=2) if a.distance < .72*b.distance]
            if len(pairs)<20:
                continue
            x = old[[a.queryIdx for a in pairs]]
            y = xy[[a.trainIdx for a in pairs]]
            H,m = cv2.findHomography(x,y,cv2.RANSAC,2.5)
            if H is None or m.sum()<max(20,.65*len(pairs)):
                continue
            keep = m.ravel()>0
            if min(cv2.contourArea(cv2.convexHull(p[keep])) for p in (x,y)) < .12*img.size:
                continue
            if int(m.sum()) > best.get(key,{}).get("apoio",0):
                best[key] = dict(quadros=[int(data["place_frames"][j]),int(frame)],
                                 apoio=int(m.sum()), estado="candidato visual")
                # Pares no referencial óptico de cada quadro, sem fundir as tomadas.
                if depth is not None and focal and keep.sum() >= 24:
                    from areas_geometry import similarity
                    clouds = []
                    for f, coords in zip(best[key]["quadros"], (x[keep],y[keep])):
                        ids = np.flatnonzero(depth.f == f)
                        if not len(ids):
                            break
                        uv = coords / img.shape[::-1] * depth.size
                        z = depth.raw(ids[0],uv)*depth.scale[ids[0]]
                        rays = np.column_stack(((uv-depth.size/2)/focal,np.ones(len(uv))))
                        clouds.append(rays*np.where(z>0,z,np.nan)[:,None])
                    if len(clouds)==2:
                        link = similarity(*clouds)
                        if link:
                            best[key]["candidato_3d_camera_a_camera"] = link
        features.append((i,xy,desc))
    return list(best.values())
