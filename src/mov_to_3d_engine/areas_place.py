"""Leva cada área à mesma distância da câmera que a prévia mostra. Só NumPy: serve ao Blender e ao After.

O resultado bruto guarda cada camada na sua própria escala; o ajuste vem em ajuste_cenario (por tomada),
fator_apoio (por quadro) e fixo (preso ao cenário). Aqui tudo vira coordenada local da câmera já corrigida.
"""
import copy

import numpy as np


def _fit(model, target):
    """Rotação, escala e posição que levam o modelo ao alvo."""
    a, b = model - model.mean(0), target - target.mean(0)
    u, s, vt = np.linalg.svd(b.T @ a)
    d = np.diag([1, 1, np.sign(np.linalg.det(u @ vt)) or 1])
    r = u @ d @ vt
    k = float((s * np.diag(d)).sum() / max((a * a).sum(), 1e-12))
    return r, k, target.mean(0) - k * r @ model.mean(0)


def base_focal_valid(x):
    return isinstance(x, (float, int, np.number)) and np.isfinite(x) and x > 0


def place(data, *, retain_offscreen=True):
    data = copy.deepcopy(data)
    for area in data["areas"].values():
        solid = area.get("geometria") or {}
        if "R" in solid and "t" in solid:
            area["R"], area["t"] = copy.deepcopy((solid["R"], solid["t"]))
            # In the native viewer sem_suporte identifies physical, frame-focal
            # poses. Exporters expect optical-depth contraction. Convert once,
            # before the already contracted gap poses are applied.
            if solid.get("sem_suporte") is not None and data.get("mundo"):
                start = int(area.get("inicio") or 0)
                lens = data["mundo"].get("focal_px")
                missing = set(solid["sem_suporte"])
                if lens is not None and base_focal_valid(data.get("focal_px")):
                    for j,p in enumerate(area["t"]):
                        i = j+start
                        if i in missing and j < len(area.get("estado") or []):
                            area["estado"][j] = "ausente"
                        if (0 <= i < len(lens) and base_focal_valid(lens[i]) and p is not None
                                and len(p)==3):
                            area["t"][j] = [p[0],p[1],p[2]*data["focal_px"]/lens[i]]
        if area.get("estado"):
            start = int(area.get("inicio") or 0)
            audit = area.get("validacao") or {}
            forecasts = set(audit.get("previsoes", ())) | set(solid.get("quadros_interpolados", ()))
            returns = set(audit.get("retornos", ()))
            unverified = set(audit.get("reaparecimentos", ()))
            for j, state in enumerate(area["estado"]):
                if state in ("medida", "textura", "marcada", "detectada", "recuperada"):
                    f = start + j
                    if f in forecasts:
                        area["estado"][j] = "estimada"
                    elif f in returns:
                        area["estado"][j] = "recuperada"
                    elif f in unverified:
                        area["estado"][j] = "reobservada"
            if retain_offscreen:
                for row in area.get("continuidade", ()):
                    j = row["quadro"] - start
                    if not 0 <= j < len(area["estado"]) or area["estado"][j] != "ausente":
                        continue
                    if area.get("tipo") == "ponto":
                        area["pontos3d"][j] = row["t"]
                    elif area.get("tipo") == "superficie":
                        area["R"][j], area["t"][j] = row["R"], row["t"]
                    else:
                        continue
                    area["estado"][j] = "estimada"
                for row in (*solid.get("apoio_mao", ()), *solid.get("continuidade", ())):
                    j = row["quadro"] - start
                    if 0 <= j < len(area["estado"]) and area["estado"][j] == "ausente":
                        area["R"][j], area["t"][j] = row["R"], row["t"]
                        if area.get("centro") is not None:
                            area["centro"][j] = row["t"]
                        area["estado"][j] = "estimada"
    world, base = data.get("mundo"), data["focal_px"]
    if not world:
        return data
    cam, origin = np.asarray(world["rotacao_camera"], float), np.asarray(world["origem_camera"], float)
    zoom, shot = np.asarray(world["focal_px"], float) / base, np.asarray(world["tomada"])

    def back(points, i):
        """Ponto do mundo para o espaço local do quadro i."""
        q = (np.asarray(points, float) - origin[i]) @ cam[i]
        q[..., 2] /= zoom[i]
        return q

    for a in data["areas"].values():
        state = a.get("estado")
        if a["tipo"] in ("camera", "cenario") or not state:
            continue
        first, m = a.get("inicio") or 0, len(state)
        at = np.clip(np.arange(m) + first, 0, len(shot) - 1)
        k = np.ones(m)
        for row in a.get("ajuste_cenario") or []:
            if row.get("aplicado"):
                k[shot[at] == row["tomada"]] = row["fator"]
        foot = np.asarray(a.get("fator_apoio") or [], float)[:m]
        k[:len(foot)] *= foot
        rigid = a["tipo"] != "ponto" and "R" in a and "t" in a
        for name in ("pontos3d", "pontos_vivos", "centro", "t"):
            if a.get(name) is None:
                continue
            a[name] = [None if p is None else (np.asarray(p, float) * s).tolist() for p, s in zip(a[name], k)]
        if rigid:
            a["tamanho_quadro"] = k.tolist()
        model = np.asarray(a.get("vertices") or a.get("pontos") or [], float) if rigid else None
        for row in a.get("fixo") or []:
            v = row.get("vertices")
            if row.get("estado") != "fixo" or not v:
                continue
            v, last = np.asarray(v, float), row.get("movel_desde")
            fit = _fit(model, v) if rigid and len(model) == len(v) and len(v) > 2 else None
            hidden = set()
            if retain_offscreen and fit and not row.get("forcado"):
                hidden = {f for lock in (a.get("geometria") or {}).get("fixos", ())
                          if lock["tomada"] == row["tomada"] for f in lock.get("quadros_fora", ())}
                hidden |= _kept(data, world, a, row)
            locked = at < (np.inf if last is None else last)
            if hidden and last is not None:
                locked |= (np.asarray(state) == "ausente") & np.isin(at, list(hidden))
            for j in np.flatnonzero((shot[at] == row["tomada"]) & locked):
                i = at[j]
                if state[j] == "ausente":
                    if i not in hidden:
                        continue
                    state[j] = "estimada"
                local = back(v, i)
                if rigid:
                    if fit:
                        rotation = cam[i].T @ fit[0]
                        if a.get("geometria"):
                            rotation[2] /= zoom[i]
                        a["R"][j], a["tamanho_quadro"][j] = rotation.tolist(), fit[1]
                        a["t"][j] = back(fit[2], i).tolist()
                    else:
                        now = (np.asarray(a["R"][j]) @ model.mean(0)) * a["tamanho_quadro"][j]
                        a["t"][j] = (local.mean(0) - now).tolist()
                for name in ("pontos3d", "pontos_vivos"):
                    p = a.get(name)
                    if p is None or p[j] is None:
                        continue
                    p, one = np.asarray(p[j], float), np.ndim(p[j]) == 1
                    a[name][j] = (local.mean(0) if one else local if p.shape == local.shape
                                  else p + np.median(local, 0) - np.median(p, 0)).tolist()
                if a.get("centro") is not None:
                    a["centro"][j] = local.mean(0).tolist()
    return data


def _kept(data, world, area, row):
    """Frames where a fixed object was not seen, yet its place in the scene is known.

    The image has to confirm that place in the nearest sighting before and after: what passed in front
    did not move the object. With only one of them, it is kept while its place is outside the picture;
    inside, somebody could have taken it away.
    """
    shot, camera = world["tomada"], (data["areas"].get("Camera") or {}).get("estado") or ()
    if (row.get("quadros_teste", 0) < 4 or len(camera) != len(shot)
            or (data.get("opcoes") or {}).get("recuperacao") == "off"):
        return set()
    size, last = np.asarray(data["tamanho"], float), row.get("movel_desde")
    n = len(shot) if last is None else min(len(shot), int(last))
    points = np.asarray(row["vertices"], float)
    x = np.einsum("fvi,fij->fvj", points[None] - np.asarray(world["origem_camera"], float)[:n, None],
                  np.asarray(world["rotacao_camera"], float)[:n])
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = (x[..., :2]/x[..., 2:]*np.asarray(world["focal_px"], float)[:n, None, None]
              + np.asarray(world.get("centro_px") or size/2, float))
    loose = 5 if len(points) >= 20 else 0                   # um ponto solto não aumenta o objeto
    (low, high), uv = np.percentile(uv, (loose, 100 - loose), axis=1), np.median(uv, 1)
    low, high = low - .125*(high - low), high + .125*(high - low)
    front = np.median(x[..., 2], 1) > 0
    outside = ~front | ((uv < 0) | (uv >= size)).any(1)
    sight = {}                                              # quadro: a caixa vista confirma o lugar guardado
    for f, x0, y0, x1, y1 in area.get("caixas") or ():
        f = int(f)
        if f < n and shot[f] == row["tomada"]:
            # A borda do quadro e quem passa na frente deixam ver só um pedaço: ele tem de caber no lugar guardado.
            both = np.clip(np.minimum(high[f], (x1, y1)) - np.maximum(low[f], (x0, y0)), 0, None).prod()
            fits = bool(front[f] and both > .6*min((x1 - x0)*(y1 - y0), (high[f] - low[f]).prod()))
            if fits or min(x0, y0) > 2 and (size - (x1, y1)).min() > 2:     # cortado pela borda, não prova que saiu do lugar
                sight[f] = fits
    frames, cuts, kept = sorted(sight), data.get("cortes") or (), set()
    for f in range(n):
        if shot[f] != row["tomada"] or camera[f] != "medida":
            continue
        k = int(np.searchsorted(frames, f))
        after = frames[k] if k < len(frames) else None
        before = f if after == f else frames[k-1] if k else None
        near = [g for g in (before, after) if g is not None]
        if not near or not all(sight[g] for g in near) or any(min(f, *near) < c <= max(f, *near) for c in cuts):
            continue
        way = range(min(f, near[0]) + 1, max(f, near[0]))
        if len(near) == 2 or outside[f] and outside[list(way)].all():
            kept.add(f)
    return kept


def physical_rigid_pose(area, zoom):
    """Undo the contracted optical depth when the Blender parent is unscaled."""
    rotation, translation = np.array(area["R"], float), np.array(area["t"], float)
    zoom = np.asarray(zoom, float)
    translation[:, 2] *= zoom
    # Legacy exports of small zoom changes may already have rotation matrices.
    expanded = rotation.copy()
    expanded[:, 2] *= zoom[:, None]
    raw_error = np.linalg.norm(rotation @ rotation.transpose(0, 2, 1) - np.eye(3), axis=(1, 2))
    expanded_error = np.linalg.norm(expanded @ expanded.transpose(0, 2, 1) - np.eye(3), axis=(1, 2))
    use = expanded_error < raw_error
    rotation[use] = expanded[use]
    return rotation.tolist(), translation.tolist()


def _rings_faces(vertices, sides):
    """Closed faces for parallel rings; correct outward winding in any local axes."""
    n = len(vertices)
    faces = [list(range(sides)), list(range(n - sides, n))]
    for ring in range(0, n - sides, sides):
        for i in range(sides):
            j = (i + 1) % sides
            faces.append([ring + i, ring + j, ring + sides + j, ring + sides + i])
    center = vertices.mean(axis=0)
    for face in faces:
        p = vertices[face]
        normal = np.cross(p, np.roll(p, -1, axis=0)).sum(axis=0)
        if normal @ (p.mean(axis=0) - center) < 0:
            face.reverse()
    return faces


def _plate(points, thickness):
    back = points.copy()
    back[:, 2] += thickness
    return np.vstack([points, back]), len(points)


def _can(radius, height, center):
    angles = np.arange(24) * (2 * np.pi / 24)
    return np.concatenate([
        np.column_stack([np.cos(angles) * r, np.full(24, y), np.sin(angles) * r]) + center
        for y, r in ((-.5 * height, .84 * radius), (-.43 * height, radius),
                     (.43 * height, radius), (.5 * height, .84 * radius))
    ])


def fallback_solid(name, width, height):
    """A nominal local form when no rotation can be recovered from the track."""
    from areas_card import SHAPES, rim
    from areas_round import SHAPES as ROUND

    if name in ROUND:
        return _can(max(width, height * ROUND[name][0]) / 2, height, np.zeros(3)), "cilindro"
    if name in SHAPES:
        ratio = SHAPES[name][0]
        height = max(height, width / ratio)
        outline = rim(ratio, .053) * height
        return np.c_[outline, np.zeros(len(outline))], "contorno"
    half = min(width, height) * .1
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * [width / 2, height / 2]
    return np.r_[np.c_[corners, np.full(4, -half)], np.c_[corners, np.full(4, half)]], "caixa_estimada"


def _solid(area):
    from areas_card import PHONES, SHAPES
    from areas_round import SHAPES as ROUND
    from scipy.spatial import ConvexHull, QhullError

    name = area.get("nome")
    if name in {"arm", "foot", "head", "face", "hand", "left hand", "right hand", "person", "body"}:
        return None
    points = np.asarray(area.get("pontos"), float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 6:
        return None
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) < 6:
        return None
    source = area.get("origem_rotacao") or []
    form = area.get("forma_rigida")
    if form == "haste" and len(points)==96:
        return points, _rings_faces(points,24), "haste_cilindrica"
    if name in ROUND and len(points) == 96 and (form == "cilindro" or "estampa" in source):
        return points, _rings_faces(points, 24), "cilindro"
    if name in SHAPES and len(points) >= 12 and (form == "contorno" or "contorno" in source):
        thickness = max(np.ptp(points[:, :2], axis=0)) * .05
        if thickness > 1e-8:
            vertices, sides = _plate(points, thickness)
            return vertices, _rings_faces(vertices, sides), "contorno"
    if form == "caixa_estimada" and len(points) == 8:
        return points, _rings_faces(points, 4), form
    if name not in SHAPES and name not in ROUND and area.get("recorte") and len(points) >= 12:
        center = np.median(points, axis=0)
        spread = np.maximum(np.percentile(abs(points - center), 90, axis=0), 1e-7)
        trimmed = points[(abs(points - center) <= spread * 1.65).all(axis=1)]
        if len(trimmed) >= 12:
            try:
                hull = ConvexHull(trimmed)
                ids = hull.vertices
                index = {int(k): i for i, k in enumerate(ids)}
                faces = []
                for tri, eq in zip(hull.simplices, hull.equations):
                    x, y, z = trimmed[tri]
                    if np.cross(y - x, z - x) @ eq[:3] < 0:
                        tri = tri[::-1]
                    faces.append([index[int(k)] for k in tri])
                return trimmed[ids], faces, "envoltoria_3d_do_recorte"
            except QhullError:
                pass
    center = np.median(points, axis=0)
    _, _, basis = np.linalg.svd(points - center, full_matrices=False)
    basis = basis.T
    if name in SHAPES:
        basis = basis[:, [1, 0, 2]]  # long axis is height
        basis[:, :2] *= np.where(np.diag(basis)[:2] < 0, -1, 1)
    basis[:, 2] = np.cross(basis[:, 0], basis[:, 1])
    lo, hi = np.percentile((points - center) @ basis, [2, 98], axis=0)
    center += basis @ ((lo + hi) / 2)
    w, h, thickness = hi - lo
    if min(w, h) < 1e-8:
        return None
    if name in SHAPES:
        from areas_card import rim

        ratio = SHAPES[name][0]
        h = max(h, w / ratio) if name not in PHONES else h
        outline = rim(ratio, .053) * h
        vertices, sides = _plate(np.c_[outline, np.zeros(len(outline))], h * .05)
        method = "contorno"
    elif name in ROUND:
        # For an unspecialized point fit, PCA's long axis is the can's height.
        basis = basis[:, [1, 0, 2]]
        basis[:, 2] = np.cross(basis[:, 0], basis[:, 1])
        vertices, sides, method = _can(w * ROUND[name][0] / 2, w, np.zeros(3)), 24, "cilindro"
    else:
        q = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * [w / 2, h / 2]
        depth = max(thickness, .04 * min(w, h)) / 2
        vertices = np.r_[np.c_[q, np.full(4, -depth)], np.c_[q, np.full(4, depth)]]
        sides, method = 4, "caixa_estimada"
    vertices = vertices @ basis.T + center
    return vertices, _rings_faces(vertices, sides), method


def _refine_phone(data, area, geometry, lines):
    from areas_card import PHONES, fit_visible_lines, screen_path

    if area.get("nome") not in PHONES or not lines:
        return
    state = area.get("estado", ())
    first = int(area.get("inicio") or 0)
    rotation, translation = np.array(area.get("R"), float), np.array(area.get("t"), float)
    if rotation.shape != (len(state), 3, 3) or translation.shape != (len(state), 3):
        return
    focal = float(data["focal_px"])
    world = data.get("mundo") or {}
    center = np.asarray(world.get("centro_px", np.asarray(data["tamanho"], float) / 2), float)
    shot = np.asarray(world.get("tomada", np.searchsorted(data.get("cortes", ()), np.arange(first + len(state)), side="right")))
    if focal <= 0 or not np.isfinite(focal) or center.shape != (2,) or not np.isfinite(center).all():
        return
    fixed = {r["tomada"]: r.get("movel_desde") for r in area.get("fixo") or () if r.get("estado") == "fixo"}
    frames, errors, inferred = [], [], []
    vertices = np.asarray(geometry["vertices"])
    pivot = vertices.mean(axis=0)
    n = len(state)
    base = rotation @ pivot + translation
    possible = np.isfinite(rotation).all((1, 2)) & np.isfinite(base).all(1) & (base[:, 2] > 1e-6)
    possible &= ~np.isin(state, ["ausente", "incerta"])
    for i in range(n):
        t = first + i
        if t >= len(shot) or (shot[t] in fixed and (fixed[shot[t]] is None or t < fixed[shot[t]])):
            possible[i] = False
    proposals = np.full((n, 4), np.nan)
    measured = {}
    for f, edges in lines:
        j = int(f) - first
        if not 0 <= j < len(state) or f >= len(shot) or state[j] in ("ausente", "incerta"):
            continue
        if shot[f] in fixed and (fixed[shot[f]] is None or f < fixed[shot[f]]):
            continue
        if not np.isfinite(rotation[j]).all() or not np.isfinite(translation[j]).all():
            continue
        fit = fit_visible_lines(vertices, rotation[j], translation[j], focal, center, edges)
        if fit is not None and possible[j]:
            r, p, before, _ = fit
            pos = r @ pivot + p
            if pos[2] <= 0:
                continue
            xy = focal * (pos[:2] / pos[2] - base[j, :2] / base[j, 2])
            theta = np.arctan2(r[1] @ rotation[j, 0], r[0] @ rotation[j, 0])
            proposals[j] = [*xy, theta, np.log(pos[2] / base[j, 2])]
            measured[j] = (np.asarray(edges), before)
    ids = np.flatnonzero(possible)
    if not len(ids) or not measured:
        return
    fps = float(data.get("fps", 30))
    width = float(max(data["tamanho"]))
    splits = np.flatnonzero((np.diff(ids) > 1) | (np.diff(shot[ids + first]) != 0)) + 1
    checked = []
    for group in np.split(ids, splits):
        fit_ids = [int(j) for j in group if j in measured]
        if not fit_ids:
            continue
        path = screen_path(proposals[group], len(group), fps, width)
        if not np.isfinite(path).all() or not np.any(path):
            continue
        co, si = np.cos(path[:, 2]), np.sin(path[:, 2])
        r = rotation[group].copy()
        r[:, 0, :] = co[:, None] * rotation[group, 0] - si[:, None] * rotation[group, 1]
        r[:, 1, :] = si[:, None] * rotation[group, 0] + co[:, None] * rotation[group, 1]
        offset = base[group] * np.exp(path[:, 3:])
        offset[:, :2] += path[:, :2] * offset[:, 2:] / focal
        t = offset - r @ pivot
        evidence = {}
        for j in fit_ids:
            k = j - group[0]
            points = vertices @ r[k].T + t[k]
            if points[:, 2].min() <= 1e-6:
                break
            uv = center + focal * points[:, :2] / points[:, 2:]
            edges, before = measured[j]
            after = np.abs((uv @ edges[:, :2].T).max(axis=0) - edges[:, 2]).mean()
            evidence[j] = [before, float(after)]
        if len(evidence) != len(fit_ids):
            continue
        control_ids = fit_ids[2::5] if len(fit_ids) >= 12 else fit_ids
        validation = np.array([evidence[j] for j in control_ids])
        # Check a complete trajectory, never toggle a correction per frame.
        if (np.median(validation[:, 1]) + .3 >= np.median(validation[:, 0])
                or np.mean(validation[:, 1]) >= .95 * np.mean(validation[:, 0])):
            continue
        if len(group) >= 5:
            # Disallow abrupt changes in offset or rotation even at a mask transition.
            velocity = np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1)
            accel = np.linalg.norm(np.diff(path[:, :2], n=2, axis=0), axis=1)
            if (velocity.max() > max(2., width * .005) * 30 / fps
                    or accel.max() > max(.8, width * .001) * (30 / fps)**2
                    or np.abs(np.diff(path[:, 2])).max() > .025 * 30 / fps):
                continue
        if len(fit_ids) >= 12:
            checked.extend([int(j + first) for j in control_ids])
        rotation[group], translation[group] = r, t
        for j, change in zip(group, path):
            if j in evidence:
                frames.append(int(j + first))
                errors.append(evidence[j])
            elif np.any(change):
                inferred.append(int(j + first))
    if frames and np.isfinite(rotation).all() and np.isfinite(translation).all():
        geometry.update(R=rotation.tolist(), t=translation.tolist(), metodo="contorno_parcial",
                        quadros_ajustados=frames, erro_bordas_px=errors,
                        quadros_interpolados=inferred, quadros_controle=checked)


def _verified_gaps(data, area):
    """Only bracketed losses followed by an image-verified return, within one shot."""
    report = area.get("recuperacao") or {}
    if report.get("modo") not in ("auto", "dense") or (data.get("opcoes") or {}).get("recuperacao") == "off":
        return
    w = data.get("mundo") or {}
    camera = data["areas"].get("Camera", {})
    state = np.asarray(area.get("estado", ()))
    first = int(area.get("inicio") or 0)
    measured = np.isin(state, ("medida", "textura", "marcada", "recuperada"))
    shots = np.asarray(w.get("tomada", ()))
    good_cam = np.asarray(camera.get("estado", ())) == "medida"
    if not len(shots) or first < 0 or len(good_cam) != len(shots) or first + len(state) > len(shots):
        return
    edges = np.flatnonzero(np.diff(np.r_[False, state == "ausente", False]))
    events = {event.get("retorno"): event for event in report.get("eventos", ()) if event.get("estado") == "aceita"}
    for lo, hi in zip(edges[::2], edges[1::2]):
        start, end = int(first + lo), int(first + hi)
        event = events.get(end)
        if not event or not 0 <= event.get("referencia", -1) < start or not event.get("perda", start + 1) <= start:
            continue
        if lo < 3 or hi + 3 > len(state) or not measured[lo-3:lo].all() or not measured[hi:hi+3].all():
            continue
        block = slice(start-3, end+3)
        shot = int(shots[start])
        if (not np.all(shots[block] == shot) or shots[event["referencia"]] != shot or not good_cam[block].all()
                or any(event["referencia"] < cut < end+3 for cut in data.get("cortes", ()))):
            continue
        yield start, end, shot


def _outside(data, area, row, vertices):
    """A static guide can persist in the orbit. Never fill the camera's missing observations."""
    if (row.get("forcado") or row.get("quadros_teste", 0) < 4 or row.get("teste_p90_px") is None
            or row.get("teste_px") is None or not data.get("mundo")):
        return []
    w = data["mundo"]
    extent = np.asarray(data["tamanho"], float)
    tolerance = max(1.5, .002 * max(extent))
    if (not np.isfinite([row["teste_px"], row["teste_p90_px"]]).all() or row["teste_px"] < 0
            or row["teste_p90_px"] < 0 or row["teste_px"] > tolerance or row["teste_p90_px"] > 2.5 * tolerance):
        return []
    confirmed = []
    for start, end, shot in _verified_gaps(data, area):
        if shot != row["tomada"] or end + 3 > (row.get("movel_desde") if row.get("movel_desde") is not None else len(w["tomada"])):
            continue
        part = slice(start, end)
        centers = np.asarray(w["origem_camera"][part], float)
        rotations = np.asarray(w["rotacao_camera"][part], float)
        focal = np.asarray(w["focal_px"][part], float)
        local = (vertices[None] - centers[:, None]) @ rotations
        if not np.isfinite(local).all() or np.min(local[..., 2]) <= 1e-6 or np.min(focal) <= 0:
            continue
        uv = local[..., :2] / local[..., 2:] * focal[:, None, None] + extent / 2
        # At the boundary the mask may disappear a few pixels before its final sliver.
        center_out = ((uv.mean(1) < 0) | (uv.mean(1) >= extent)).any(1)
        clipped = ((uv < 0) | (uv >= extent)).any(2)
        if center_out.all() and np.mean(clipped.all(1)) >= .5:
            confirmed.extend(range(start, end))
    return confirmed


def _physical_samples(area, ids, shot, zoom):
    """Pose in camera coordinates with scene scale. Never read hidden object poses."""
    first = int(area.get("inicio") or 0)
    index = ids - first
    geom = area.get("geometria") or {}
    r, t = geom.get("R", area.get("R")), geom.get("t", area.get("t"))
    if r is None or t is None or index.min() < 0 or index.max() >= min(len(r), len(t)):
        return None
    scale = _scene_scale(area, index, shot)
    if scale is None:
        return None
    rows = dict(R=[r[i] for i in index], t=[t[i] for i in index])
    try:
        rot, pos = map(np.asarray, physical_rigid_pose(rows, zoom[ids]))
    except (TypeError, ValueError, IndexError):
        return None
    if (not np.isfinite(rot).all() or not np.isfinite(pos).all() or pos[:, 2].min() <= 0
            or np.max(abs(rot @ rot.transpose(0, 2, 1) - np.eye(3))) > .005 or np.min(np.linalg.det(rot)) < .995):
        return None
    return rot, pos * scale[:, None], scale


def _scene_scale(area, index, shot):
    k = np.ones(len(index))
    for row in area.get("ajuste_cenario") or ():
        if row.get("aplicado") and row["tomada"] == shot:
            k *= row["fator"]
    foot = area.get("fator_apoio") or []
    if len(foot):
        if index.min() < 0 or index.max() >= len(foot):
            return None
        k *= np.asarray(foot)[index]
    return k if np.isfinite(k).all() and np.min(k) > 0 else None


def _touches(boxes, palm, ids):
    for frame in ids:
        if frame not in boxes or frame not in palm:
            return False
        a, b = boxes[frame], palm[frame]
        overlap = np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])
        size = np.minimum(a[2:] - a[:2], b[2:] - b[:2])
        if not (np.all(size > 0) and np.all(overlap > .05 * size)):
            return False
    return True


def _grip_support(data, area, geometry):
    """Carry a rigid guide only across a short loss with one continuous measured grip."""
    if (not (data.get("opcoes") or {}).get("apoios", True)
            or area.get("forma_rigida") == "esfera" or not area.get("caixas")):
        return []
    hands = [(key, a) for key, a in data["areas"].items() if a.get("nome") in ("hand", "left hand", "right hand")
             and a.get("movimento") == "rigido" and a.get("caixas")]
    if not hands:
        return []
    w = data.get("mundo") or {}
    boxes = {int(f):np.array(v, float) for f, *v in area["caixas"] if len(v) == 4}
    size = np.max(np.ptp(geometry["vertices"], axis=0))
    results = []
    for start, end, shot in _verified_gaps(data, area):
        if end - start > max(1, int(.4 * data.get("fps", 30))) or size < 1e-6:
            continue
        if any(r["tomada"] == shot and r["estado"] == "fixo" and
               (r.get("movel_desde") is None or start - 3 < r["movel_desde"]) for r in area.get("fixo", ())):
            continue
        sides = np.r_[start-3:start, end:end+3]
        window = np.arange(start-3, end+3)
        origins = area.get("origem_rotacao") or []
        if (set(sides) & set(geometry.get("quadros_interpolados", ()))
                or any(origins and origins[i-int(area.get("inicio") or 0)] == "ligacao" for i in sides)):
            continue
        touching = [(label, h) for label, h in hands
                    if _touches(boxes, {int(f):np.array(v, float) for f, *v in h["caixas"] if len(v) == 4}, sides)]
        if len(touching) != 1:
            continue
        name, hand = touching[0]
        hidx = window - int(hand.get("inicio") or 0)
        states, source = hand.get("estado", ()), hand.get("origem_rotacao", ())
        if (hidx.min() < 0 or hidx.max() >= min(len(states), len(source)) or
                any(states[i] not in ("medida", "textura") or source[i] not in ("textura", "pontos") for i in hidx)):
            continue
        zoom = np.asarray(w["focal_px"], float) / data["focal_px"]
        if not np.all(np.isfinite(zoom[window]) & (zoom[window] > 0)):
            continue
        ref = _physical_samples(dict(area, geometria=geometry), sides, shot, zoom)
        anchor = _physical_samples(hand, window, shot, zoom)
        if ref is None or anchor is None:
            continue
        r, t, k = ref
        h, y, _ = anchor
        height = size * np.median(k)
        test = np.r_[:3, len(h)-3:len(h)]
        inv = h[test].transpose(0, 2, 1)
        relation = inv @ r
        offset = (inv @ (t - y[test])[..., None])[..., 0]
        if (np.max(np.linalg.norm(offset, axis=1)) > 1.45 * height
                or np.max(np.linalg.norm(offset - np.median(offset, 0), axis=1)) > .15 * height
                or np.max(k) / np.min(k) > 1.04):
            continue
        from scipy.spatial.transform import Rotation, Slerp
        delta = Rotation.from_matrix(relation)
        if (np.max((delta.mean().inv() * delta).magnitude()) > np.deg2rad(17)
                or np.max(Rotation.from_matrix(h[1:] @ h[:-1].transpose(0, 2, 1)).magnitude()) > np.deg2rad(22)):
            continue
        hidden = np.arange(start, end)
        alpha = (hidden-start+1)/(end-start+1)
        # Interpolate the small change of grip, letting the measured hand drive the larger motion.
        grip = Slerp([0., 1.], delta[[2, 3]])(alpha).as_matrix()
        vector = offset[2] + alpha[:, None] * (offset[3]-offset[2])
        rotation = h[3:-3] @ grip
        pos = y[3:-3] + (h[3:-3] @ vector[..., None])[..., 0]
        scale = _scene_scale(area, hidden-int(area.get("inicio") or 0), shot)
        if scale is None or np.any(np.abs(scale / np.median(k) - 1) > .04) or np.min(pos[:, 2]) < .5 * height:
            continue
        # Reject jumps or hand swaps in world space. Do not mistake camera motion for hand motion.
        world_r = np.asarray(w["rotacao_camera"])[start-1:end+1]
        world_t = np.asarray(w["origem_camera"])[start-1:end+1]
        centers = (world_r @ np.vstack([t[2], pos, t[3]])[..., None])[..., 0] + world_t
        if (not np.isfinite(centers).all() or np.max(np.linalg.norm(np.diff(centers, axis=0), axis=1)) > .50 * height
                or np.max(np.linalg.norm(np.diff(centers, 2, axis=0), axis=1)) > .26 * height):
            continue
        # A hand is a noisy support, not a rigid measurement of the object. Calibrate
        # its weight with six *visible* pose pairs. Never fit it to the hidden segment.
        spread = np.linalg.norm(offset - np.median(offset, 0), axis=1).max() / height
        angle = (delta.mean().inv() * delta).magnitude().max()
        weight = 1 / (1 + (spread/.02)**2 + (angle/np.deg2rad(4))**2)
        side_r = np.asarray(w["rotacao_camera"])[sides]
        side_t = np.asarray(w["origem_camera"])[sides]
        ref_center = (side_r @ t[..., None])[..., 0] + side_t
        # A short bridge uses the chord. On longer gaps use damped endpoint velocities.
        u = alpha[:, None]
        step = end-start+1
        line = ref_center[2] + u * (ref_center[3] - ref_center[2])
        left = (ref_center[2]-ref_center[0]) / 2
        right = (ref_center[5]-ref_center[3]) / 2
        tangent = (ref_center[3]-ref_center[2])/step
        curve = step * u * (1-u) * ((1-u)*(left-tangent) - u*(right-tangent))
        correction = curve * np.clip((step-4)/4, 0, 1)
        if np.max(np.linalg.norm(correction, axis=1)) > .25 * height:
            continue
        predicted = line + correction
        if np.max(np.linalg.norm(predicted-centers[1:-1], axis=1)) > .32 * height:
            continue
        blend = predicted + weight*(centers[1:-1]-predicted)
        local_r = world_r[1:-1].transpose(0, 2, 1)
        pos = (local_r @ (blend-world_t[1:-1])[..., None])[..., 0]
        if np.min(pos[:, 2]) <= .5*height:
            continue
        ends = Rotation.from_matrix(side_r[2:4] @ r[2:4])
        orient = Slerp([0., 1.], ends)(alpha)
        shift = (orient.inv() * Rotation.from_matrix(world_r[1:-1] @ rotation)).as_rotvec()
        if np.max(np.linalg.norm(shift, axis=1)) > np.deg2rad(30):
            continue
        rotation = local_r @ (orient * Rotation.from_rotvec(weight * shift)).as_matrix()
        pos /= scale[:, None]
        pos[:, 2] /= zoom[hidden]
        rotation[:, 2] /= zoom[hidden, None]
        results.extend(dict(quadro=int(i), R=R.tolist(), t=p.tolist(), mao=name)
                       for i, R, p in zip(hidden, rotation, pos))
    return results


def bake_solids(data, *, enabled=True):
    """Store guides, derived from measurements without modifying them or opening cache files."""
    for area in data["areas"].values():
        lines = area.pop("_bordas_geometria", None)
        if not enabled or area.get("geometria") or area.get("tipo") != "objeto" or area.get("movimento") != "rigido":
            continue
        solid = _solid(area)
        if solid is None:
            continue
        vertices, faces, method = solid
        if not np.isfinite(vertices).all() or np.linalg.matrix_rank(vertices - vertices[0]) < 3:
            continue
        geometry = dict(vertices=vertices.tolist(), faces=faces, metodo=method, estimada=True)
        # Swift does not run the Blender alignment fit. Save the small fixed
        # guide in world coordinates once per shot, using the same source points.
        locked = []
        model = np.asarray(area.get("vertices") or area.get("pontos") or [], float)
        for row in area.get("fixo") or ():
            if row.get("estado") != "fixo" or not row.get("vertices"):
                continue
            target = np.asarray(row["vertices"], float)
            if (model.shape != target.shape or not np.isfinite(model).all() or not np.isfinite(target).all()
                    or len(model) < 3):
                continue
            r, factor, t = _fit(model, target)
            if np.isfinite(factor) and factor > 0:
                fixed = factor * vertices @ r.T + t
                lock = dict(tomada=row["tomada"], vertices=fixed.tolist())
                outside = _outside(data, area, row, fixed)
                if outside:
                    lock["quadros_fora"] = outside
                locked.append(lock)
        if locked:
            geometry["fixos"] = locked
        _refine_phone(data, area, geometry, lines)
        grip = _grip_support(data, area, geometry)
        if grip:
            geometry["apoio_mao"] = grip
        area["geometria"] = geometry
    return data
