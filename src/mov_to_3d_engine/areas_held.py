"""Objeto rígido levado na mão: um tamanho só na tomada e a distância que o recorte e a mão aceitam juntos.

Com a base tapada pelos dedos, o contorno encolhe e o objeto parece mais longe do que está. Aqui o recorte
diz quanto o desenho pode crescer em cada quadro, a mão da malha diz a que distância ele está e o tamanho,
igual em todos os quadros, liga os dois.
"""
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

from areas_rest import _area, _draw, _match, _Views

HANDS = (range(42, 65), range(78, 101))
GROW = np.linspace(-.5, .5, 21)          # crescimento do desenho na imagem, em log
SIZES = np.linspace(-.5, .5, 41)         # tamanho do objeto, em log
SHIFT = 10                               # ajuste do lugar na imagem, em pixels do recorte
IMAGE, TOUCH, STEP, SMOOTH = 24., 1.2, .02, 2.5       # peso do recorte, da mão e passo livre da distância por quadro


def _slide(image, mask, cover):
    """Melhor encaixe do desenho no recorte, andando até SHIFT pixels. O que a mão tapa não conta."""
    x, y, w, h = cv2.boundingRect(image)
    p = SHIFT
    pad = lambda m, v=0: cv2.copyMakeBorder(m, p, p, p, p, cv2.BORDER_CONSTANT, value=v)[y:y + h + 2 * p, x:x + w + 2 * p]
    clear = (cover == 0).astype(np.float32)
    seen = mask.astype(np.float32) * clear
    form = image[y:y + h, x:x + w].astype(np.float32)
    both = cv2.matchTemplate(pad(seen), form, cv2.TM_CCORR)
    drawn = cv2.matchTemplate(pad(clear), form, cv2.TM_CCORR)
    away = np.hypot(*np.mgrid[-p:p + 1, -p:p + 1]) / p
    score = both / np.maximum(drawn + seen.sum() - both, 1) - .02 * away
    j = np.unravel_index(score.argmax(), score.shape)
    return float(score[j]), (j[1] - p, j[0] - p)


def _path(cost, step):
    """Caminho mais barato na grade de distâncias, com troca suave de um quadro para o outro."""
    n, m = cost.shape
    total, back = cost[0].copy(), np.zeros((n, m), int)
    for i in range(1, n):
        way = total[:, None] + step
        back[i] = way.argmin(0)
        total = way[back[i], np.arange(m)] + cost[i]
    out = [int(total.argmin())]
    for i in range(n - 1, 0, -1):
        out.append(int(back[i, out[-1]]))
    return np.array(out[::-1]), float(total.min())


def _reach(points, hand, f):
    """Distância da mão e a do objeto no mesmo trecho da imagem; None se ela não o toca."""
    q = hand[hand[:, 2] > 1e-6]
    if len(q) < 20:
        return None
    u, v = q[:, :2] / q[:, 2:] * f, points[:, :2] / points[:, 2:] * f
    hull = cv2.convexHull(v.astype(np.float32))
    edge = .04 * np.linalg.norm(np.ptp(v, 0))
    low, high = v.min(0) - edge, v.max(0) + edge
    inside = ((u >= low) & (u <= high)).all(1)
    inside[inside] = [cv2.pointPolygonTest(hull, (float(a), float(b)), True) > -edge for a, b in u[inside]]
    if inside.sum() < 15 or inside.mean() < .1:
        return None
    near = np.argsort(np.linalg.norm(v - u[inside].mean(0), axis=1))[:max(8, len(v) // 6)]
    return np.median(q[inside, 2]), np.median(points[near, 2]), inside.mean()


def _solve(V, faces, R, t, f, c, shots_ok, views, key, rows, mesh, hands):
    """R, t na câmera física. Devolve tamanho, distância relativa, ajuste na imagem e medidas."""
    n, eye, zero = len(t), np.eye(3), np.zeros(3)
    fit, slide = np.full((n, len(GROW)), np.nan), np.zeros((n, len(GROW), 2))
    pull = [[] for _ in range(n)]
    for i in np.flatnonzero(shots_ok):
        X = V @ R[i].T + t[i]
        j = rows.get(i)
        for h in hands if j is not None else ():
            got = _reach(X, np.asarray(mesh[j][h], float), f[i])
            if got:
                pull[i].append((np.log(got[0] / got[1]), got[2]))
        if i % 2 or i >= len(views.bits[key][0]) or not views.bits[key][0][i].any():
            continue                    # a mão conta em todos os quadros; o recorte, em quadros alternados
        mask = views.mask(key, i)
        scale, (h, w) = mask.shape[1] / views.size[0], mask.shape
        x, y, bw, bh = cv2.boundingRect(mask)
        if _area(mask) < 150:
            continue
        cut = x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1      # sai pela borda: vale o encaixe, não o passo
        cover = views.front(key, i, mask.shape)
        for k in hands if j is not None else ():
            q = np.asarray(mesh[j][k], float)
            q = q[q[:, 2] > 1e-6]
            uv = np.rint((q[:, :2] / q[:, 2:] * f[i] + c) * scale).astype(int)
            uv = uv[((uv >= 0) & (uv < (w, h))).all(1)]
            print_ = np.zeros(mask.shape, np.uint8)
            print_[uv[:, 1], uv[:, 0]] = 1
            cover |= cv2.dilate(print_, np.ones((11, 11), np.uint8))
        cover &= 1 - mask
        for g, grow in enumerate(GROW):
            T = t[i] / [1, 1, np.exp(grow)]
            T[:2] /= np.exp(grow)
            image = _draw(X - t[i] + T, faces, (zero, eye, f[i], c), scale, mask.shape)
            if image is None or not image.any():
                continue
            if cut:
                fit[i, g] = _match(image, mask, cover)
                continue
            fit[i, g], move = _slide(image, mask, cover)
            slide[i, g] = np.array(move) / scale
    return fit, slide, pull


def _choose(fit, pull, live):
    """Tamanho e distância: a imagem depende só de tamanho/distância, então a grade dela serve a todos."""
    grid = np.linspace(-.8, .8, 65)                       # log da distância nova sobre a antiga
    top = np.nanmax(np.where(np.isfinite(fit), fit, 0), 1)
    lost = np.where(np.isfinite(fit), top[:, None] - fit, .5)
    lost[top == 0] = 0
    jump = (grid[:, None] - grid[None]) ** 2 / (2 * STEP ** 2)
    jump = np.minimum(jump, 40)
    best = None
    ids = np.flatnonzero(live)
    for size in SIZES:
        cost = np.zeros((len(ids), len(grid)))
        for r, i in enumerate(ids):
            if top[i]:
                cost[r] = IMAGE * np.interp(size - grid, GROW, lost[i], left=1, right=1)
            for want, part in pull[i]:
                e = (grid - want) / .08
                cost[r] += TOUCH * min(1, part * 3) * (np.sqrt(1 + e * e) - 1) / max(1, len(pull[i]))
        way, total = _path(cost, jump)
        if best is None or total < best[0]:
            best = total, size, grid[way]
    return best[1], best[2], ids


def _overlap(fit, i, grow):
    return np.interp(grow, GROW, np.nan_to_num(fit[i]))


def _profile_depth(z, pull):
    """Use sustained hand contact only. Reject a second hand crossing at another depth."""
    measured = np.full(len(z), np.nan)
    for i, candidates in enumerate(pull):
        if not candidates:
            continue
        values = [z[i] * np.exp(want) for want, _ in candidates]
        if max(values) > min(values) * 1.18:
            continue
        measured[i] = np.median(values)
    known = np.flatnonzero(np.isfinite(measured))
    if len(known) < max(12, .55 * len(z)):
        return None
    ids = np.arange(len(z))
    distance = np.minimum(
        ids - np.maximum.accumulate(np.where(np.isfinite(measured), ids, -100)),
        np.minimum.accumulate(np.where(np.isfinite(measured), ids, len(z)+100)[::-1])[::-1] - ids)
    depth = np.interp(ids, known, measured[known])
    depth = gaussian_filter1d(median_filter(depth, 5, mode="nearest"), 1.5, mode="nearest")
    return depth, np.clip(1 - distance / 8, 0, 1)


def _drink(data, rotations, centers, crop, vertices, contact, focal):
    """A sustained lip/neck match constrains depth. Keep the hand as a second support."""
    face = data["areas"].get("Rosto") or {}
    count = len(centers)
    if (face.get("inicio") or len(face.get("vertices", [])) not in (468, 478)
            or any(len(face.get(k, [])) != count for k in ("R","t","estado"))
            or not np.allclose(focal, data["focal_px"])):
        return []
    height = np.ptp(vertices[:,1])
    if height < 1e-6 or not np.isfinite(height):
        return []
    rim = vertices[vertices[:,1] <= vertices[:,1].min()+.04*height]
    if np.ptp(rim[:,0]) > .75*np.ptp(vertices[:,0]):
        return []
    lips = np.mean(np.asarray(face["vertices"])[[13,14]],axis=0)
    scale = next((x["fator"] for x in face.get("ajuste_cenario",[]) if x.get("aplicado")),1.)
    mouth = (np.asarray(face["R"]) @ lips + np.asarray(face["t"])) * scale
    mouth *= np.asarray(face.get("fator_apoio", np.ones(count)))[:,None]
    direction = rotations[:,:,1].copy()
    half = height/2
    tip = crop - half*direction
    good = ((mouth[:,2] > 0) & (tip[:,2] > 0) & contact &
            np.isin(face["estado"], ["medida","recuperada","reobservada"]))
    uv = lambda x: x[:,:2] / np.maximum(x[:,2:],1e-6)
    error = np.linalg.norm(uv(mouth)-uv(tip),axis=1)*crop[:,2]/height
    delta = mouth-centers
    good &= (error < .105) & (np.abs(delta[:,2]) < .85*height)
    good &= (np.sum(delta*direction,axis=1) < -.22*height)
    active = np.flatnonzero(good)
    changes = []
    for ids in np.split(active,np.flatnonzero(np.diff(active)>1)+1):
        if len(ids) < max(4,round(.13*data["fps"])):
            continue
        # A rigid cylinder rotates about the grip. The coordinates of the palm
        # within the bottle vary as fingers change grip, not its dimensions.
        axis = direction[ids]
        m = mouth[ids]
        offset = np.clip(np.linalg.norm(delta[ids],axis=1)-half, .12*height, .35*height)
        anchor = centers[ids] + axis*offset[:,None]
        ray = anchor-m
        angle = np.arctan2(ray[:,2],np.linalg.norm(ray[:,:2],axis=1))
        angle = gaussian_filter1d(median_filter(angle,3,mode="nearest"),1.4,mode="nearest")
        ramp = np.minimum(1.,(np.arange(len(ids))+1)/5)
        if ids[-1] != count-1:
            ramp = np.minimum(ramp,ramp[::-1])
        angle = np.clip(angle,-1.1,1.1)*ramp
        c,s = np.cos(angle),np.sin(angle)
        turn = rotations[ids].copy()
        turn[:,:,1] = axis*c[:,None]+turn[:,:,2]*s[:,None]
        turn[:,:,2] = np.cross(turn[:,:,0],turn[:,:,1])
        desired = m+turn[:,:,1]*half
        pivot = anchor-turn[:,:,1]*offset[:,None]
        proposal = .8*desired+.2*pivot
        proposal = centers[ids]+ramp[:,None]*(proposal-centers[ids])
        residual = np.linalg.norm(proposal-turn[:,:,1]*half-m,axis=1)
        previous = np.linalg.norm(centers[ids]-axis*half-m,axis=1)
        if np.median(residual) >= .75*np.median(previous):
            continue
        rotations[ids],centers[ids] = turn,proposal
        changes.extend(ids.tolist())
    return changes


def refine_held(data, cache, mesh_path, log=print):
    """Muda data. Objeto parado, sem recorte ou que a mão quase não toca fica como está."""
    world, mesh_path = data.get("mundo") or {}, Path(mesh_path)
    if not cache or not mesh_path.is_file() or len(set(world.get("tomada") or [])) != 1:
        return
    chosen = [k for k, a in data["areas"].items()
              if a.get("tipo") == "objeto" and a.get("recorte") and not a.get("inicio")
              and not a.get("malha_parcial") and "transporte" not in (a.get("geometria") or {})
              and "na_mao" not in (a.get("geometria") or {})
              and "R" in (a.get("geometria") or {}) and a["geometria"].get("faces") and a.get("t")
              and not any(r.get("estado") == "fixo" or "movel_desde" in r for r in a.get("fixo") or [])
              and all(x is not None for x in a["geometria"]["t"])]
    if not chosen:
        return
    from areas_body import skin
    from areas_place import place
    try:
        views = _Views(data, cache)
        with np.load(mesh_path, allow_pickle=False) as z:
            z = dict(z)
        own = np.asarray(skin(z).argmax(1)).ravel()
    except (OSError, ValueError, KeyError, RuntimeError):
        return
    hands = [np.flatnonzero(np.isin(own, h))[::3] for h in HANDS]
    rows = {int(t): j for j, t in enumerate(z["linhas"][:, 0])}
    C, cam, f, c = (np.asarray(world[k], float) for k in ("origem_camera", "rotacao_camera", "focal_px", "centro_px"))
    zoom = f / data["focal_px"]
    placed = place(data)["areas"]
    for key in chosen:
        a, b = data["areas"][key], placed[key]
        n = len(a["estado"])
        live = np.array([s != "ausente" for s in a["estado"]])
        if n != len(C) or live.sum() < 12 or not live.all():
            continue
        g = a["geometria"]
        k = np.asarray(b["tamanho_quadro"], float)
        if not np.isfinite(k).all() or k.min() <= 0:
            continue
        # Objeto rígido tem um tamanho só. Tamanho e distância na mesma razão dão a mesma imagem.
        one = float(np.median(k))
        V = np.asarray(g["vertices"], float) * one
        lens = np.stack([np.ones(n), np.ones(n), zoom], 1)
        R, t = np.asarray(b["R"], float) * lens[:, :, None], np.asarray(b["t"], float) * lens
        # A silhouette can enter late or leave early. Never infer a pose across
        # missing data, and never let padding at zero depth enter the log solver.
        ids_ok = np.flatnonzero(live & ~np.isin(np.arange(n), g.get("sem_suporte", [])) & (t[:, 2] > 1e-6))
        if len(ids_ok) < 12 or np.any(np.diff(ids_ok) != 1):
            continue
        span = slice(ids_ok[0], ids_ok[-1]+1)
        if len(ids_ok) != n and g.get("metodo") != "perfil":
            continue
        if not np.isfinite(t).all():
            continue
        first, t = t, t * (one / k)[:, None]
        live[:] = False
        live[span] = True
        fit, slide, pull = _solve(V, [list(q) for q in g["faces"]], R, t, f, c, live, views, key, rows, z["malha"], hands)
        full_t = t.copy()
        fit, slide, pull = fit[span], slide[span], pull[span]
        first, t, live = first[span], t[span], live[span]

        held, seen = np.array([bool(p) for p in pull]), np.isfinite(fit).any(1)
        if held.mean() < .5 or seen.sum() < 24:
            continue
        # Primeiro a escala geral, que não muda a imagem; a busca fina parte já perto da mão.
        near = float(np.median([np.median([p[0] for p in pull[i]]) for i in np.flatnonzero(held)]))
        near = near if abs(near) > .3 else 0.
        V, t = V * np.exp(near), t * np.exp(near)
        pull = [[(want - near, part) for want, part in p] for p in pull]
        size, away, ids = _choose(fit, pull, live)
        # a distância inteira anda macia, não só a correção: o vaivém lido da silhueta não é da mão
        deep = np.log(t[:, 2])
        away = gaussian_filter1d(median_filter(deep + away, 7, mode="nearest"), SMOOTH, mode="nearest") - deep
        grow = size - away
        move = np.array([[np.interp(grow[i], GROW, slide[i, :, d]) for d in (0, 1)] if seen[i] else [np.nan] * 2 for i in ids])
        good = np.flatnonzero(seen)
        move = np.stack([np.interp(ids, good, move[good, d]) for d in (0, 1)], 1)
        move = gaussian_filter1d(median_filter(move, (7, 1), mode="nearest"), 3, axis=0, mode="nearest")
        new = t * np.exp(away)[:, None]
        new[:, :2] += move * new[:, 2:] / f[span, None]
        gap = lambda e: np.median([abs(np.median([p[0] for p in pull[i]]) - e[i]) for i in np.flatnonzero(held)])
        was, now = gap(np.log(first[:, 2] / t[:, 2])), gap(away)
        old_fit = np.median([_overlap(fit, i, 0.) for i in good])
        new_fit = np.median([_overlap(fit, i, grow[i]) for i in good])
        world_step = lambda x: np.median(np.linalg.norm(np.diff(np.einsum("nij,nj->ni", cam[span], x) + C[span], 2, axis=0), axis=1))
        grown = float(np.exp(near + size)) * one / k[span.start]
        shake = world_step(first), world_step(new) / grown
        if now > .8 * was or new_fit < old_fit - .01 or shake[1] > 1.3 * shake[0] + 5e-4:
            log(f"{key}: distância da mão mantida ({was:.3f} para {now:.3f}, recorte {old_fit:.3f} para {new_fit:.3f}, tremor {shake[0]*1000:.1f} para {shake[1]*1000:.1f} mm)")
            continue
        scale = one * float(np.exp(near + size))
        if g.get("metodo") == "perfil" and "sem_suporte" in g:
            contact = _profile_depth(t[:, 2], pull)
            if contact is not None:
                depth, weight = contact
                # Keep the measured outline in the video. The orbital view and
                # exports share the same solid, with a single size per shot.
                candidate = new * (1 + weight[:, None] * (depth[:, None] / new[:, 2:] - 1))
                cost = gap(np.log(candidate[:, 2] / t[:, 2]))
                if cost < now and world_step(candidate) <= 1.3 * world_step(first) + 5e-4:
                    new, now = candidate, cost
                    shake = shake[0], world_step(new) / grown
                    crop = full_t.copy() * (scale / one)
                    # Suppress short changes in apparent length at the same image centre.
                    z0 = crop[span, 2]
                    smooth = gaussian_filter1d(median_filter(z0, 5, mode="nearest"), 1.25, mode="nearest")
                    crop[span] *= np.clip(smooth / z0, .95, 1.05)[:, None]
                    g["vista_recorte"] = crop.tolist()
        full_t[span] = new
        new = full_t
        if a.get("nome") == "bottle" and "vista_recorte" in g:
            touching = np.zeros(n, bool)
            touching[span] = held
            measured = R.copy()
            ids = _drink(data, R, new, crop, V * np.exp(size), touching, f)
            if ids:
                g["giro_recorte"] = measured.tolist()
                g["inclinacao_estimada"] = ids
                g["vista_recorte"] = crop.tolist()
        turn = np.einsum("nij,njk->nik", cam, R)
        spot = np.einsum("nij,nj->ni", cam, new) + C
        local = (new / lens).tolist()
        g.update(vertices=(np.asarray(g["vertices"], float) * scale).tolist(), t=local, R=(R / lens[:, :, None]).tolist(),
                 na_mao=dict(tamanho=round(grown, 3), distancia=[round(float(was), 3), round(float(now), 3)],
                             recorte=[round(float(old_fit), 3), round(float(new_fit), 3)]))
        for name in ("fixos", "apoio_mao", "continuidade"):
            g.pop(name, None)
        a.update(pontos=(np.asarray(a["pontos"], float) * scale).tolist(), t=local, centro=local, R=g["R"], fixo=[])
        if "mundo" in a:
            a["mundo"] = dict(base=turn.tolist(), origem=spot.tolist(), centro=spot.tolist())
        for name in ("ajuste_cenario", "fator_apoio", "ancoras_locais"):
            a.pop(name, None)
        far = a.get("distancia_camera")
        if far:
            reach = np.linalg.norm(new, axis=1)
            far.update(valor=reach.tolist(), relativa=(reach / reach[span.start]).tolist())
        log(f"{key}: na mão, tamanho {grown:.2f}, distância até a mão de {was*100:.0f}% para {now*100:.0f}%, "
            f"recorte de {old_fit:.2f} para {new_fit:.2f}, tremor de {shake[0]*1000:.1f} para {shake[1]*1000:.1f} mm")
