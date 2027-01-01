"""Põe malha, esqueleto, mãos, rosto e objetos do corpo na mesma distância da câmera.

Cada camada nasce com uma régua própria. Todas projetam certo na imagem, porque andar ao longo do raio da
câmera não muda o pixel, mas de lado elas se separam. A cena dá a escala (uma por tomada, pois a pessoa não
muda de tamanho) e a malha dá a distância de cada quadro. Tudo aqui é só escala a partir da câmera.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

PARTS = ("head", "face", "hand", "arm", "foot", "leg", "cabeca", "cabeça", "rosto", "mao", "mão", "pe", "pé", "braco", "braço", "perna")
NEAR = .04          # distância máxima do corpo na imagem, em fração da altura dele
HELD = .08          # idem, do objeto até a mão que o segura
TORSO = (11, 12, 23, 24)


def steady(times, values, shots):
    """Tira tranco de um quadro sem misturar tomadas."""
    out = np.log(values)
    for s in np.unique(shots[times]):
        q = np.flatnonzero(shots[times] == s)
        if len(q) > 4:
            out[q] = gaussian_filter1d(median_filter(out[q], 5, mode="nearest"), 1.5, mode="nearest")
    return np.exp(out)


def key_of(world):
    return next((k for k in ("pontos3d", "pontos_vivos", "centro", "origem") if k in world), None)


def unite(result, z, settle=None):
    """Muda result e devolve a malha na escala da cena. Sem medida suficiente, não mexe na tomada.

    settle: ajuste da malha já no lugar, antes de mãos e objetos irem para a distância dela.
    """
    w, areas = result["mundo"], result["areas"]
    C, R, f, shots = (np.asarray(w[k]) for k in ("origem_camera", "rotacao_camera", "focal_px", "tomada"))
    middle = np.asarray(result["tamanho"]) / 2
    frames = z["linhas"][:, 0].astype(int)
    row = {int(t): j for j, t in enumerate(frames)}
    # Predictions can receive a scale. Only measurements can determine it.
    from areas_quality import classes
    inferred_mesh = set(result.get("polimento",{}).get("oclusoes", ()))
    observed = {id(a):np.array([v in ("medidos","deteccoes","retomados","reobservados")
                                 for v in classes(a)],bool) for a in areas.values() if "estado" in a}

    def seen(a, i, t):
        """Pontos do alvo na câmera do quadro t."""
        P = np.asarray(a["mundo"][key_of(a["mundo"])][i], float).reshape(-1, 3)
        q = (P - C[t]) @ R[t]
        return np.where((np.isfinite(q).all(1) & (q[:, 2] > 1e-9))[:, None], q, np.nan)

    def flat(q, t):
        return q[:, :2] / q[:, 2:] * f[t] + middle

    body = areas["Corpo"]
    start = int(body.get("inicio", 0))
    trunk = {}
    for t, j in row.items():
        i = t - start
        if not 0 <= i < len(body["estado"]) or not observed[id(body)][i] or t in inferred_mesh:
            continue
        q, J = seen(body, i, t)[list(TORSO)], np.asarray(z["juntas"][j], float)
        q, J = q[np.isfinite(q).all(1)], J[J[:, 2] > 0]
        if len(q) < 3 or not len(J):
            continue
        near = np.linalg.norm(flat(q, t)[:, None] - flat(J, t)[None], axis=2).argmin(1)
        trunk[t] = np.median(q[:, 2]), np.median(J[near, 2])
    scale = np.ones(len(frames))
    done = set()
    for s in np.unique(shots[frames]):
        v = [a / b for t, (a, b) in trunk.items() if shots[t] == s]
        if len(v) >= 4:
            scale[shots[frames] == s] = np.median(v)
            done.add(int(s))
    if not done:
        return z
    z = dict(z)
    for k in ("malha", "juntas", "origin"):
        z[k] = np.multiply(z[k], scale.reshape(-1, *[1] * (z[k].ndim - 1)),
                           out=np.empty_like(z[k]), casting="unsafe")
    z["pose"] = z["pose"].copy()
    z["pose"][:, :, [0, 1, 2, 7]] *= scale[:, None, None].astype(z["pose"].dtype)
    z["escala"] = scale.astype(np.float32)

    from areas_consensus import refine
    torso = [5,6,9,10] if z["juntas"].shape[1] > 10 else slice(None)
    old = z["juntas"][:,torso,2].mean(1)
    z = refine(result,z,trunk)
    if settle:
        z = settle(z)
    for t,(a,b) in trunk.items():
        j = row[t]
        trunk[t] = a,b+(z["juntas"][j,torso,2].mean()-old[j])/scale[j]
    skin = {}

    def outline(t):
        if t not in skin:
            V = np.asarray(z["malha"][row[t]], float)
            V = V[V[:, 2] > 1e-6]
            p = flat(V, t)
            skin[t] = np.ascontiguousarray(p.T), V[:, 2], np.ptp(p[:, 1])
        return skin[t]

    def surface(t, uv):
        """Distância da pele da frente junto de cada ponto da imagem; nan longe do corpo."""
        p, d, tall = outline(t)
        r = NEAR * tall
        out = np.full(len(uv), np.nan)
        for n, x in enumerate(uv):
            if np.isfinite(x).all():
                dx, dy = p[0]-x[0], p[1]-x[1]
                q = dx*dx + dy*dy < r*r
                if np.count_nonzero(q) >= 5:
                    depths = d[q]
                    pos = .1 * (len(depths) - 1)
                    lo = int(pos)
                    depths.partition((lo, lo + 1))
                    out[n] = depths[lo] + (pos - lo) * (depths[lo+1] - depths[lo])
        return out

    report, hands = {}, []

    def is_part(name, a):
        return a["tipo"] != "objeto" or name.lower().split("_")[0].split(" ")[0] in PARTS

    def grip(t, uv):
        """Distância da mão já unida mais próxima na imagem; nan se nenhuma está perto."""
        best = HELD * outline(t)[2], np.nan
        for a in hands:
            i = t - int(a.get("inicio", 0))
            if 0 <= i < len(a["estado"]) and observed[id(a)][i]:
                q = seen(a, i, t)
                gap = np.nanmin(np.linalg.norm(flat(q, t) - uv[0], axis=1), initial=np.inf)
                if gap < best[0]:
                    best = gap, np.nanmedian(q[:, 2])
        return np.full(len(uv), best[1])

    # primeiro o corpo e suas partes; depois os objetos, que podem estar presos a uma mão já no lugar
    for name, a in sorted(areas.items(), key=lambda row: not is_part(*row)):
        if a["tipo"] not in ("corpo", "rosto", "mao", "objeto") or key_of(a.get("mundo") or {}) is None:
            continue
        part = is_part(name, a)
        begin, n = int(a.get("inicio", 0)), len(a["estado"])
        time = begin + np.arange(n)
        free = np.isin(shots[time], list(done))
        for r in a.get("fixo", []):
            if r["estado"] == "fixo" or "movel_desde" in r:
                free &= (shots[time] != r["tomada"]) | (time >= r.get("movel_desde", len(shots)))
        live = np.array([i for i in np.flatnonzero(free) if a["estado"][i] != "ausente"], int)
        at, own, goal = [], [], []
        evidence = live[observed[id(a)][live]]
        for i in evidence:
            t = int(time[i])
            if t in inferred_mesh:
                continue
            if a is body:
                if t in trunk:
                    at.append(i), own.append(trunk[t][0]), goal.append(trunk[t][1] * scale[row[t]])
                continue
            if t not in row:
                continue
            q = seen(a, i, t)
            if "visivel" in a and np.shape(a["visivel"][i]) == (len(q),):
                q = q[np.asarray(a["visivel"][i], bool)]
            d = (surface if part else grip)(t, flat(q, t))
            k = np.isfinite(d)
            if k.any() and k.mean() >= .5:
                at.append(i), own.append(np.median(q[k, 2])), goal.append(np.median(d[k]))
        if not len(evidence) or len(at) < max(3, .6 * len(evidence)):
            continue
        at, own, goal = np.array(at), np.array(own), np.array(goal)
        gap = np.median(goal / own)
        if not part and abs(np.log(gap)) > np.log(1.6):
            continue                    # passa na frente da mão, mas não está nela
        ratio = steady(time[at], goal, shots) / own
        factor = np.ones(n)
        for s in np.unique(shots[time[live]]):
            i, q = live[shots[time[live]] == s], shots[time[at]] == s
            if q.any():
                factor[i] = np.exp(np.interp(i, at[q], np.log(ratio[q])))
        world, key = a["mundo"], key_of(a["mundo"])
        for k in {key, "centro", "origem", "pontos3d", "pontos_vivos"} & set(world):
            P = np.asarray(world[k], float)
            lead = (-1, *[1] * (P.ndim - 1))
            centre = C[time].reshape(n, *[1] * (P.ndim - 2), 3)
            world[k] = centre + (P - centre) * factor.reshape(lead)
        if "base" in world:
            world["base"] = np.asarray(world["base"], float) * factor[:, None, None]
        a["fator_apoio"] = np.asarray(a.get("fator_apoio", np.ones(n)), float) * factor
        if part and (a["tipo"] == "mao" or name.lower().startswith(("hand", "mao", "mão"))):
            hands.append(a)
        report[name] = round(float(1 / gap), 3)
    body["distancia_malha"] = dict(quadros=frames.tolist(), meio=np.median(z["malha"][:, :, 2], 1).tolist(),
                                   frente=np.quantile(z["malha"][:, :, 2], .25, 1).tolist())
    result["polimento"] = {**result.get("polimento", {}), "distancia": dict(
        escala=[round(float(np.median(scale[shots[frames] == s])), 4) for s in sorted(done)], antes=report)}
    print("Distância unida à malha: " + ", ".join(f"{k} {v:.2f}" for k, v in report.items()))
    return z


LIMBS = dict(Hand=range(15, 23), Foot=range(27, 33), Arm=range(11, 17))


def redundant(areas, keep=()):
    """Mão, braço ou pé solto que a malha do corpo já traz, medido pior e desenhado de novo. Só vale na busca automática."""
    bodies = [b for b in areas.values() if b.get("tipo") == "corpo" and b.get("mhr")]
    found = []
    for name, area in areas.items():
        joints = LIMBS.get(name.split("_")[0])
        if joints is None or name in keep or area.get("tipo") != "objeto" or not len(area.get("caixas", ())):
            continue
        for body in bodies:
            p, first = np.asarray(body["pontos2d"], float), int(body.get("inicio") or 0)
            hits = 0
            for f, x0, y0, x1, y1 in (r[:5] for r in area["caixas"]):
                i = int(f) - first
                if 0 <= i < len(p):
                    q, w, h = p[i, list(joints), :2], (x1 - x0) / 2, (y1 - y0) / 2    # a caixa pega só parte do pé
                    hits += bool(((q >= (x0 - w, y0 - h)) & (q <= (x1 + w, y1 + h))).all(axis=1).any())
            if hits >= .4 * len(area["caixas"]):    # quem passa por perto só de relance continua
                found.append(name)
                break
    return found


def off_feet(data, cache):
    """Dedo do pé lido como mão: quadro cujas juntas caem dentro do recorte de um pé sai do rastro.

    O recorte do pé não inclui a mão que passa na frente dele, então a mão de verdade fica de fora.
    """
    from areas_rest import _Views
    feet = {k: a for k, a in data["areas"].items() if a.get("nome") == "foot" and a.get("recorte")}
    if not feet:
        return []
    try:
        views = _Views({**data, "areas": feet}, cache)
    except (OSError, ValueError, KeyError):
        return []
    removed = []
    for name, area in list(data["areas"].items()):
        if area.get("tipo") != "mao":
            continue
        live = (area.get("mundo") or {}).get("pontos3d")
        for j, state in enumerate(area["estado"]):
            if state == "ausente":
                continue
            i = j + int(area.get("inicio") or 0)
            points = np.asarray(area["pontos2d"][j], float)[:, :2]
            for key in feet:
                if i >= len(views.bits[key][0]):
                    continue
                mask = views.mask(key, i)
                q = np.rint(points * mask.shape[1] / data["tamanho"][0]).astype(int)
                q = q[((q >= 0) & (q < mask.shape[::-1])).all(1)]
                if mask[q[:, 1], q[:, 0]].sum() < .6 * len(points):
                    continue
                for seq in (area["pontos2d"], area["pontos3d"], live):
                    if seq and j < len(seq) and seq[j]:
                        seq[j] = np.zeros_like(seq[j], float).tolist()
                area["estado"][j] = "ausente"
                area.setdefault("sobre_o_pe", []).append(i)
                break
        if area.get("sobre_o_pe") and all(s == "ausente" for s in area["estado"]):
            del data["areas"][name]
            removed.append(name)
    return removed
