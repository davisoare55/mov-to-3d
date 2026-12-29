"""Alinhamento opcional da cena, por tomada. Não altera as coordenadas do contrato.

Quem lê aplica: p_alinhado = rotacao @ (p - origem). A convenção continua X direita,
Y baixo, Z frente, com o plano de apoio em Y = 0.
Automático só com plano horizontal amplo, sem cena abaixo dele e reconhecido na imagem como chão.
Uma cama ou mesa passa na geometria e nos pés, por isso esses sinais sozinhos não bastam.
Sem piso nem mesa, by_gravity() nivela pela gravidade lida na imagem (areas_gravity).
Quando o piso aparece pouco (vídeo de mesa), level() nivela pela mesa reconhecida e mede a altura
do piso nos pedaços visíveis. Sem piso medido o estado é "horizonte": rotação certa, altura na mesa.
"""
import numpy as np

GROUND = ("floor", "pavement", "grass", "road", "soccer field")    # "ground" quase não é reconhecido pelo modelo; gramado de estádio só pelo nome do campo
WORDS = dict(floor="piso", pavement="calçada", grass="gramado", road="rua", **{"soccer field": "campo"})
LEVEL = ("table",)                                 # serve de nível, nunca de piso
UP = np.array([0., -1., 0.])
LIMIT = np.cos(np.radians(60))


def dense_points(result, data, depth, step=14):
    """Amostra das profundidades no mundo, sem as pessoas. Devolve pontos, tomada, quadro e pixel."""
    from areas_solve import Lens
    lens = Lens(result["tamanho"], result["focal_px"])
    w, h = lens.c * 2
    u, v = np.meshgrid(np.arange(step/2, w, w/64), np.arange(step/2, h, h/40))
    uv = np.column_stack((u.ravel(), v.ravel()))
    rows = []
    bodies = [data["body"], *data.get("bodies_extra", [])] if "body" in data else []
    faces = [data["face"], *data.get("faces_extra", [])] if "face" in data else []
    for i, f in enumerate(depth.f):
        keep = np.ones(len(uv), bool)
        for people in (bodies, faces):
            for p in people:
                q = p[f][:, :2]
                if np.isfinite(q).all():
                    a, b = q.min(0), q.max(0)
                    pad = .12 * (b - a).max()
                    keep &= ~((uv > a - pad) & (uv < b + [pad, 0])).all(1)
        z = depth.raw(i, uv) * depth.scale[i]
        keep &= np.isfinite(z) & (z > 0)
        rows.append((to_world(result, lens.ray(uv[keep]) * z[keep, None], f), np.full(keep.sum(), f), uv[keep]))
    P, F, U = (np.concatenate(x) for x in zip(*rows))
    return P, np.asarray(result["mundo"]["tomada"])[F], F, U


def to_world(result, p, f):
    m = result["mundo"]
    q = np.asarray(p, float).copy()
    q[..., 2] *= m["focal_px"][f] / result["focal_px"]
    return q @ np.asarray(m["rotacao_camera"][f]).T + m["origem_camera"][f]


def fit_plane(P, up, tol, rounds=400, limit=LIMIT):
    """RANSAC determinístico. Normal para cima e sem ficar quase vertical."""
    if len(P) < 60:
        return None
    rng = np.random.default_rng(0)
    T = P[rng.integers(0, len(P), (rounds, 3))]
    N = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    size = np.linalg.norm(N, axis=1)
    ok = size > 1e-12
    N, T = N[ok] / size[ok, None], T[ok, 0]
    N *= np.where(N @ up < 0, -1, 1)[:, None]
    ok = N @ up > limit
    if not ok.any():
        return None
    N, T = N[ok], T[ok]
    # Blocos limitam o pico de memória. Em empate vale o primeiro plano.
    best = -1
    offset = np.einsum("ij,ij->i", N, T)
    for j in range(0, len(N), 32):
        residual = P @ N[j:j+32].T
        residual -= offset[j:j+32]
        np.abs(residual, out=residual)
        mask = residual < tol
        counts = mask.sum(0)
        i = counts.argmax()
        if counts[i] > best:
            best, inside = counts[i], mask[:, i].copy()
    for _ in range(4):
        c = P[inside].mean(0)
        n = np.linalg.svd(P[inside] - c, full_matrices=False)[2][2]
        n = n if n @ up > 0 else -n
        new = np.abs((P - c) @ n) < tol
        if new.sum() < 40 or (new == inside).all():
            break
        inside = new
    return (n, c, inside) if n @ up > limit else None


def camera_axes(result, shot):
    """Alto e frente da imagem no início da tomada. A gravidade não é medida."""
    f = int(np.flatnonzero(np.asarray(result["mundo"]["tomada"]) == shot)[0])
    R = np.asarray(result["mundo"]["rotacao_camera"][f])
    return R @ UP, R[:, 2], np.asarray(result["mundo"]["origem_camera"][f])


def transform(n, front, eye, c):
    """Y para baixo ao longo do plano; Z na direção em que a câmera olha; origem sob a câmera."""
    y = -n
    z = front - (front @ y) * y
    if np.linalg.norm(z) < .15:       # câmera quase a pino: usa o lado de cima da imagem
        z = np.cross([1., 0., 0.], y)
    z /= np.linalg.norm(z)
    return np.stack([np.cross(y, z), y, z]), eye - ((eye - c) @ n) * n


def candidate(result, cloud, shot):
    """Plano horizontal amplo e mais baixo da tomada, ainda sem nome."""
    P, S, F, _ = cloud
    k = S == shot
    if k.sum() < 200:
        return None
    up, front, eye = camera_axes(result, shot)
    p = P[k]
    reach = np.median(np.linalg.norm(p - eye, axis=1))
    # Tolerância acompanha a distância mediana, pois a escala é estimada.
    tol = .03 * reach
    pool = np.ones(len(p), bool)
    for _ in range(3):                # retira paredes e móveis até achar o plano mais baixo
        fit = fit_plane(p[pool], up, tol)
        if fit is None:
            return None
        n, c, _ = fit
        side = (p - c) @ n
        below = float((side < -2.5 * tol).mean())
        if below <= .04:
            break
        pool = side < -tol
    inside = np.abs(side) < tol
    frames = np.unique(F[k])
    seen = np.mean([(inside & (F[k] == f)).sum() >= .06 * (F[k] == f).sum() for f in frames])
    return dict(n=n, c=c, tol=tol, inside=np.flatnonzero(k)[inside], apoio=float(inside.mean()), abaixo=below,
                quadros=float(seen), altura=float((eye - c) @ n), eixos=(up, front, eye))


def refine_floor(plan, cloud, result, named, names):
    """Reduz influência das bordas e dos pés de móveis sobre o plano amplo.
    Mantém o candidato inicial se outros quadros não confirmarem a melhora.
    """
    P, _, F, _ = cloud
    ids = plan["inside"]
    p, f = P[ids], F[ids]
    # Retém só o piso reconhecido, sem deixar a geometria decidir sozinha
    # se os pontos de parede, rodapés e móveis são referências de validação.
    frame = named["quadro"]
    d = next(d for word,d in names if word == named["nome"] and frame in d["frames"])
    j = list(d["frames"]).index(frame)
    h,w = map(int,d["shape"])
    mask = np.zeros((h,w),bool)
    for obj,packed in zip(d["obj"],d["obj_masks"]):
        if int(obj[0]) == j and obj[2] >= .5:
            mask |= np.unpackbits(packed,count=h*w).reshape(h,w).astype(bool)
    m = result["mundo"]
    size = np.asarray(result["tamanho"],float)
    local = (p - m["origem_camera"][frame]) @ np.asarray(m["rotacao_camera"][frame])
    uv = local[:,:2] / np.maximum(local[:,2:],1e-9) * m["focal_px"][frame] + size/2
    ok = (local[:,2] > 0) & (uv >= 0).all(1) & (uv < size).all(1)
    x,y = (uv[ok]/size*[w,h]).astype(int).T
    ok[ok] = mask[y,x]
    p,f = p[ok],f[ok]
    frames = np.unique(f)
    if len(frames) < 3:
        return
    train = np.isin(f, frames[::2])
    if min(train.sum(), (~train).sum()) < 60:
        return
    q = p[train]
    n, c = plan["n"], plan["c"]
    for _ in range(4):
        residual = (q - c) @ n
        med = np.median(residual)
        sigma = 1.4826 * np.median(np.abs(residual - med))
        near = np.abs(residual - med) <= max(.12 * plan["tol"], 2.5 * sigma)
        if near.mean() < .65:
            return
        clean = q[near]
        c = clean.mean(0)
        _, width, axes = np.linalg.svd(clean - c, full_matrices=False)
        if width[1] < 2 * plan["tol"] * np.sqrt(len(clean)):
            return
        n = axes[-1] if axes[-1] @ plan["n"] > 0 else -axes[-1]
    up, _, eye = plan["eixos"]
    if n @ up <= LIMIT or n @ plan["n"] < np.cos(np.radians(3)) or (eye-c) @ n <= 0:
        return
    test = p[~train]
    before = np.abs((test - plan["c"]) @ plan["n"])
    after = np.abs((test - c) @ n)
    if np.median(after) + .001 * plan["tol"] >= np.median(before) or np.quantile(after,.9) > np.quantile(before,.9):
        return
    plan.update(n=n, c=c, ajuste=dict(quadros_teste=frames[1::2].tolist(),
               pontos_teste=len(test), mediana_antes=float(np.median(before)), mediana_depois=float(np.median(after))))


def feet(result, plan, shot):
    """Distância dos tornozelos medidos ao plano, em alturas de corpo. Só apoio, nunca prova."""
    out = []
    shots = result["mundo"]["tomada"]
    for a in result["areas"].values():
        if a["tipo"] != "corpo":
            continue
        P, vis = np.asarray(a["mundo"]["pontos3d"], float), np.asarray(a["visivel"], bool)
        for i, state in enumerate(a["estado"]):
            if shots[i + a.get("inicio", 0)] != shot or state == "ausente" or not vis[i][[27, 28]].any():
                continue
            size = np.ptp(P[i] @ plan["n"])
            if size > 0:
                out.append(min((P[i][j] - plan["c"]) @ plan["n"] for j in (27, 28) if vis[i][j]) / size)
    return float(np.median(out)) if len(out) >= 5 else None


def best_views(cloud, plan):
    """Os dois quadros em que o plano ocupa mais lugar."""
    f, many = np.unique(cloud[2][plan["inside"]], return_counts=True)
    return sorted(int(v) for v in f[np.argsort(-many)[:2]])


def is_ground(named):
    """O plano é o chão reconhecido quando os dois coincidem, ou quando todo o chão visto cai nele.
    No segundo caso o plano pode sobrar para fora da máscara: acostamento de terra, grama ao lado da rua.
    """
    a, b = named["plano_no_chao"], named["chao_no_plano"]
    return min(a, b) >= .5 or (b >= .9 and a >= .2 and named["pontos"] >= 40)


def near_ground(named):
    """Todo o piso reconhecido cai no plano, mas o plano sobra muito para fora da máscara.
    Sozinho não basta; com a gravidade concordando (outra medida, que não usa a profundidade) basta."""
    return bool(named) and named["chao_no_plano"] >= .9 and named["pontos"] >= 40


def named_ground(result, cloud, plan, names, shot):
    """Fração do plano dentro de máscaras de chão e das máscaras dentro do plano."""
    P, S, F, U = cloud
    size = np.asarray(result["tamanho"], float)
    inside = np.zeros(len(P), bool)
    inside[plan["inside"]] = True
    # A máscara vale no quadro dela. O plano é levado a esse quadro pela câmera resolvida.
    best = None
    m = result["mundo"]
    for word, d in names or []:
        if word not in GROUND:
            continue
        h, w = map(int, d["shape"])
        for j, f in enumerate(map(int, d["frames"])):
            if m["tomada"][f] != shot:
                continue
            mask = np.zeros((h, w), bool)
            for obj, packed in zip(d["obj"], d["obj_masks"]):
                if int(obj[0]) == j and obj[2] >= .5:
                    mask |= np.unpackbits(packed, count=h * w).reshape(h, w).astype(bool)
            if mask.mean() < .02:
                continue
            near = F == F[S == shot][np.abs(F[S == shot] - f).argmin()]
            q = (P[near] - m["origem_camera"][f]) @ np.asarray(m["rotacao_camera"][f])
            uv = q[:, :2] / np.maximum(q[:, 2:], 1e-9) * m["focal_px"][f] + size / 2
            ok = (q[:, 2] > 0) & (uv >= 0).all(1) & (uv < size).all(1)
            x, y = (uv[ok] / size * [w, h]).astype(int).T
            on, flat = mask[y, x], inside[near][ok]
            if on.sum() < 12 or flat.sum() < 12:
                continue
            score = dict(nome=word, quadro=f, plano_no_chao=float(on[flat].mean()), chao_no_plano=float(flat[on].mean()),
                         pontos=int(on.sum()))
            if best is None or min(score["plano_no_chao"], score["chao_no_plano"]) > min(best["plano_no_chao"], best["chao_no_plano"]):
                best = score
    return best


def chosen(result, cloud, name):
    """Plano da superfície marcada, medido na profundidade do quadro-chave mais próximo."""
    area = result["areas"].get(name)
    if area is None or area["tipo"] != "superficie":
        raise ValueError(f"O plano escolhido para o chão não existe: {name}")
    import cv2
    good = [i + int(area.get("inicio", 0)) for i, s in enumerate(area["estado"]) if s in ("medida", "marcada")]
    if not good:
        return None
    shots = np.asarray(result["mundo"]["tomada"])
    shot = int(shots[good[0]])
    for row in area.get("fixo",[]):
        if row["tomada"]==shot and row["estado"]=="fixo":
            v=np.asarray(row["vertices"])
            n=np.cross(v[1]-v[0],v[3]-v[0])
            if np.linalg.norm(n)>1e-9:
                return shot,n/np.linalg.norm(n),v.mean(0),dict(quadro=good[0],pontos=4),None
    if cloud is not None:
        P, S, F, U = cloud
        for f in sorted(set(good) & set(F.tolist())):
            q = np.asarray(area["vertices"]) @ np.asarray(area["R"][f - int(area.get("inicio", 0))]).T + area["t"][f - int(area.get("inicio", 0))]
            hull = (q[:, :2] / q[:, 2:] * result["focal_px"] + np.asarray(result["tamanho"]) / 2).astype(np.float32)
            k = np.flatnonzero(F == f)
            k = k[[cv2.pointPolygonTest(hull, tuple(map(float, u)), False) >= 0 for u in U[k]]]
            if len(k) >= 12 and shots[f] == shot:
                p = P[k]
                c = np.median(p, 0)
                n = np.linalg.svd(p - c, full_matrices=False)[2][2]
                spread = float(np.median(np.abs((p - c) @ n)) / np.linalg.norm(p - c, axis=1).max())
                return shot, n, c, dict(quadro=int(f), pontos=len(k), desvio_relativo=round(spread, 4)), None
    i = good[0] - int(area.get("inicio", 0))
    p = np.asarray(area["vertices"]) @ area["mundo"]["base"][i].T + area["mundo"]["origem"][i]
    n = np.cross(p[1] - p[0], p[3] - p[0])
    return shot, n / np.linalg.norm(n), p.mean(0), dict(quadro=good[0], pontos=4), \
        "Inclinação pela marca, sem profundidade nesse trecho"


def needs_name(result, data, depth):
    """Só vale consultar o modelo de imagem quando a geometria já tem um candidato."""
    if depth is None:
        return False
    cloud = dense_points(result, data, depth)
    return any(plausible(candidate(result, cloud, s)) for s in np.unique(result["mundo"]["tomada"]))


def plausible(p):
    return bool(p and p["apoio"] >= .10 and p["abaixo"] <= .04 and p["quadros"] >= .6 and p["altura"] > 0)


def flat_part(P, F, up, tol):
    """Plano de uma região já reconhecida. Só vale se quase todos os pontos concordam."""
    if len(P) < 80:
        return None
    fit = fit_plane(P, up, tol)
    if fit is None or fit[2].mean() < .8:
        return None
    width = np.linalg.svd(P[fit[2]] - fit[1], full_matrices=False)[1]
    if width[1] < 2 * tol * np.sqrt(fit[2].sum()):       # faixa estreita não define inclinação
        return None
    return fit[0], fit[1], int(fit[2].sum())


def look_frames(result, cloud, shot):
    """Até dois quadros com profundidade onde mais aparece cena abaixo do plano horizontal dominante."""
    P, S, F, _ = cloud
    k = S == shot
    if k.sum() < 200:
        return None
    up, front, eye = camera_axes(result, shot)
    p, f = P[k], F[k]
    tol = .03 * np.median(np.linalg.norm(p - eye, axis=1))
    fit = fit_plane(p, up, tol)
    if fit is None or fit[2].mean() < .10:
        return None
    frames = np.unique(f)
    low = (p - fit[1]) @ fit[0] < -2.5 * tol
    amount = np.array([low[f == t].mean() for t in frames])
    if amount.max() < .02:
        amount = np.array([fit[2][f == t].mean() for t in frames])
    a = frames[amount.argmax()]
    far = np.abs(frames - a) >= .25 * np.ptp(frames)
    out = [int(a)]
    if far.any() and len(frames) > 1:
        out.append(int(frames[np.where(far, amount, -1).argmax()]))
    return dict(quadros=sorted(out), tol=float(tol), eixos=(up, front, eye))


def in_mask(result, cloud, names, words, frames, shot):
    """Pontos da profundidade dentro das máscaras, lidos no próprio quadro da máscara."""
    import cv2
    P, S, F, U = cloud
    size = np.asarray(result["tamanho"], float)
    ids = []
    for word, d in names or []:
        if word not in words:
            continue
        h, w = map(int, d["shape"])
        for j, f in enumerate(map(int, d["frames"])):
            if f not in frames:
                continue
            mask = np.zeros((h, w), np.uint8)
            for obj, packed in zip(d["obj"], d["obj_masks"]):
                if int(obj[0]) == j and obj[2] >= .6:
                    mask |= np.unpackbits(packed, count=h * w).reshape(h, w)
            mask = cv2.erode(mask, np.ones((9, 9)))      # a borda mistura frente e fundo
            k = np.flatnonzero((F == f) & (S == shot))
            x, y = (U[k] / size * [w, h]).astype(int).T
            ids.append(k[mask[y, x] > 0])
    ids = np.unique(np.concatenate(ids)) if ids else np.zeros(0, int)
    return P[ids], F[ids]


def level(result, cloud, shot, view, names):
    """Rotação e posição por regiões reconhecidas. Mesa dá só a inclinação; altura só do piso visto."""
    up, front, eye = view["eixos"]
    tol = view["tol"]
    G, GF = in_mask(result, cloud, names, GROUND, view["quadros"], shot)
    T, TF = in_mask(result, cloud, names, LEVEL, view["quadros"], shot)
    floor, table = flat_part(G, GF, up, tol), flat_part(T, TF, up, tol)
    if table and (eye - table[1]) @ table[0] <= 0:
        table = None
    if floor and table and floor[0] @ table[0] < np.cos(np.radians(12)):
        return None                                      # os dois planos se contradizem
    main = max((v for v in (floor, table) if v), key=lambda v: v[2], default=None)
    if main is None:
        return None
    n = main[0]
    out = dict(n=n, eixos=view["eixos"], quadros=view["quadros"], evidencias=[], c=None, altura=None)
    if table:
        out["evidencias"].append("inclinação da mesa reconhecida na imagem")
    if floor or len(G) >= 60:
        h = (eye - G) @ n
        rows = [h[GF == f] for f in np.unique(GF) if (GF == f).sum() >= 25]
        mid = np.array([np.median(v) for v in rows])
        if len(mid):
            height = float(mid.mean())
            scatter = max(float(np.median(np.abs(v - m))) for v, m in zip(rows, mid))
            below = float(((eye - cloud[0][cloud[1] == shot]) @ n > height + 2.5 * tol).mean())
            agree = np.ptp(mid) <= .10 * height and (len(mid) > 1 or floor is not None)
            higher = table is None or height > (eye - table[1]) @ n + 2.5 * tol
            if height > 0 and scatter <= .06 * height and agree and higher and below <= .04:
                out.update(c=eye - n * height, altura=height, abaixo=below, dispersao=scatter,
                           alturas=[round(float(v), 4) for v in mid])
                out["evidencias"].append("altura do piso reconhecido na imagem")
    if out["c"] is None:
        if not table:
            return None
        out["c"] = table[1]
    return out


def wobble(plan, cloud):
    """Quanto a inclinação do plano muda de um quadro para outro, em graus. A profundidade rasante engana."""
    P, F = cloud[0][plan["inside"]], cloud[2][plan["inside"]]
    out = []
    for f in np.unique(F):
        q = P[F == f]
        if len(q) >= 100:
            a = np.linalg.svd(q - q.mean(0), full_matrices=False)[2][2]
            out.append(float(np.degrees(np.arccos(np.clip(abs(a @ plan["n"]), 0, 1)))))
    return float(np.median(out)) if len(out) >= 3 else None, len(out)


def steady_tilt(row, cloud, result, plan, up):
    """Junta a inclinação do piso e a gravidade da imagem, cada uma com o peso da própria firmeza."""
    n, off = plan["n"], float(np.degrees(np.arccos(np.clip(plan["n"] @ up["n"], -1, 1))))
    if off > 2 * AGREE:
        return
    a = plan["balanco"] / np.sqrt(plan["quadros_do_plano"])
    b = max(1.25 * up["dispersao"] / np.sqrt(up["quadros"]), 1.)       # o leitor tem erro próprio, que não cai com a média
    m = n / a**2 + up["n"] / b**2
    m /= np.linalg.norm(m)
    q = cloud[0][plan["inside"]]
    up_, front, eye = plan["eixos"]
    # A altura vale perto de onde a cena acontece: o meio do piso visto.
    c = eye - m * float(np.median((eye - q) @ m))
    if (eye - c) @ m <= 0:
        return
    R, o = transform(m, front, eye, c)
    row.update(rotacao=R, origem=o)
    row["evidencias"].append("inclinação firmada pela gravidade da imagem")
    row["apoio"].update(diferenca_da_gravidade_graus=round(off, 2), balanco_do_piso_graus=round(plan["balanco"], 2),
                        inclinacao_graus=round(float(np.degrees(np.arccos(np.clip(m @ up_, -1, 1)))), 2))


def settle_ground(row, p, cloud, result, named, names):
    row["evidencias"].append(f"reconhecido na imagem como {WORDS.get(named['nome'], named['nome'])}")
    up, front, eye = p["eixos"]
    refine_floor(p, cloud, result, named, names)
    if "ajuste" in p:
        row["apoio"]["ajuste"] = p["ajuste"]
    row["apoio"]["inclinacao_graus"] = round(float(np.degrees(np.arccos(np.clip(p["n"] @ up, -1, 1)))), 2)
    R, o = transform(p["n"], front, eye, p["c"])
    row.update(estado="automatico", rotacao=R, origem=o, aviso=None)


def align(result, data, depth=None, names=(), pick=None, *, lookup=None, level_lookup=None, plane_lookup=None, gravity=None):
    """Uma entrada por tomada: automatico, escolhido ou indefinido, sempre com o motivo."""
    names = tuple(names or ())
    shots = np.unique(result["mundo"]["tomada"])
    out = [dict(tomada=int(s), estado="indefinido", rotacao=None, origem=None, evidencias=[], apoio={}, aviso=None) for s in shots]
    cloud = dense_points(result, data, depth) if depth is not None else None
    fixed = chosen(result, cloud, pick) if pick else None
    if pick and fixed is None:
        raise ValueError(f"{pick} não foi medida em nenhum quadro. Marque outra região para o chão")
    waiting, loose, tries = {}, {}, 3
    fallback = {}
    for row in out:
        s = row["tomada"]
        if fixed and fixed[0] == s:
            _, n, c, support, note = fixed
            up, front, eye = camera_axes(result, s)
            n = n if (eye - c) @ n > 0 else -n
            R, o = transform(n, front, eye, c)
            tilt = float(np.degrees(np.arccos(np.clip(n @ up, -1, 1))))
            if tilt > 60:
                note = f"O plano escolhido está a {tilt:.0f} graus do alto da imagem. Confira se é mesmo o chão"
            row.update(estado="escolhido", rotacao=R, origem=o, plano=pick, evidencias=["escolha do usuário"],
                       apoio=dict(support, inclinacao_graus=round(tilt, 1)), aviso=note)
            continue
        if cloud is None:
            row["aviso"] = "Sem profundidade não há como medir o chão. Ligue a profundidade ou marque o plano"
            continue
        p = candidate(result, cloud, s)
        if p:
            row["apoio"] = dict(fracao_dos_pontos=round(p["apoio"], 3), quadros=round(p["quadros"], 3), abaixo=round(p["abaixo"], 3))
        if not plausible(p):
            row["aviso"] = "Nenhum plano horizontal amplo e claro nesta tomada. Marque o chão se ele aparecer"
            continue
        # Uma única consulta para todas as tomadas, só depois de confirmar geometria.
        if lookup is not None and not pick:
            names = tuple(lookup() or ())
            lookup = None
        row["evidencias"].append("plano horizontal amplo, sem cena abaixo dele")
        step = feet(result, p, s)
        if step is not None:
            row["apoio"]["pes_em_alturas_de_corpo"] = round(step, 3)
            if abs(step) < .15:
                row["evidencias"].append("pés sobre o plano")
        named = named_ground(result, cloud, p, names, s)
        if not named and plane_lookup is not None and not pick and tries:
            # O quadro do meio pode ser um close, sem piso. Olha de novo onde o plano mais aparece.
            tries -= 1
            names = (*names, *(plane_lookup(best_views(cloud, p)) or ()))
            named = named_ground(result, cloud, p, names, s)
        if named:
            row["apoio"]["imagem"] = {k: round(v, 3) if isinstance(v, float) else v for k, v in named.items()}
        if not named or not is_ground(named):
            row["aviso"] = "Há um plano horizontal, mas ele pode ser mesa, cama ou bancada. Marque o chão para alinhar"
            if (not named and step is not None and abs(step)<.15
                    and p["apoio"]>=.60 and p["quadros"]>=.9 and p["abaixo"]<=.03):
                fallback[s] = p
            if near_ground(named):
                waiting[s] = p, named, names
            continue
        settle_ground(row, p, cloud, result, named, names)
        p["balanco"], p["quadros_do_plano"] = wobble(p, cloud)
        if p["balanco"] is not None and p["balanco"] > 2.:
            loose[s] = p
    if level_lookup is not None and cloud is not None:
        views = {r["tomada"]: v for r in out if r["estado"] == "indefinido" and (v := look_frames(result, cloud, r["tomada"]))}
        views = dict(list(views.items())[:6])             # vídeos com muitos cortes não disparam dezenas de consultas
        named = tuple(level_lookup(sorted({f for v in views.values() for f in v["quadros"]})) or ()) if views else ()
        for row in out:
            view = views.get(row["tomada"])
            p = level(result, cloud, row["tomada"], view, named) if view and named else None
            if p is None:
                continue
            up, front, eye = p["eixos"]
            R, o = transform(p["n"], front, eye, p["c"])
            measured = p["altura"] is not None
            row.update(estado="automatico" if measured else "horizonte", rotacao=R, origem=o, evidencias=p["evidencias"],
                       aviso=None if measured else "Horizonte nivelado pela mesa. O piso não aparece o bastante para medir a altura")
            row["apoio"].update(inclinacao_graus=round(float(np.degrees(np.arccos(np.clip(p["n"] @ up, -1, 1)))), 2),
                                metodo="regioes reconhecidas", quadros_consultados=p["quadros"])
            if measured:
                row["apoio"].update(alturas_do_piso=p["alturas"], abaixo=round(p["abaixo"], 3))
    if gravity is not None and cloud is not None and (loose or any(r["estado"] == "indefinido" for r in out)):
        ups = gravity(result) or {}
        by_gravity(result, cloud, out, ups, waiting, data)
        for row in out:
            if row["tomada"] in loose and ups.get(row["tomada"]):
                steady_tilt(row, cloud, result, loose[row["tomada"]], ups[row["tomada"]])
    for row in out:
        p = fallback.get(row["tomada"])
        if p and row["estado"]=="indefinido":
            _, front, eye = p["eixos"]
            R, o = transform(p["n"], front, eye, p["c"])
            row.update(estado="horizonte", rotacao=R, origem=o,
                       aviso="Grade estimada pelo plano dominante junto aos pés. Confirme a altura do piso.")
            row["apoio"]["metodo"]="plano e pés"
    return out


AGREE = 5.          # graus entre o plano medido e a gravidade para um confirmar o outro


def by_gravity(result, cloud, rows, ups, waiting=None, data=None):
    """Sem piso reconhecido, o nível sai da gravidade lida na imagem e a altura, do apoio mais baixo à vista."""
    from areas_gravity import support, walked
    P, S, F, _ = cloud
    for row in rows:
        g = ups.get(row["tomada"])
        if row["estado"] != "indefinido" or not g:
            continue
        s = row["tomada"]
        if s in (waiting or {}):
            p, named, names = waiting[s]
            off = float(np.degrees(np.arccos(np.clip(p["n"] @ g["n"], -1, 1))))
            if off <= AGREE:
                settle_ground(row, p, cloud, result, named, names)
                row["evidencias"].append("inclinação confirmada pela gravidade")
                row["apoio"].update(diferenca_da_gravidade_graus=round(off, 2), quadros_consultados=g["quadros"])
                continue
        _, front, eye = camera_axes(result, s)
        w = walked(result, data["body"], data.get("body_score"), s, g) if data and "body" in data and "firmeza" in g else None
        if w and (eye - w["ponto"]) @ w["n"] > 0:
            R, o = transform(w["n"], front, eye, w["ponto"])
            off = float(np.degrees(np.arccos(np.clip(w["n"] @ g["n"], -1, 1))))
            row.update(estado="automatico", rotacao=R, origem=o, aviso=None,
                       evidencias=["direção da gravidade lida na imagem", "piso firmado pelo caminho dos pés de quem anda na cena"])
            if "esquadro" in g:
                row["evidencias"].append("inclinação firmada pelas linhas em esquadro da cena")
            row["apoio"].update(metodo="pes", dispersao_graus=round(g["dispersao"], 2), quadros_consultados=g["quadros"],
                                quadros_com_pes=w["quadros"], percurso_em_alturas=round(w["percurso"], 1),
                                sobra_em_alturas=round(w["sobra"], 3), diferenca_da_gravidade_graus=round(off, 2))
            continue
        k = S == s
        tol = .03 * np.median(np.linalg.norm(P[k] - eye, axis=1))
        h = support(P[k], F[k], eye, g["n"], tol)
        if h is None:
            continue
        R, o = transform(g["n"], front, eye, eye - h * g["n"])
        row.update(estado="horizonte", rotacao=R, origem=o, evidencias=["direção da gravidade lida na imagem"] + ["inclinação firmada pelas linhas em esquadro da cena"] * ("esquadro" in g),
                   aviso="O piso não aparece. O horizonte está nivelado e a grade fica na superfície mais baixa que a cena mostra")
        row["apoio"].update(metodo="gravidade", dispersao_graus=round(g["dispersao"], 2), quadros_consultados=g["quadros"])


def camera_distance(result):
    """Distância de cada alvo à câmera, por quadro, na escala estimada da cena."""
    m = result["mundo"]
    n = result["quadros"]
    shots = np.asarray(m["tomada"])

    def row(points, states):
        d = [float(np.linalg.norm(np.asarray(p, float) - m["origem_camera"][t])) if p is not None and np.isfinite(p).all() else None
             for t, p in enumerate(points)]
        d = [v if v is not None and v > 1e-9 else None for v in d]    # colado na câmera = sem medida
        first = {}
        for t, v in enumerate(d):
            if v is not None and states[t] in ("medida", "textura", "marcada", "detectada", "recuperada", "reobservada"):
                first.setdefault(int(shots[t]), v)
        return dict(valor=d, relativa=[v / first[int(shots[t])] if v is not None and int(shots[t]) in first else None for t, v in enumerate(d)],
                    base="1 = primeiro quadro medido da tomada", escala="estimada, não métrica")
    for a in result["areas"].values():
        w = a.get("mundo")
        if a["tipo"] in ("camera", "cenario") or not w:
            continue
        start = int(a.get("inicio", 0))
        points, states = [None] * n, ["ausente"] * n
        for i, state in enumerate(a["estado"]):
            if state == "ausente":
                continue
            q = next((np.asarray(w[k][i], float) for k in ("centro", "origem", "pontos3d", "pontos_vivos") if k in w), None)
            if q is None:
                continue
            if q.ndim == 2:
                k = np.isfinite(q).all(1)
                if "visivel" in a and np.shape(a["visivel"][i]) == (len(q),):
                    k &= np.asarray(a["visivel"][i], bool)
                if not k.any():
                    continue
                q = np.median(q[k], 0)
            for pose in a.get("fixo",[]):
                if pose["tomada"]==shots[start+i] and pose["estado"]=="fixo" and start+i<pose.get("movel_desde",n):
                    q=np.mean(pose["vertices"],axis=0)
            points[start + i], states[start + i] = q, state
        a["distancia_camera"] = row(points, states)
    for e in result.get("alvos", []):
        if "xyz" in e:
            e["distancia_camera"] = row(e["xyz"], e["estados"])


def sole_reference(result, z):
    """Estimate one level per shot from visible soles. Never override a solved floor."""
    w = result["mundo"]
    body = result["areas"]["Corpo"]
    vis = np.asarray(body.get("visivel"), bool)
    if vis.ndim != 2 or vis.shape[1] < 33:
        return
    p = np.asarray(body["pontos2d"])
    interpolated = set(result.get("polimento",{}).get("oclusoes",()))
    for row in w.get("alinhamento") or []:
        if row.get("estado") != "horizonte" or row.get("rotacao") is None:
            continue
        down = np.asarray(row["rotacao"])[1]
        origin = np.asarray(row["origem"])
        samples = []
        for j, t in enumerate(z["linhas"][:,0].astype(int)):
            i = t-int(body.get("inicio",0))
            if w["tomada"][t] != row["tomada"] or not 0 <= i < len(vis) or t in interpolated:
                continue
            feet = p[i,27:33]
            if not vis[i,27:33].all() or not ((feet>0)&(feet<result["tamanho"])).all():
                continue
            v = z["malha"][j]
            axis = np.asarray(w["rotacao_camera"][t]).T @ down
            h = v @ axis
            samples.append((t, np.quantile(h,.999)+(np.asarray(w["origem_camera"][t])-origin)@down, np.ptp(h)))
        if len(samples)<12:
            continue
        t,y,height = np.array(samples).T
        stable = (np.diff(t)==1)&(abs(np.diff(y))<.012*np.median(height))
        if stable.sum()<10:
            continue
        levels = y[1:][stable]
        delta = np.median(levels)
        if np.percentile(abs(levels-delta),90) > .035*np.median(height) or abs(delta) > .25*np.median(height):
            continue
        row["origem"] = (origin+delta*down).tolist()
        row.setdefault("apoio",{}).update(solas=int(len(levels)), ajuste_solas=float(delta))
        row["aviso"] = "Altura estimada pelas solas visíveis. Contato fora do quadro é incerto."


def supported_motion(vertices, down, contact):
    """Local body-space support hypothesis. Only for explicitly grounded intervals.

    Returns a translation for every joint and vertex, independent of the
    camera solve. Leave airborne or unknown samples untouched.
    """
    axis = np.asarray(down, float)
    if axis.shape != (3,) or not np.isclose(np.linalg.norm(axis),1):
        raise ValueError("Direção vertical inválida")
    active = np.asarray(contact, bool)
    if active.shape != (len(vertices),):
        raise ValueError("Contato incompatível com a sequência")
    height = np.max(np.asarray(vertices) @ axis, axis=1)
    if not np.isfinite(height[active]).all():
        raise ValueError("Malha inválida no intervalo de apoio")
    return -np.where(active, height, 0)[:,None] * axis
