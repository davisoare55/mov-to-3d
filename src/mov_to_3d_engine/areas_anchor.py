"""Câmera apoiada no que está parado: mesa, notebook, cadeiras, celular largado.

A leitura comum deixa entrar o contorno do cabelo e da mão, que andam com a pessoa, e deixa de fora
os objetos seguidos, que muitas vezes são o melhor apoio da cena. Aqui o contorno de gente sai, o
objeto parado entra e a câmera cresce dos trechos firmes para os fracos, até fechar a tomada inteira.
Só vale quando prevê melhor leituras que nenhuma das contas viu.
"""
import hashlib
import json
from pathlib import Path
import warnings

import cv2
import numpy as np

BODY = {"arm", "foot", "hand", "left hand", "right hand", "person", "head", "face", "leg", "body", "animal"}
NEAR = 2.5          # px: leitura que confirma um ponto parado
LINES, MANY = 960, 300   # leitura do cenário: lado maior da imagem e pontos por quadro


def _touched(row, rows, reach):
    """Parte dos quadros em que a mão encosta no objeto."""
    hands = [r for r in rows if "hand" in r["nome"]]
    frames = np.flatnonzero(row["tem"])
    if not hands or not len(frames):
        return 0.
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1,) * 2)
    hits = 0
    frames = frames[::max(1, len(frames) // 60)]
    for f in frames:
        m = np.any([h["m"][f].astype(bool) for h in hands], 0)
        hits += bool(m.any() and (cv2.dilate(m.astype(np.uint8), disk).astype(bool) & row["m"][f].astype(bool)).any())
    return hits / len(frames)


def split(rows, limit=.5):
    """(soltos na cena, o que anda com a pessoa)."""
    still, moving = [], []
    for r in rows:
        held = r["nome"] in BODY or _touched(r, rows, max(2, max(r["m"].shape[1:]) // 160)) > limit
        (moving if held else still).append(r)
    return still, moving


def _hidden(shape, scale, crowd, moving, border=.006):
    """O que não é cenário em cada quadro: gente e o que anda com ela, com uma folga fina."""
    n, h, w = shape
    q = max(1, round(border * h))
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * q + 1,) * 2)
    out = np.zeros(shape, bool)
    for f in range(n):
        m = crowd[f].astype(np.uint8)
        for r in moving:
            if r["tem"][f]:
                v = r["m"][f].astype(np.uint8)
                m |= v if v.shape == (h, w) else cv2.resize(v, (w, h), interpolation=cv2.INTER_NEAREST)
        out[f] = cv2.dilate(m, disk) > 0 if m.any() else False
    return out


def _clear(O, hide, scale):
    """Leituras de cenário que caem em cima de gente somem."""
    O = O.copy()
    p, f = np.nonzero(np.isfinite(O[..., 0]))
    x, y = np.clip((O[p, f] + .5) * scale - .5, 0, [hide.shape[2] - 1, hide.shape[1] - 1]).astype(int).T
    out = hide[f, y, x]
    O[p[out], f[out]] = np.nan
    return O


def refine(D, lens, depth, camera, use, limits=(15., 5.)):
    """Readmite a cada volta os pontos largados quando a câmera ainda estava torta, e aperta aos poucos."""
    import areas_solve as S
    k = np.flatnonzero(D["cls"] == 0)
    O = D["tracks"][k].astype(float)
    moves = bool(np.ptp(np.log(camera["zoom"])) > .04)
    best = camera
    for limit in limits:
        X = S.place_points(O, lens, camera, use)
        off = np.where(use, S.travel_misfit(dict(camera, X=X), lens, O), np.nan)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = np.nanmedian(off, 1)
        T = np.where(use[..., None], O, np.nan)
        T[~(m < limit)] = np.nan
        T[off > 2 * limit] = np.nan
        tracks = D["tracks"].copy()
        tracks[k] = T
        new = S.solve_travel(dict(D, tracks=tracks), lens, depth, zoom=moves, start=dict(camera, X=X, solto=True))
        if new is None:
            break
        camera = best = new
    return best


def score(O, lens, camera, use, judged):
    """Parte das leituras reservadas que a câmera prevê a menos de NEAR px, com os pontos postos só pelas outras."""
    import areas_solve as S
    if "t" not in camera:
        camera = dict(camera, t=np.zeros((O.shape[1], 3)))
    with np.errstate(all="ignore"):
        off = S.travel_misfit(dict(camera, X=S.place_points(O, lens, camera, use)), lens, O)
    return float((off[judged] < NEAR).mean()) if judged.any() else 0.


def gather(background, dense, people, lens, read, kit):
    """Fundo novo: sem o contorno de gente, com as coisas paradas e com pontos lidos de novo no cenário."""
    from areas_back import blobs, crowd
    n = int(background["n"])
    if "frames" not in kit:
        kit["frames"], kit["scale"] = read()
        kit["crowd"] = crowd(kit["frames"], people, lens.cuts)
    frames, scale = kit["frames"], kit["scale"]
    still, moving = split(dense[0]) if dense else ([], [])
    hide = _hidden((n, *frames[0].shape[:2]), scale, kit["crowd"], moving)
    k = background["cls"] == 0
    parts = [_clear(background["tracks"][k], hide, scale), ((blobs(frames, hide, lens.cuts, LINES, MANY) + .5) / scale - .5)]
    parts += [r["trilhas"] for r in still]
    parts = [p[np.isfinite(p[..., 0]).sum(1) >= 3].astype(np.float32) for p in parts]
    rest = {a: b for a, b in background.items() if a != "indice_original"}      # a lista mudou: a numeração antiga não vale
    O = np.concatenate(parts)
    return dict(rest, tracks=np.concatenate([O, background["tracks"][~k]]).astype(np.float32),
                cls=np.r_[np.zeros(len(O), background["cls"].dtype), background["cls"][~k]])


def lens_trial(data, lens, depth, base, O, use, judged):
    """Try a lens ramp before estimating translation. Never cross a cut."""
    import areas_solve as S
    import areas_zoom as Z
    n = O.shape[1]
    if (lens.cuts is not None and len(lens.cuts)) or np.ptp(np.log(base["zoom"])) > .04:
        return None
    if not S.coherent_scale_change(np.where(use[..., None], O, np.nan), lens.shots(n)):
        return None
    scales, rotations = [1.], [np.eye(3)]
    for f in range(n - 1):
        good = use[:, f] & use[:, f+1]
        if good.sum() < 3:
            return None
        m, valid = cv2.estimateAffinePartial2D(O[good, f], O[good, f+1], ransacReprojThreshold=3.)
        if m is None or not np.isfinite(m).all():
            return None
        scale = scales[-1] * (np.hypot(*m[:, 0]) if valid.sum() > 15 else 1.)
        if not .15 < scale < 7.:
            return None
        scales.append(scale)
        delta = (m[:, :2] @ lens.c + m[:, 2] - lens.c) / (lens.f * scale)
        turn = np.array([-delta[1], delta[0], np.arctan2(m[1, 0], m[0, 0])])
        rotations.append(cv2.Rodrigues(turn)[0] @ rotations[-1])
    hold = np.zeros(data["tracks"].shape[:2], bool)
    hold[data["cls"] == 0] = judged
    spin = S.solve_camera(data, lens, hold, start=(np.array(rotations), np.array(scales)), ease=(.045, .0015))
    if spin is None:
        return None
    zoom = spin["zoom"]
    if not np.isfinite(zoom).all() or np.max(np.abs(np.diff(np.log(zoom)))) > .22:
        return None
    flat = Z.flat_data(data, zoom, lens.c)
    trial = S.solve_travel(flat, lens, depth, hold)
    if trial is None:
        return None
    trial = refine(flat, lens, depth, trial, use, (5., 2.5))
    def restore(c):
        d = c["d"] * zoom[None, :]
        state, err, good = S.quality(d)
        return dict(c, zoom=zoom, d=d, estado=state, erro_px=err, pontos=good)
    def errors(c):
        x = S.place_points(O, lens, c, use)
        return S.travel_misfit(dict(c, X=x), lens, O)[judged]
    before, after = errors(base), errors(restore(trial))
    shared = np.isfinite(before) & np.isfinite(after)
    if (shared.sum() < max(60, .95 * np.isfinite(before).sum())
            or np.mean(after < NEAR) < np.mean(before < NEAR)
            or np.median(after[shared]) >= np.median(before[shared])
            or np.percentile(after[shared], 90) > .95 * np.percentile(before[shared], 90)):
        return None
    return restore(trial), restore(refine(flat, lens, depth, trial, use | judged, (5.,)))


def anchor(camera, background, dense, world, lens, depth, read, kit, cache=None, log=print):
    """Câmera firmada no que está parado, ou None quando ela não é melhor que a comum.

    kit: guarda os quadros e o recorte de gente para quem vier depois não ler de novo.
    Devolve (câmera, fundo).
    """
    import areas_solve as S
    people = next((d for x, d in (world or {}).get("gente") or () if x == "person"), None)
    n = int(background["n"])
    held = lambda c: sum(x == "medida" for x in c["estado"]) if c else 0
    if not read or people is None or depth is None or getattr(depth, "E", None) is None or "zoom_digital" in background \
            or held(camera) >= .95 * n:
        return None
    from areas_sensor import digest, load_part, save_part
    path = None
    if cache:
        code = hashlib.sha256(b"".join(Path(__file__).with_name(x + ".py").read_bytes() for x in ("areas_anchor", "areas_back", "areas_solve", "areas_static"))).hexdigest()
        rows = [r["trilhas"] for r in dense[0]] if dense else []
        path = Path(cache) / f"apoio-{digest(code, n, lens.f, [int(c) for c in lens.cuts], background['tracks'], background['cls'], depth.D, depth.E, depth.scale, *rows)}.npz"
        z = load_part(path) if path.is_file() else None
        if z is not None:
            extra = json.loads(str(z.pop("resto")))
            if not extra.pop("vale"):
                return None
            log("Câmera pelo que está parado: reaproveitada")
            rest = {a: b for a, b in background.items() if a != "indice_original"}
            return dict(extra, **{a[2:]: b for a, b in z.items() if a[:2] == "c_"}), dict(rest, tracks=z["tracks"], cls=z["cls"])
    log("Câmera: apoiando no que está parado")
    data = gather(background, dense, people, lens, read, kit)
    found = None
    if (data["cls"] == 0).sum() >= 60:
        found = S.choose_camera(data, lens, depth)
    if found and found["movimento"] == "anda" and "t" in found:
        k = data["cls"] == 0
        O = data["tracks"][k].astype(float)
        seen = np.isfinite(O[..., 0])
        judged = seen & (np.random.default_rng(5).random(seen.shape) < .1)
        # Prova: a conta que julga não vê as leituras reservadas; a entregue usa todas.
        proof = refine(data, lens, depth, found, seen & ~judged)
        now = score(O, lens, proof, seen & ~judged, judged)
        before = score(O, lens, camera, seen & ~judged, judged) if camera else 0.
        new = refine(data, lens, depth, proof, seen, (5.,))
        candidate = lens_trial(data, lens, depth, proof, O, seen & ~judged, judged)
        if candidate and held(candidate[1]) >= held(new):
            proof, new = candidate
            now = score(O, lens, proof, seen & ~judged, judged)
            log("Câmera: zoom separado do deslocamento e conferido no fundo")
        keep = {a: found[a] for a in ("teste_px", "tomadas", "movimento") if a in found}
        new = dict(new, **keep)
        log(f"Câmera: {held(camera)} quadros medidos antes, {held(new)} pelo que está parado; acerto escondido {100*before:.0f}% e {100*now:.0f}%")
        found = new if held(new) > held(camera) + .02 * n and now > before else None
    else:
        found = None
    if path:
        if found:
            arrays = {a: b for a, b in found.items() if isinstance(b, np.ndarray)}
            rest = {a: b for a, b in found.items() if a not in arrays}
            save_part(path, dict({"c_" + a: b for a, b in arrays.items()}, tracks=data["tracks"], cls=data["cls"],
                                 resto=np.array(json.dumps(dict(rest, vale=True)))), fast=True)
        else:
            save_part(path, dict(resto=np.array(json.dumps(dict(vale=False)))))
    return (found, data) if found else None
