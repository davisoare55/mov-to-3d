"""Background registration across shots or two independently solved cameras.

Keep the two solves intact. Only the validated static point cloud is shared.
No file from inside a reference result is opened.
"""
import base64
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from areas_geometry import join_maps

VIEW_LIMIT, FEATURES, MIN = 24, 360, 24


def _support(depth, i, uv, focal, origin, rotation, scene):
    """Put sampled depth in the same units as the reconstructed background."""
    local = (scene - origin) @ rotation
    local = local[np.isfinite(local).all(1) & (local[:, 2] > 1e-6)]
    xy = local[:, :2] * focal / local[:, 2:] + depth.size / 2
    inside = ((xy >= 0) & (xy < depth.size)).all(1)
    z = local[inside, 2]
    if len(z) < MIN:
        return
    ref = depth.raw(i, xy[inside])
    good = np.isfinite(ref) & (ref > 0)
    if good.sum() < MIN:
        return
    scales = z[good] / ref[good]
    scale = np.median(scales)
    if np.median(np.abs(scales / scale - 1)) > .16:
        return
    rays = np.column_stack(((uv - depth.size / 2) / focal, np.ones(len(uv))))
    values = depth.raw(i, uv) * scale
    points = rays * np.where(values > 0, values, np.nan)[:, None]
    return points @ rotation.T + origin


def _view_order(frames, shots, eligible):
    """Use widely separated witnesses in each eligible shot before filling the remaining slots."""
    groups = {}
    for j, f in enumerate(frames):
        if int(f) in eligible:
            groups.setdefault(int(shots[f]), []).append(j)
    if sum(map(len, groups.values())) <= VIEW_LIMIT:
        return sorted(i for g in groups.values() for i in g)
    # At most 12 independent pairs fit. Prefer longer baselines and sample across the take.
    groups = [g for g in groups.values() if len(g) >= 2]
    if len(groups) * 2 > VIEW_LIMIT:
        order = np.rint(np.linspace(0, len(groups) - 1, VIEW_LIMIT // 2)).astype(int)
        groups = [groups[i] for i in order] + [g for j, g in enumerate(groups) if j not in order]
    pairs = [idx for g in groups for idx in (g[0], g[-1])]
    return pairs + [i for g in groups for i in g[1:-1]]


def landmarks(result, data, depth, rows):
    """Only small masked grayscale thumbnails at real depth keyframes."""
    world, areas = result["mundo"], result["areas"]
    if depth is None or "Cenario" not in areas or "place_gray" not in data:
        return []
    scene = areas["Cenario"]
    pts = np.asarray(scene["pontos"], float).reshape(-1, 3)
    shot = np.asarray(scene["tomada_por_ponto"])
    idx = {int(f): i for i, f in enumerate(depth.f)}
    orb = cv2.ORB_create(nfeatures=FEATURES, fastThreshold=10, edgeThreshold=12)
    views, seen = [], set()
    eligible = {f for f in idx if areas["Camera"]["estado"][f] == "medida"}
    for j in _view_order(data["place_frames"], world["tomada"], eligible):
        f = int(data["place_frames"][j])
        image, valid = data["place_gray"][j], data["place_mask"][j]
        digest = hashlib.sha256(image.tobytes()).hexdigest()[:24]
        if digest in seen:
            continue
        size = image.shape[::-1]
        mask = valid.copy()
        for r in rows:
            if "m" in r and f < len(r["m"]):
                occupied = cv2.resize(r["m"][f].astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
                mask[occupied > 0] = 0
        mask = cv2.erode(mask, np.ones((9, 9), np.uint8))
        k, desc = orb.detectAndCompute(image, mask)
        if desc is None or len(desc) < MIN:
            continue
        xy = (np.float32([p.pt for p in k]) + .5) / size
        s = int(world["tomada"][f])
        xyz = _support(depth, idx[f], xy * depth.size - .5, world["focal_px"][f],
                       world["origem_camera"][f], world["rotacao_camera"][f], pts[shot == s])
        if xyz is None:
            continue
        ok = np.isfinite(xyz).all(1)
        if ok.sum() < MIN:
            continue
        seen.add(digest)
        views.append(dict(f=f, s=s, digest=digest, d=desc[ok], xy=xy[ok], xyz=xyz[ok]))
        if len(views) >= VIEW_LIMIT:
            break
    return sorted(views, key=lambda v: v["f"])


def pack(views):
    """Compact numeric observations only. No raw footage, paths or executable data."""
    return [dict(quadro=v["f"], tomada=v["s"], imagem=v["digest"],
                 orb=base64.b64encode(v["d"].tobytes()).decode("ascii"),
                 pontos=np.round(np.column_stack((v["xy"], v["xyz"])), 7).tolist()) for v in views]


def reference(path):
    path = Path(path)
    if path.is_symlink() or path.suffix.lower() != ".json" or not path.is_file() or path.stat().st_size > 128 * 1024**2:
        raise ValueError("Selecione um resultado MOV.3D com mapa de câmera disponível")
    try:
        result = json.loads(path.read_bytes())
        return unpack_reference(result)
    except (ValueError, RecursionError, OSError) as exc:
        raise ValueError("Referência sem duas vistas válidas. Refaça o tracking com mapas ativados.") from exc


def unpack_reference(result):
    try:
        world = result["mundo"]
        bank, shots = world["referencias_3d"], world["tomada"]
        frames = result.get("quadros", len(shots) if isinstance(shots, list) else 0)
        if (result["formato"] != "mov-to-3d-areas/1" or not isinstance(bank, list) or not 2 <= len(bank) <= VIEW_LIMIT
                or type(frames) is not int or not isinstance(shots, list) or frames != len(shots)):
            raise ValueError
        views, seen, seen_frames = [], set(), set()
        for v in bank:
            f, s, tag = v["quadro"], v["tomada"], v["imagem"]
            if (type(f) is not int or type(s) is not int or not 0 <= f < frames or s < 0
                    or type(shots[f]) is not int or s != shots[f] or f in seen_frames
                    or not isinstance(tag, str) or len(tag) != 24 or any(c not in "0123456789abcdef" for c in tag) or tag in seen
                    or not isinstance(v["orb"], str) or len(v["orb"]) > FEATURES * 44
                    or not isinstance(v["pontos"], list) or not MIN <= len(v["pontos"]) <= FEATURES
                    or any(not isinstance(row, list) or len(row) != 5 or
                           any(type(value) not in (int, float) for value in row) for row in v["pontos"])):
                raise ValueError
            seen.add(tag)
            seen_frames.add(f)
            desc = np.frombuffer(base64.b64decode(v["orb"], validate=True), np.uint8).reshape(-1, 32)
            x = np.asarray(v["pontos"], float)
            if (x.shape != (len(desc), 5) or not np.isfinite(x).all() or np.abs(x).max() > 1e8
                    or np.any((x[:, :2] < 0) | (x[:, :2] > 1))):
                raise ValueError
            views.append(dict(f=f, s=s, digest=tag, d=desc, xy=x[:, :2], xyz=x[:, 2:]))
        return views
    except (KeyError, TypeError, ValueError, RecursionError, OverflowError, OSError) as exc:
        raise ValueError("Referência sem duas vistas válidas. Refaça o tracking com mapas ativados.") from exc


def _matches(a, b):
    """Bidirectional, unambiguous descriptors spread across the frame."""
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    def pairs(x, y):
        return {m.queryIdx: m.trainIdx for m, n in matcher.knnMatch(x["d"], y["d"], k=2)
                if m.distance < .74 * n.distance and m.distance <= 58}
    back = pairs(b, a)
    ids = [(i, j) for i, j in pairs(a, b).items() if back.get(j) == i]
    if len(ids) < MIN:
        return
    ii, jj = np.asarray(ids).T
    for view, index in [(a, ii), (b, jj)]:
        xy = np.float32(view["xy"][index])
        if cv2.contourArea(cv2.convexHull(xy)) < .12 or len(np.unique(np.floor(xy * 12), axis=0)) < 9:
            return
    return a["xyz"][ii], b["xyz"][jj]


def _register(source, target):
    """Select views on appearance alone, reserve a separate pair for validation."""
    candidates = []
    for a in source:
        for b in target:
            pairs = _matches(a, b)
            if pairs:
                candidates.append((a, b, pairs))
    candidates.sort(key=lambda row: -len(row[2][0]))
    if len(candidates) < 2:
        return
    a, b, fit = candidates[0]
    for c, d, check in candidates[1:]:
        if (c["f"] == a["f"] or d["f"] == b["f"] or c["digest"] == a["digest"]
                or d["digest"] == b["digest"] or {a["digest"], b["digest"]} & {c["digest"], d["digest"]}):
            continue
        # Exclude repeated landmarks from the check and require independent 3D support.
        from scipy.spatial import cKDTree
        keep = np.ones(len(check[0]), bool)
        for fitted, other in zip(fit, check):
            radius = np.median(np.linalg.norm(fitted - np.median(fitted, axis=0), axis=1))
            keep &= cKDTree(fitted).query(other)[0] > .005 * radius
        if keep.sum() < MIN:
            continue
        controls = tuple(x[keep] for x in check)
        if any(np.linalg.matrix_rank(x - x.mean(0)) < 3 for x in controls):
            return
        # No search for a passing test pair once the independent sample was chosen.
        src, dst = [np.vstack([x, y]) for x, y in zip(fit, controls)]
        linked = join_maps(src, dst, fit, controls)
        if linked is None:
            return
        transformed = linked.pop("pontos")[:len(src)]
        radius = np.median(np.linalg.norm(dst - np.median(dst, axis=0), axis=1))
        agree = np.linalg.norm(transformed - dst, axis=1) < .08 * radius
        if agree.sum() < MIN:
            return
        return dict(linked, quadros=[[a["f"], b["f"]], [c["f"], d["f"]]],
                    ajuste=len(fit[0])), transformed[agree]


def combine(result, views, external=()):
    """Append only confirmed static landmarks to the destination. No chaining."""
    w, scene = result["mundo"], result["areas"].get("Cenario")
    if not views or not scene:
        if external:
            result["avisos"].append("Mapas separados. Fundo ou profundidade insuficiente no take.")
        return
    w["referencias_3d"] = pack(views)
    prior, current = {}, {}
    for group, items in ((prior, external), (current, views)):
        for v in items:
            group.setdefault(v["s"], []).append(v)
    links, extra, tags = [], [], []
    for dst, target in current.items():
        if len(target) < 2:
            continue
        options = [(s, source, True) for s, source in prior.items()]
        options.extend((s, source, False) for s, source in current.items() if s < dst)
        for src, source, other in options:
            if len(source) < 2:
                continue
            registered = _register(source, target)
            if registered is not None:
                meta, points = registered
                links.append(dict(meta, origem=src, destino=dst, externa=other, pontos=len(points)))
                extra.append(points)
                tags.extend([dst] * len(points))
    if extra:
        scene["pontos"] = np.vstack([scene["pontos"], *extra])
        scene["tomada_por_ponto"] = np.concatenate((scene["tomada_por_ponto"], np.int64(tags)))
        w["mapas_unidos"] = links
    if external and not any(link["externa"] for link in links):
        result["avisos"].append("Mapas separados. A segunda vista não confirmou a união entre câmeras.")
