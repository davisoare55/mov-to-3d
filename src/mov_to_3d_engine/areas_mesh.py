"""Forma 3D das pessoas nos quadros-chave, para dar relevo ao que a lente achata.

A malha vem do SAM 3D Body (areas_flesh, na placa de vídeo). Dela usamos só a distância RELATIVA de cada
parte do corpo: onde a pessoa está no mundo continua sendo decidido pela cena já resolvida.
"""
import json
import os
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np

import areas_host

MODEL = "sam3d-body-6bit"
MATCH = .5          # sobreposição mínima entre a malha e o recorte da pessoa; abaixo disso a malha é descartada


def bodies(video, first, rows, cache, log=print, full=False, only=None):
    """rows: [quadro, x0, y0, x1, y1, focal] em pixels do vídeo; only: recorte por quadro da única pessoa a ler. Devolve (linhas, malhas na câmera, juntas, faces) ou None."""
    from areas_sensor import MODELS, digest, load_part, save_part
    here, folder = Path(__file__).resolve(), MODELS / MODEL
    if not len(rows) or not (folder / "model.safetensors").is_file():
        return None
    rows = np.array(sorted([round(float(v), 1) for v in r] for r in rows), np.float32)
    stat = os.stat(video)
    code = here.with_name("areas_flesh.py")
    path = Path(cache) / f"corpo3d-{digest(rows, str(Path(video).resolve()), stat.st_size, stat.st_mtime_ns, first, code.read_text(), *(() if only is None else (only,)))}.npz"
    z = load_part(path) if path.is_file() else None
    if z is None:
        python = str(areas_host.vision_python())
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            extra = {}
            if only is not None:
                np.savez(tmp / "m.npz", m=only)
                extra["recorte"] = str(tmp / "m.npz")
            (tmp / "j.json").write_text(json.dumps(dict(**extra, video=str(video), primeiro=int(first), linhas=[[int(r[0]), *map(float, r[1:])] for r in rows],
                                                        pesos=str(folder), saida=str(tmp / "o.npz"))))
            r = subprocess.run([python, str(code), str(tmp / "j.json")], stdout=None if os.getenv("TRACK_STUDIO_PROGRESS")=="1" else subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=None, env=areas_host.vision_env())
            if r.returncode:
                raise RuntimeError(r.stderr.strip()[-400:])
            with np.load(tmp / "o.npz") as o:
                z = {k: o[k] for k in o.files}
        log(f"Corpo 3D: {len(rows)} vistas em {float(z.pop('segundos')):.1f} s, {float(z.pop('memoria_gb')):.2f} GB")
        Path(cache).mkdir(parents=True, exist_ok=True)
        save_part(path, z)
    if full: return z
    return z["linhas"], z["malha"], z["juntas"], z["faces"].astype(int)


def relief(V, faces, f, centre, w, h):
    """Distância da superfície mais próxima em cada pixel; infinito onde a malha não aparece."""
    out = np.full(w * h, np.inf)
    if (V[:, 2] <= 1e-3).any():
        return out.reshape(h, w)
    T = V[faces]
    uv = T[:, :, :2] / T[:, :, 2:] * f + centre
    side = np.ptp(uv, axis=1).max(1)
    for n in (2, 4, 8, 16):                     # amostras por lado: no máximo meio pixel de passo
        q = (side <= n / 2) & (side > (n / 4 if n > 2 else -1)) if n < 16 else side > 4
        i, j = np.mgrid[:n + 1, :n + 1]
        i, j = (a[i + j <= n] / n for a in (i, j))
        b = np.column_stack((i, j, 1 - i - j))
        p, z = (b @ uv[q]).reshape(-1, 2), 1 / (1 / T[q][:, :, 2] @ b.T).ravel()
        x, y = np.round(p).astype(int).T
        ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        np.minimum.at(out, y[ok] * w + x[ok], z[ok])
    return out.reshape(h, w)


def people(mask, most=3):
    """Pedaços grandes do recorte, um por pessoa separada na imagem."""
    n, label, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)))
    big = [i for i in np.argsort(-stats[1:, 4]) + 1 if stats[i, 4] >= max(60, .15 * stats[1:, 4].max())][:most]
    return [(label == i) & (mask > 0) for i in big]


def owner(result, keys, masks, scale):
    """Por quadro-chave: recorte da pessoa da malha do rastreio e a distância dela (meio e frente do corpo)."""
    person, out = result.get("pessoa"), {}
    if not person:
        return out
    row = {t: j for j, t in enumerate(person["quadros"])}
    for i, t in enumerate(keys):
        j = row.get(int(t))
        if j is None:
            continue
        p = np.asarray(person["pontos2d"][int(t)], float) / scale
        p = p[np.isfinite(p).all(1)]
        x, y = np.round(p).astype(int).T if len(p) else (np.zeros(0, int),) * 2
        h, w = masks[i].shape
        ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        parts = [(m[y[ok], x[ok]].mean(), m) for m in people(masks[i])] if ok.sum() >= 5 else []
        share, m = max(parts, key=lambda v: v[0], default=(0, None))
        if share >= .5:
            out[i] = m, person["meio"][j], person["frente"][j]
    return out


def stand(result, keys, depth, masks, scale):
    """Leva a pessoa rastreada à distância da malha, sem mexer no relevo."""
    depth = depth.copy()
    for i, (m, _, front) in owner(result, keys, masks, scale).items():
        depth[i][m] *= front / np.median(depth[i][m])
    return depth


def sculpt(video, result, cam, keys, depth, masks, cache, log=print):
    """Troca o relevo de cada pessoa pelo da malha; a distância média dela não muda. Diz quantas entraram."""
    scale = result["tamanho"][0] / cam.w
    at = owner(result, keys, masks, scale)
    rows, parts, ready = [], [], []
    mesh = result.get("_mesh", {})
    for i, t in enumerate(keys):
        for m in people(masks[i]):
            if int(t) in mesh and i in at and (m & at[i][0]).any():
                V, faces = mesh[int(t)]
                surface = relief(V, faces, float(cam.f[t]), cam.c, cam.w, cam.h)
                valid = np.isfinite(surface)
                if (valid & m).sum() >= MATCH * (valid | m).sum():
                    ready.append((i,m,V,surface))
                    continue
            y, x = np.nonzero(m)
            pad = .04 * max(np.ptp(x), np.ptp(y))
            box = np.array([x.min() - pad, y.min() - pad, x.max() + 1 + pad, y.max() + 1 + pad]) * scale
            rows.append([int(t), *box, float(cam.f[t]) * scale])
            parts.append((i, m))
    reused = len(ready)
    got = bodies(video, result["primeiro_quadro"], rows, cache, log) if rows else None
    if got is None and not ready:
        return stand(result, keys, depth, masks, scale), dict(pessoas=len(rows), com_malha=0)
    order = sorted(range(len(rows)), key=lambda k: [round(float(v), 1) for v in rows[k]])
    depth, fits = depth.copy(), []
    if got is None and rows:
        depth = stand(result, keys, depth, masks, scale)
    for k, V in zip(order, got[1] if got is not None else []):
        i, m = parts[k]
        z = relief(V, got[3], float(cam.f[keys[i]]), cam.c, cam.w, cam.h)
        ready.append((i,m,V,z))
    for i,m,V,z in ready:
        on = np.isfinite(z)
        fits.append((on & m).sum() / max(1, (on | m).sum()))
        mine = at.get(i, (None,))[0]
        mine = mine if mine is not None and (mine & m).any() else None
        if fits[-1] < MATCH:
            if mine is not None:
                depth[i][m] *= at[i][2] / np.median(depth[i][m])
            continue
        both = on & m
        z = np.where(both, z, 0) * (np.median(depth[i][both]) / np.median(z[both]) if mine is None else at[i][1] / np.median(V[:, 2]))
        _, near = cv2.distanceTransformWithLabels((~both).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        table = np.zeros(near.max() + 1)
        table[near[both]] = z[both]
        rim = cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        rim &= m | (masks[i] == 0)
        depth[i][rim] = np.where(both, z, table[near])[rim]
    fits = np.array(fits)
    log(f"Relevo do corpo: {(fits >= MATCH).sum()} de {len(fits)} pessoas, encaixe mediano {np.median(fits):.2f}")
    return depth, dict(reutilizadas=reused, pessoas=len(fits), com_malha=int((fits >= MATCH).sum()), encaixe=round(float(np.median(fits)), 3))


def visible_boxes(p, visible, size):
    """Juntas extrapoladas fora da imagem não definem a escala do recorte."""
    wh = np.asarray(size, float)
    ok = np.isfinite(p).all(2) & (p >= 0).all(2) & (p < wh).all(2)
    if visible is not None:
        ok &= np.asarray(visible, bool)
    low = np.where(ok[..., None], p, np.inf).min(1)
    high = np.where(ok[..., None], p, -np.inf).max(1)
    valid = (ok.sum(1) >= 5) & ((high-low) > 4).all(1)
    return np.column_stack((low, high)), valid


def capture_body(result, video, output, cache, data=None, found=None, cut=None):
    """MHR global em cm, quaternion xyzw. Câmera em metros após inversão Y/Z e soma de origin."""
    body=result["areas"].get("Corpo")
    if not body:return
    p=np.asarray(body["pontos2d"],float)
    if "tamanho" in result:
        boxes, valid = visible_boxes(p, body.get("visivel"), result["tamanho"])
    else:
        boxes = np.column_stack((p.min(1), p.max(1)))
        valid = np.isfinite(boxes).all(1)
    valid &= np.isin(body["estado"],["medida","estimada"])
    if not valid.any():return
    boxes[~valid] = 0.
    height=boxes[:,3]-boxes[:,1]
    boxes+=height[:,None]*np.array([-.025,-.1,.025,.025])
    for j in range(4):
        boxes[:,j]=np.interp(np.arange(len(p)),np.where(valid)[0],boxes[valid,j])
    boxes=cv2.GaussianBlur(boxes,(1,7),1)
    only=None
    if data is not None and found:
        from areas_who import alone
        only=alone(video,data,found)
        if only is not None:
            only,boxes,seen=only
            valid=seen
            only=only[valid]
            print("Corpo: duas pessoas sobrepostas, lendo só a dona dos braços")
    rows=[[i,*boxes[i],result["mundo"]["focal_px"][i]] for i in np.flatnonzero(valid)]
    z=bodies(video,result["primeiro_quadro"],rows,cache,full=True,only=only)
    if z is None:raise RuntimeError("Pesos do SAM 3D Body indisponíveis")
    if z["pose"].shape!=(len(rows),127,8) or not all(np.isfinite(z[k]).all() for k in ("pose","origin","malha")):
        raise ValueError("Pose 3D incompleta")
    interpolated = []
    if "polimento" in result:
        from areas_polish import mesh
        result["polimento"]["malha"]=mesh(z,result["mundo"]["tomada"])
        kit={}
        try:
            from areas_body import polish
            z,result["polimento"]["corpo"]=polish(z,video,result["primeiro_quadro"],result["mundo"]["tomada"],kit=kit)
        except (ValueError,np.linalg.LinAlgError,cv2.error) as error:
            print(f"Corpo: ajuste conjunto ignorado ({error})")
        from areas_polish import bridge_mesh
        from areas_seat import fill, person_mask, present, skeleton
        mask=person_mask(video,result["primeiro_quadro"],result["mundo"]["tomada"],found,cut,cache)
        z, interpolated = bridge_mesh(z, result["mundo"]["tomada"], present(body["estado"],mask))
        fill(body, interpolated)
        result["polimento"]["oclusoes"] = interpolated
        from areas_unite import unite
        settled=[]
        def settle(mesh):
            """O corpo resolvido no mundo. Qualquer falha devolve a malha como veio."""
            if "passos" not in kit:
                return mesh
            from areas_seat import settle
            try:
                mesh,result["polimento"]["mundo"]=settle(result,mesh,kit["passos"],mask)
                if (result["polimento"]["mundo"] or {}).get("aceito"):
                    settled.append(True)
            except (ValueError,IndexError,np.linalg.LinAlgError,cv2.error) as error:
                print(f"Corpo no mundo: ajuste ignorado ({error})")
            return mesh
        z=unite(result,z,settle)
        from areas_align import sole_reference
        sole_reference(result,z)
        if settled:
            skeleton(result,z)
        vis = np.asarray(body.get("visivel"), bool)
        if vis.shape == p.shape[:2] and p.shape[1] >= 27 and "tamanho" in result:
            frames = z["linhas"][:, 0].astype(int)
            i = frames - int(body.get("inicio", 0))
            if np.all((i >= 0) & (i < len(p))):
                knees = p[i, 25:27]
                visible = vis[i, 25:27].all(1) & ((knees > 0) & (knees < result["tamanho"])).all((1, 2))
                state = knee_support(z, result["mundo"]["tomada"], visible)
                body["apoio_joelho"] = dict(quadros=frames.tolist(), estimativa=state.tolist(),
                    legenda=["-1 incerto", "0 sem indicacao", "1 provavel"])
    dest=Path(output).with_suffix(".mhr.npz")
    with tempfile.NamedTemporaryFile(dir=dest.parent,suffix=".npz") as tmp:
        np.savez(tmp,**z)
        tmp.flush()
        with open(dest,"xb") as out:
            import shutil
            tmp.seek(0)
            shutil.copyfileobj(tmp,out)
    import hashlib
    with dest.open("rb") as stream:
        checksum = hashlib.sha256()
        for buf in iter(lambda: stream.read(1048576), b""):
            checksum.update(buf)
    body["mhr"]=dict(sha256=checksum.hexdigest(),arquivo=dest.name,quadros=len(z["malha"]),articulacoes=127,
                     rotacao="xyzw global MHR",estado="estimada",
                     quadros_interpolados=interpolated,
                     quadros_modelo=[int(row[0]) for row in rows])


def knee_support(z, shots, visible):
    """Hipótese por linha MHR. -1 desconhecido, 0 sem indicação, 1 apoio provável."""
    from scipy.ndimage import median_filter
    frames = np.asarray(z["linhas"])[:, 0].astype(int)
    joints = np.asarray(z["juntas"])
    mesh = np.asarray(z["malha"])
    status = np.full(len(frames), -1, np.int8)
    if (len(frames) < 5 or joints.ndim != 3 or joints.shape[1] < 15
            or not mesh.shape[1] or np.shape(visible) != frames.shape
            or np.any(frames < 0) or np.any(frames >= len(shots))):
        return status
    legs = joints[:, 9:15]
    floor = mesh[:, :, 1].max(1)
    good = np.isfinite(legs).all((1, 2)) & np.isfinite(floor)
    split = (np.diff(frames) != 1) | (np.diff(np.asarray(shots)[frames]) != 0)
    split |= ~good[1:] | ~good[:-1]
    for ix in np.split(np.arange(len(frames)), np.flatnonzero(split) + 1):
        if len(ix) < 5:
            continue
        x = legs[ix]
        length = np.median(np.linalg.norm(x[:, :2] - x[:, 2:4], axis=2))
        if length <= 1e-6:
            continue
        knee = floor[ix, None] - x[:, 2:4, 1]
        hip = floor[ix] - x[:, :2, 1].mean(1)
        low = knee.min(1)
        candidate = (low < .75 * length) & (np.ptp(knee, 1) > .3 * length)
        status[ix] = 0
        if candidate.any():
            near = candidate & (low < .16 * length)
            near &= hip < np.median(hip[candidate]) + .15 * length
            status[ix] = median_filter(near.astype(np.int8), 5)
    status[~np.asarray(visible, bool)] = -1
    return status
