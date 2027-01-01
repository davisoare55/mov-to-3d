"""Place the lightweight object meshes in a single camera solve, at a common instant."""

import numpy as np
from .lowpoly import anatomy
import cv2

# OpenCV camera coordinates to glTF. The Q6 export's initial view looks along -X.
FLIP = np.diag([1.0, -1.0, -1.0])
VIEW = np.array([[0.0, 0.0, -1.0], [0.0, -1.0, 0.0], [-1.0, 0.0, 0.0]])


def fit(vertices, rotation, depth, box, focal, principal):
    """Fit one uniform scale at fixed solver depth, respecting perspective."""
    v = vertices @ rotation.T
    v -= (v.min(0) + v.max(0)) / 2
    target = (box[:2] + box[2:]) / 2
    span = box[2:] - box[:2]
    if depth <= 0 or focal <= 0 or min(span) <= 0:
        raise ValueError("Invalid projection")
    shift = (target - principal) * depth / focal
    scale = depth * max(span) / (focal * max(np.ptp(v[:, :2], axis=0)))
    for _ in range(6):
        q = v * scale + np.r_[shift, depth]
        if np.min(q[:, 2]) <= 0:
            raise ValueError("Mesh crosses camera")
        uv = q[:, :2] / q[:, 2:] * focal + principal
        shift += (target - (uv.min(0) + uv.max(0)) / 2) * depth / focal
        scale *= max(span) / max(np.ptp(uv, axis=0))
    return v * scale + np.r_[shift, depth]


def align_visible(v, box, size, f, c):
    # Anchor the observed edge when the opposite one leaves the sensor.
    for axis in (0, 1):
        low, high = box[axis] <= 3, box[axis + 2] >= size[axis] - 3
        if low == high:
            continue
        edge = box[axis + 2] if low else box[axis]
        offsets = (edge - c[axis]) * v[:, 2] / f - v[:, axis]
        v[:, axis] += offsets.min() if low else offsets.max()
    return v


def scene(data, report, output, cache):
    import trimesh

    world = data["mundo"]
    start = data.get("primeiro_quadro", 0)
    tracks = {}
    scores = np.zeros(data["quadros"])
    width, height = data["tamanho"]
    for key, meta in report["meshes"].items():
        a = data["areas"][key]
        if anatomy(key, a):
            continue
        seed = meta["frame"] - start
        if not a.get("mundo", {}).get("centro"):
            continue
        candidates = {}
        for j, x, y, r, b in a["caixas"]:
            j = int(j)
            if a["estado"][j] == "ausente" or world["tomada"][j] != world["tomada"][seed]:
                continue
            if not np.isfinite(np.array(a["mundo"]["centro"][j], float)).all():
                continue
            complete = min(x, y, width - r, height - b) > 2
            candidates[j] = np.array([x, y, r, b])
            scores[j] += (1 if complete else 0.14) * (1 if a["estado"][j] != "estimada" else 0.5) * (1 + 0.4 / (1 + abs(seed - j) / 12))
        tracks[key] = (a, seed, candidates)
    if not scores.any():
        raise ValueError("No common camera solution")
    j = int(scores.argmax())
    C = np.array(world["origem_camera"][j], float)
    Q = np.array(world["rotacao_camera"][j], float)
    f = world["focal_px"][j]
    c = np.array(world["centro_px"])
    if not np.allclose(c, [width / 2, height / 2], atol=1):
        raise ValueError("Off-axis camera unsupported")
    result = trimesh.Scene()
    summary = dict(frame=j + start, objects={}, skipped={})
    for key, (a, seed, boxes) in tracks.items():
        if j not in boxes:
            summary["skipped"][key] = "outside common view"
            continue
        mesh = trimesh.load(output / report["meshes"][key]["file"], force="mesh", process=False)
        z = (Q.T @ (np.array(a["mundo"]["centro"][j]) - C))[2]
        rot = VIEW
        rigid = a.get("movimento") == "rigido" and "R" in a
        if rigid:
            rot = np.array(a["R"][j]) @ np.array(a["R"][seed]).T @ VIEW
        try:
            v = fit(mesh.vertices, rot, z, boxes[j], f, c)
        except ValueError as exc:
            summary["skipped"][key] = str(exc)
            continue
        if not np.isfinite(v).all():
            raise ValueError("Invalid camera coordinates")
        rec = a["recorte"]
        w, h = rec["lados"]
        with np.load(cache / rec["arquivo"], allow_pickle=False) as masks:
            mask = np.unpackbits(masks[rec["parte"]][j], count=w * h).reshape(h, w)

        def overlap(points):
            uv = (points[:, :2] / points[:, 2:] * f + c) * [w / width, h / height]
            drawn = np.zeros_like(mask)
            for tri in np.rint(uv).astype(np.int32)[mesh.faces]:
                cv2.fillConvexPoly(drawn, tri, 1)
            return float((mask & drawn).sum() / max(1, (mask | drawn).sum()))

        iou = initial = overlap(v)
        method = "relative" if rigid else "view estimate"
        if iou < 0.75 and mask.any():
            x, y, bw, bh = cv2.boundingRect(mask)
            visible = np.array([x, y, x + bw, y + bh]) * np.tile([width / w, height / h], 2)
            aligned = align_visible(v.copy(), boxes[j], (width, height), f, c)
            if overlap(aligned) > iou + 0.01:
                iou, v, method = overlap(aligned), aligned, "visible edge"
            for angle in range(0, 360, 30):
                rotation = cv2.Rodrigues(np.array([0.0, 0.0, np.deg2rad(angle)]))[0] @ VIEW
                try:
                    alt = fit(mesh.vertices, rotation, z, visible, f, c)
                except ValueError:
                    continue
                alt = align_visible(alt, visible, (width, height), f, c)
                score = overlap(alt)
                if score > iou + 0.01:
                    iou, v, method = score, alt, "silhouette estimate"
        mesh.vertices = (v @ Q.T + C) @ FLIP
        result.add_geometry(mesh, geom_name=key, node_name=key)
        summary["objects"][key] = dict(depth=float(z), iou=iou, initial_iou=initial, rotation=method, review=iou < 0.6, state=a["estado"][j])
    if not result.geometry:
        raise ValueError("No object in front of camera")
    pose = np.eye(4)
    pose[:3, :3] = FLIP @ Q @ FLIP
    pose[:3, 3] = FLIP @ C
    result.camera = trimesh.scene.cameras.Camera(name="MOV3D", resolution=[width, height], focal=[f, f])
    result.camera_transform = pose

    def camera(tree):
        tree["cameras"][0]["perspective"].update(aspectRatio=width / height, yfov=float(2 * np.arctan(height / (2 * f))), znear=0.001)

    blob = trimesh.exchange.gltf.export_glb(result, tree_postprocessor=camera)
    with (output / "Scene.glb").open("xb") as file:
        file.write(blob)
    from .lowpoly_motion import animate

    try:
        summary["animation"] = animate(data, report, output, result, j, camera, cache)
    except (KeyError, ValueError, IndexError, TypeError, OSError) as exc:
        summary["animation_error"] = str(exc)
    return summary
