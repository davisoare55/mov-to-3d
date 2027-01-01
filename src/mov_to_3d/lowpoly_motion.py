"""Bake a single solved shot into standard glTF TRS channels, without per-frame remeshing."""

import json
import struct
import numpy as np
from .lowpoly import anatomy
from scipy.spatial.transform import Rotation
from .lowpoly_scene import FLIP, VIEW, fit


def continuous(matrices):
    q = Rotation.from_matrix(matrices).as_quat()
    turns = np.sum(q[1:] * q[:-1], axis=1) < 0
    q[1:] *= np.cumprod(np.where(turns, -1, 1))[:, None]
    return q


def encode(blob, times, tracks, start, yfov=None):
    length = struct.unpack_from("<I", blob, 12)[0]
    tree = json.loads(blob[20 : 20 + length])
    binary = bytearray(blob[28 + length :])
    anim = dict(name="MOV.3D", channels=[], samplers=[], extras=dict(firstFrame=start))

    def accessor(array, kind):
        values = np.ascontiguousarray(array, dtype="<f4")
        if len(values) != len(times) or not np.isfinite(values).all():
            raise ValueError("Invalid animation keys")
        view = dict(buffer=0, byteOffset=len(binary), byteLength=values.nbytes)
        binary.extend(values.tobytes())
        item = dict(bufferView=len(tree["bufferViews"]), componentType=5126, count=len(times), type=kind)
        if kind == "SCALAR":
            item.update(min=[float(values.min())], max=[float(values.max())])
        tree["bufferViews"].append(view)
        tree["accessors"].append(item)
        return len(tree["accessors"]) - 1

    if len(times) < 2 or not np.all(np.diff(np.asarray(times, dtype="f")) > 0):
        raise ValueError("Invalid animation times")
    clock = accessor(times, "SCALAR")
    for i, node in enumerate(tree["nodes"]):
        key = None if "camera" in node else node["name"]
        if key not in tracks:
            continue
        node.pop("matrix", None)
        for path, values in tracks[key].items():
            node[path] = values[0].tolist()
            out = accessor(values, "VEC4" if path == "rotation" else "VEC3")
            anim["channels"].append(dict(sampler=len(anim["samplers"]), target=dict(node=i, path=path)))
            anim["samplers"].append(dict(input=clock, output=out, interpolation="STEP" if path == "scale" else "LINEAR"))
    if yfov is not None:
        values = np.asarray(yfov, float)
        if values.shape != (len(times),) or not np.all((values > 0) & (values < np.pi)):
            raise ValueError("Invalid lens samples")
        tree["cameras"][0]["perspective"]["yfov"] = float(values[0])
        if np.ptp(values) > 1e-7:
            ext = "KHR_animation_pointer"
            tree.setdefault("extensionsUsed", []).append(ext)
            target = dict(path="pointer", extensions={ext: dict(pointer="/cameras/0/perspective/yfov")})
            anim["channels"].append(dict(sampler=len(anim["samplers"]), target=target))
            anim["samplers"].append(dict(input=clock, output=accessor(values, "SCALAR"), interpolation="LINEAR"))
    tree["animations"] = [anim]
    tree["buffers"][0]["byteLength"] = len(binary)
    text = json.dumps(tree, separators=(",", ":"), allow_nan=False).encode()
    text += b" " * (-len(text) % 4)
    return struct.pack("<4sIII4s", b"glTF", 2, 28 + len(text) + len(binary), len(text), b"JSON") + text + struct.pack("<I4s", len(binary), b"BIN\0") + binary


def recover_pose(vertices, pose, box, size, focal, principal):
    """Correct excessive projection at reacquisition by translation only."""
    from .lowpoly_scene import align_visible

    v = vertices + pose
    span = box[2:] - box[:2]
    if min(span) <= 0 or v[:, 2].min() <= 0 or focal <= 0:
        return pose
    uv = v[:, :2] / v[:, 2:] * focal + principal
    ratio = np.ptp(uv, axis=0).max() / max(span)
    if ratio <= 1.05:
        return pose
    # A clipped silhouette is a lower bound. Leave margin for invisible edges.
    margin = 1.12 if np.any(box[:2] <= 3) or np.any(box[2:] >= size - 3) else 1.
    weight = min(1., (ratio - 1.05) / .4)
    center = (box[:2] + box[2:]) / 2
    for _ in range(6):
        z = np.median(v[:, 2])
        uv = v[:, :2] / v[:, 2:] * focal + principal
        v[:, :2] += (center - (uv.min(0) + uv.max(0)) / 2) * z / focal
        v[:, 2] += max(0., np.ptp(uv, axis=0).max() / (margin * max(span)) - 1) * v[:, 2].min()
    align_visible(v, box, size, focal, principal)
    return pose + weight * (v[0] - vertices[0] - pose)


def reacquire(vertices, rotations, positions, visible, boxes, camera, origins, world, size, anchor, evidence=None):
    from scipy.ndimage import median_filter

    corrected = positions.copy()
    lookup = {int(row[0]): np.asarray(row[1:], float) for row in boxes}
    ids = np.flatnonzero(visible)
    for run in np.split(ids, np.flatnonzero(np.diff(ids) > 1) + 1)[1:]:
        offsets = np.zeros((len(run), 3))
        for t, i in enumerate(run):
            if i not in lookup or i == anchor:
                continue
            inv = camera[i].T @ FLIP
            pose = inv @ positions[i] - camera[i].T @ origins[i]
            delta = recover_pose(vertices @ (inv @ rotations[i]).T, pose, lookup[i],
                                 np.asarray(size), world["focal_px"][i], np.asarray(world["centro_px"])) - pose
            offsets[t] = inv.T @ delta
        filtered = median_filter(offsets, size=(3, 1), mode="nearest")
        mask = np.any(offsets != 0, axis=1)
        if evidence is not None:
            import cv2
            packed, (width, height) = evidence
            gains = []
            for i, shift in zip(run[mask], filtered[mask]):
                target = np.unpackbits(packed[i], count=width * height).reshape(height, width)[::4, ::4]
                if not target.any():
                    continue
                view = camera[i].T @ FLIP
                v = vertices @ (view @ rotations[i]).T + view @ positions[i] - camera[i].T @ origins[i]

                def coverage(points):
                    if points[:, 2].min() <= 0:
                        return 0.
                    uv = points[:, :2] / points[:, 2:] * world["focal_px"][i] + world["centro_px"]
                    pixels = uv * np.array([width, height]) / np.asarray(size) / 4
                    hull = cv2.convexHull(np.rint(pixels).astype(np.int32))
                    drawn = np.zeros(target.shape, np.uint8)
                    cv2.fillConvexPoly(drawn, hull, 1)
                    return (target & drawn).sum() / (target | drawn).sum()

                gains.append(coverage(v + view @ shift) - coverage(v))
            # Accept a whole segment or none, avoiding per-frame switching.
            if not gains or np.mean(gains) < .01 or min(gains) < -.10:
                continue
        corrected[run[mask]] += filtered[mask]
    return corrected


def refine_shape(vertices, faces, samples, audit=None):
    """One object-space transform for the entire shot. Reserve alternating views for validation."""
    import cv2

    if len(samples) < 8:
        return vertices, {}
    pivot = vertices.mean(0)
    axes = np.linalg.eigh(np.cov(vertices.T))[1]
    local = (vertices - pivot) @ axes

    def score(v, views, exact=False):
        values = []
        for rotation, offset, focal, origin, mask in views:
            points = v @ rotation.T + offset
            if np.min(points[:, 2]) <= 1e-5:
                return np.zeros(len(views))
            uv = np.rint(points[:, :2] / points[:, 2:] * focal + origin).astype(np.int32)
            image = np.zeros_like(mask)
            if exact:
                for tri in uv[faces]:
                    cv2.fillConvexPoly(image, tri, 1)
            else:
                cv2.fillConvexPoly(image, cv2.convexHull(uv), 1)
            values.append((image & mask).sum() / max(1, (image | mask).sum()))
        return np.array(values)

    train, check = samples[::2], samples[1::2]
    best = score(vertices, train).mean()
    factors = np.ones(3)
    for step in (.16, .08, .04):
        for axis in (2, 1, 0):
            base = factors.copy()
            for sign in (-1, 1):
                trial = base.copy()
                trial[axis] += step * sign
                value = score((local * trial) @ axes.T + pivot, train).mean() - .04 * np.sum((trial - 1)**2)
                if value > best + .0005:
                    best, factors = value, trial
    if np.all(factors == 1):
        return vertices, {}
    candidate = (local * factors) @ axes.T + pivot
    old, new = score(vertices, check, True), score(candidate, check, True)
    if (new - old).min() < -.04 or new.mean() < old.mean() + .005:
        return vertices, {}
    if audit is not None:
        baseline = score(vertices, audit, True)
        for weight in (1., .5, .25, .125):
            adjusted = vertices + weight * (candidate - vertices)
            delta = score(adjusted, audit, True) - baseline
            if delta.min() >= -.04 and delta.mean() >= .002:
                factors = 1 + weight * (factors - 1)
                candidate = adjusted
                new = score(candidate, check, True)
                break
        else:
            return vertices, {}
    return candidate, dict(factors=factors.tolist(), before=float(old.mean()), after=float(new.mean()), checked=len(check))


def shape_views(area, cache, ids, rotations, centers, Q, C, world, size):
    rec = area["recorte"]
    w, h = rec["lados"]
    scale = np.array([w, h]) / np.asarray(size) / 4
    with np.load(cache / rec["arquivo"], allow_pickle=False) as masks:
        packed = masks[rec["parte"]]
    samples = []
    for i in ids[np.linspace(0, len(ids)-1, min(512, len(ids)), dtype=int)]:
        mask = np.unpackbits(packed[i], count=w*h).reshape(h, w)[::4, ::4].copy()
        if mask.sum() < 32:
            continue
        inv = Q[i].T @ FLIP
        samples.append((inv @ rotations[i], inv @ centers[i] - Q[i].T @ C[i],
                        world["focal_px"][i] * scale, world["centro_px"] * scale, mask))
    return samples


def tracking_mesh(mesh, views):
    """One fixed manifold proxy per track. Keep the source if geometry or projection drifts."""
    import cv2

    count = len(mesh.faces)
    stats = dict(source=count, faces=count, reason="keep")
    if count <= 320 or not views or not mesh.is_volume:
        return mesh, stats
    sample = [views[i] for i in np.linspace(0, len(views)-1, min(12, len(views)), dtype=int)]

    def silhouettes(body):
        rows = []
        for rotation, shift, focal, origin, mask in sample:
            v = body.vertices @ rotation.T + shift
            if np.min(v[:, 2]) <= 1e-5:
                return []
            xy = np.rint(v[:, :2] / v[:, 2:] * focal + origin)
            if not np.isfinite(xy).all() or np.abs(xy).max() > 1e6:
                return []
            image = np.zeros(mask.shape, np.uint8)
            for tri in xy.astype(np.int32)[body.faces]:
                cv2.fillConvexPoly(image, tri, 1)
            rows.append(image)
        return rows

    source = silhouettes(mesh)
    if not source:
        return mesh, stats
    import trimesh
    try:
        import manifold3d as md
        base = mesh
        if mesh.euler_number > 2:
            main = max(mesh.split(only_watertight=False), key=lambda part: abs(part.volume))
            if main.is_volume and abs(main.volume / mesh.volume - 1) < .0001:
                base = main
        body = md.Manifold(md.Mesh(np.ascontiguousarray(base.vertices, dtype="f"),
                                   np.ascontiguousarray(base.faces, dtype=np.uint32)))
    except (ImportError, RuntimeError, ValueError) as err:
        stats["reason"] = type(err).__name__
        return mesh, stats
    for tolerance in (.04, .03, .025, .022, .018, .015):
        try:
            raw = body.simplify(float(mesh.extents.max()) * tolerance).to_mesh()
            proxy = trimesh.Trimesh(raw.vert_properties[:, :3], raw.tri_verts, process=False)
        except (RuntimeError, ValueError):
            continue
        if (not proxy.is_volume or proxy.euler_number != base.euler_number or
                len(proxy.faces) >= count * .85 or abs(proxy.volume / mesh.volume - 1) > .025 or
                np.any(np.abs(proxy.bounds - mesh.bounds) > .025 * mesh.extents)):
            continue
        images = silhouettes(proxy)
        if not images:
            continue
        scores = [float((a & b).sum() / max(1, (a | b).sum())) for a, b in zip(source, images)]
        if min(scores) >= .95 and np.mean(scores) >= .97:
            stats.update(reason="manifold", faces=len(proxy.faces), min_iou=min(scores))
            return proxy, stats
    return mesh, stats


def animate(data, report, output, reference, index, camera, cache):
    import trimesh

    world = data["mundo"]
    n = data["quadros"]
    start = data.get("primeiro_quadro", 0)
    if n < 2 or len(set(world["tomada"])) != 1 or len(world["focal_px"]) != n or not np.all(np.asarray(world["focal_px"]) > 0) or data["fps"] <= 0:
        raise ValueError("Animation requires one shot with valid focal lengths and positive fps")
    Q = np.array(world["rotacao_camera"], float)
    C = np.array(world["origem_camera"], float)
    tracks = {None: dict(translation=C @ FLIP, rotation=continuous(FLIP @ Q @ FLIP))}
    result = trimesh.Scene()
    info = {}
    for key, entry in report["meshes"].items():
        a = data["areas"][key]
        if anatomy(key, a):
            continue
        if not a.get("mundo", {}).get("centro"):
            continue
        centers = np.asarray(a["mundo"]["centro"], float) @ FLIP
        visible = np.array(a["estado"]) != "ausente"
        visible &= np.isfinite(centers).all(1)
        rigid = a.get("movimento") == "rigido" and "R" in a
        if rigid:
            basis = FLIP @ Q @ np.asarray(a["R"], float)
            visible &= np.isfinite(basis).all((1, 2))
        if key in reference.geometry:
            j = index
            mesh = reference.geometry[key].copy()
        else:
            j = entry["frame"] - start
            if not visible[j]:
                continue
            box = next((np.array(row[1:]) for row in a["caixas"] if row[0] == j), None)
            if box is None:
                continue
            mesh = trimesh.load(output / entry["file"], force="mesh", process=False)
            z = (Q[j].T @ (FLIP @ centers[j] - C[j]))[2]
            v = fit(mesh.vertices, VIEW, z, box, world["focal_px"][j], np.asarray(world["centro_px"]))
            mesh.vertices = (v @ Q[j].T + C[j]) @ FLIP
        if not visible[j]:
            continue
        mesh.vertices -= centers[j]
        ids = np.flatnonzero(visible)
        # Hold the nearest observed transform through hidden frames. Scale is only a visibility switch.
        right = np.minimum(ids.searchsorted(np.arange(n)), len(ids) - 1)
        left = np.maximum(right - 1, 0)
        nearest = np.where(np.arange(n) - ids[left] <= ids[right] - np.arange(n), ids[left], ids[right])
        rot = basis[nearest] @ basis[j].T if rigid else np.tile(np.eye(3), (n, 1, 1))
        if np.any(np.diff(ids) > 1) and a.get("recorte"):
            rec = a["recorte"]
            with np.load(cache / rec["arquivo"], allow_pickle=False) as masks:
                centers = reacquire(np.asarray(mesh.vertices), rot, centers, visible, a["caixas"], Q, C,
                                    world, data["tamanho"], j, (masks[rec["parte"]], rec["lados"]))
        shape, views = {}, []
        if a.get("recorte"):
            views = shape_views(a, cache, ids, rot, centers, Q, C, world, data["tamanho"])
            subset = [views[t] for t in np.linspace(0, len(views)-1, min(24, len(views)), dtype=int)]
            refined, shape = refine_shape(np.asarray(mesh.vertices), np.asarray(mesh.faces), subset, views)
            if shape:
                mesh.vertices = refined
        mesh, reduction = tracking_mesh(mesh, views)
        tracks[key] = dict(translation=centers[nearest], rotation=continuous(rot), scale=np.repeat(visible[:, None], 3, axis=1).astype(float))
        result.add_geometry(mesh, geom_name=key, node_name=key)
        info[key] = dict(shape=shape, simplification=reduction, visible=int(visible.sum()), anchor=j + start, mode="rigid" if rigid else "translation")
    if not info:
        raise ValueError("No timed objects")
    result.camera = reference.camera
    result.camera_transform = reference.camera_transform
    blob = trimesh.exchange.gltf.export_glb(result, tree_postprocessor=camera)
    yfov = 2 * np.arctan(data["tamanho"][1] / (2 * np.asarray(world["focal_px"])))
    payload = encode(blob, np.arange(n) / data["fps"], tracks, start, yfov)
    with (output / "Motion.glb").open("xb") as file:
        file.write(payload)
    native_preview(data, tracks, result.geometry, output, cache)
    return dict(file="Motion.glb", preview="PreviewQ6.json", frames=n, fps=data["fps"], objects=info)


def visibility_curve(visible, fps):
    """Ease the guide back in after a gap, leaving physical scale untouched."""
    result = []
    elapsed = None
    for show in visible:
        if not show:
            elapsed = 0
        elif elapsed is not None:
            elapsed += 1
        u = 1. if elapsed is None else min(1., elapsed / max(1., fps * .16))
        result.append(u * u * (3 - 2 * u))
    return result


def camera_masks(area, cache, hands, visible):
    import cv2

    rec = area["recorte"]
    width, height = rec["lados"]
    with np.load(cache / rec["arquivo"], allow_pickle=False) as masks:
        packed = masks[rec["parte"]]
    rows = []
    for i, show in enumerate(visible):
        polygons = []
        rows.append(polygons)
        if not show:
            continue
        mask = np.unpackbits(packed[i], count=width * height).reshape(height, width)
        for other, w, h in hands:
            front = np.unpackbits(other[i], count=w * h).reshape(h, w)
            if front.shape != mask.shape:
                front = cv2.resize(front, (width, height), interpolation=cv2.INTER_NEAREST)
            mask[cv2.dilate(front, np.ones((3, 3), np.uint8)) != 0] = 0
        contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            path = cv2.approxPolyDP(contour, .85, True).reshape(-1, 2)
            if len(path) >= 3:
                polygons.append(np.round((path + .5) / [width, height], 5).tolist())
    return rows


def native_preview(data, tracks, geometry, output, cache=None):
    """Translate the animated glTF poses into Mac RigidGuide camera space, leaving the solve intact."""
    native = dict(data, areas=dict(data["areas"]))
    camera = tracks[None]
    inv = FLIP @ Rotation.from_quat(camera["rotation"]).as_matrix().transpose(0, 2, 1)
    hands = []
    if cache is not None:
        for name, area in data["areas"].items():
            if area.get("tipo") != "objeto" or not anatomy(name, area):
                continue
            native["areas"].pop(name, None)
            rec = area.get("recorte")
            if not rec:
                continue
            path = cache / rec["arquivo"]
            if path.parent != cache or path.is_symlink() or path.suffix != ".npz" or not path.is_file():
                continue
            with np.load(path, allow_pickle=False) as masks:
                packed = masks[rec["parte"]].copy()
            packed[np.asarray(area["estado"]) == "ausente"] = 0
            hands.append((packed, *rec["lados"]))
    else:
        native["areas"] = {k: a for k, a in native["areas"].items()
                           if a.get("tipo") != "objeto" or not anatomy(k, a)}
    for key, mesh in geometry.items():
        if anatomy(key, data["areas"][key]):
            continue
        obj = tracks[key]
        rot = inv @ Rotation.from_quat(obj["rotation"]).as_matrix()
        shift = np.einsum("nij,nj->ni", inv, obj["translation"] - camera["translation"])
        guide = dict(vertices=mesh.vertices.tolist(), faces=mesh.faces.tolist(), R=rot.tolist(), t=shift.tolist(), sem_suporte=[])
        original = data["areas"][key]
        if cache is not None and original.get("recorte"):
            visible = obj["scale"][:, 0] != 0
            guide["opacidade_q6"] = visibility_curve(visible, data["fps"])
            guide["recorte_q6"] = camera_masks(original, cache, hands, visible)
        native["areas"][key] = dict(
            tipo="objeto", nome=original.get("nome", key), estado=[state if show else "ausente" for state, show in zip(original["estado"], obj["scale"][:, 0])], geometria=guide
        )
    with (output / "PreviewQ6.json").open("x") as file:
        json.dump(native, file, allow_nan=False, separators=(",", ":"), ensure_ascii=False)
