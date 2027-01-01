"""Opt-in local, object-space GLB export. No downloads or tracking edits."""

import hashlib
import json
from pathlib import Path
import re
import threading
import unicodedata
import cv2
import numpy as np

SHA = "857bed78233d49cba424bd3e71c66f0e7888ff80552fd7fadc30810ccba9b189"
_lock = threading.Lock()


def anatomy(key, area):
    """Route only exact human labels to the existing anatomical trackers."""
    for value in (key, area.get("nome"), area.get("classe")):
        if not isinstance(value, str):
            continue
        label = unicodedata.normalize("NFKD", value.casefold()).encode("ascii", "ignore").decode()
        label = re.sub(r"[ _-]+", " ", label.strip())
        label = re.sub(r" ?#?[0-9]+$", "", label).strip()
        if re.fullmatch(r"(?:(?:left|right|human) )?(?:hands?|maos?|mao|face|rosto|body|corpo|person|pessoa|head|cabeca|arms?|braco|forearm|antebraco|finger|dedo|wrist|punho|leg|perna|foot|pe)(?: (?:esquerda|direita|esquerdo|direito|left|right))?", label):
            return True
    return False


def best(rec, cache, n):
    name = rec["arquivo"]
    if Path(name).name != name or not name.endswith(".npz") or (cache / name).is_symlink():
        raise ValueError("Invalid mask path")
    w, h = rec["lados"]
    if not (0 < w <= 16384 and 0 < h <= 16384 and 0 < n * w * h <= 8_000_000_000):
        raise ValueError("Invalid mask size")
    with np.load(cache / name, allow_pickle=False) as z:
        bits = z[rec["parte"]]
    if bits.dtype != np.uint8 or bits.shape != (n, (w * h + 7) // 8):
        raise ValueError("Mask length mismatch")
    choices = []
    for i, row in enumerate(bits):
        m = np.unpackbits(row, count=w * h).reshape(h, w)
        area = cv2.countNonZero(m)
        if area < 64:
            continue
        score = (not (m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any()), area)
        choices.append((score, i))
    if not choices:
        raise ValueError("No usable mask")
    choices.sort(key=lambda entry: entry[0], reverse=True)
    (complete, largest), seed = choices[0]

    def unpack(i):
        return np.unpackbits(bits[i], count=w * h).reshape(h, w)

    # Prefer a representative silhouette to a single unusually large pose.
    # Thin objects lose width detail quickly when the view is foreshortened.
    short, long = sorted(cv2.minAreaRect(cv2.findNonZero(unpack(seed)))[1])
    if len(choices) >= 8 and long < 3 * short:
        sample = sorted(i for _, i in choices)
        ids = [sample[i] for i in np.linspace(0, len(sample) - 1, min(24, len(sample)), dtype=int)]
        candidates = [i for (ok, size), i in choices[:32] if ok == complete and size >= .60 * largest]
        thumbs = {}
        for i in set(ids + candidates):
            mask = unpack(i)
            x, y, a, b = cv2.boundingRect(mask)
            scale = 60 / max(a, b)
            mat = np.c_[np.eye(2) * scale, 32 - np.array([x + a / 2, y + b / 2]) * scale]
            thumbs[i] = cv2.warpAffine(mask, mat, (64, 64), flags=cv2.INTER_NEAREST)

        def affinity(i):
            return np.mean([(thumbs[i] & thumbs[j]).sum() / max(1, (thumbs[i] | thumbs[j]).sum()) for j in ids])

        alternative = max(candidates, key=affinity)
        # A much smaller end-on view often collapses depth despite good 2D overlap.
        alt = unpack(alternative)
        _, _, w0, h0 = cv2.boundingRect(unpack(seed))
        _, _, w1, h1 = cv2.boundingRect(alt)
        ratio = (w1 * h0) / (h1 * w0)
        supported = cv2.countNonZero(alt) >= .80 * largest or .8 <= ratio <= 1.25
        if supported and affinity(alternative) > affinity(seed) + .035:
            seed = alternative
    return seed, unpack(seed)


def crop(frame, m):
    h, w = frame.shape[:2]
    mask = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
    x, y, a, b = cv2.boundingRect(mask)
    scale = 512 * 0.85 / max(a - 1, b - 1, 1)
    mat = np.c_[np.eye(2) * scale, 256 - np.array([x + (a - 1) / 2, y + (b - 1) / 2]) * scale]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb[mask == 0] = 128
    return cv2.warpAffine(rgb, mat, (512, 512), borderValue=(128, 128, 128))


def export_objects(video, data, output, weights, cache=Path.home() / "Library/Caches/MOVto3D"):
    return export_batch([(video, data, output, cache)], weights)[0]


def export_batch(jobs, weights):
    """Keep one verified Q6 model only during this serial batch."""
    jobs = list(jobs)
    seen = set()
    for _, _, output, _ in jobs:
        if output.exists() or output.is_symlink() or output.resolve() in seen:
            raise ValueError("Choose a new mesh directory")
        seen.add(output.resolve())
    if not jobs:
        return []
    with weights.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
            raise ValueError("Expected verified TripoSR Q6_K weights")
    try:
        from . import _triposr as model
        import manifold3d  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(f"Install optional Q6 dependencies: {exc}") from exc
    with _lock:
        try:
            return [_export_video(*job, weights, model) for job in jobs]
        finally:
            model.w.clear()


def _export_video(video, data, output, cache, weights, model):
    report = {"space": "normalized object local", "meshes": {}, "skipped": {}}
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            raise ValueError("Unreadable video")
        for key, obj in data["areas"].items():
            if obj.get("tipo") != "objeto" or anatomy(key, obj):
                continue
            if str(obj.get("nome", key)).lower().split("_")[0] in {
                "animal", "dog", "cat", "bird", "horse", "camel", "goat", "cow", "zebra", "elephant", "lion", "fish"
            }:
                report["skipped"][key] = "Animal retained in deformable tracking"
                continue
            try:
                i, m = best(obj["recorte"], cache, data["quadros"])
                frame = data.get("primeiro_quadro", 0) + i
                if frame < 0 or not cap.set(cv2.CAP_PROP_POS_FRAMES, frame):
                    raise ValueError("Seek failed")
                ok, image = cap.read()
                if not ok or list(image.shape[1::-1]) != data["tamanho"]:
                    raise ValueError("Video dimensions or frame mismatch")
                if not model.w:
                    model.load(weights)
                mesh = model.reconstruct(crop(image, m))
                name = f"{len(report['meshes']):03d}-" + re.sub(r"[^a-zA-Z0-9_-]", "_", key)[:64] + ".glb"
                if not report["meshes"]:
                    output.mkdir()
                with (output / name).open("xb") as f:
                    f.write(mesh.export(file_type="glb"))
                report["meshes"][key] = dict(file=name, frame=frame, triangles=len(mesh.faces))
            except (KeyError, ValueError, TypeError, FileNotFoundError, cv2.error) as exc:
                report["skipped"][key] = str(exc)
    finally:
        cap.release()
    if not report["meshes"]:
        raise ValueError("No usable object tracks: " + str(report["skipped"]))
    if data.get("mundo"):
        from .lowpoly_scene import scene

        try:
            report["scene"] = scene(data, report, output, cache)
        except (ValueError, OSError, KeyError, IndexError, TypeError, cv2.error) as exc:
            report["scene_error"] = str(exc)
    with (output / "objects.json").open("x") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    return report
