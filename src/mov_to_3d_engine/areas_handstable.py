"""Temporal filtering of estimated MHR hands. Never create missing samples."""
import numpy as np


def _weights(faces, n):
    # Keep the wrist attached to the existing forearm, tapering over four rings.
    w = np.ones(n)
    if n < 50 or not faces:
        return w
    tri = np.asarray(faces)
    edges = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
    edges, counts = np.unique(edges, axis=0, return_counts=True)
    w[edges[counts == 1]] = 0
    for _ in range(4):
        near = w[edges].min(axis=1) + .25
        np.minimum.at(w, edges[:, 0], near)
        np.minimum.at(w, edges[:, 1], near)
    return w


def _filter(rows):
    if len(rows) < 3:
        return
    samples, vertices = zip(*rows)
    x = np.stack(vertices)
    center = x.mean(axis=1, keepdims=True)
    local = x - center
    articulated = np.array([s["mhr"] == "articulada" for s in samples])
    wrist = _weights(samples[0].get("faces"), x.shape[1])
    # Keep observed motion. Bridge short silhouette failures only between
    # compatible articulated poses, never extrapolate through a real gap.
    poses = local.copy()
    ids = np.flatnonzero(articulated)
    for left, right in zip(ids, ids[1:]):
        if 1 < right-left <= 7:
            a, b = local[left], local[right]
            if np.linalg.norm(a-b) < .85 * min(np.linalg.norm(a), np.linalg.norm(b)):
                for i in range(left+1, right):
                    poses[i] = a + (b-a)*((i-left)/(right-left))
    for i in range(1, len(rows)-1):
        s = samples[i]
        if s.get("contato_estimado"):
            continue
        a, b, c = poses[i-1:i+2]
        # Isolated reversals get a stronger correction than sustained motion.
        distance = np.linalg.norm(a-c)
        spike = min(np.linalg.norm(a-b), np.linalg.norm(c-b))
        alpha = .95 if spike > 1.6*distance else .48
        target = b + alpha*((a+c)*.5-b)
        # Avoid collapsing the mesh when adjacent hands face opposite ways.
        if np.linalg.norm(target) < .7*np.linalg.norm(b) and alpha < .9:
            target = b
        shift = np.median(center[i-1:i+2], axis=0) - center[i]
        out = target + center[i] + .8*shift
        if articulated[i]:
            out = x[i] + wrist[:, None]*(out-x[i])
        if np.isfinite(out).all() and out[:, 2].min() > 0:
            s["vertices"] = out.round(7).tolist()


def stabilize(data):
    shots = (data.get("mundo") or {}).get("tomada") or []
    cuts = set(data.get("cortes") or [])
    for area in data["areas"].values():
        if area.get("nome") not in ("hand", "right hand", "left hand"):
            continue
        rows = []
        states = area.get("estado") or []
        for i, s in enumerate(area.get("malha_parcial") or []):
            valid = s and s.get("mhr") in ("articulada", "silhueta")
            if i < len(states) and states[i] in ("ausente", "perdida", "incerta"):
                valid = False
            try:
                x = np.asarray(s.get("vertices"), float) if valid else None
            except (TypeError, ValueError):
                x = None
            valid = (x is not None and x.ndim == 2 and x.shape[1] == 3 and len(x)
                     and np.isfinite(x).all() and x[:, 2].min() > 0)
            if rows and (not valid or i in cuts or (i < len(shots) and shots[i] != shots[i-1])
                         or x.shape != rows[-1][1].shape or s.get("faces") != rows[-1][0].get("faces")):
                _filter(rows)
                rows = []
            if valid:
                rows.append((s, x))
        _filter(rows)
