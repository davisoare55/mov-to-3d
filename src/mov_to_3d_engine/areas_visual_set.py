"""Conservative instance-level review of overlapping open-vocabulary proposals.

The review only supplies seeds. Neither class agreement nor colour counts as a
measurement of pose. Depth, motion and mask propagation still use the video.
"""
from collections import defaultdict
from dataclasses import dataclass, field

import cv2
import numpy as np

SPECIES = frozenset(("dog", "cat", "horse", "goat", "camel", "bird", "rabbit", "cow", "sheep"))
PROMPTS = ("geometric shape", "3d shape", "floating object", "ring", "cone", "cube", "cylinder")


def frames(d):
    return np.asarray(d["frames"], int)[np.asarray(d["obj"][:, 0], int)]


def subset(d, keep):
    return dict(d, obj=d["obj"][keep], obj_masks=d["obj_masks"][keep])


def mask(d, i, size=None):
    h, w = map(int, d["shape"])
    if not (0 < w <= 8192 and 0 < h <= 8192 and w*h <= 16_777_216):
        raise ValueError("dimensões inválidas da máscara")
    a = np.unpackbits(d["obj_masks"][i], count=w*h).reshape(h, w)
    if size and (w, h) != tuple(size):
        return cv2.resize(a, size, interpolation=cv2.INTER_NEAREST)
    return a


def iou(a, b):
    shared = cv2.countNonZero(cv2.bitwise_and(a, b))
    return shared / max(1, cv2.countNonZero(a) + cv2.countNonZero(b) - shared)


def animals(found, people, explicit, cuts=()):
    """Remove a duplicate at its actual frame, retaining independent animals."""
    if "animal" in explicit or not any(k == "animal" for k, _ in found):
        return found
    reference = defaultdict(list)
    for name, d in [*found, *people]:
        if name not in SPECIES | {"person"} or "shape" not in d:
            continue
        for i, f in enumerate(frames(d)):
            score = float(d["obj"][i, 2])
            if score >= (.75 if name == "person" else .56):
                reference[int(f)].append((name, score, i, d))
    if not reference:
        return found
    result = []
    for name, d in found:
        if name != "animal" or "shape" not in d:
            result.append((name, d))
            continue
        fs = frames(d)
        rows = defaultdict(list)
        for i, f in enumerate(fs):
            if f not in reference:
                continue
            a = mask(d, i)
            for other, score, j, ref in reference[int(f)]:
                human = other == "person"
                if human and score - float(d["obj"][i, 2]) < .16:
                    continue
                if iou(a, mask(ref, j, a.shape[::-1])) >= (.89 if human else .84):
                    rows[int(np.searchsorted(cuts, f, side="right")), other].append(i)
        keep = np.ones(len(fs), bool)
        for indices in rows.values():
            if len(set(fs[indices])) >= 2:
                keep[indices] = False
        if keep.any():
            result.append((name, d if keep.all() else subset(d, keep)))
    return result


def delta(a, b):
    return np.abs((a - b + 90.) % 180. - 90.)


def colour(pixels):
    """Estimate the circular mode on just the chromatic part of an instance."""
    if len(pixels) < 24:
        return None
    hue = pixels[(pixels[:, 1] > 65) & (pixels[:, 2] > 50), 0].astype(int)
    if len(hue) < max(20, .48 * len(pixels)):
        return None
    hist = np.bincount(hue, minlength=180)
    peak = np.argmax(sum(np.roll(hist, shift) for shift in range(-4, 5)))
    near = (hue - peak + 90) % 180 - 90
    if np.mean(np.abs(near) <= 8) < .80:
        return None
    return float((peak + np.median(near)) % 180)


def crowded(d):
    """A normal single-object, sports or achromatic shot needs no second search."""
    if len(d.get("frames", ())) < 3 or "thumbs" not in d or len(d["obj"]) < 5:
        return False
    distinct = 0
    for i in np.unique(d["obj"][:, 0].astype(int)):
        ids = np.where((d["obj"][:, 0] == i) & (d["obj"][:, 2] >= .53))[0]
        if len(ids) < 2:
            continue
        hsv = cv2.cvtColor(d["thumbs"][i], cv2.COLOR_BGR2HSV)
        peaks = []
        for j in ids:
            q = colour(hsv[mask(d, j, hsv.shape[1::-1]) != 0])
            if q is not None and all(delta(q, p) >= 12 for p in peaks):
                peaks.append(q)
        distinct += len(peaks) >= 2
        if distinct >= 2:
            return True
    return False


@dataclass
class Hit:
    index: int
    frame: int
    hue: float
    area: float
    shape: np.ndarray
    votes: set = field(default_factory=set)

    def agrees(self, other):
        return delta(self.hue, other.hue) <= 7 and .16 < self.area/other.area < 6.25


def measurements(m):
    cs, tree = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    j = max(range(len(cs)), key=lambda k: cv2.contourArea(cs[k]))
    p = cs[j]
    a = cv2.contourArea(p)
    if a < 140 or a < .73 * cv2.countNonZero(m):
        return None
    hull = cv2.convexHull(p)
    outer = cv2.contourArea(hull)
    w, h = cv2.minAreaRect(p)[1]
    hole = max((cv2.contourArea(v) for v, r in zip(cs, tree[0]) if r[3] == j), default=0)
    ellipse = np.pi * w * h/4
    poly = cv2.approxPolyDP(hull, .018*cv2.arcLength(hull, True), True)
    return np.array([outer/(np.pi * cv2.minEnclosingCircle(p)[1]**2), min(w, h)/max(w, h),
                     cv2.minEnclosingTriangle(hull)[0]/outer, hole/a, a/outer, outer/ellipse, len(poly)])


def gather(all_found, extras):
    """Corroborate visible masks across queries. Never cluster solely by label."""
    base = extras["geometric shape"]
    if not 1 <= len(base["obj"]) <= 2500:
        return []
    references = defaultdict(list)
    for name, d in [*all_found, *extras.items()]:
        if name == "geometric shape" or "shape" not in d:
            continue
        for i, f in enumerate(frames(d)):
            if d["obj"][i, 2] >= .49:
                references[int(f)].append((name, d, i))
    chosen = []
    cache = {}
    for i, frame in enumerate(frames(base)):
        if frame not in references:
            continue
        thumb = base["thumbs"][int(base["obj"][i, 0])]
        a = mask(base, i)
        small = cv2.resize(a, thumb.shape[1::-1], interpolation=cv2.INTER_NEAREST)
        area = cv2.countNonZero(small)
        if not 24 <= area < .18 * small.size:
            continue
        col = colour(cv2.cvtColor(thumb, cv2.COLOR_BGR2HSV)[small != 0])
        if col is None:
            continue
        props = measurements(a)
        if props is None:
            continue
        hit = Hit(i, int(frame), col, area, props)
        for name, d, j in references[int(frame)]:
            key = (id(d), j)
            if key not in cache:
                if len(cache) >= 640:
                    return []
                cache[key] = mask(d, j, thumb.shape[1::-1])
            if iou(cache[key], small) >= .75:
                hit.votes.add(name)
        if hit.votes - ({"ball"} | set(PROMPTS)):
            continue
        chosen.append(hit)
    return chosen


def groups(hits):
    """Each ambiguous appearance is omitted instead of combining two identities."""
    pool = [r for r in hits if r.votes & {"3d shape", "floating object"}]
    used = set()
    output = []
    while pool and len(output) < 12:
        anchor = max(pool, key=lambda r: sum(other.agrees(r) for other in pool))
        seeds = [s for s in pool if s.agrees(anchor)]
        pool = [x for x in pool if not x.agrees(anchor)]
        if len({s.frame for s in seeds}) < max(3, len(seeds) - 1):
            continue
        if len({s.frame for s in seeds if {"3d shape", "floating object"} <= s.votes}) < 2:
            continue
        candidates = defaultdict(list)
        for h in hits:
            if h.index not in used and h.agrees(anchor):
                candidates[h.frame].append(h)
        observations = []
        for rows in candidates.values():
            supported = [h for h in rows if h.votes]
            if len(supported) == 1:
                observations.append(supported[0])
            elif len(rows) == 1:
                observations.append(rows[0])
        if len(observations) < 3 or sum("3d shape" in x.votes or "floating object" in x.votes for x in observations) < 3:
            continue
        if any(any(delta(q.hue, h.hue) <= 7 for h in observations) for g in output for q in g):
            continue
        used.update(x.index for x in observations)
        output.append(observations)
    return output


def category(rows):
    shape = np.array([r.shape for r in rows])
    circular, ratio, triangle, hole, solidity, ellipse, sides = np.median(shape, axis=0)

    def votes(label):
        return sum(label in r.votes for r in rows)

    if votes("ring") >= 2 and (shape[:, 3] >= .035).sum() >= 2:
        return "torus"
    if votes("cone") >= 2 and triangle < 1.28:
        return "cone"
    if votes("ball") >= 2 and circular > .89 and ratio > .91 and solidity > .94:
        return "ball"
    if votes("cylinder") >= 2 and ratio < .9:
        return "cylinder"
    if votes("cube") >= 2 and sides <= 6 and ellipse > 1.03:
        return "box"
    if votes("ball") >= 2 and ratio < .83 and .92 < ellipse < 1.06 and solidity > .966:
        return "egg"
    if solidity < .966:
        return "irregular object"
    return "convex object"


def review(found, people, explicit, cuts, detect):
    """Leave ambiguous balls intact unless other queries also support a collection."""
    original = list(found)
    try:
        found = animals(original, people, explicit, cuts)
        if explicit or len(cuts) or not any(k == "ball" and crowded(d) for k, d in found):
            return found
        extra = dict(detect(PROMPTS))
        if not all(x in extra for x in PROMPTS[:3]):
            return found
        hits = gather([*found, *people], extra)
        clusters = groups(hits)
        if len(clusters) < 3:
            return found
        base = extra["geometric shape"]
        by_label = defaultdict(list)
        for cluster in clusters:
            by_label[category(cluster)].extend(h.index for h in cluster)
        if len(by_label) < 2 or any(k != "ball" and k in by_label for k, _ in found):
            return found
        occupied = defaultdict(list)
        for ids in by_label.values():
            for i in ids:
                f = int(base["frames"][int(base["obj"][i, 0])])
                occupied[f].append(mask(base, i, (320, 180)))
        revised = []
        for name, d in found:
            if name == "ball":
                keep = [i for i, f in enumerate(frames(d))
                        if not any(iou(mask(d, i, (320, 180)), b) >= .70 for b in occupied[int(f)])]
                if keep:
                    independent = [i for i in keep if d["obj"][i, 2] >= .65]
                    if len(set(frames(d)[independent])) >= 2:
                        # Do not replace a separate, repeatedly confirmed ball.
                        if name in by_label:
                            return found
                        revised.append((name, subset(d, keep)))
            else:
                revised.append((name, d))
        for label, ids in by_label.items():
            item = subset(base, sorted(ids))
            kinds = [rows for rows in clusters if category(rows) == label]
            if len(kinds) == 1:
                hues = [x.hue for x in kinds[0] if x.votes]
                middle = hues[0] + np.median((np.asarray(hues) - hues[0] + 90) % 180 - 90)
                if len(hues) >= 3 and max(delta(np.asarray(hues), middle)) <= 8:
                    item["confirmed_instance"] = float(middle % 180)
            revised.append((label, item))
        return revised
    except (RuntimeError, OSError, ValueError, IndexError, KeyError, TypeError, cv2.error) as exc:
        print("Revisão de instâncias indisponível:", type(exc).__name__)
        return original


def appearance(img, region, hue):
    """Fraction matching a learned colour. White logo or shadow is not a rival."""
    x, y, w, h = cv2.boundingRect(region.view(np.uint8))
    if w*h < 24:
        return 0., 0.
    pixels = img[y:y+h, x:x+w][region[y:y+h, x:x+w]]
    hsv = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    rich = hsv[(hsv[:, 1] > 60) & (hsv[:, 2] > 45)]
    if len(rich) < 12:
        return 0., 0.
    return float(np.mean(delta(rich[:, 0].astype(float), hue) <= 9)), len(rich) / len(hsv)


def reconcile_one(images, group, data):
    """Resolve diverging tracks before deduplication, with independent detector anchors."""
    n = len(images)
    if len(group) > 3 or n < 3:
        return None
    hue = data["confirmed_instance"]
    h, w = images[0].shape[:2]
    evidence = {}
    for j, f in enumerate(frames(data)):
        if not 0 <= f < n or f in evidence:
            return None
        evidence[int(f)] = mask(data, j, (w, h)).astype(bool)
    quality = np.zeros((len(group), n))
    inliers = np.zeros_like(quality)
    rich = np.zeros_like(quality)
    for j, candidate in enumerate(group):
        if candidate["m"].shape != (n, h, w) or candidate["m"].dtype != np.bool_:
            return None
        for i in np.flatnonzero(candidate["tem"]):
            v = candidate["m"][i]
            s, fraction = appearance(images[i], v, hue)
            inliers[j, i], rich[j, i] = s, fraction
            if i in evidence:
                quality[j, i] = iou(v.view("uint8"), evidence[i].view("uint8"))
    # A proposal leaking into a different object must not dominate by length.
    verified = (quality > .68) & (inliers > .68) & (rich >= .38)
    ids = np.where(verified.any(0))[0]
    if len(ids) < 3:
        return None
    top = int(np.argmax(verified.sum(1)))
    initial = group[top]
    support = np.median(rich[verified])
    reliable = (inliers >= .63) & (rich >= max(.28, .5*support))
    rejected = (rich >= .32) & (inliers < .19)
    for j in range(len(group)):
        active = np.flatnonzero(reliable[j])
        # Never transfer a mask across an interval that has no anchor of its own.
        for run in np.split(active, np.flatnonzero(np.diff(active) > 3)+1):
            if len(run) and not verified[j, run].any():
                reliable[j, run] = False
    updates = {}
    for i in range(n):
        if reliable[top, i] or quality[top, i] > .8:
            continue
        others = [j for j in range(len(group)) if j != top and reliable[j, i]]
        if others and (rejected[top, i] or not initial["tem"][i] or inliers[top, i] < .45):
            alt = max(others, key=lambda j: quality[j, i]+inliers[j, i])
            updates[i] = group[alt]["m"][i]
        elif rejected[top, i] and quality[top, i] < .4:
            updates[i] = None
        elif initial["tem"][i] and inliers[top, i] < .10 and i not in evidence:
            q = slice(max(0, i-2), min(n, i+3))
            if rejected[top, q].sum() >= 2 and not reliable[top, q].any():
                updates[i] = None
    if not updates:
        return None
    checks = {}
    m = initial["m"].copy()
    for i, v in updates.items():
        m[i] = v if v is not None else False
    for i, truth in evidence.items():
        if m[i].any():
            checks[i] = iou(truth.view("uint8"), m[i].view("uint8"))
    return dict(initial, m=m, tem=m.any(axis=(1, 2)),
                conferencia=np.array(sorted(checks.items()), float).reshape(-1, 2)), updates


def reconcile(images, rows, names, cache, cuts, log):
    """New mask files are content-addressed, preserving every original proposal."""
    if not cache or len(cuts) or not rows:
        return rows
    from pathlib import Path
    from areas_sensor import digest, save_part
    out = list(rows)
    for name, d in names:
        if "confirmed_instance" not in d:
            continue
        group = [row for row in out if row["nome"] == name]
        if not group:
            continue
        try:
            changes = reconcile_one(images, group, d)
            if not changes:
                if len(group) == 1:
                    out = [dict(item, classificacao_conjunta=True) if item is group[0] else item for item in out]
                continue
            row, updates = changes
            row = dict(row, classificacao_conjunta=True)
            packed = np.packbits(row["m"].reshape(len(images), -1), 1)
            checks = row["conferencia"]
            file = Path(cache) / ("alvo-" + digest("consensus-v1", name, packed, checks, row["recorte"]["lados"]) + ".npz")
            save_part(file, dict(m0=packed, c0=checks, l0=np.array([], str), sobra=np.array(0)))
            row["recorte"] = dict(row["recorte"], arquivo=file.name, parte="m0")
            first = next(j for j, item in enumerate(out) if item["nome"] == name)
            out = [item for item in out if item["nome"] != name]
            out.insert(first, row)
            others = sum(q is not None for q in updates.values())
            log(f"{name}: {others} recuperados por outra máscara, {len(updates)-others} sem identidade confirmada")
        except (ValueError, TypeError, KeyError, IndexError, OSError, cv2.error) as exc:
            log("Revisão de identidade indisponível: " + type(exc).__name__)
    return out
