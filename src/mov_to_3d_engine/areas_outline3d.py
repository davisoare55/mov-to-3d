"""Fit one rigid shape over time from confirmed instance masks.

Camera motion and depth samples stay independent. Fit alternate boundary
directions and measure projection on the remaining directions. Ambiguous
rotations stay marked as estimates. Never promote a contour to a 6-DoF reading.
"""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
import cv2 as cv
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull
import areas_reproject as proxy
from areas_layers import packed, bitmap
from areas_place import _rings_faces

N = 40
angles = np.arange(N)*2*np.pi/N
U = np.stack([np.cos(angles), np.sin(angles)], axis=1)
FIT = U[::2]
CHECK = U[1::2]
KINDS = {"torus": "toro", "egg": "ovo", "cone": "cone", "cylinder": "cilindro",
         "box": "caixa_arestas", "convex object": "envoltoria_3d_do_recorte"}
PROFILES = {"torus": (.22, .26, .30, .34, .38), "cone": (.54, .62, .70, .78, .86, .94, 1.02, 1.1),
            "cylinder": (.40, .45, .50, .55, .60, .65, .70, .75, .80, .85, .90), "egg": (.48, .52, .56, .60, .64, .68, .72, .76, .80, .84, .88, .92),
            "convex object": (.65, .78, .91, 1.), "box": (1.,)}
OCT = Rotation.create_group("O").as_matrix()
IDENTITY = np.eye(3)


@dataclass
class Contour:
    hull: np.ndarray
    support: np.ndarray
    origin: np.ndarray
    radius: float
    full: bool
    fill: float
    bore: float
    area: float


def descriptor(x):
    """Remove translation and uniform scale in the support function."""
    directions = FIT if x.shape[-1] == len(FIT) else U
    origin = x @ directions * (2./len(directions))
    size = x.mean(axis=-1)
    return origin, size, (x - origin @ directions.T) / np.maximum(size[..., None], 1e-7)


def describe(m):
    contours, tree = cv.findContours(m, cv.RETR_CCOMP, cv.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    j = max(range(len(contours)), key=lambda i: cv.contourArea(contours[i]))
    p = contours[j]
    area = cv.contourArea(p)
    if area < 140 or area < .64*cv.countNonZero(m):
        return None
    hull = cv.convexHull(p)
    x, y, w, h = cv.boundingRect(hull)
    H, W = m.shape
    if min(w, h) < 13 or area > .65*m.size:
        return None
    hole = max((cv.contourArea(q) for q, r in zip(contours, tree[0]) if r[3] == j), default=0)
    sub = hull[:, 0].astype(float) + .5
    # Masks are sampled at pixel centres. Compensate half-pixel boundary erosion.
    support = (sub @ U.T).max(axis=0) + .36
    origin, radius, _ = descriptor(support[::2])
    return Contour(sub, support, origin, float(radius), min(x, y, W-x-w, H-y-h) >= 2,
                   area/cv.contourArea(hull), hole/area, area)


def model(kind, ratio, *, dense=False):
    """A unit-size prior. Aspect comes from multiple masks of this object."""
    if kind in ("cone", "torus", "egg"):
        V, faces = proxy.surface(kind)
        if kind == "torus":
            r = np.hypot(V[:, 0], V[:, 2])
            multiplier = ((r-.36) * ratio/.28 + .5-ratio/2.)/r
            V[:, (0, 2)] *= multiplier[:, None]
            V[:, 1] *= ratio/.28
        else:
            V[:, (0, 2)] *= ratio / (.74 if kind == "cone" else .73)
        if kind == "cone":
            V[:, 1] -= (V[:, 1].max() + V[:, 1].min()) / 2.
        return V, faces
    if kind == "cylinder":
        V = np.array([[np.cos(b)*ratio/2, y, np.sin(b)*ratio/2]
                      for y in (-.5, .5) for b in np.arange(32)*np.pi/16])
        return V, _rings_faces(V, 32)
    if kind == "box":
        from areas_cuboid import BOX, FACES
        return BOX.copy(), [list(p) for p in FACES]
    if kind == "convex object":
        # Convex guide only. No claim to have reconstructed unseen facets.
        if dense:
            # A fixed, regular lattice avoids depth pulses as a coarse polygon
            # changes which vertex is tangent to the current viewing direction.
            if ratio<=1:
                raise ValueError("A second contour requires a wide proxy")
            V=np.asarray([[.5*ratio*np.cos(phi)*np.cos(theta),.5*np.sin(phi),
                           .5*ratio*np.cos(phi)*np.sin(theta)]
                          for phi in np.arange(1,8)*np.pi/8-np.pi/2
                          for theta in np.arange(16)*np.pi/8]+[[0,-.5,0],[0,.5,0]])
        else:
            V = np.asarray([[.5*ratio*np.cos(phi)*np.cos(theta+.21*(i%2)), .5*np.sin(phi),
                             .5*ratio*np.cos(phi)*np.sin(theta+.21*(i%2))]
                             for i, phi in enumerate(np.linspace(-1.22, 1.22, 5))
                             for theta in np.arange(8)*np.pi/4] + [[0, -.5, 0], [0, .5, 0]])
        g = ConvexHull(V)
        faces = []
        for tri, eq in zip(g.simplices, g.equations):
            a, b, c = V[tri]
            if np.cross(b-a, c-a) @ eq[:3] < 0:
                tri = tri[::-1]
            faces.append(tri.tolist())
        return V, faces
    raise ValueError("Unknown surface")


def simplify(v, kind):
    if kind == "cone":
        return np.vstack((v[:1], v[-24:]))
    return v


@lru_cache(maxsize=30)
def dictionary(kind, ratio, *, dense=False):
    V, _ = model(kind, ratio, dense=dense)
    v = simplify(V, kind)
    if kind == "box":
        # The 24 equivalent axes of a cube are matched against the previous frame later.
        R = Rotation.random(1800, random_state=9).as_matrix()
        B = (v @ R.transpose(0, 2, 1))[:, :, :2] @ U.T
        return R, *descriptor(B.max(1))
    # Rotate support functions in the image instead of redrawing the object at every roll.
    r = Rotation.from_euler("x", np.linspace(-np.pi/2, np.pi/2, 25)[:, None]).as_matrix()
    B = ((v @ r.transpose(0, 2, 1))[:, :, :2] @ U.T).max(1)
    caps = np.concatenate([np.roll(B, i, axis=1) for i in range(N)])
    R = (Rotation.from_euler("z", angles[:, None]).as_matrix()[:, None] @ r).reshape(-1, 3, 3)
    return R, *descriptor(caps)


def profile(kind, rows):
    sample = [e for e in rows if e and e.full and e.fill >= .91 and (kind != "torus" or e.bore > .02)]
    if len(sample) < 6:
        return None
    # Do not let a partly covered frame vote for a thinner model.
    sample = [sample[j] for j in np.unique(np.linspace(0, len(sample)-1, min(42, len(sample))).astype(int))]
    observed = descriptor(np.stack([q.support[::2] for q in sample]))[-1]
    if kind == "egg":
        dims = [cv.minAreaRect(q.hull.astype(np.float32))[1] for q in sample]
        typical = np.percentile([min(x)/max(x) for x in dims], 10)
    best = []
    for ratio in PROFILES[kind]:
        bank = dictionary(kind, ratio)[-1][:, ::2]
        dist = np.sum(observed**2, 1)[:, None] + np.sum(bank**2, 1)[None] - 2 * observed @ bank.T
        raw = np.sqrt(np.maximum(0, dist.min(axis=1))/(N/2))
        loss = np.median(raw)+.5*np.percentile(raw, 75)
        if kind == "torus":
            # For a frontal ring, projected inner/outer area estimates the tube fraction.
            r = (1-np.sqrt(np.percentile([q.bore for q in sample], 90)))/2
            loss += .30*abs(ratio-r)
        if kind == "egg":
            # Side views expose a lower bound on apparent width; a thin egg
            # viewed end-on can otherwise match a thicker one at every frame.
            loss += .14*abs(ratio-typical)
        best.append((loss, ratio))
    loss, ratio = min(best)
    return ratio if loss < .195 else None


def ray_basis(o, f, c):
    u = np.r_[(o-c)/f, 1.]
    u /= np.linalg.norm(u)
    x, y = -u[1], u[0]
    K = np.array([[0., 0., y], [0., 0., -x], [-y, x, 0.]])
    return IDENTITY + K + K@K/(1+u[2])


def initial(ob, V, R, f, c):
    v = V@R.T
    ray = (ob.origin-c)/f
    h = ((v[:, :2]-v[:, 2:]*ray)@U.T).max(0)
    centre, radius, _ = descriptor(h)
    z = f * radius/ob.radius
    return np.r_[ray*z-centre, z]


def energy(V, r, t, f, c, directions, objective):
    local = V @ r.T
    X = local+t
    if X[:, 2].min() < 1e-5:
        raise ValueError("unsupported perspective")
    uv = X[:, :2]*f/X[:, 2:]+c
    ids = (uv@directions.T).argmax(0)
    projected = (uv[ids]*directions).sum(1)
    return objective - projected, local[ids], X[ids]


def adjust(ob, V, rotation, position, f, c, rounds=7):
    """Robust point-to-support alignment. Only even directions enter the update."""
    r, t = rotation.copy(), position.copy()
    best = None
    for _ in range(rounds):
        e, v, x = energy(V, r, t, f, c, FIT, ob.support[::2])
        w = 1./np.sqrt(1.+(e/max(.8, .036*ob.radius))**2)
        loss = float(np.mean(w*e*e))
        if best is not None and best[0] <= loss*1.00001:
            break
        best = loss, r, t
        g = np.column_stack((FIT, -np.sum(FIT*x[:, :2], 1)/x[:, 2])) * (f/x[:, 2])[:, None]
        J = np.column_stack((np.cross(v, g), g[:, :2]*t[2]/f, g @ t))
        damper = np.square(np.array([.12]*3+[.01/max(ob.radius, 1.)]*2+[.035])*ob.radius)
        A = J.T*w
        d = np.linalg.solve(A@J + np.diag(damper), A@e)
        if not np.isfinite(d).all() or np.linalg.norm(d[:3]) > .75 or abs(d[5]) > .65:
            break
        r = cv.Rodrigues(d[:3])[0]@r
        t = t*np.exp(d[5])
        t[:2] += d[3:5]*t[2]/f
        if np.linalg.norm(d[:3])+abs(d[5])+np.linalg.norm(d[3:5])/ob.radius < .0004:
            break
    _, r, t = best
    unused = energy(V, r, t, f, c, CHECK, ob.support[1::2])[0]
    err = np.percentile(np.abs(unused), 75)/ob.radius
    return float(err), r, t


def closest(r, reference, kind):
    if kind == "box":
        s = r @ OCT
        return s[np.argmax(np.sum(s*reference, axis=(1, 2)))]
    if kind in ("torus", "cylinder", "convex object") and reference[:, 1] @ r[:, 1] < 0:
        r = r * np.array([1., -1., -1.])
    # Transport the basis with the observed axis. Only texture may resolve axial spin.
    if kind in ("cone", "egg", "cylinder", "torus", "convex object"):
        u, v = reference[:, 1], r[:, 1]
        if u @ v > -.95:
            x, y, z = np.cross(u, v)
            K = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
            return (IDENTITY + K + K@K/(1+u@v)) @ reference
    return r


def seed_sequence(kind, ratio, rows, f, c, *, dense=False):
    V, F = model(kind, ratio, dense=dense)
    v = simplify(V, kind)
    library, origin, radius, signatures = dictionary(kind, ratio, dense=dense)
    results = {}
    last = -1000
    for i, ob in enumerate(rows):
        if not ob or not ob.full or ob.fill < .80:
            continue
        linked = i-last <= 3
        prior = results[last][0] if linked else None
        _, _, q = descriptor(ob.support[::2])
        cost = np.sum((signatures[:, ::2] - q[None, :])**2, axis=1)
        view = ray_basis(ob.origin, f[i], c)
        candidates = []
        if linked:
            candidates.append(prior)
        ix = np.argpartition(cost, 12)[:12]
        for j in ix[np.argsort(cost[ix])]:
            z = view @ library[j]
            if linked:
                z = closest(z, prior, kind)
            if all(np.linalg.norm(z-m) > .245 for m in candidates):
                candidates.append(z)
            if len(candidates) >= (4 if not linked else 3):
                break
        possible = []
        for r in candidates:
            try:
                err, r, t = adjust(ob, v, r, initial(ob, v, r, f[i], c), f[i], c)
            except (np.linalg.LinAlgError, ValueError, cv.error):
                continue
            if linked:
                r = closest(r, prior, kind)
            turn = np.linalg.norm(r-prior) if linked else 0.
            if err < .18 and np.isfinite(t).all() and t[2] > .6:
                possible.append((err+.035*min(1.5, turn), err, r, t))
                if linked and err < .026 and turn < .23:
                    break
        if not possible:
            continue
        _, err, r, t = min(possible, key=lambda x: x[0])
        results[i] = r, t, err
        last = i
    return V, F, results



def reflections(r, ray):
    # Two proper poses with the same weak-perspective envelope, opposite tilt.
    m = IDENTITY - 2*np.outer(ray, ray)
    return m @ r * np.array([1., 1., -1.])


def axis_distance(a, b, kind):
    if kind == "box":
        return np.linalg.norm(closest(a, b, kind)-b)*.7071
    dot = a[:, 1] @ b[:, 1]
    if kind in ("torus", "cylinder", "convex object"):
        dot = abs(dot)
    return np.sqrt(max(0., 2.-2.*dot))


def branch_refine(kind, V, F, seeds, rows, f, c):
    """Resolve tilt over a time span. A gap starts a new decision."""
    if not seeds:
        return {}
    v = simplify(V, kind)
    ids = np.array(sorted(seeds))
    output = {}
    for times in np.split(ids, np.where(np.diff(ids) > 3)[0]+1):
        states = []
        previous = None
        for i in times:
            ob = rows[i]
            base, t, _ = seeds[i]
            ray = t/np.linalg.norm(t)
            opts = [(base, t)]
            other = reflections(base, ray)
            if axis_distance(other, base, kind) > .06:
                opts.append((other, initial(ob, v, other, f[i], c)))
            if previous is not None:
                for old in sorted(states[-1], key=lambda x:x[0])[:3]:
                    rot = old[2]
                    if all(axis_distance(rot, q[0], kind) > .12 for q in opts):
                        opts.append((rot, initial(ob, v, rot, f[i], c)))
            trials = []
            for r0, t0 in opts:
                try:
                    err, r, point = adjust(ob, v, r0, t0, f[i], c, 6)
                except (np.linalg.LinAlgError, ValueError, cv.error):
                    continue
                if not np.isfinite(err+point[2]) or err > .21 or point[2] < .6:
                    continue
                dl = energy(v, r, point, f[i], c, FIT, ob.support[::2])[0]/ob.radius
                score = np.mean(np.minimum(.12, abs(dl)))
                if previous is None:
                    cost, link = 0., None
                else:
                    def transition(o):
                        dt = i-previous
                        ang = axis_distance(r, o[2], kind)/dt
                        z = abs(np.log(point[2]/o[3][2]))/dt
                        return o[0]+min(.17, .56*ang**2)+min(.085, 1.8*z**2)
                    cost, link = min((transition(q), j) for j, q in enumerate(states[-1]))
                trials.append((score+cost, link, r, point, err))
            if not trials:
                continue
            states.append(sorted(trials,key=lambda q:q[0]))
            previous = i
            states[-1] = [(*q, i) for q in states[-1]]
        slot = 0
        path = []
        for options in reversed(states):
            _, slot, r, point, err, i = options[slot]
            path.append((i,r,point,err))
        last = None
        for i,r,point,err in reversed(path):
            if last is not None:
                r = closest(r, last, kind)
            output[int(i)] = r,point,err
            last = r
    return output


def fit(kind, ratio, rows, f, c, *, dense=False):
    V, F, result = seed_sequence(kind, ratio, rows, f, c, dense=dense)
    return V, F, branch_refine(kind, V, F, result, rows, f, c)



MEASURED = ("medida", "detectada", "recuperada", "textura")
BAD = (ValueError, IndexError, KeyError, TypeError, ZeroDivisionError, OverflowError,
       OSError, FloatingPointError, np.linalg.LinAlgError, cv.error)


def depth_keys(d, depth, rows):
    """Scale independent foreground depth observations by structured background.

    Only the automatically confirmed objects may supply masks. No size, id or
    track from the example shots is used. A failed sensor contributes no key.
    """
    if depth is None or not rows or depth.zoom is not None or len(d.get("cortes", ())):
        return {}
    from areas_static import scene_points
    W = d["mundo"]
    X = scene_points(d, 0)
    if not 40 <= len(X) <= 150000:
        return {}
    size = np.asarray(d["tamanho"], float)
    obs = {}
    for j, i in enumerate(depth.f):
        if not 0 <= i < d["quadros"] or d["areas"]["Camera"]["estado"][i] not in MEASURED:
            continue
        p = (X-W["origem_camera"][i])@W["rotacao_camera"][i]
        p = p[p[:, 2] > 1.e-6]
        uv = p[:, :2]*W["focal_px"][i]/p[:, 2:]+W["centro_px"]
        ok = ((uv >= 3) & (uv < size-3)).all(1)
        if ok.sum() < 40:
            continue
        p, uv = p[ok], uv[ok]
        raw = depth.raw(j, uv)
        valid = np.isfinite(raw) & (raw > 0.)
        if valid.sum() < 40:
            continue
        scales = p[valid, 2]/raw[valid]
        calibration = np.median(scales)
        if not np.isfinite(calibration) or calibration <= 0 or np.median(abs(scales/calibration-1.)) > .25:
            continue
        for name, row in rows.items():
            masks = row.get("m")
            if masks is None or len(masks) != d["quadros"]:
                continue
            mask = np.asarray(masks[i], np.uint8)
            if mask.ndim != 2 or not mask.any():
                continue
            h, w = mask.shape
            x, y, dx, dy = cv.boundingRect(mask)
            if min(x, y, w-x-dx, h-y-dy) < 2 or min(dx, dy) < 16:
                continue
            kernel = 2*int(np.clip(min(dx, dy)/12, 2, 9))+1
            v, u = np.where(cv.erode(mask, np.ones((kernel, kernel), np.uint8)))
            if len(v) < 40:
                continue
            step = max(1, len(v)//384)
            s = depth.raw(j, (np.column_stack((u[::step], v[::step]))+.5)*size/[w,h])
            values = s[np.isfinite(s) & (s > 0)]
            if len(values) < .8*len(s):
                continue
            val = np.median(values)
            spread = np.median(abs(values/val-1.))
            if spread <= .14 and 1.e-6 < val*calibration < 1.e6:
                obs.setdefault(name, []).append([int(i), float(val*calibration), float(spread)])
    return obs


def bounds_iou(vertices, faces, mask, ring=False):
    """Use only a compact ROI, counting all mask pixels outside it as misses."""
    if (not np.isfinite(vertices).all() or abs(vertices).max() > 500000.):
        return 0., 0.
    lo = np.floor(vertices.min(0)).astype(int)-1
    hi = np.ceil(vertices.max(0)).astype(int)+2
    if (lo < -1).any() or (hi > np.asarray(mask.shape[::-1])+1).any():
        return 0., 0.
    x0, y0 = np.maximum(0, lo)
    x1, y1 = np.minimum(mask.shape[::-1], hi)
    if x0 >= x1 or y0 >= y1:
        return 0., 0.
    small = proxy.silhouette(vertices-[x0,y0], faces, (y1-y0,x1-x0), ring)
    inter = cv.countNonZero(small & mask[y0:y1,x0:x1])
    size = cv.countNonZero(mask)
    return inter/max(1, size+cv.countNonZero(small)-inter), inter/max(1, size)


def eligible(a):
    g = a.get("geometria") or {}
    hull = (g.get("reprojecao") or {}).get("forma") == "hull" and a.get("nome") == "box"
    if (not a.get("classificacao_conjunta") or a.get("tipo") != "objeto" or
            a.get("movimento") != "rigido" or a.get("inicio") or a.get("nome") not in KINDS or
            a.get("manual") or a.get("travada") or a.get("escala_previa") or a.get("ancoras_locais") or
            a.get("contato") or a.get("malha_parcial") or a.get("fator_apoio") is not None or
            any(q.get("estado") == "fixo" or q.get("forcado") for q in a.get("fixo",[])) or
            (not hull and any(k in g for k in ("R","t","reprojecao"))) or
            any(k in g for k in ("apoio_mao","continuidade","apoio","fixos","encaixe_contorno","sem_suporte",
                                "giro_superficie","giro_por_textura","na_mao","recorte_q6"))):
        return False
    return g.get("metodo") in ("caixa_estimada","envoltoria_3d_do_recorte")


def coherent(observations, samples, V, F, bits, size, focal, c, kind):
    """Discard weak shapes, time outliers and edge-on ambiguities before interpolation."""
    w,h = size
    use = {}
    for i,(r,t,err) in samples.items():
        if not np.isfinite(r).all() or not np.isfinite(t).all() or err > .135:
            continue
        uv = proxy.project(V,r,t,focal[i],c)
        score,_ = bounds_iou(uv,F,bitmap(bits[i],w,h),kind=="torus")
        if score >= (.81 if kind != "convex object" else .80):
            use[i] = score
    if len(use) < 7:
        return {}
    good = {}
    for i,score in use.items():
        r,t,err = samples[i]
        hood = [j for j in range(i-6,i+7) if j != i and j in use]
        if len(hood) < 2:
            continue
        z = [samples[j][1][2] for j in hood]
        if abs(np.log(t[2]/np.median(z))) > .11:
            continue
        turn = [axis_distance(r,samples[j][0],kind) for j in hood]
        if np.median(turn) > .47:
            continue
        if kind == "torus" and observations[i].bore < .015 and score < .88:
            continue
        good[i] = score
    return good


def unit_scale(a, samples, good, scale):
    """Find a single fixed length, using supported depth keys before range estimates."""
    depth = []
    for i, value, scatter in a.get("medidas_profundidade", ()):
        if i in good and .0 <= scatter <= .14 and np.isfinite(value) and value > 0:
            depth.append(value/samples[i][1][2]/scale)
    ranges = (a.get("distancia_camera") or {}).get("valor") or ()
    backup = np.array([ranges[i]/np.linalg.norm(samples[i][1])/scale for i in good
                       if i < len(ranges) and ranges[i] is not None and np.isfinite(ranges[i]) and ranges[i] > 0])
    if len(depth) >= 3 and np.median(abs(np.array(depth)/np.median(depth)-1)) <= .23:
        return float(np.median(depth)), "profundidade_do_recorte", len(depth)
    if len(backup) >= 7 and np.median(abs(backup/np.median(backup)-1)) < .32:
        return float(np.median(backup)), "distancia_anterior", len(backup)
    return None


def smooth_poses(samples, good, n, kind, B, C, f, c, rows, size):
    """Fit in the stationary frame with a local robust quadratic. Preserve shot boundaries."""
    from scipy.spatial.transform import Slerp
    ids = np.array(sorted(good))
    out = {}
    smooth = {}
    for span in np.split(ids,np.where(np.diff(ids) > 6)[0]+1):
        if len(span) < 4:
            continue
        basis = np.stack([B[i]@samples[i][0] for i in span])
        for j in range(1,len(basis)):
            basis[j] = closest(basis[j], basis[j-1], kind)
        pos = np.vstack([C[i]+B[i]@samples[i][1]*size for i in span])
        for j,i in enumerate(span):
            idx = np.flatnonzero(abs(span-i) <= 6)
            if len(idx) < 5:
                smooth[int(i)] = (basis[j],pos[j])
                continue
            dt = (span[idx]-i)/6.
            delta = Rotation.from_matrix(basis[idx]@basis[j].T).as_rotvec()
            A = np.column_stack((dt*0.+1,dt,dt**2))
            quality = np.clip((np.array([good[int(k)] for k in span[idx]])-.78)*5.,.05,1.)
            w = np.exp(-1.55*dt**2)*quality
            y = np.column_stack((pos[idx]-pos[j],delta))
            for _ in range(3):
                coeff = np.linalg.lstsq(A*w[:,None], y*w[:,None], rcond=None)[0]
                residual = np.linalg.norm((A@coeff-y)/[size,size,size,1,1,1],axis=1)
                w = np.exp(-1.55*dt**2)*quality/np.sqrt(1.+(residual/.115)**2)
            shift = coeff[0]
            # Preserve measured image rays while stabilizing the weak depth component.
            q = samples[i][1]
            new = (pos[j]+shift[:3]-C[i])@B[i]/size
            if new[2] <= 0 or abs(np.log(new[2]/q[2])) > .115:
                new = q
            uv = .67*new[:2]/new[2]+.33*q[:2]/q[2]
            pos_j = C[i]+B[i]@np.r_[uv,1.]*new[2]*size
            rot = Rotation.from_rotvec(shift[3:]).as_matrix() @ basis[j]
            smooth[int(i)] = (rot,pos_j)
        for i in span:
            r,t = smooth[int(i)]
            out[int(i)] = B[i].T@r,(t-C[i])@B[i]/size,False
        for i,j in zip(span,span[1:]):
            if j-i < 2 or j-i > 6:
                continue
            R0,p0 = smooth[int(i)]
            R1,p1 = smooth[int(j)]
            if np.linalg.norm(R0-R1) > .69 or np.linalg.norm(p1-p0) > 1.6*size:
                continue
            between = np.arange(i+1,j)
            rotations = Slerp([i,j],Rotation.from_matrix([R0,R1]))(between).as_matrix()
            for k,r in zip(between,rotations):
                t = p0+(p1-p0)*((k-i)/(j-i))
                out[int(k)] = B[k].T@r,(t-C[k])@B[k]/size,True
    return out


def angular_pulse(C, D, support, radius, focal):
    """Independent lateral acceleration of the camera and the tracked surface.

    Test the inverse scale on disjoint intervals. Use only uninterrupted
    measurements, discarding the ends of each filter. An object attached to
    the camera, a forward dolly or unobservable translation cannot decide it.
    """
    from scipy.signal import savgol_filter
    parts=[]
    for ids in np.split(support,np.where(np.diff(support)>1)[0]+1):
        if len(ids)<2*radius+6:
            continue
        signals=np.column_stack((C[ids],D[ids]))
        ray=D[ids]/np.linalg.norm(D[ids],axis=1,keepdims=True)
        delta=signals-savgol_filter(signals,2*radius+1,3,axis=0)
        for block in (delta[:,:3],delta[:,3:]):
            block -= ray*np.sum(ray*block,axis=1,keepdims=True)
        parts.append(np.column_stack((ids,delta))[radius:-radius])
    if not parts:
        return None
    data=np.concatenate(parts)
    power=np.linalg.norm(data[:,1:4],axis=1)
    data=data[power>max(1.e-10,np.median(power)*.65)]
    if len(data)<42:
        return None
    ids=data[:,0].astype(int)
    apparent=focal[ids]*np.linalg.norm(data[:,1:4],axis=1)/np.linalg.norm(D[ids],axis=1)
    if np.median(apparent)<.6:
        return None
    middle=int(np.median(ids))
    # The original images contributing to one split cannot be used by the other.
    left,right=data[ids<=middle-radius],data[ids>middle+radius]
    if min(len(left),len(right))<16:
        return None
    log_k=[]
    ratios=[]
    corr=[]
    for training,test in ((left,right),(right,left)):
        c,y=training[:,1:4],training[:,4:]
        cc,dd,cd=np.sum(c*c),np.sum(y*y),-np.sum(c*y)
        if min(cc,dd,cd)<=1.e-14 or cd/np.sqrt(cc*dd)<.89:
            return None
        if np.linalg.svd(c,compute_uv=False)[1]<.12*np.sqrt(cc):
            return None
        k=cc/cd
        if not .66<k<1.45 or abs(np.log(k))<.055:
            return None
        x,z=test[:,1:4],test[:,4:]
        baseline=np.linalg.norm(x+z)
        error=np.linalg.norm(x/k**.65+z)
        if baseline<1.e-9 or error>.976*baseline:
            return None
        ratios.append(error/baseline)
        log_k.append(np.log(k))
        corr.append(cd/np.sqrt(cc*dd))
    if np.ptp(log_k)>.16 or log_k[0]*log_k[1]<0:
        return None
    return float(np.mean(log_k)),dict(raio=int(radius),amostras=[len(left),len(right)],
                                      residual_relativo=round(float(max(ratios)),5),
                                      correlacao=round(float(min(corr)),5))


def _robust_parallax(data):
    """Estimate inverse scale in image units, downweighting subject accelerations."""
    c, y = data[:, 1:4], data[:, 4:]
    power = np.sum(c*c, axis=1)
    if np.linalg.svd(c, compute_uv=False)[1] < .12*np.sqrt(power.sum()):
        return None
    inverse = -(c*y).sum()/power.sum()
    for _ in range(6):
        residual = np.linalg.norm(y+c*inverse, axis=1)
        noise = max(.07, np.median(residual))
        weights = 1./(1.+(residual/(1.65*noise))**2)
        supported = weights @ power
        if supported < .35*power.sum():
            return None
        inverse = -np.sum(weights[:, None]*c*y)/supported
    if not .70 < inverse < 1.45:
        return None
    corr = inverse*np.sqrt(supported/np.sum(weights[:, None]*y*y))
    if not .87 < corr <= 1.00001:
        return None
    return -np.log(inverse), float(min(corr, 1.))


def _camera_pulses(C, D, ids, radius, focal):
    from scipy.signal import savgol_filter
    parts = []
    for run in np.split(ids, np.flatnonzero(np.diff(ids)!=1)+1):
        if len(run) < 2*radius+5:
            continue
        frame = run[radius:-radius]
        track = np.column_stack((C[run], D[run]))
        delta = (track-savgol_filter(track, 2*radius+1, 3, axis=0))[radius:-radius]
        depth = np.linalg.norm(D[frame], axis=1, keepdims=True)
        ray = D[frame]/depth
        for p in (delta[:, :3], delta[:, 3:]):
            p -= ray*np.sum(ray*p, axis=1, keepdims=True)
        parts.append(np.column_stack((frame, delta*focal[frame, None]/depth)))
    if not parts:
        return None
    values = np.concatenate(parts)
    values = values[np.linalg.norm(values[:, 1:4], axis=1) >= .5]
    return values


def partial_pulse(C, D, ids, radius, focal, span):
    """For intermittent excitation, find disjoint windows with two-axis camera
    movement. Require each to improve on the other and to agree with the robust
    whole track. The subject's own accelerations do not measure distance."""
    values = _camera_pulses(C, D, ids, radius, focal)
    if values is None:
        return None
    if len(values) < 64:
        return None
    pooled = _robust_parallax(values)
    if not pooled or pooled[1] < 0.96 or abs(pooled[0]) < 0.075:
        return None
    rows = []

    def score(r, k):
        c, y = r[:, 1:4], r[:, 4:]
        base = np.linalg.norm(c + y, axis=1)
        test = np.linalg.norm(c * np.exp(-k) + y, axis=1)
        cap = max(0.07, np.median(base))
        return np.log1p((test / cap) ** 2).sum() / max(1.0e-10, np.log1p((base / cap) ** 2).sum()), (test < base).mean()

    for run in np.split(values, np.flatnonzero(np.diff(values[:, 0]) > radius * 0.5) + 1):
        if len(run) < 16:
            continue
        for window in np.array_split(run, max(1, round(len(run) / span))):
            if len(window) < 16:
                continue
            fit = _robust_parallax(window)
            if not fit or fit[1] < 0.97:
                continue
            if fit[0] * pooled[0] <= 0 or abs(fit[0] - pooled[0]) > 0.085:
                return None
            rows.append((window, fit))
    if len(rows) < 3:
        return None
    a, b = rows[0], rows[-1]
    if b[0][0, 0] - a[0][-1, 0] <= radius * 2 or np.ptp([k[0] for _, k in rows]) > 0.075:
        return None
    # Cross-predict on the most distant windows. Hold out each full filter radius.
    rates = []
    for source, other in ((a, b), (b, a)):
        error, prop = score(other[0], source[1][0])
        if prop < 0.60 or error > 0.94:
            return None
        rates.append(error)
    k = float(np.median([r[0] for _, r in rows]))
    error, fraction = score(values, k)
    if fraction < 0.55 or error > 0.965:
        return None
    return k, dict(
        raio=radius,
        amostras=[len(s) for s, _ in rows],
        residual_relativo=round(float(max(rates + [error])), 5),
        correlacao=round(min(r[1] for _, r in rows), 5),
        fim_do_primeiro_bloco=int(a[0][-1, 0]),
        inicio_do_ultimo_bloco=int(b[0][0, 0]),
    )


def intermittent_scale(C, D, ids, focal, fps):
    groups = []
    radii = sorted({max(5, round(fps * s)) for s in (0.26, 0.31, 0.37, 0.43, 0.50)})
    for radius in radii:
        result = partial_pulse(C, D, ids, radius, focal, max(18, round(fps * 2 / 3)))
        if result:
            groups.append(result)
    if len(groups) < 3:
        return None
    estimates = np.array([x for x, _ in groups])
    if np.ptp(estimates) > 0.045 or estimates.min() * estimates.max() <= 0:
        return None
    k = float(np.exp(0.91 * np.median(estimates)))
    if not 0.80 <= k <= 1.25:
        return None
    return dict(fator=k, bandas=[v for _, v in groups], origem="paralaxe_em_blocos_independentes")


def marker_pulse(C, D, ids, radius, focal):
    """When the camera was independently checked, retain subpixel lateral motion.

    Bound the influence of the subject's own movement. A high score from a
    single fast pan or a single portion of the timeline cannot set the scale.
    """
    values = _camera_pulses(C,D,ids,radius,focal)
    if values is None or len(values) < 48:
        return None
    clock = values[:, 0]
    mid = np.median(clock)
    left = values[clock <= mid-radius]
    right = values[clock > mid+radius]
    if min(len(left), len(right)) < 16:
        return None
    factors, ratios, correlations = [], [], []
    for train, holdout in ((left, right), (right, left)):
        fit = _robust_parallax(train)
        if not fit or abs(fit[0]) < .045:
            return None
        k, corr = fit
        x, y = holdout[:, 1:4], holdout[:, 4:]
        base = np.linalg.norm(x+y, axis=1)
        test = np.linalg.norm(x*np.exp(-k)+y, axis=1)
        cap = max(.07, np.median(base))
        error = np.log1p((test/cap)**2).sum()/max(1.e-10, np.log1p((base/cap)**2).sum())
        if error > .965 or np.linalg.norm(np.minimum(test, 3*cap)) > .99*np.linalg.norm(np.minimum(base, 3*cap)):
            return None
        ratios.append(error)
        factors.append(k)
        correlations.append(corr)
    if np.ptp(factors) > .11 or factors[0]*factors[1] <= 0:
        return None
    full = _robust_parallax(values)
    if not full or full[1] < .95:
        return None
    factor = full[0]
    if factor*factors[0] <= 0 or max(abs(factor-q) for q in factors) > .1:
        return None
    return factor, dict(raio=int(radius), amostras=[len(left), len(right)],
                        residual_relativo=round(float(max(ratios)), 5),
                        correlacao=round(float(min(correlations)), 5))


def checked_marker_camera(camera):
    m = camera.get("marcadores_cenario") or {}
    if not isinstance(m, dict) or m.get("fonte") != "cantos_e_fundo":
        return False
    try:
        a, b = m["erro_px"]
        c, d = m["p90_px"]
        x, y = m["fundo_px"]
        return (m["marcadores"] >= 5 and m["controle"] >= 32 and m["amostras"] >= 250
                and 0. < b < min(a, .85) and b <= d < min(c, 2.) and 0. < y <= x < 1.5)
    except (TypeError, KeyError, ValueError):
        return False


def motion_scale(C, rays, ids, focal, fps, *, calibrated=False):
    """Single conservative size adjustment. Does not change a single projected point."""
    ids=np.asarray(ids,int)
    if (len(ids)<84 or len(ids)>600 or not 12<=fps<=120 or
            np.min(np.diff(ids))<1 or ids[0]<0 or ids[-1]>=len(C)
            or C.shape!=rays.shape or C.shape!=(len(focal),3)
            or not all(np.isfinite(v[ids]).all() for v in (C,rays,focal))
            or np.min(np.linalg.norm(rays[ids],axis=1))<1.e-6 or np.min(focal[ids])<1):
        return None
    if calibrated:
        radii = sorted({max(5, round(fps*s)) for s in (.26, .31, .37, .43, .50)})
        valid = [r for radius in radii if (r := marker_pulse(C, rays, ids, radius, focal))]
        if len(valid) >= 2:
            ln = np.array([row[0] for row in valid])
            k = float(np.exp(.95*np.median(ln)))
            if np.ptp(ln) < .055 and min(ln)*max(ln) > 0 and .76 <= k <= 1.30:
                return dict(fator=k, bandas=[b for _, b in valid], origem="paralaxe_com_camera_conferida")
    radii=sorted({max(5,round(fps*s)) for s in (.27,.37,.50,.63)})
    checks=[]
    for radius in radii:
        row=angular_pulse(C,rays,ids,radius,focal)
        if row is not None:
            checks.append(row)
    if len(checks)<2:
        return intermittent_scale(C,rays,ids,focal,fps) if calibrated else None
    ln=[r[0] for r in checks]
    if np.ptp(ln)>.095 or min(ln)*max(ln)<=0:
        return None
    # Retain part of the independent range prior. The absolute scene scale is estimated.
    k=float(np.exp(.65*np.median(ln)))
    if not .8<=k<=1.25:
        return None
    return dict(fator=k,bandas=[b for _,b in checks],origem="paralaxe_transversal")


def propose(a,d,cache):
    """Return a distinct guide only on verified projection gains. Raw readings stay unchanged."""
    if not eligible(a):
        return None
    n = int(d["quadros"])
    if (not 9 <= n <= 600 or d.get("cortes") or len(a["estado"]) != n or
            (np.isin(a["estado"], MEASURED).sum() < 5 and
             len({int(frame) for frame,conf in a.get("conferencia", ()) if conf >= .7 and 0 <= frame < n}) < 3)):
        return None
    ms = packed(a,cache,n)
    if ms is None:
        return None
    bits,w,h = ms
    sensor = np.asarray(d["tamanho"],float)
    if (w*h*n>1000000000 or sensor.shape != (2,) or not (sensor>0).all() or
            abs(w/sensor[0]-h/sensor[1]) > 2/min(sensor)):
        return None
    world = d["mundo"]
    f = np.asarray(world["focal_px"],float)*w/sensor[0]
    c = np.asarray(world["centro_px"],float)*[w,h]/sensor
    B = np.asarray(world["rotacao_camera"],float)
    C = np.asarray(world["origem_camera"],float)
    if (f.shape!=(n,) or B.shape!=(n,3,3) or C.shape!=(n,3) or c.shape!=(2,) or
            not np.isfinite(f).all() or not (f>0).all() or not np.isfinite(B).all() or
            not np.isfinite(C).all() or not np.isfinite(c).all() or len(set(world["tomada"])) != 1 or
            np.max(abs(B@B.transpose(0,2,1)-IDENTITY)) > .003 or np.min(np.linalg.det(B)) < .995):
        return None
    camera = d["areas"]["Camera"]
    ok = np.isin(a["estado"], (*MEASURED,"estimada")) & np.isin(camera["estado"],MEASURED)
    for k in ("black","white","repeated"):
        alerts = (d.get("tempo") or {}).get("alertas") or {}
        for i in alerts.get(k, ()):
            if 0 <= i < n:
                ok[i] = False
    rows = [describe(bitmap(mask,w,h)) if ok[i] else None for i,mask in enumerate(bits)]
    kind = a["nome"]
    ratio = profile(kind, rows)
    if ratio is None:
        return None
    def candidate(ratio,alternative=False,*,dense=False):
        return _shape_fit(a,d,world,kind,ratio,rows,f,c,B,C,bits,w,h,n,ok,camera,sensor,alternative,dense=dense)

    best=candidate(ratio)
    if (not best or kind!="convex object" or ratio>=.9 or n<120 or
            not checked_marker_camera(camera) or a.get("dimensoes") or
            best["encaixe_contorno"]["escala"]!="profundidade_do_recorte" or
            best.get("encaixe_contorno",{}).get("paralaxe") or
            d.get("escala")!="estimada" or world.get("escala")!="estimada"):
        return best
    # A wide, flat hull seen obliquely and a long hull pointing at the lens
    # can have the same outline. Compare fixed solids in disjoint time windows.
    for dense in (False, True):
        # Retry at finer angular resolution only when the coarse proxy failed.
        # Same held-out angles, time intervals, coverage and scale rules.
        try:
            second=candidate(1./ratio,True,dense=dense)
            if not second:
                continue
            proof=check_hulls(best,second,float(d.get("fps") or 0))
            if not proof:
                continue
            oblate=stable_hull(second,B,bits,w,h,f,c,float(d["fps"]))
            if oblate is not None:
                if dense:
                    proof["refinamento"]="tangencia_da_envoltoria"
                oblate["encaixe_contorno"]["comparacao_de_volume"]=proof
                oblate["encaixe_contorno"]["eixo"]="normal_curta_em_z_sem_sinal"
                return oblate
        except BAD:
            # The original fit is still valid.
            break
    return best


def regularized_axes(orientations,weight):
    """Project the minimum-acceleration fit back onto SO(3), independently per run."""
    from scipy.linalg import solveh_banded
    n=len(orientations)
    # I + lambda D2^T D2 is symmetric pentadiagonal.
    terms=np.zeros((3,n))
    terms[0,:]=6.
    terms[0,[0,-1]]=1.
    terms[0,[1,-2]]=5.
    terms[1,:-1]=-4.
    terms[1,[0,-2]]=-2.
    terms[2,:-2]=1.
    terms*=weight
    terms[0]+=1.
    target=solveh_banded(terms,orientations.reshape(n,9),lower=True)
    u,s,v=np.linalg.svd(target.reshape(n,3,3))
    result=u@v
    if np.min(s)<.78 or np.min(np.linalg.det(result))<.999:
        raise ValueError("Disconnected rigid orientations")
    return result


def stable_hull(second,B,bits,w,h,f,c,fps):
    """Preserve the in-plane local Y convention, normal along local Z.

    Rigid orientation remains a proxy. Check every adjusted silhouette against
    the recorded mask and decline the alternative if it causes a new jump.
    """
    import copy
    guide=copy.deepcopy(second)
    R=np.asarray(guide["R"],float)
    t=np.asarray(guide["t"],float)
    V=np.asarray(guide["vertices"],float)
    n=len(R)
    ok=np.ones(n,bool)
    ok[guide["sem_suporte"]]=False
    ids=np.flatnonzero(ok)
    new=R.copy()
    for run in np.split(ids,np.flatnonzero(np.diff(ids)>1)+1):
        if len(run)<7:
            continue
        axes=B[run]@R[run]
        recovered=regularized_axes(axes,64.*(fps/30.)**4)
        if np.max(np.linalg.norm(recovered-axes,axis=(1,2)))>.38:
            return None
        new[run]=B[run].transpose(0,2,1)@recovered
    supported=ok.copy()
    supported[guide["quadros_interpolados"]]=False
    scores=[]
    for i in np.flatnonzero(supported):
        mask=bitmap(bits[i],w,h)
        scores.append([bounds_iou(proxy.project(V,r,t[i],f[i],c),guide["faces"],mask)[0]
                       for r in (R[i],new[i])])
    if not scores:
        return None
    before,after=np.asarray(scores).T
    if (np.min(after-before)<-.02 or np.mean(after-before)<-.002 or
            np.median(after)<.85 or np.percentile(after,10)<np.percentile(before,10)-.006):
        return None
    # Keep a single right-handed basis throughout the clip. The coordinate
    # permutation moves neither a vertex nor the object's centre.
    basis=np.eye(3)[:,[2,0,1]]
    new[ok]=new[ok]@basis
    guide.update(vertices=(V@basis).tolist(),R=new.tolist())
    guide["encaixe_contorno"]["iou_mediana_depois"]=round(float(np.median(after)),5)
    return guide


def check_hulls(first,second,fps):
    """Require independent depth motion, stable coverage and a physical scale.

    Unlike a sphere's radius, a proxy's long axis is not a scale reference.
    The alternative must retain the same good views and improve both halves.
    """
    from scipy.signal import savgol_filter
    a=first["encaixe_contorno"]
    b=second["encaixe_contorno"]
    if (not 12<=fps<=120 or not b.get("paralaxe") or
            b["paralaxe"].get("origem")!="paralaxe_com_camera_conferida" or
            b["iou_mediana_depois"]<a["iou_mediana_depois"]-.003 or
            b["quadros"]<.99*a["quadros"] or min(a["amostras"],b["amostras"])<4):
        return None
    n=len(first["t"])
    good=np.ones(n,bool)
    for guide in (first,second):
        good[guide["sem_suporte"]+guide["quadros_interpolados"]]=False
    ids=np.flatnonzero(good)
    if len(ids)<max(105,.98*a["quadros"]):
        return None
    distance=np.stack([np.linalg.norm(g["t"],axis=1) for g in (first,second)],axis=1)
    if not np.isfinite(distance[ids]).all() or distance[ids].min()<1.e-6:
        return None
    bands=[]
    for half in np.array_split(ids,2):
        # The filters do not cross the check boundary or any missing frame.
        for radius in sorted({max(4,round(fps*s)) for s in (.23,.33)}):
            length=1+2*radius
            blocks=[]
            for part in np.split(half,np.flatnonzero(np.diff(half)>1)+1):
                if len(part)>=length:
                    depth=np.log(distance[part])
                    blocks.append(abs(depth-savgol_filter(depth,length,2,axis=0)))
            if not blocks or sum(map(len,blocks))<40:
                return None
            values=np.vstack(blocks)
            mid,tail=np.percentile(values,[50,90],axis=0)
            if mid[0]<.001 or tail[0]<.003 or mid[1]>=.995*mid[0] or tail[1]>=.97*tail[0]:
                return None
            bands.append([float(mid[1]/mid[0]),float(tail[1]/tail[0])])
    if len(bands)<4 or np.mean(bands)>.84:
        return None
    return dict(quadros_comuns=int(len(ids)),residuos_relativos=np.round(bands,5).tolist(),
                origem="estabilidade_radial_das_duas_metades",perfil_anterior=a["perfil"])


def _shape_fit(a,d,world,kind,ratio,rows,f,c,B,C,bits,w,h,n,ok,camera,sensor,alternative,*,dense=False):
    V,F,samples = fit(kind, ratio, rows, f, c, dense=dense)
    good = coherent(rows, samples, V,F,bits,(w,h),f,c,kind)
    if len(good) < max(9, .46*ok.sum()):
        return None
    factors = [q["fator"] for q in a.get("ajuste_cenario",[]) if q.get("aplicado")]
    scale = np.prod(factors)
    if not .01 <= scale <= 100:
        return None
    sizes = unit_scale(a,samples,good,scale)
    if sizes is None:
        return None
    size,method,nkeys = sizes
    if not 1.e-6 < size < 1.e6:
        return None
    smooth = smooth_poses(samples,good,n,kind,B,C,f,c,rows,size*scale)
    R = np.broadcast_to(IDENTITY,(n,3,3)).copy()
    positions = np.zeros((n,3))
    supported = []
    fill = []
    evidence = []
    old = a["geometria"]
    old_v = np.array(old["vertices"],float)
    if (old_v.ndim != 2 or old_v.shape[1]!=3 or not 4<=len(old_v)<=8192 or
            not np.isfinite(old_v).all() or len(a.get("R",()))!=n or len(a.get("t",()))!=n):
        return None
    base = d["focal_px"]*w/sensor[0]
    for i,(r,q,bridge) in sorted(smooth.items()):
        if not ok[i] or not bits[i].any() or (q[2]+V@r[2]).min() <= 1.e-5:
            continue
        mask = bitmap(bits[i],w,h)
        score,contained = bounds_iou(proxy.project(V,r,q,f[i],c),F,mask,kind=="torus")
        if bridge:
            if score < .53 or contained < .825:
                continue
            fill.append(i)
        elif score < max(.78,good[i]-.042):
            continue
        else:
            supported.append(i)
        R[i],positions[i] = r,q*size
        if not bridge:
            T = np.asarray(old.get("t",a["t"])[i],float)
            U0 = np.asarray(old.get("R",a["R"])[i],float)
            if T.shape != (3,) or U0.shape != (3,3) or not np.isfinite(T).all() or not np.isfinite(U0).all():
                return None
            before = 0.
            if (old_v@U0[2]+T[2]).min() > 1.e-5:
                before,_ = bounds_iou(proxy.project(old_v,U0,T,base,c),old["faces"],mask)
            evidence.append((i,before,score))
    if len(evidence) < max(9, .43*ok.sum()):
        return None
    before,after = np.asarray(evidence)[:,1:].T
    if (np.median(after) < .85 or np.median(after-before) < .025 or
            np.percentile(after,10)<np.percentile(before,10)-.01 or np.mean(after+.025<before)>.085):
        return None
    meta = dict(perfil=ratio,escala=method,amostras=nkeys,quadros=len(supported),
                ajuste="contorno_projetado",simetria="indeterminada",referencia="mascara",
                iou_mediana_antes=round(float(np.median(before)),5),
                iou_mediana_depois=round(float(np.median(after)),5))
    if (method == "profundidade_do_recorte" and d.get("escala") == "estimada"
            and world.get("escala") == "estimada" and not a.get("dimensoes")):
        rays=np.einsum("fij,fj->fi",B,positions)*scale
        check=motion_scale(C,rays,supported,f*sensor[0]/w,float(d.get("fps") or 0),
                           # Only a separately tested shape may propose parallax for a proxy hull.
                           calibrated=(kind!="convex object" or alternative) and checked_marker_camera(camera))
        if check:
            meta["paralaxe"]=check
            size*=check["fator"]
            positions*=check["fator"]
    guide = dict(vertices=(V*size).tolist(),faces=F,metodo=KINDS[kind],estimada=True,
                 R=R.tolist(),t=positions.tolist(),sem_suporte=sorted(set(range(n))-set(supported)-set(fill)),
                 quadros_interpolados=fill,encaixe_contorno=meta)
    if kind in ("cylinder","egg","cone","torus"):
        guide["giro_axial"]="indeterminado"
    if kind == "convex object":
        guide["envoltoria_estimada"]=True
    if old.get("oclusores_2d"):
        guide["oclusores_2d"] = old["oclusores_2d"]
    return guide


def apply(d, cache, video=None):
    opt = d.get("opcoes") or {}
    cam = d.get("areas",{}).get("Camera") or {}
    if (not opt.get("automatico") or not opt.get("solidos") or not opt.get("apoios",True)
            or opt.get("recuperacao")=="off" or opt.get("perfil","auto")!="auto" or
            cam.get("manual") or cam.get("travada") or not cam or not cache or d.get("cortes")):
        return {}
    counts = {}
    for key,a in d["areas"].items():
        try:
            guide = propose(a,d,cache)
            if not guide:
                continue
            temp = dict(a,geometria=guide)
            if video:
                if a["nome"] in ("egg", "cylinder"):
                    from areas_latitude import refine as check_inclination
                    try:
                        check_inclination(temp, d, cache, video)
                    except BAD as exc:
                        d.setdefault("avisos", []).append("Inclinação sem confirmação · "+type(exc).__name__)
                if a["nome"] == "cylinder":
                    from areas_axial import refine_spin
                    refine_spin(temp,d,cache,video)
                elif guide.get("giro_axial")=="indeterminado":
                    from areas_twist import refine
                    refine(temp,d,cache,video)
            if not np.isfinite(np.asarray(guide["R"])).all():
                continue
            a["geometria"] = guide
            counts[key] = guide["encaixe_contorno"]
        except BAD as exc:
            d.setdefault("avisos",[]).append("Contorno 3D indisponível · "+type(exc).__name__)
    return counts
