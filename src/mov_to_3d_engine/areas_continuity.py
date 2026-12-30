"""Occlusion bridges. Fit missing samples only, preserving every trusted observation."""
import cv2
import numpy as np


def _join(sides, length):
    """Match position and velocity at both ends. Smooth only the unobserved interval."""
    # sides: three trusted samples on each side, in chronological order.
    p = np.asarray(sides, float)
    v = np.diff(p, axis=0)
    left = .75*v[1] + .25*v[0]
    right = .75*v[3] + .25*v[4]
    u = np.arange(1, length+1, dtype=float).reshape((-1,)+(1,)*(p.ndim-1)) / (length+1)
    chord = (p[3]-p[2])/(length+1)
    return p[2]+u*(p[3]-p[2])+(length+1)*u*(1-u)*((1-u)*(left-chord)-u*(right-chord))


def _partial(mask, scale, expected, radius):
    """Infer a soft constraint from a circular arc, rejecting occluding straight edges."""
    contours, _ = cv2.findContours(np.asarray(mask, np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    candidates = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:3]:
        fraction = cv2.contourArea(contour) / (np.pi * (radius * scale)**2)
        if not .075 <= fraction <= 1.15 or len(contour) < 14:
            continue
        points = (contour[::max(1, (len(contour)+63)//64), 0]+.5)/scale-.5
        if np.max(np.ptp(points, axis=0)) > 2.3*radius:
            continue
        # Two distinct points on an arc give two candidate centres for a known radius.
        v = np.roll(points, len(points)//4, axis=0) - points
        lengths = np.linalg.norm(v, axis=1)
        ok = (lengths > .42*radius) & (lengths < 2*radius)
        if not ok.any():
            continue
        base = points[ok] + .5*v[ok]
        perp = v[ok, ::-1]*[-1., 1.]
        height = np.sqrt((radius/lengths[ok])**2-.25)
        choices = np.vstack([base + perp*height[:, None], base - perp*height[:, None]])
        distance = np.linalg.norm(choices-expected, axis=1)/radius
        residual = np.linalg.norm(choices[:, None] - points, axis=2)/radius
        support = (np.abs(residual-1) < max(.08, 1.5/(scale*radius))).mean(1)
        accept = (distance < 2.3) & (support >= .28) & ((residual < 1.17).mean(1) >= .86)
        if accept.any():
            score = support - .065*distance
            best = np.argmax(np.where(accept, score, -np.inf))
            candidates.append((score[best], choices[best], float(support[best])))
    if not candidates:
        return None
    if len(candidates) > 1:  # Two plausible balls cannot establish identity.
        return None
    return candidates[0][1:]


def _arc_path(masks, scale, ids, observed, radii):
    """Join positions using image velocity and sparse partial contours."""
    guess = _join(observed, len(ids))
    targets, weights = guess.copy(), np.zeros(len(ids))
    for j, frame in enumerate(ids):
        hit = _partial(masks[frame], scale, guess[j], radii[j])
        if hit is not None:
            targets[j], weights[j] = hit
    support = np.flatnonzero(weights)
    if len(support) < max(3, .22*len(ids)) or np.diff(np.r_[-1, support, len(ids)]).max() > .6*len(ids)+1:
        return None
    # Fixed boundary values make the first and last differences match the observed motion.
    fixed = np.vstack([observed[1:3], np.zeros_like(guess), observed[3:5]])
    d2 = np.diff(np.eye(len(fixed)), 2, axis=0)
    mid = d2[:, 2:-2]
    # A weak prior in unsupported frames. Two robust passes downweight outlying arcs.
    path = guess
    for _ in range(2):
        miss = np.linalg.norm(targets-path, axis=1)/radii
        w = weights / (1 + (miss/.9)**2)
        system = mid.T @ mid + np.diag(.00085 + .24*w)
        rhs = -mid.T @ (d2 @ fixed) + .00085*guess + .24*w[:, None]*targets
        path = np.linalg.solve(system, rhs)
    checked = np.linalg.norm(targets[support]-path[support], axis=1) / radii[support]
    whole = np.vstack([observed[1:3], path, observed[3:5]])
    if (np.median(checked) > .4 or np.percentile(checked, 90) > .92
            or np.linalg.norm(np.diff(whole, axis=0), axis=1).max() > 1.7*radii.min()
            or np.linalg.norm(np.diff(whole, 2, axis=0), axis=1).max() > .7*radii.min()):
        return None
    return path, support


def bridge_ball(data, area, row):
    """Only one sphere, a tracked occluder, nearby partial arcs and two stable runs.

    A bad fit to a fragment can imply a huge depth excursion. Keep its original
    parameters for inspection and never count that provisional fit as a detection.
    """
    guide = area.get("geometria") or {}
    world = data.get("mundo") or {}
    cam = data["areas"].get("Camera", {})
    bodies = [a for a in data["areas"].values() if a.get("tipo") == "corpo" and "pontos2d" in a]
    if (not guide.get("raio") or guide.get("continuidade") or not bodies or not world
            or "m" not in row or "estado" not in cam or "focal_px" not in world):
        return
    state = area["estado"]
    n = len(state)
    if (len(row["m"]) != n or len(cam["estado"]) != n or n < 10
            or sum(a.get("forma_rigida")=="esfera" for a in data["areas"].values()) != 1):
        return
    shot = np.asarray(world["tomada"])
    c = np.asarray(world["centro_px"], float)
    f = np.asarray(world["focal_px"], float)
    zoom = f / data["focal_px"]
    t = np.array(area["t"], float)
    t[:, 2] *= zoom
    good = np.array([s=="detectada" for s in state]) & (t[:, 2] > 0)
    # Identify stable triples from the actual depth of the sphere, independent of zoom.
    stable = np.zeros(n, bool)
    triples = np.flatnonzero(good[:-2] & good[1:-1] & good[2:] & (shot[2:]==shot[:-2]))
    for j in triples:
        z = t[j:j+3, 2]
        if z.max() < 1.2*z.min():
            stable[j:j+3] = True
    if not stable.any():
        return
    observed = np.flatnonzero(stable)
    for a, b in zip(observed[:-1], observed[1:]):
        length = b-a-1
        if not 4 <= length <= min(120, int(1.6*data["fps"])) or a < 2 or b+2 >= n:
            continue
        sides = np.r_[a-2:a+1,b:b+3]
        ids = np.arange(a+1, b)
        if (not stable[sides].all() or not np.all(shot[a-2:b+3] == shot[a])
                or any(x in range(a-1, b+3) for x in data.get("cortes", ()))
                or any(s != "medida" for s in cam["estado"][a-2:b+3])
                or any(state[i] not in ("ausente", "detectada") for i in ids)):
            continue
        z = t[sides, 2]
        if not np.isfinite(z).all() or z.max() > 1.32*z.min():
            continue
        weak = ids[good[ids]]
        # Preserve every plausible detection, even if this leaves a gap.
        if len(weak) and np.any((t[weak, 2] / np.median(z)) < 1.32):
            continue
        pixels = c + f[sides, None]*t[sides,:2]/z[:, None]
        depth = np.exp(np.linspace(np.log(z[2]), np.log(z[3]), length+2)[1:-1])
        radii = guide["raio"]*f[ids]/depth
        if not np.isfinite(radii).all() or radii.min() < 4:
            continue
        if np.linalg.norm(pixels[2]-pixels[3]) > 7*radii.mean():
            continue
        fit = _arc_path(row["m"], row["escala"], ids, pixels, radii)
        if fit is None:
            continue
        path, arcs = fit
        # Require one unambiguous person in the image corridor throughout the loss.
        occluders = 0
        for body in bodies:
            local = ids - int(body.get("inicio") or 0)
            if (local.min() < 0 or local.max() >= len(body.get("estado", ()))
                    or any(body["estado"][i] not in ("medida", "detectada") for i in local)):
                continue
            points = np.asarray(body["pontos2d"], float)[local, :, :2]
            if not np.isfinite(points).all():
                continue
            inside = (path >= points.min(1)-radii[:, None]) & (path <= points.max(1)+radii[:, None])
            occluders += int(inside.all())
        if occluders != 1:
            continue
        # Reject discontinuities in world space as well as image space.
        local = np.c_[(path-c)*depth[:, None]/f[ids, None], depth]
        win = np.arange(a,b+1)
        turns = np.asarray(world["rotacao_camera"])[win]
        origin = np.asarray(world["origem_camera"])[win]
        world_xyz = (turns @ np.vstack([t[a],local,t[b]])[...,None])[...,0] + origin
        if (not np.isfinite(world_xyz).all()
                or np.max(np.linalg.norm(np.diff(world_xyz, axis=0),axis=1)) > 2.5*guide["raio"]):
            continue
        local[:, 2] /= zoom[ids]
        rotations = turns[1:-1].transpose(0,2,1).copy()
        rotations[:, 2] /= zoom[ids,None]
        for i in weak:
            guide.setdefault("ajustes_parciais", []).append(dict(quadro=int(i), t=area["t"][i], erro_px=area["erro_px"][i]))
            state[i] = "ausente"
            area["erro_px"][i] = None
        guide["quadros_ajustados"] = [j for j in guide["quadros_ajustados"] if good[j] and state[j]=="detectada"]
        area["caixas"] = [v for v in area["caixas"] if state[int(v[0])]=="detectada"]
        guide.setdefault("reaparecimentos", []).append(int(b))
        guide.setdefault("arcos_parciais", []).extend(ids[arcs].tolist())
        guide.setdefault("continuidade", []).extend(
            dict(quadro=int(i), R=r.tolist(), t=p.tolist()) for i,r,p in zip(ids,rotations,local))


def _rotation_join(rotations, length, max_speed):
    """Use a continuous local chart for rotation, including across +/- 180 degrees."""
    from scipy.spatial.transform import Rotation
    if not np.isfinite(rotations).all() or np.any(np.abs(np.linalg.det(rotations)-1) > .05):
        return None
    r = Rotation.from_matrix(rotations)
    v = (r[2].inv() * r).as_rotvec()
    if np.max(np.linalg.norm(v,axis=1)) > 2.5:
        return None
    delta = (r[:-1].inv() * r[1:]).magnitude()
    delta[2] /= (length+1)
    if np.max(delta) > max_speed:
        return None
    k = _join(v, length)
    guide = r[2] * Rotation.from_rotvec(k)
    full = Rotation.concatenate([r[1:3],guide,r[3:5]])
    spin = (full[:-1].inv()*full[1:]).as_rotvec()
    if (np.max(np.linalg.norm(spin,axis=1)) > max_speed
            or np.max(np.linalg.norm(np.diff(spin,axis=0),axis=1)) > .6*max_speed):
        return None
    return guide.as_matrix()


def _plane_prediction(plane, frames, anchors, focal):
    """Test the same surface coordinates on three visible samples at each end."""
    if (plane.get("recuperacao",{}).get("metodo") != "textura_marcada"
            or np.shape(plane.get("vertices")) != (4,3)
            or any(r.get("estado")=="fixo" for r in plane.get("fixo",()))):
        return None
    offset = int(plane.get("inicio") or 0)
    idx = frames-offset
    if idx[0]<0 or idx[-1]>=len(plane["estado"]):
        return None
    side = np.r_[:3, len(frames)-3:len(frames)]
    valid = np.isin(np.asarray(plane["estado"])[idx],("marcada","medida","recuperada"))
    if not valid[side].all():
        return None
    rotations = np.asarray(plane["R"],float)[idx]
    positions = np.asarray(plane["t"],float)[idx]
    inferred = {r["quadro"]:r for r in plane.get("continuidade",())}
    for j in np.flatnonzero(~valid):
        row = inferred.get(frames[j])
        if row is None:
            return None
        rotations[j], positions[j] = row["R"], row["t"]
    corners = np.asarray(plane["vertices"],float) @ rotations.transpose(0,2,1)+positions[:,None]
    if not np.isfinite(corners).all() or corners[:,:,2].min() <= 0:
        return None
    base = corners[:,0]
    u,v = corners[:,1]-base, corners[:,3]-base
    rays = anchors/anchors[:,2:]
    system = np.stack((u[side],v[side],-rays),axis=2)
    if np.linalg.cond(system).max()>1e5:
        return None
    ab = np.linalg.solve(system,-base[side,:,None])[:,:2,0]
    if ab.min()<0 or ab.max()>1:
        return None
    x,y = np.median(ab,axis=0)
    target = base+x*u+y*v
    if target[:,2].min()<=0:
        return None
    uv = focal*target[:,:2]/target[:,2:]
    error = rays[:,:2]*focal-uv[side]
    if np.linalg.norm(error,axis=1).max()>max(1.5,.002*focal):
        return None
    # Keep the point's scale. The plane contributes relative depth motion only.
    ratio = anchors[:,2]/target[side,2]
    if ratio.max()>1.15*ratio.min():
        return None
    w = (np.arange(1,len(frames)-5)/(len(frames)-5))[:,None]
    pixels = uv[3:-3]+(1-w)*error[2]+w*error[3]
    depth = target[3:-3,2:] * ((1-w)*ratio[2]+w*ratio[3])
    return np.c_[pixels/focal*depth,depth]


def bridge_marks(data, area, *, planes=()):
    """Keep verified short point/plane gaps in the spatial view and 3D exports only."""
    proof = area.get("recuperacao") or {}
    kind = area.get("tipo")
    if (kind not in ("ponto","superficie") or proof.get("metodo") != "textura_marcada"
            or area.get("continuidade") or (data.get("opcoes") or {}).get("recuperacao") == "off"):
        return
    state = np.asarray(area["estado"])
    w = data["mundo"]
    first = int(area.get("inicio") or 0)
    shots = np.asarray(w["tomada"])
    F = float(data["focal_px"])
    camera = data["areas"].get("Camera")
    confirmed = {int(e["retorno"]) for e in proof.get("eventos",())
                 if e.get("estado") == "aceita" and e.get("pontos",0) >= 10}
    gaps = np.flatnonzero(np.diff(np.r_[False, state == "ausente", False]))
    direct = np.isin(state, ("medida","textura","marcada","recuperada"))
    for a,b in zip(gaps[::2],gaps[1::2]):
        gap = b-a
        short = gap <= min(12, max(1,int(.35*data["fps"])))
        if (a < 3 or b+3 > len(state) or gap > min(45, max(1,int(.8*data["fps"])))
                or not ({a-1+first,b+first} & confirmed)):
            continue
        near = np.r_[a-3:a,b:b+3]
        ids = np.arange(a,b)+first
        all_frames = np.arange(a-3,b+3)+first
        if (not direct[near].all() or all_frames[0] < 0 or all_frames[-1] >= len(shots)
                or not np.all(shots[all_frames]==shots[ids[0]])
                or any(all_frames[0] < x <= all_frames[-1] for x in data.get("cortes",()))
                or (camera and any(camera["estado"][i]!="medida" for i in all_frames))):
            continue
        # A fixed plane has its own world transform. Never override an explicit lock.
        if any(x.get("estado")=="fixo" and x["tomada"]==shots[ids[0]] and
               all_frames[0] < (x.get("movel_desde") if x.get("movel_desde") is not None else np.inf)
               for x in area.get("fixo",())):
            continue
        side = near+first
        cam_r = np.asarray(w["rotacao_camera"],float)
        cam_t = np.asarray(w["origem_camera"],float)
        zoom = np.asarray(w["focal_px"],float)/F
        if not np.isfinite(zoom[all_frames]).all() or np.min(zoom[all_frames]) <= 0:
            continue
        pos = np.asarray(area["pontos3d" if kind=="ponto" else "t"],float)[near].copy()
        if not np.isfinite(pos).all() or pos[:,2].min() <= 0:
            continue
        predictions = []
        if kind=="ponto" and not any(area.get("sobre_rosto",())):
            for name,plane in planes:
                prediction = _plane_prediction(plane,all_frames,pos,F)
                if prediction is not None:
                    predictions.append((name,prediction))
        if not short and len(predictions)!=1:
            continue
        pos[:,2] *= zoom[side]
        if not np.isfinite(pos).all() or pos[:,2].min() <= 0 or pos[:,2].max() > 1.3*pos[:,2].min():
            continue
        base = (cam_r[side] @ pos[...,None])[...,0] + cam_t[side]
        source = None
        if len(predictions)==1:
            source, predicted = predictions[0]
            predicted[:,2] *= zoom[ids]
            joined = (cam_r[ids] @ predicted[...,None])[...,0]+cam_t[ids]
        else:
            joined = _join(base, gap)
        # Reject displacements not supported by the incoming or outgoing speed.
        projected = F/np.median(pos[:,2])
        motion = np.diff(np.vstack([base[:3],joined,base[3:]]),axis=0)*projected
        scale = max(data["tamanho"])
        speed = np.linalg.norm(motion, axis=1)
        if (np.max(speed) > .085*scale or np.max(np.linalg.norm(np.diff(motion,axis=0),axis=1)) > .016*scale
                or np.max(speed) > 2.5*np.max(speed[[0,1,-2,-1]])+.008*scale):
            continue
        back = cam_r[ids].transpose(0,2,1)
        local = (back @ (joined-cam_t[ids])[...,None])[...,0]
        local[:,2] /= zoom[ids]
        if not np.isfinite(local).all() or np.min(local[:,2]) <= 0:
            continue
        if kind=="superficie":
            r = np.asarray(area["R"],float)[near].copy()
            r[:,2] *= zoom[side,None]
            joined_r = _rotation_join(cam_r[side]@r, gap, np.deg2rad(18))
            if joined_r is None:
                continue
            rot = back @ joined_r
            rot[:,2] /= zoom[ids,None]
        else:
            rot = np.broadcast_to(np.eye(3),(gap,3,3))
        area.setdefault("continuidade",[]).extend(
            dict(quadro=int(i), R=r.tolist(), t=t.tolist(), **({"apoio_superficie":source} if source else {}))
            for i,r,t in zip(ids,rot,local))


def _ease(p, left, right):
    """Regularize a bounded seam with fixed image samples on either side."""
    # Only two flanking observations are ever used, and never as unknowns.
    n = len(p)
    variable = np.arange(left, n-right)
    if not len(variable) or n < 3:
        return p.copy()
    d = np.diff(np.eye(n), 2, axis=0)
    block = d[:,variable]
    out = p.copy()
    # A small displacement penalty preserves real curvature in the supporting motion.
    delta = np.linalg.solve(block.T@block + .45*np.eye(len(variable)), -block.T @ (d@p))
    out[variable] += delta
    return out


def ease_anatomy(area, cuts, focal):
    """Keep detections immutable. Ease synthetic translation, depth and head orientation only."""
    from scipy.spatial.transform import Rotation
    kind = area.get("tipo")
    if kind not in ("rosto","mao","corpo") or "estado" not in area:
        return
    rigid = kind == "rosto"
    field = "t" if rigid else "pontos3d"
    if field not in area or (rigid and "R" not in area):
        return
    state = np.asarray(area["estado"])
    start = int(area.get("inicio") or 0)
    points = np.asarray(area[field], float)
    if len(points)!=len(state) or points.ndim != (2 if rigid else 3):
        return
    if area.get("transicoes_estimadas") or not np.isfinite(focal) or focal <= 0:
        return
    # Existing joint solvers already regularize individual landmarks. Only
    # intervene on a visible kink or a transition between independent solvers.
    linked = set(area.get("apoio_cabeca", ()))
    shot = np.searchsorted(cuts, start + np.arange(len(state)),side="right")
    observed = np.isin(state,("medida","textura","detectada","recuperada","marcada"))
    boundaries = np.flatnonzero(np.diff(np.r_[False,state=="estimada",False]))
    touched = []
    for a,b in zip(boundaries[::2],boundaries[1::2]):
        if not np.all(shot[a:b]==shot[a]):
            continue
        left = right = 0
        for k in range(1,3):
            if a-k<0 or shot[a-k]!=shot[a] or not observed[a-k]:
                break
            left=k
        for k in range(1,3):
            if b+k>len(state) or shot[b+k-1]!=shot[a] or not observed[b+k-1]:
                break
            right=k
        if not left+right:
            continue
        # A long supported motion keeps its centre intact. Treat the two edges independently.
        ranges = [(a,b,left,right)]
        if b-a > 10:
            ranges = []
            if left:
                ranges.append((a,a+4,left,2))
            if right:
                ranges.append((b-4,b,2,right))
        for low, high, lead, trail in ranges:
            full = slice(low-lead,high+trail)
            inside = slice(lead,lead+high-low)
            values = points[full]
            center = values if rigid else np.median(values,axis=1)
            if not np.isfinite(center).all() or center[:,2].min() <= 0:
                continue
            encoded = np.c_[focal*center[:,:2]/center[:,2:],np.log(center[:,2])]
            backed = rigid and any(frame in linked for frame in range(low+start,high+start))
            if not backed:
                accel = np.diff(encoded,2,axis=0)
                if not len(accel) or (np.linalg.norm(accel[:,:2],axis=1).max() < max(3.,.006*focal)
                                      and np.abs(accel[:,2]).max() < .08):
                    continue
            filtered = _ease(encoded,lead,trail)[inside]
            correction = filtered-encoded[inside]
            bound = max(3.,.012*focal)
            if (np.linalg.norm(correction[:,:2],axis=1).max()>bound or np.abs(correction[:,2]).max()>.09):
                continue
            if not backed:
                filtered[:,2] = encoded[inside,2]
            depth = np.exp(filtered[:,2:])
            xyz = np.c_[filtered[:,:2]/focal*depth,depth]
            if rigid:
                mats = np.asarray(area["R"])[full]
                if not np.isfinite(mats).all() or np.max(abs(np.linalg.det(mats)-1))>.03:
                    continue
                rot = Rotation.from_matrix(mats)
                relative = (rot[len(mats)//2].inv()*rot).as_rotvec()
                if np.max(np.linalg.norm(relative,axis=1))<2.5:
                    moved = rot[len(mats)//2]*Rotation.from_rotvec(_ease(relative,lead,trail)[inside])
                    shift = (rot[inside].inv()*moved).magnitude()
                    if np.max(shift) <= np.deg2rad(16):
                        area["R"][low:high] = moved.as_matrix()
                points[low:high] = xyz
            else:
                # One translation for all joints. Never shrink a bone or average finger angles.
                adjusted = values[inside] + (xyz-center[inside])[:,None]
                if not np.isfinite(adjusted).all() or adjusted[...,2].min()<=0:
                    continue
                if "pontos2d" in area:
                    before = values[inside]
                    delta = focal*(adjusted[...,:2]/adjusted[...,2:] - before[...,:2]/before[...,2:])
                    if not np.isfinite(delta).all() or np.max(np.linalg.norm(delta,axis=2))>bound:
                        continue
                    observed_xy = np.asarray(area["pontos2d"],float)
                    observed_xy[low:high] += delta
                    area["pontos2d"] = observed_xy
                points[low:high] = adjusted
            touched.extend(range(start+low,start+high))
    if touched:
        area[field] = points
        area["transicoes_estimadas"] = touched
