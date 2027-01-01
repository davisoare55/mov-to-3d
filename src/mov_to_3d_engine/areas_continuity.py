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


def stabilize_rigid(area,row,lens):
    """Symmetric pose refinement in image coordinates, before calibration and grip."""
    from scipy.spatial.transform import Rotation
    if area.get("movimento")!="rigido" or "R" not in area or "centro" not in area:return
    states=np.asarray(area["estado"])
    n=len(states)
    if n<5:return
    R=np.asarray(area["R"],float).copy()
    T=np.asarray(area["t"],float).copy()
    C=np.asarray(area["centro"],float).copy()
    if R.shape!=(n,3,3) or T.shape!=(n,3) or C.shape!=T.shape:return
    ok=np.isin(states,["estimada","detectada","medida","textura","recuperada"])
    ok &= (C[:,2]>1e-6)&np.isfinite(C).all(1)&np.isfinite(T).all(1)
    ok &= np.linalg.norm(R.transpose(0,2,1)@R-np.eye(3),axis=(1,2))<1e-4
    ok &= np.linalg.det(R)>.999
    cuts=lens.shots(n)
    tracks=row.get("trilhas")
    scale=row.get("escala",1.)
    uv=C[:,:2]/np.maximum(C[:,2:],1e-6)*lens.f
    logz=np.log(np.maximum(C[:,2],1e-6))
    changed=[]
    for i in np.flatnonzero(ok[1:-1]&ok[:-2]&ok[2:])+1:
        if cuts[i-1]!=cuts[i+1]:continue
        neighbours=np.array([i-1,i+1])
        turn=Rotation.from_matrix(R[neighbours]@R[i].T).as_rotvec()
        if np.linalg.norm(turn,axis=1).max()>1.25:continue
        offset=uv[neighbours]-uv[i]
        depth=logz[neighbours]-logz[i]
        # A sharp change of direction can be a real bounce. Preserve a reliable tangent fit.
        if area.get("forma_rigida") == "esfera" and states[i] == "detectada":
            import sys
            errors = area.get("erro_px")
            if (sys.platform == "darwin" and errors is not None and len(errors) == n
                    and errors[i] is not None and errors[i] * scale < 1.25
                    and np.dot(*offset) > 0 and np.linalg.norm(offset, axis=1).min() * scale > 3
                    and np.max(abs(depth)) < .1):
                continue
        # Subtract genuine acceleration measured on the same material points.
        motion=np.zeros(2);evidence=False
        if tracks is not None and tracks.shape[1]==n:
            patches=tracks[:,i-1:i+2]
            patches=patches[np.isfinite(patches).all((1,2))]
            if len(patches)>=5:
                acc=patches[:,[0,2]].mean(1)-patches[:,1]
                mid=np.median(acc,axis=0)
                if np.median(np.linalg.norm(acc-mid,axis=1))*scale<2.5:
                    motion=mid;evidence=True
        def gain(delta):
            spike=np.linalg.norm(delta.mean(0))
            drift=np.linalg.norm(delta[1]-delta[0])
            return .92 if spike>1.1*drift else (.62 if spike>.35*drift else .28)
        delta=offset.mean(0)-motion
        if not evidence and np.linalg.norm(delta)*scale>20 and gain(offset)<.9:continue
        shift=gain(offset-motion)*delta
        dz=gain(depth)*depth.mean()
        dr=gain(turn)*turn.mean(0)
        # A single bad neighbour must not pull a good frame toward it.
        for side,j in enumerate(neighbours):
            k=2*j-i
            if k<0 or k>=n or not ok[k] or cuts[k]!=cuts[i]:continue
            if not evidence and np.linalg.norm(offset[side])>2*np.linalg.norm(uv[k]-uv[i])+1/scale:
                shift=np.zeros(2)
            if abs(depth[side])>2*abs(logz[k]-logz[i])+.005:dz=0.
            if np.linalg.norm(turn[side])>2*np.linalg.norm(R[k]-R[i])+.01:dr=np.zeros(3)
        if np.linalg.norm(shift)*scale<.12 and abs(dz)<.0008 and np.linalg.norm(dr)<.0015:continue
        newC=np.r_[(uv[i]+shift)/lens.f,1.]*np.exp(logz[i]+dz)
        adjust=Rotation.from_rotvec(dr).as_matrix()
        newT=newC+adjust@(T[i]-C[i])
        if newT[2]<=0:continue
        area["R"][i]=adjust@R[i]
        area["t"][i]=newT
        area["centro"][i]=newC
        changed.append(int(i))
    if changed:area["pose_estabilizada"]=changed


def fit_visible_axis(area,row,lens):
    """Refine transverse slip only, preserving estimated length, tilt and depth."""
    if area.get("forma_rigida")!="haste" or "m" not in row:return
    scale=row['escala']
    zoom=row.get('zoom')
    points=np.asarray(area['pontos'])
    shots=lens.shots(len(area['estado']))
    t=np.asarray(area['t'])
    body_all=points@np.asarray(area['R']).transpose(0,2,1)+t[:,None]
    trajectory=(body_all[:,:,:2]/np.maximum(body_all[:,:,2:],1e-6)).mean(1)*lens.f*scale
    for i,state in enumerate(area['estado']):
        if state!='detectada':continue
        mask=np.ascontiguousarray(row['m'][i],dtype=np.uint8)
        x,y,w,h=cv2.boundingRect(mask)
        if min(x,y)<2 or x+w>=mask.shape[1]-1 or y+h>=mask.shape[0]-1:continue
        pts=cv2.findNonZero(mask).reshape(-1,2)
        if len(pts)<60:continue
        T,R=area['t'][i],area['R'][i]
        f=lens.f*scale*(zoom[i] if zoom is not None else 1.)
        center=lens.c*scale
        body=points@R.T+T
        if body[:,2].min()<=0:continue
        uv=body[:,:2]/body[:,2:]*f+center
        axis=R[:2,1]-T[:2]*R[2,1]/T[2]
        axis/=max(np.linalg.norm(axis),1e-8)
        side=np.array([-axis[1],axis[0]])
        origin=T[:2]/T[2]*f+center
        u=(uv-origin)@axis
        length=np.ptp(u);width=np.ptp(uv@side)
        if length<3*width or width<3:continue
        along=(pts-origin)@axis;across=(pts-origin)@side
        if not .73*length<np.ptp(along)<1.23*length:continue
        bands=[]
        for s in np.linspace(u.min()+.15*length,u.max()-.15*length,9):
            values=across[np.abs(along-s)<.039*length]
            if len(values)<6:continue
            lo,hi=np.percentile(values,[3,97])
            if .50*width<hi-lo<1.32*width:bands.append((s,(lo+hi)/2))
        if len(bands)<6:continue
        a,b=np.asarray(bands).T
        slope,shift=np.polyfit(a,b,1)
        if abs(slope)>.20 or abs(shift)>.45*width or np.median(abs(b-slope*a-shift))>.09*width:continue
        if abs(shift)<.65:continue
        newT=T.copy();newT[:2]+=(.38 if len(trajectory)>=5 else .72)*side*shift*T[2]/f
        moved=points@R.T+newT
        def hits(p):
            hull=cv2.convexHull(np.rint(p-[x,y]).astype(np.int32))
            return cv2.countNonZero(cv2.fillConvexPoly(np.zeros((h,w),np.uint8),hull,1)&mask[y:y+h,x:x+w])
        if hits(moved[:,:2]/moved[:,2:]*f+center)<=hits(uv)+.002*len(pts):continue
        # Reject edge corrections that introduce a new acceleration peak nearby.
        if len(trajectory)>=5:
            if i<2 or i+2>=len(trajectory) or shots[i-2]!=shots[i+2]:continue
            if any(s!='detectada' for s in area['estado'][i-2:i+3]):continue
            patch=trajectory[i-2:i+3].copy()
            before=np.linalg.norm(np.diff(patch,n=2,axis=0),axis=1)
            patch[2]=(moved[:,:2]/moved[:,2:]).mean(0)*lens.f*scale
            after=np.linalg.norm(np.diff(patch,n=2,axis=0),axis=1)
            if after.max()>before.max()+.1 or after[1]>=before[1] or after@after>before@before:continue
            trajectory[i]=patch[2]
        area['centro'][i]=area['centro'][i]+(newT-T)
        area['t'][i]=newT
        area.setdefault('ajuste_lateral',[]).append(i)


def pose_memory(data,a,masks,radius=1,weight=.65,world=False,tol=0.):
    """Short, cut-bounded pose consensus. Reject changes unsupported by silhouette."""
    from scipy.spatial.transform import Rotation
    n=len(a['estado'])
    if n<2*radius+1 or a.get('memoria_pose') or a.get('inicio',0) or n!=data['quadros']:return
    if any(p['estado']=='fixo' for p in a.get('fixo',[])):return
    R,T,C=[np.asarray(a[k],float) for k in ('R','t','centro')]
    v=np.asarray(a['geometria']['vertices'],float)
    if v.ndim!=2 or len(v)<4 or len(v)>1024 or v.shape[1]!=3:return
    w=a['mundo']
    W=data['mundo']
    A=np.array(W['rotacao_camera'])
    O=np.array(W['origem_camera'])
    Z=np.asarray(data['areas']['Camera'].get('zoom',np.ones(n)))
    if A.shape!=(n,3,3) or Z.shape!=(n,) or T.shape!=(n,3) or C.shape!=T.shape:return
    B=A.copy();B[:,:,2]*=Z[:,None]
    good=np.isin(a['estado'],['medida','detectada','estimada','textura','recuperada'])&(T[:,2]>0)
    good &= np.linalg.norm(R@R.transpose(0,2,1)-np.eye(3),axis=(1,2))<1e-4
    good &= np.linalg.det(R)>.999
    shot=np.searchsorted(data['cortes'],np.arange(n),side='right')
    P=O+np.einsum('ijk,ik->ij',B,T) if world else T
    U=A@R if world else R
    packed=masks.ndim==2
    L,H=a["recorte"]["lados"] if packed else masks.shape[1:][::-1]
    f=data['focal_px']*L/data['tamanho'][0]
    def project(r,t):
        p=v@r.T+t
        if p[:,2].min()<=1e-6:return
        return p[:,:2]*f/p[:,2:]+[L/2,H/2]
    changed=[]
    for i in range(radius,n-radius):
        s=slice(i-radius,i+radius+1)
        if not good[s].all() or shot[i-radius]!=shot[i+radius] or Z[i]<=0:continue
        if not masks[i].any():continue
        offset=np.arange(1,radius+1)
        ids=np.r_[i-offset,i+offset]
        angles=Rotation.from_matrix(U[ids]@U[i].T).as_rotvec()
        if np.linalg.norm(angles,axis=1).max()>.8:continue
        weights=np.tile(1/offset**2,2)
        dr=weight*np.average(angles,axis=0,weights=weights)
        dt=weight*np.average(P[ids]-P[i],axis=0,weights=weights)
        if world:dr=A[i].T@dr;dt=np.linalg.solve(B[i],dt)
        if np.linalg.norm(dr)>.12 or np.linalg.norm(dt)>.05*T[i,2]:continue
        r=Rotation.from_rotvec(dr).as_matrix()@R[i];t=T[i]+dt
        u=project(R[i],T[i]);q=project(r,t)
        if u is None or q is None:continue
        shift=np.linalg.norm(u-q,axis=1)
        if shift.max()>min(L,H)*.022 or shift.max()<.3:continue
        both=np.vstack([u,q])
        lo=np.maximum(np.floor(both.min(0)).astype(int)-1,0)
        hi=np.minimum(np.ceil(both.max(0)).astype(int)+2,[L,H])
        if (hi<=lo).any():continue
        frame=np.unpackbits(masks[i]).reshape(H,L) if packed else masks[i]
        b=frame[lo[1]:hi[1],lo[0]:hi[0]]
        count=cv2.countNonZero(frame)
        def score(x):
            hull=cv2.convexHull(np.rint(x-lo).astype(np.int32))
            mask=cv2.fillConvexPoly(np.zeros_like(b),hull,1)
            hit=cv2.countNonZero(mask&b)
            return hit/max(1,count+cv2.countNonZero(mask)-hit)
        base=score(u)
        if base<.45 or base>=.9999 or score(q)<base-tol:continue
        c=t+r@R[i].T@(C[i]-T[i])
        # Preserve any calibrated per-object metric scale.
        old=np.asarray(w['base'][i])
        if not np.allclose(w['origem'][i],O[i]+B[i]@T[i],atol=1e-5):continue
        w['base'][i]=(old@R[i].T@r).tolist()
        w['origem'][i]=(O[i]+B[i]@t).tolist()
        w['centro'][i]=(np.asarray(w['centro'][i])+old@R[i].T@(c-C[i])).tolist()
        a['t'][i]=t.tolist();a['R'][i]=r.tolist();a['centro'][i]=c.tolist()
        changed.append(i)
    if changed:a['memoria_pose']=changed


def refine_memory(data,cache):
    """Use material masks only for mobile solids. Leave fixed anchors and manual marks alone."""
    from pathlib import Path
    from areas_align import camera_distance
    if not cache or 'Camera' not in data['areas'] or not {'rotacao_camera','origem_camera','tomada'}<=data.get('mundo',{}).keys():return
    touched=False
    for a in data['areas'].values():
        if a.get('movimento')!='rigido' or not a.get('pose_estabilizada') or a.get('memoria_pose'):continue
        if 'vertices' not in a.get('geometria',{}) or not {'base','centro','origem'}<=a.get('mundo',{}).keys():continue
        r=a.get('recorte')
        if not r or not r.get('arquivo') or not r.get('lados'):continue
        path=Path(cache)/Path(r['arquivo']).name
        if not path.is_file():continue
        try:
            width,height=r['lados']
            with np.load(path,allow_pickle=False) as src:
                packed=src[r['parte']]
            if packed.dtype!=np.uint8 or packed.size*8!=data['quadros']*width*height:continue
            if width*height%8 or width<=0 or height<=0:continue
            # Keep only one unpacked mask resident. Commit atomically per object.
            candidate=dict(a,mundo=dict(a["mundo"]))
            for obj,keys in ((candidate,("t","R","centro")),(candidate["mundo"],("base","origem","centro"))):
                for key in keys:obj[key]=list(obj[key])
            pose_memory(data,candidate,packed.reshape(data["quadros"],-1))
            if candidate.get("memoria_pose"):a.update(candidate)
            del packed
            touched |= bool(a.get('memoria_pose'))
        except (KeyError,OSError,ValueError,IndexError,TypeError,np.linalg.LinAlgError,cv2.error) as exc:
            data.setdefault('avisos',[]).append('Memória de pose indisponível · '+type(exc).__name__)
    if touched:
        adjusted={k:a for k,a in data['areas'].items() if a.get('memoria_pose')}
        camera_distance(dict(data,areas=adjusted,alvos=[]))

def stabilize_rods(data):
    """Regularize apparent length without rescaling the solid. Anchor the free tip."""
    from scipy.linalg import solveh_banded
    from areas_align import camera_distance
    n=data.get('quadros',0)
    W=data.get('mundo',{})
    if n<9 or not {'rotacao_camera','origem_camera','tomada'}<=W.keys():return
    for key,a in data['areas'].items():
        if (a.get('forma_rigida')!='haste' or not a.get('eixo_estimado') or a.get('inicio')
            or a.get('movimento')!='rigido' or a.get('comprimento_estabilizado')
            or any(x.get('estado')=='fixo' for x in a.get('fixo',[]))):continue
        try:
            g=a['geometria'];w=a['mundo'];v=np.asarray(g['vertices'],float)
            occ=g.get('oclusores_2d') or []
            if len(occ)!=n or v.shape!=(96,3) or g.get('metodo')!='haste_cilindrica':continue
            R,T,C=[np.asarray(a[k],float) for k in ('R','t','centro')]
            O=np.asarray(W['origem_camera']);B=np.array(W['rotacao_camera'],float)
            Z=np.asarray(data['areas']['Camera'].get('zoom',np.ones(n)))
            if R.shape!=(n,3,3) or B.shape!=R.shape or T.shape!=(n,3) or C.shape!=T.shape or Z.shape!=(n,):continue
            B[:,:,2]*=Z[:,None]
            f=float(data['focal_px']);size=np.asarray(data['tamanho'],float)
            valid=np.isin(a['estado'],['detectada','estimada']) & (T[:,2]>np.linalg.norm(v,axis=1).max()) & (Z>0)
            valid &= np.linalg.norm(R@R.transpose(0,2,1)-np.eye(3),axis=(1,2))<1e-4
            valid &= np.asarray(a['origem_rotacao'])=='contorno'
            if not valid.any():continue
            hz=np.clip(float(data['fps'])/30,.5,3)
            def tips(r,t):
                p=v@r.T+t
                uv=f*p[:,:2]/p[:,2:]
                axis=r[:2,1]-t[:2]*r[2,1]/t[2]
                axis/=max(1e-8,np.linalg.norm(axis))
                s=uv@axis
                return np.ptp(s),uv[[s.argmin(),s.argmax()]],axis
            lengths=np.zeros(n);anchors=np.full(n,-1);ph=a.get('fases_movimento',['']*n)
            for i in np.flatnonzero(valid):
                L,ends,axis=tips(R[i],T[i]);lengths[i]=L
                if L<12 or not occ[i]:continue
                hit=[]
                for j,end in enumerate(ends):
                    p=end+size/2
                    hit.append(any(cv2.pointPolygonTest(np.float32(poly)*size.astype('f'),tuple(p+axis*(2*j-1)*L*s),True)>-.045*L
                              for poly in occ[i] if len(poly)>=3 for s in (0,.08,-.06)))
                if sum(hit)==1:anchors[i]=int(hit[0])
            # A stable free corner and continuing occluder support a resting rod,
            # even across a brief missing observation. Never synthesize that observation.
            for i in range(1,n-1):
                if anchors[i]<0 and (occ[i] or (occ[i-1] and occ[i+1])) and valid[i] and anchors[i-1]>=0 and W['tomada'][i-1]==W['tomada'][i]:
                    if any(anchors[k]==anchors[i-1] for k in range(i+1,min(i+4,n)) if W['tomada'][i]==W['tomada'][k] and valid[i:k+1].all()):
                        anchors[i]=anchors[i-1]
            support={}
            boxes={int(q[0]):np.asarray(q[1:],float).reshape(2,2) for q in a.get('caixas',[]) if len(q)==5}
            span=max(5,round(6*hz))
            for i in range(span,n):
                if not occ[i] or anchors[i]<0 or anchors[i-1]>=0 or i-1 not in boxes:continue
                hist=slice(i-span,i)
                if not valid[hist].all() or not all(x=='fixo' for x in ph[hist]):continue
                if np.ptp(lengths[hist])>.06*lengths[i-1]:continue
                ref=i-1;L,_,axis=tips(R[ref],T[ref])
                if np.min(abs(axis))<.18:continue
                corner=((2*anchors[i]-1)*axis>0).astype(int)
                # end 0 is the negative tip, end 1 the positive tip
                def free(k):return boxes[k][corner,[0,1]]
                for k in range(i,min(n,i+round(42*hz))):
                    if ((not occ[k] and a['estado'][k]!='ausente') or ph[k]!='fixo' and not (ph[k]=='incerto' and k+1<n and ph[k-1]==ph[k+1]=='fixo') or k not in boxes or W['tomada'][k]!=W['tomada'][ref]
                        or k in data.get('cortes',[]) or abs(Z[k]/Z[ref]-1)>.04):break
                    diff=free(k)-free(ref)
                    if np.linalg.norm(diff)>.17*L or np.linalg.norm(free(k)-free(k-1))>.07*L:break
                    if not valid[k]:
                        if a['estado'][k]=='ausente' and valid[k-1]:continue
                        break
                    if abs(axis@tips(R[k],T[k])[2])<.90 or lengths[k]>1.08*L:break
                    support[k]=(ref,diff)
            changed=[];new=dict(a,mundo=dict(w))
            for obj,fields in [(new,['R','t','centro']),(new['mundo'],['base','origem','centro'])]:
                for field in fields:obj[field]=list(obj[field])
            cuts=np.r_[0,np.flatnonzero(np.diff(W['tomada']))+1,data.get('cortes',[]),n].astype(int)
            valid &= lengths>12
            limits=np.unique(np.r_[cuts,np.flatnonzero(np.diff(valid))+1])
            for start,end in zip(limits,limits[1:]):
                m=end-start
                if m<3 or (m<9 and start not in support) or not valid[start] or not (anchors[start:end]>=0).any():continue
                ids=np.arange(start,end);y=np.log(lengths[ids]);weights=np.ones(m)
                # A partial silhouette is a lower bound. Give isolated contractions less weight.
                radius=max(3,round(6*hz))
                for j,i in enumerate(ids):
                    if anchors[i]<0:continue
                    local=y[max(0,j-radius):j+radius+1]
                    if y[j]<np.max(local)-.10:weights[j]=.09
                # A fast collapse followed by a matching return under the same occluder
                # should not shrink the guide to the exposed fraction.
                span=max(5,round(hz*16))
                for j,i in enumerate(ids):
                    if anchors[i]<0:continue
                    left=np.max(y[max(0,j-span):j+1]);right=np.max(y[j:j+span+1])
                    if min(left,right)-y[j]>.19 and abs(left-right)<.65:
                        weights[j]=.004
                    if i in support:y[j]=np.log(lengths[support[i][0]]);weights[j]=1
                if np.max(abs(np.diff(np.log(lengths[ids]))))<.035 and not support:continue
                lam=24*hz**4
                ab=np.zeros((3,m));ab[0]=weights
                for offset,value in enumerate([1,4,1]):ab[0,offset:offset+m-2]+=value*lam
                ab[1,:-2]-=2*lam;ab[1,1:-1]-=2*lam;ab[2,:-2]=lam
                fit=solveh_banded(ab,weights*y,lower=True)
                for j,i in enumerate(ids):
                    target=np.exp(fit[j]);L,ends,axis=tips(R[i],T[i]);anchor=anchors[i]
                    if i not in support and (anchor<0 or abs(target/L-1)<.006):continue
                    target=np.clip(target,L*.94,L*1.75)
                    origin=ends[anchor]/f;r=R[i].copy();t=T[i].copy()
                    if i in support:
                        ref,diff=support[i];r=R[ref].copy();t=T[ref].copy()
                        t[:2]+=diff*t[2]/f
                    else:
                        for _ in range(6):
                            current,points,_=tips(r,t)
                            z=t[2]*np.clip(current/target,.55,1.55)
                            if z<=np.linalg.norm(v,axis=1).max():break
                            t[:2]+=(origin-points[anchor]/f)*t[2]+origin*(z-t[2]);t[2]=z
                        actual,points,_=tips(r,t)
                        if abs(actual/target-1)>.012 or np.linalg.norm(points[anchor]-origin*f)>.025*L:continue
                    old=np.asarray(w['base'][i])
                    if not np.allclose(w['origem'][i],O[i]+B[i]@T[i],atol=1e-5):continue
                    c=t+r@R[i].T@(C[i]-T[i])
                    new['mundo']['base'][i]=(old@R[i].T@r).tolist()
                    new['mundo']['origem'][i]=(O[i]+B[i]@t).tolist()
                    new['mundo']['centro'][i]=(np.asarray(w['centro'][i])+old@R[i].T@(c-C[i])).tolist()
                    new['t'][i]=t.tolist();new['R'][i]=r.tolist();new['centro'][i]=c.tolist()
                    changed.append(int(i))
            if changed:
                new['comprimento_estabilizado']=changed
                camera_distance(dict(data,areas={key:new},alvos=[]))
                a.update(new)
        except (KeyError,ValueError,IndexError,TypeError,np.linalg.LinAlgError,cv2.error) as exc:
            data.setdefault('avisos',[]).append('Estabilização de haste indisponível · '+type(exc).__name__)

def recover_supported_rods(data, cache):
    """Bridge one missing pose only inside a supported, masked rest sequence."""
    import areas_visible
    from areas_align import camera_distance
    if not cache or data.get('opcoes',{}).get('recuperacao')=='off': return
    W=data.get('mundo',{})
    for key,a in data['areas'].items():
        if (a.get('forma_rigida')!='haste' or a.get('movimento')!='rigido' or
            a.get('manual') or a.get('travada') or a.get('inicio') or not a.get('eixo_estimado')):continue
        stable=set(a.get('comprimento_estabilizado',[]))
        if not stable or 'ausente' not in a.get('estado',[]):continue
        try:
            boxes={int(q[0]):np.array(q[1:],float) for q in a['caixas']}
            g=dict(a['geometria']);occ=g.pop('oclusores_2d')[:]
            new=dict(a,geometria=g,mundo=dict(a['mundo']))
            for ob,fields in [(new,('estado','origem_rotacao','R','t','centro')),(new['mundo'],('base','origem','centro'))]:
                for k in fields:ob[k]=list(ob[k])
            candidates=[]
            for i,s in enumerate(a['estado']):
                l,h=i-1,i+1
                if s!='ausente' or not {l,h}<=stable or not {l,i,h}<=boxes.keys():continue
                if (a['origem_rotacao'][i]!='ligacao' or not occ[l] or not occ[h] or
                    any(a['estado'][j]!='detectada' for j in (l,h)) or
                    any(j in data.get('cortes',[]) for j in (i,h)) or
                    any(a['fases_movimento'][j]!='fixo' or W['tomada'][j]!=W['tomada'][i] for j in (l,i,h))):continue
                if not any(o.get('nome')=='hand' and areas_visible._reading(o,i) in ('medida','detectada') for o in data['areas'].values()):continue
                if not np.allclose(a['R'][l],a['R'][h],atol=1e-6):continue
                x,y=map(lambda j:np.array(a['t'][j]),(l,h))
                if x[2]<=0 or abs(y[2]-x[2])>1e-6 or np.linalg.norm(x-y)>.015*x[2]:continue
                b=boxes[i];size=np.linalg.norm(b[2:]-b[:2])
                if size<12 or np.any(b[2:]<=b[:2]) or np.linalg.norm(b-(boxes[l]+boxes[h])/2)>.12*size:continue
                if not np.allclose([a['centro'][l],a['centro'][h]],[x,y]):continue
                new['estado'][i]='estimada';candidates.append(i)
            if not candidates:continue
            shadow=dict(data,areas=dict(data['areas'],**{key:new}))
            areas_visible.preserve(shadow,cache)
            recovered=[]
            for i in candidates:
                mask=g.get('oclusores_2d',[None]*data['quadros'])[i]
                if not mask:
                    new['estado'][i]='ausente';continue
                t=np.mean([a['t'][i-1],a['t'][i+1]],axis=0)
                r=np.array(a['R'][i-1])
                B=np.array(W['rotacao_camera'][i],float)
                B[:,2]*=data['areas']['Camera'].get('zoom',[1]*data['quadros'])[i]
                base=np.asarray(a["mundo"]["base"][i])@np.asarray(a["R"][i]).T@r;origin=W['origem_camera'][i]+B@t
                if not np.isfinite(origin).all() or not np.isfinite(base).all():return
                for k in ('t','centro'):new[k][i]=t.tolist()
                new['mundo']['origem'][i]=origin.tolist()
                new['mundo']['centro'][i]=np.mean([a['mundo']['centro'][i-1],a['mundo']['centro'][i+1]],axis=0).tolist()
                new['mundo']['base'][i]=base.tolist();new['R'][i]=r.tolist()
                occ[i]=mask;recovered.append(i)
            if recovered:
                g['oclusores_2d']=occ
                new['ponte_apoio']=recovered
                camera_distance(dict(data,areas={key:new},alvos=[]))
                a.update(new)
        except (KeyError,ValueError,IndexError,TypeError,OSError,cv2.error) as exc:
            data.setdefault('avisos',[]).append('Recuperação de haste indisponível · '+type(exc).__name__)
