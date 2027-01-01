"""Partial MHR skin. Only the estimated preview changes, never sensor samples."""
import json
import struct
import numpy as np
from scipy.spatial.transform import Rotation


def template(path):
    # Map only the rest pose and topology, without loading the neural network.
    with path.open("rb") as stream:
        n, = struct.unpack("<Q", stream.read(8))
        if n > 100_000_000:
            raise ValueError("header")
        header = json.loads(stream.read(n))
    def read(key):
        meta = header["head_pose." + ("" if key == "faces" else "body_model.") + key]
        return np.memmap(path, mode="r", offset=8+n+meta["data_offsets"][0],
                         shape=tuple(meta["shape"]), dtype={"F32":"<f4","I32":"<i4"}[meta["dtype"]])
    bind = read("inverse_bind_pose")
    joints = Rotation.from_quat(bind[:,3:7]).inv().apply(-bind[:,:3]/bind[:,7:])
    verts = read("base_shape")
    skin = np.zeros((len(verts),len(joints)),np.float32)
    np.add.at(skin,(read("vert_indices"),read("skin_indices")),read("skin_weights"))
    labels = skin.argmax(1)
    faces = read("faces")
    parts = {}
    indices = {}
    for name, ids in [("hand",range(42,65)),("arm",[40,41,65,66,67,68]),("foot",range(5,9))]:
        tri = faces[np.isin(labels[faces],ids).all(1)]
        idx, remap = np.unique(tri,return_inverse=True)
        indices[name] = idx
        weights = skin[idx,42:65].astype(float)
        parts[name] = (verts[idx].astype(float),remap.reshape(-1,3).tolist(),
                       weights/np.maximum(weights.sum(1,keepdims=True),1e-8))
    both = np.concatenate([indices["arm"],indices["hand"]])
    mixed = faces[np.isin(faces,both).all(1) & np.isin(faces,indices["arm"]).any(1) &
                  np.isin(faces,indices["hand"]).any(1)]
    lookup = np.full(len(verts),-1,int)
    lookup[both] = np.arange(len(both))
    bridge = lookup[mixed]
    narm = len(indices["arm"])
    ring = np.unique(bridge[bridge>=narm])-narm
    bridge[bridge>=narm] = narm+np.searchsorted(ring,bridge[bridge>=narm]-narm)
    parts["_seam"] = (ring,bridge.tolist())
    parts["_hand_ids"] = indices["hand"]
    return joints,parts


def unit(v):
    return v/max(np.linalg.norm(v),1e-9)


def basis(axis, across):
    x = unit(axis)
    z = unit(np.cross(x,across))
    return np.stack((x,np.cross(z,x),z),1)


def pose_hand(joints, part, target):
    v,_,weights = part
    # MHR wrist, thumb, index, middle, ring and little finger.
    ids = [42,61,62,63,64,56,57,58,59,52,53,54,55,48,49,50,51,44,45,46,47]
    rest = joints[ids]
    def palm(p):
        return basis(p[9]-p[0],p[5]-p[17])
    rot = palm(target) @ palm(rest).T
    scale = np.median(np.linalg.norm(target[[5,9,13,17]]-target[0],axis=1) /
                      np.linalg.norm(rest[[5,9,13,17]]-rest[0],axis=1))
    result = np.zeros_like(v)
    for k in range(42,65):
        w = weights[:,k-42]
        mask = w>0
        if not mask.any():
            continue
        i = ids.index(k) if k in ids else 0
        R = rot
        if i:
            start = i if i%4 else i-1
            a = rot @ unit(rest[start+1]-rest[start])
            b = unit(target[start+1]-target[start])
            axis = np.cross(a,b)
            angle = np.arctan2(np.linalg.norm(axis),a@b)
            R = Rotation.from_rotvec(unit(axis)*angle).as_matrix() @ rot
        result[mask] += w[mask,None]*((v[mask]-rest[i])@R.T*scale+target[i])
    return result


def fit_part(joints, parts, name, uv, depth, focal, center, wrist, previous):
    v = parts[name][0]
    _,axes = np.linalg.eigh(np.cov(uv.T))
    axis = axes[:,-1]
    pivot = uv.mean(0)
    if wrist is not None and name=="arm":
        if (pivot-wrist)@axis<0:
            axis = -axis
    elif previous is not None:
        if previous@axis<0:
            axis = -axis
    elif axis[1]<0:
        axis = -axis
    cross = np.array([-axis[1],axis[0]])
    frame = np.stack([axis,cross],1)
    xy = (uv-pivot)@frame
    if name=="arm":
        local = (v-joints[42])@basis(joints[40]-joints[42],joints[56]-joints[44])
    elif name=="foot":
        local = (v-joints[6])@basis(joints[8]-joints[6],[1,0,0])
    else:
        local = (v-joints[42])@basis(joints[52]-joints[42],joints[56]-joints[44])
    t = (local[:,0]-local[:,0].min())/np.ptp(local[:,0])
    length = np.ptp(xy[:,0])
    along = xy[:,0].min()+t*length
    width = np.ptp(xy[:,1])/np.ptp(local[:,1])
    side = (local[:,1]-np.median(local[:,1]))*width
    grid = np.linspace(0,1,9)
    offsets = []
    for u in grid:
        near = xy[np.abs(xy[:,0]-(xy[:,0].min()+u*length))<length*.12,1]
        offsets.append(np.median(near) if len(near) else 0.)
    pixels = pivot+np.column_stack((along,side+np.interp(t,grid,offsets)))@frame.T
    z = depth*(1+(local[:,2]-np.median(local[:,2]))*width/focal)
    return np.column_stack(((pixels-center)*z[:,None]/focal,z)),axis


def _crossing(points, rotation, center, radius, half):
    """Where each camera ray enters and leaves a capped cylinder, as a factor of the point's depth."""
    ray, eye = points@rotation, center@rotation
    a = np.sum(ray[:,[0,2]]**2,1)
    b = ray[:,[0,2]]@eye[[0,2]]
    disc = b*b-a*(eye[[0,2]]@eye[[0,2]]-radius**2)
    with np.errstate(divide="ignore",invalid="ignore"):
        root = np.sqrt(disc)
        caps = np.sort(np.stack([(eye[1]-half)/ray[:,1],(eye[1]+half)/ray[:,1]]),axis=0)
        near,far = np.maximum((b-root)/a,caps[0]),np.minimum((b+root)/a,caps[1])
    return near,far,(disc>0)&(near<far)&(near>0)


def place(points, objects, seen, previous=None):
    """One depth factor for the whole hand, so most of its skin is already on the right side.

    Shape and image stay the same. The hand's own depth is a guess from its silhouette,
    and the object it holds is measured better.
    """
    grid = np.linspace(.75,1.35,121)
    cost = np.zeros(len(grid))
    found = 0
    for rotation,center,radius,half in objects:
        near,far,hit = _crossing(points,rotation,center,radius,half)
        if not hit.any():
            continue
        found += hit.sum()
        w = np.clip(seen[hit],0,1)
        cost += 5*(np.maximum(grid[:,None]-near[hit],0)**2@w+np.maximum(far[hit]-grid[:,None],0)**2@(1-w))
    if not found:
        return 1.
    cost = cost/found+.05*abs(grid-1)
    if previous is not None:
        cost += .4*abs(grid-previous)
    return float(grid[cost.argmin()])


def _spread(points, edges, near, far, hit, front, behind):
    """Depth moves that respect each side, and how much they tear the skin."""
    move = np.zeros(len(points))
    move[front] = np.minimum(near[front]-1,0)
    move[behind] = np.maximum(far[behind]-1,0)
    if not len(edges):
        return move,0.
    i,j = np.concatenate([edges,edges[:,::-1]]).T
    # Depth may change by at most 60% of the distance walked along the skin.
    fade = .6*np.linalg.norm(points[i]-points[j],axis=1)/np.linalg.norm(points[i],axis=1)
    low,high = np.minimum(move,0),np.maximum(move,0)
    for _ in range(200):
        before = low.copy(),high.copy()
        np.minimum.at(low,i,np.minimum(low[j]+fade,0))
        np.maximum.at(high,i,np.maximum(high[j]-fade,0))
        if np.array_equal(before[0],low) and np.array_equal(before[1],high):
            break
    move = low+high
    # A neighbour carried along must not enter the object from the other side.
    near_side,far_side = hit&(near>=1-1e-9),hit&(far<=1+1e-9)
    front |= near_side&~behind
    behind |= far_side&~front
    move[front] = np.minimum(move[front],near[front]-1)
    move[behind] = np.maximum(move[behind],far[behind]-1)
    return move,float(np.maximum(abs(move[i]-move[j])-3*fade,0).sum()/len(points)*10)


def contact(points, rotation, center, radius, half, faces=None, seen=None, margin=0.):
    """Take a hand out of a cylinder along camera rays, so the image does not change.

    Skin that covers the object stays on one side of it: in front when the image shows it,
    behind when the object hides it. The move fades along the skin, which keeps fingers thick.
    """
    near,far,hit = _crossing(points,rotation,center,radius+margin,half+margin)
    inside = hit&(near<1-1e-9)&(far>1+1e-9)
    if not inside.any():
        return 0
    n = len(points)
    edges = np.empty((0,2),int)
    if faces is not None and len(faces):
        tri = np.asarray(faces)
        edges = np.unique(np.sort(np.concatenate([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]]),axis=1),axis=0)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    over = edges[hit[edges].all(1)]
    def sides(links):
        _,label = connected_components(coo_matrix((np.ones(len(links)),links.T),shape=(n,n)),directed=False)
        front = np.zeros(n,bool)
        for k in np.unique(label[inside]):
            own = np.flatnonzero((label==k)&hit)
            shown = .5 if seen is None else np.mean(seen[own])
            if shown>.6 or (shown>=.2 and np.maximum(1-near[own],0).sum()<=np.maximum(far[own]-1,0).sum()):
                front[own] = True
        moved = np.isin(label,label[inside])&hit
        return front,moved&~front
    choices = [sides(over)]
    if seen is not None and len(over):
        # The image can show the thumb over the object while the other fingers go behind it.
        choices.append(sides(over[(seen[over[:,0]]>.5)==(seen[over[:,1]]>.5)]))
        choices += [(hit.copy(),np.zeros(n,bool)),(np.zeros(n,bool),hit.copy())]
    best = None
    for front,behind in choices:
        move,tear = _spread(points,edges,near,far,hit,front.copy(),behind.copy())
        cost = tear+abs(move).mean()
        if seen is not None:
            cost += .3*np.mean(abs(np.clip(seen[hit],0,1)-(near[hit]>=1+move[hit]-1e-6)))
        if best is None or cost<best[0]:
            best = cost,move
    move = best[1]
    points *= (1+move)[:,None]
    return int(inside.sum())


def scale(area, i, shot):
    value = next((r["fator"] for r in area.get("ajuste_cenario",[]) if r["tomada"]==shot and r["aplicado"]),1.)
    factors = area.get("escala_previa") or []
    j = i-(area.get("inicio") or 0)
    return value*(factors[j] if 0<=j<len(factors) else 1.)


def reject_duplicate_feet(areas, focal, center):
    """A foot cannot reuse both the arm and the hand mask of the same grip."""
    from scipy.spatial import cKDTree
    def pixels(sample):
        v = np.asarray(sample["vertices"],float)
        return v[:,:2]/v[:,2:]*focal+center
    for foot in areas:
        if foot.get("nome")!="foot":
            continue
        for i,sample in enumerate(foot.get("malha_parcial") or []):
            if not sample or sample.get("mhr"):
                continue
            q = pixels(sample)
            radius = max(2.,np.ptp(q,axis=0).max()*.05)
            overlap = {}
            for a in areas:
                name = a.get("nome")
                if name not in ("arm","hand","left hand","right hand"):
                    continue
                seq = a.get("malha_parcial") or []
                if i>=len(seq) or not seq[i] or seq[i].get("mhr"):
                    continue
                target = pixels(seq[i])
                if np.ptp(target,axis=0).max()<radius*2:
                    continue
                dist = cKDTree(target).query(q)[0]
                key = "arm" if name=="arm" else "hand"
                overlap[key] = max(overlap.get(key,0),float(np.mean(dist<radius)))
            if overlap.get("arm",0)>.48 and overlap.get("hand",0)>.065:
                foot["malha_parcial"][i] = None
                foot.setdefault("conflito_anatomico",[]).append(i)


def extend_arm(sample, xyz, uv, direction, center, focal, length, reach, side=None):
    """Keep the wrist fixed. The image edge constrains visibility, not bone length."""
    size = center*2
    margin = np.minimum(size*.07,max(3.,np.max(np.ptp(uv,axis=0))*.07))
    end = uv[(uv@direction)>=np.percentile(uv@direction,80)]
    image = xyz[:,:2]/xyz[:,2:]*focal+center
    origin = image[reach<.08].mean(0)
    direction = unit(direction+unit(end.mean(0)-origin))
    exits = ((end.max(0)>size-margin)&(direction>.15)) | ((end.min(0)<margin)&(direction<-.15))
    if not exits.any():
        return
    distance = np.where(direction>0,size-origin,-origin)/np.where(abs(direction)>.01,direction,np.inf)
    border = min((d for d in distance if d>0),default=0.)
    if border<=0 or not np.isfinite(length):
        return
    current = np.median((image[reach>.9]-origin)@direction)
    if current<=0:
        return
    if border>current*1.55:
        # A partial silhouette can run along an edge. Aim at the actual exit.
        tip = end.mean(0)
        tip[exits] = np.where(direction[exits]>0,size[exits],0.)
        direction = unit(tip-origin)
        border = np.linalg.norm(tip-origin)
        current = np.median((image[reach>.9]-origin)@direction)
        if current<=0 or border>current*1.55:
            return
    target = max(current,border*1.12,min(length,border+max(.6*border,.18*max(size))))
    if target<=current:
        return
    image += np.outer(reach*(target-current),direction)
    if side is not None:
        # A cropped mask narrows toward the corner. Preserve the MHR cross-section.
        normal = np.array([-direction[1],direction[0]])
        radial = side[:,:2]@normal
        mid = (reach>.22)&(reach<.5)
        if mid.sum()>5 and np.ptp(radial[mid])>1e-6:
            measured = (image-origin)@normal
            width = np.ptp(measured[mid])/np.ptp(radial[mid])
            residual = measured-radial*width
            drift = np.median(residual[mid])/np.median(reach[mid])
            drift = np.clip(drift,-.35*target,.35*target)
            blend = np.clip((reach-.23)/.34,0,1)
            blend = blend*blend*(3-2*blend)
            image += np.outer(blend*(radial*width+reach*drift-measured),normal)
    xyz[:,:2] = (image-center)*xyz[:,2:]/focal
    sample["vertices_previstos"] = np.flatnonzero(((image<0)|(image>size)).any(1)).tolist()


def attach(data, path):
    if not path.is_file():
        return
    try:
        joints,parts = template(path)
    except (OSError,ValueError,KeyError,struct.error,IndexError):
        data.setdefault("avisos",[]).append("Modelo MHR incompatível para partes visíveis.")
        return
    from scipy.spatial import cKDTree
    areas = list(data["areas"].values())
    center = np.asarray(data["tamanho"])*.5
    focal = data["focal_px"]
    shots = (data.get("mundo") or {}).get("tomada") or []
    tracks = [a for a in areas if a.get("tipo")=="mao"]
    cylinders = [a for a in areas if (a.get("geometria") or {}).get("metodo") in ("cilindro","haste_cilindrica")]
    reject_duplicate_feet(areas,focal,center)
    wrists = {}
    for area in sorted(areas,key=lambda x:x.get("nome")=="arm"):
        name = area.get("nome")
        if name in ("left hand","right hand"):
            name = "hand"
        if name not in ("hand","arm","foot") or not area.get("malha_parcial"):
            continue
        rows = []
        previous = None
        sides = None
        for i,sample in enumerate(area["malha_parcial"]):
            if not sample or (i<len(shots) and shots[i]!=shots[i-1]):
                previous = sides = None
            if sample and sample.get("mhr")=="ajustada":
                # A mão já resolvida com o objeto só entrega o punho ao antebraço.
                skin = np.asarray(sample["vertices"],float)
                cuff = skin[parts["_seam"][0]].mean(0)
                wrists.setdefault(i,[]).append((cuff[:2]/cuff[2]*focal+center,skin,scale(area,i,shots[i] if i<len(shots) else 0),cuff[2]))
                continue
            if not sample or sample.get("mhr"):
                continue
            shot = shots[i] if i<len(shots) else 0
            factor = scale(area,i,shot)
            surface = np.asarray(sample["vertices"],float)
            uv = surface[:,:2]/surface[:,2:]*focal+center
            low,high = uv.min(0),uv.max(0)
            span = high-low
            if min(span)<2:
                continue
            candidates = []
            last,sides = sides,None
            for track in tracks if name=="hand" else []:
                j = i-(track.get("inicio") or 0)
                if not 0<=j<len(track.get("pontos3d",[])) or track["estado"][j] in ("ausente","perdida","incerta"):
                    continue
                p = np.asarray(track["pontos3d"][j],float)
                if p.shape!=(21,3) or not np.isfinite(p).all() or p[:,2].min()<=0:
                    continue
                xy = p[:,:2]/p[:,2:]*focal+center
                if ((xy>=low-.22*span)&(xy<=high+.22*span)).all(1).sum()>=10 and np.linalg.norm(xy[9]-xy[0])>.15*max(span):
                    candidates.append((p,xy,track,j))
            count = 0
            if len(candidates)==1:
                p,xy,track,j = candidates[0]
                p = p*(np.median(surface[:,2])/np.median(p[:,2]))
                out = pose_hand(joints,parts[name],p)
                free = out.copy()
                wrists.setdefault(i,[]).append((xy[0],out, factor))
                own,objects = j,[]
                for obj in cylinders:
                    g = obj["geometria"]
                    t,R = g.get("t",obj.get("t")),g.get("R",obj.get("R"))
                    j = i-(obj.get("inicio") or 0)
                    if not t or not R or not 0<=j<min(len(t),len(R)) or t[j] is None or R[j] is None:
                        continue
                    if obj.get("estado") and obj["estado"][j] in ("ausente","perdida","incerta"):
                        continue
                    ratio = scale(obj,i,shot)/factor
                    dims = np.ptp(np.asarray(g["vertices"]),axis=0)*ratio*.5
                    rot,offset = np.asarray(R[j],float),np.asarray(t[j],float)*ratio
                    if rot.shape==(3,3) and offset.shape==(3,) and np.isfinite(rot).all() and np.isfinite(offset).all():
                        objects.append((rot,offset,min(dims[0],dims[2]),dims[1]))
                depth = 1.
                if objects:
                    away = cKDTree(uv).query(out[:,:2]/out[:,2:]*focal+center)[0]
                    shown = (away<max(2.,.05*max(span))).astype(float)
                    depth = place(out,objects,shown,last[1] if last else None)
                    out *= depth
                    if last:
                        # Near a tie, keep each finger on the side it had in the previous frame.
                        shown += .3*last[0]
                    for obj in objects:
                        count += contact(out,*obj,parts[name][1],shown,.0005)
                move = out[:,2]/free[:,2]
                sides = np.where(abs(move/depth-1)>1e-6,np.sign(depth-move),0.),depth
                if objects:
                    skin = cKDTree(free).query(p,k=12)[1]
                    # The preview skeleton follows its skin. The measured joints stay untouched.
                    bones = p*move[skin].mean(1)[:,None]
                    for obj in objects:
                        contact(bones,*obj,None,.5+.5*sides[0][skin].mean(1),.004)
                    track.setdefault("escala_juntas",[None]*len(track["pontos3d"]))[own] = (bones[:,2]/p[:,2]).round(5).tolist()
                mode = "articulada"
            else:
                if name == "hand":
                    # Sem juntas, preserve o relevo visível. A mão aberta de referência
                    # não representa uma pegada e pode atravessar o cilindro.
                    previous = sides = None
                    sample["origem"] = "superficie_visivel"
                    continue
                # O punho ajustado pode estar fora do quadro: o alcance é o da própria mão.
                near = [q for q in wrists.get(i,[]) if np.linalg.norm(np.clip(q[0],low,high)-q[0])<
                        max(.25*max(span),.6*np.ptp(q[1][:,:2]/q[1][:,2:]*focal,axis=0).max() if len(q)>3 else 0)]
                depth = np.median(surface[:,2])
                if name=="arm" and len(near)==1 and len(near[0])>3:
                    depth = near[0][3]*near[0][2]/factor  # o punho ajustado manda na distância
                out,previous = fit_part(joints,parts,name,uv,depth,focal,center,
                                        near[0][0] if len(near)==1 else None,previous)
                mode = "silhueta"
            if not np.isfinite(out).all() or out[:,2].min()<=0:
                continue
            faces = parts[name][1]
            if name=="arm" and len(near)==1:
                ring,bridge = parts["_seam"]
                seam = near[0][1][ring]*near[0][2]/factor
                if len(seam) and abs(np.median(seam[:,2])/np.median(out[:,2])-1)<.25:
                    rows.append((i,shot,factor,seam,uv))
                    # Attach the original MHR wrist triangles in shared camera coordinates.
                    edge = np.unique([x for tri in bridge for x in tri if x<len(out)])
                    rest = parts["hand"][0][ring]
                    x = rest-rest.mean(0)
                    y = seam-seam.mean(0)
                    u,sv,vt = np.linalg.svd(x.T@y)
                    rotated = (parts["arm"][0]-rest.mean(0))@(u@vt)*(sv.sum()/np.sum(x*x))
                    axis = unit(out.mean(0)-out[edge].mean(0))
                    along = (out-out[edge].mean(0))@axis
                    bone = unit(rotated.mean(0)-rotated[edge].mean(0))
                    cross = np.cross(bone,axis)
                    align = Rotation.from_rotvec(unit(cross)*np.arctan2(np.linalg.norm(cross),bone@axis))
                    rotated = align.apply(rotated)
                    side = rotated-np.outer(rotated@axis,axis)
                    reach = np.clip(along/max(along.max(),1e-6),0,1)
                    normal = unit(np.cross(axis,[0,0,1]))
                    # Match the measured outline while preserving the wrist's roll.
                    bins = np.linspace(0,1,9)
                    offsets,scales = [],[]
                    for t in bins:
                        mask = abs(reach-t)<.11
                        if not mask.any():
                            offsets.append(0.)
                            scales.append(1.)
                            continue
                        dst = (out[mask]-seam.mean(0))@normal
                        src = side[mask]@normal
                        ratio = np.clip(np.ptp(dst)/max(np.ptp(src),1e-6),.65,1.6)
                        offsets.append((dst.max()+dst.min()-ratio*(src.max()+src.min()))*.5)
                        scales.append(ratio)
                    blend = np.clip(reach*4,0,1)
                    base = seam.mean(0)+np.outer(along,axis)
                    out = base+side*(1+blend*(np.interp(reach,bins,scales)-1))[:,None]
                    out += np.outer(blend*np.interp(reach,bins,offsets),normal)
                    # Fit in pixel space: changing depth must not stretch a foreshortened arm.
                    direction = previous
                    across = np.array([-direction[1],direction[0]])
                    start = (seam[:,:2]/seam[:,2:]*focal+center).mean(0)
                    extent = (uv-start)@direction
                    transverse = (uv-start)@across
                    widths,centers = [],[]
                    for t in bins:
                        near_mask = np.abs(extent-t*extent.max())<.14*max(extent.max(),1)
                        if not near_mask.any():
                            near_mask = np.abs(extent-t*extent.max())==np.min(np.abs(extent-t*extent.max()))
                        subset = transverse[near_mask]
                        centers.append(np.median(subset))
                        widths.append(max(np.ptp(subset),.3*np.ptp(transverse)))
                    projected = out[:,:2]/out[:,2:]*focal+center
                    off = (projected-start)@across
                    lo,hi = [],[]
                    for t in bins:
                        band = off[abs(reach-t)<.13]
                        if not len(band):
                            band = off
                        lo.append(band.min())
                        hi.append(band.max())
                    low_side = np.interp(reach,bins,lo)
                    rel = (off-low_side)/np.maximum(1.,np.interp(reach,bins,hi)-low_side)-.5
                    offset = np.interp(reach,bins,centers)+rel*np.interp(reach,bins,widths)
                    desired = start+np.outer(reach*extent.max(),direction)+np.outer(offset,across)
                    mix = np.clip(reach*6,0,1)[:,None]
                    out[:,:2] = (projected*(1-mix)+desired*mix-center)*out[:,2:]/focal
                    natural = np.ptp(rotated@axis)*focal/np.median(seam[:,2])
                    extend_arm(sample,out,uv,direction,center,focal,natural,reach,side)
                    out = np.vstack([out,seam])
                    faces = faces+bridge
            if name=="arm" and len(out)==len(parts["arm"][0]):
                src = parts["arm"][0]
                bone = unit(joints[40]-joints[42])
                along = src@bone
                reach = (along-along.min())/np.ptp(along)
                width = np.ptp(uv@np.array([-previous[1],previous[0]]))
                extend_arm(sample,out,uv,previous,center,focal,width*3.3,reach)
            sample.update(vertices=out.round(7).tolist(),faces=faces,mhr=mode,
                          contato_estimado=count)
        if rows:
            from areas_forearm import stabilize
            stabilize(data,area,rows,joints,parts)
