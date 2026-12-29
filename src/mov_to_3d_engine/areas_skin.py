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


def contact(points, rotation, center, radius, half):
    """Resolve penetrations along camera rays, retaining projection and cap limits."""
    local = (points-center)@rotation
    radial = np.linalg.norm(local[:,[0,2]],axis=1)
    inside = (radial<radius)&(abs(local[:,1])<half)
    if not inside.any():
        return 0
    rays = points[inside]@rotation
    p = local[inside]
    a = np.sum(rays[:,[0,2]]**2,1)
    b = np.sum(rays[:,[0,2]]*p[:,[0,2]],1)
    disc = np.sqrt(np.maximum(0,b*b+a*(radius**2-radial[inside]**2)))
    with np.errstate(divide="ignore",invalid="ignore"):
        roots = np.stack([(-b-disc)/a,(-b+disc)/a,(-half-p[:,1])/rays[:,1],(half-p[:,1])/rays[:,1]],1)
    roots[~np.isfinite(roots)] = np.inf
    # One side per connected neighbourhood, avoid splitting the skin across the can.
    shift = np.max(np.where(roots<=0,roots,-np.inf),axis=1)
    ok = (shift>-.25)&np.isfinite(shift)
    points[np.flatnonzero(inside)[ok]] *= 1+shift[ok,None]
    return int(ok.sum())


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
    areas = list(data["areas"].values())
    center = np.asarray(data["tamanho"])*.5
    focal = data["focal_px"]
    shots = (data.get("mundo") or {}).get("tomada") or []
    tracks = [a for a in areas if a.get("tipo")=="mao"]
    cylinders = [a for a in areas if (a.get("geometria") or {}).get("metodo")=="cilindro"]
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
        for i,sample in enumerate(area["malha_parcial"]):
            if not sample or (i<len(shots) and shots[i]!=shots[i-1]):
                previous = None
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
            for track in tracks if name=="hand" else []:
                j = i-(track.get("inicio") or 0)
                if not 0<=j<len(track.get("pontos3d",[])) or track["estado"][j] in ("ausente","perdida","incerta"):
                    continue
                p = np.asarray(track["pontos3d"][j],float)
                if p.shape!=(21,3) or not np.isfinite(p).all() or p[:,2].min()<=0:
                    continue
                xy = p[:,:2]/p[:,2:]*focal+center
                if ((xy>=low-.22*span)&(xy<=high+.22*span)).all(1).sum()>=10 and np.linalg.norm(xy[9]-xy[0])>.15*max(span):
                    candidates.append((p,xy))
            count = 0
            if len(candidates)==1:
                p,xy = candidates[0]
                p = p*(np.median(surface[:,2])/np.median(p[:,2]))
                out = pose_hand(joints,parts[name],p)
                wrists.setdefault(i,[]).append((xy[0],out, factor))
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
                        count += contact(out,rot,offset,min(dims[0],dims[2]),dims[1])
                mode = "articulada"
            else:
                near = [q for q in wrists.get(i,[]) if np.linalg.norm(np.clip(q[0],low,high)-q[0])<.25*max(span)]
                out,previous = fit_part(joints,parts,name,uv,np.median(surface[:,2]),focal,center,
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
