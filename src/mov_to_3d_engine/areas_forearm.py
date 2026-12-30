"""Fit one MHR forearm per continuous wrist track, in calibrated camera coordinates."""
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-10)


def smooth(x, sigma):
    # Compare to neighbours, not the first frame. Never cross a missing wrist or cut.
    return gaussian_filter1d(median_filter(x,size=(3,1),mode="nearest"),sigma,axis=0,mode="nearest")


def segments(rows):
    start = 0
    for i in range(1,len(rows)):
        if rows[i][0]!=rows[i-1][0]+1 or rows[i][1]!=rows[i-1][1]:
            yield rows[start:i]
            start=i
    if rows:
        yield rows[start:]


def stabilize(data,area,rows,joints,parts):
    world = data.get("mundo") or {}
    center = np.array(data["tamanho"],float)/2
    native = data["focal_px"]
    ring,bridge = parts["_seam"]
    rest = parts["hand"][0][ring]
    anchor = rest.mean(0)
    rest = rest-anchor
    mesh = parts["arm"][0]-anchor
    axis = unit(joints[40]-joints[42])
    long = mesh@axis
    n = unit(rest[np.argmax(np.linalg.norm(rest-np.outer(rest@axis,axis),axis=1))])
    n = unit(n-axis*(axis@n))
    local = mesh@np.stack([axis,n,np.cross(axis,n)],1)
    length = np.linalg.norm(joints[40]-joints[42])
    for group in segments(rows):
        if len(group)<3:
            continue
        ids = [x[0] for x in group]
        rotations = np.asarray([world["rotacao_camera"][i] if world.get("rotacao_camera") else np.eye(3) for i in ids])
        origins = np.asarray([world["origem_camera"][i] if world.get("origem_camera") else np.zeros(3) for i in ids])
        fs = np.asarray([world["focal_px"][i] if world.get("focal_px") else native for i in ids])
        if not np.isfinite(fs).all() or min(fs)<=0:
            continue
        factors = np.array([x[2] for x in group])
        rings = np.stack([x[3] for x in group])*factors[:,None,None]
        rings[:,:,2] *= fs[:,None]/native
        wrist = rings.mean(1)
        rel = rings-wrist[:,None]
        sizes = np.linalg.norm(rel,axis=(1,2))/np.linalg.norm(rest)
        scale = np.median(sizes)
        if not np.isfinite(scale) or scale<=0:
            continue
        # Bone length is a single estimate for the shot; the edge is never an elbow.
        bone = scale*length
        dirs, normals = [],[]
        for k,(_,_,_,_,pixels) in enumerate(group):
            root = wrist[k,:2]*fs[k]/wrist[k,2]+center
            delta = pixels-root
            radius = np.linalg.norm(delta,axis=1)
            band = delta[(radius>=np.percentile(radius,18)) & (radius<=np.percentile(radius,75))]
            direction = unit(np.median(band,axis=0))
            tip = np.percentile(delta@direction,97)
            # Choose a ray-plane angle supported by the silhouette and the wrist depth.
            clipped = ((pixels.min(0)<.044*center)&(direction<-.1) |
                       (pixels.max(0)>1.956*center)&(direction>.1)).any()
            side = np.r_[direction,0.]
            ray = unit(wrist[k])
            perp = unit(side-ray*(side@ray))
            angles = np.linspace(-1.32,1.32,105)
            vectors = np.cos(angles[:,None])*perp+np.sin(angles[:,None])*ray
            ends = wrist[k]+bone*vectors
            projected = ends[:,:2]*fs[k]/np.maximum(ends[:,2:],.001)+center
            reach = (projected-root)@direction
            # Keep foreshortening plausible. A cropped observation gives only a lower bound.
            error = reach/max(tip,1)-1
            if clipped:
                error = np.minimum(error-.12,0)
            score = error**2+.10*(vectors[:,2]+(.12 if clipped else 0))**2
            if clipped and dirs:
                # Keep the previous world direction when multiple elbow
                # depths project beyond the frame. Release on re-entry.
                prior = rotations[k].T@dirs[-1]
                score += .35*(vectors@ray-prior@ray)**2
            score[ends[:,2]<max(.1*wrist[k,2],scale*6)] = np.inf
            v = vectors[np.argmin(score)]
            dirs.append(rotations[k]@v)
            u,_,vt = np.linalg.svd(rest.T@rel[k])
            if np.linalg.det(u@vt)<0:
                u[:,-1]*=-1
            normal = rotations[k]@(n@u@vt)
            normals.append(normal)
        sigma = np.clip(data.get("fps",30)/30,.65,2.)
        forward = unit(smooth(np.array(dirs),1.45*sigma))
        roll = np.array(normals)
        for k in range(1,len(roll)):
            if roll[k]@roll[k-1]<0:
                roll[k]*=-1
        roll = smooth(roll,1.8*sigma)
        z = unit(np.cross(forward,roll))
        y = unit(np.cross(z,forward))
        world_wrist = np.einsum('nij,nj->ni',rotations,wrist)+origins
        displacement = smooth(world_wrist,sigma)-world_wrist
        displacement *= np.minimum(1.,bone*.035/np.maximum(np.linalg.norm(displacement,axis=1),1e-9))[:,None]
        for k,i in enumerate(ids):
            frame = np.stack([forward[k],y[k],z[k]])@rotations[k]
            if abs(np.linalg.det(frame)-1)>.001:
                continue
            root = wrist[k]+displacement[k]@rotations[k]
            points = root+scale*local@frame
            # Deform only the wrist cuff to meet the independently articulated hand.
            cuff = np.clip(1-long/(length*.22),0,1)**2
            u,_,vt = np.linalg.svd(rest.T@rel[k])
            if np.linalg.det(u@vt)<0:
                u[:,-1]*=-1
            joined = wrist[k]+sizes[k]*mesh@(u@vt)
            points += cuff[:,None]*(joined-points)
            if not np.isfinite(points).all() or points[:,2].min()<=0:
                continue
            xy = points[:,:2]*fs[k]/points[:,2:]+center
            sample = area["malha_parcial"][i]
            sample["vertices_previstos"] = np.flatnonzero(((xy<0)|(xy>=2*center)).any(1)).tolist()
            points[:,2] *= native/fs[k]
            sample["vertices"] = np.vstack([points/factors[k],group[k][3]]).round(7).tolist()
            sample["faces"] = parts["arm"][1]+bridge
            sample["osso_estimado"] = [root.tolist(),(root+frame[0]*bone).tolist()]
            sample["mhr"] = "antebraco"
