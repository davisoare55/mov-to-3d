"""Fit one MHR forearm per continuous wrist track, in calibrated camera coordinates."""
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.spatial.transform import Rotation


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


def elbow(bodies, i, root, pixels):
    """Cotovelo do corpo rastreado cujo punho é o desta mão: posição na imagem e quanto ele recua da câmera (-1 a 1)."""
    best = None
    for body in bodies:
        j = i-(body.get("inicio") or 0)
        flat,deep = body["pontos2d"],body.get("pontos3d") or []
        if not 0<=j<min(len(flat),len(deep)) or flat[j] is None or deep[j] is None or body["estado"][j] in ("ausente","perdida","incerta"):
            continue
        xy,p = np.asarray(flat[j],float),np.asarray(deep[j],float)
        if len(xy)!=33 or len(p)!=33:
            continue
        for e,w in ((13,15),(14,16)):
            long = np.linalg.norm(xy[e]-xy[w])
            away = np.linalg.norm(xy[w]-root)
            span = np.linalg.norm(p[e]-p[w])
            if not np.isfinite([long,away,span]).all() or span<=0 or np.linalg.norm(xy[e]-root)<4:
                continue
            real = max(long,.5*np.ptp(pixels,axis=0).max())
            # O punho tem de ser este, e o cotovelo tem de cair no braço recortado.
            if away>.45*real or np.linalg.norm(pixels-xy[e],axis=1).min()>.15*real:
                continue
            if best is None or away<best[0]:
                best = away,xy[e],float((p[e]-p[w])@unit(p[w])/span)
    return best and best[1:]


def stabilize(data,area,rows,joints,parts):
    world = data.get("mundo") or {}
    center = np.array(data["tamanho"],float)/2
    native = data["focal_px"]
    ring,bridge = parts["_seam"]
    anchor = parts["hand"][0][ring].mean(0)
    moulds = []
    for flip in (np.ones(3),np.array([-1.,1,1])):  # direita, e esquerda pelo espelho
        rest,mesh = (parts["hand"][0][ring]-anchor)*flip,(parts["arm"][0]-anchor)*flip
        axis = unit((joints[40]-joints[42])*flip)
        n = unit(rest[np.argmax(np.linalg.norm(rest-np.outer(rest@axis,axis),axis=1))])
        n = unit(n-axis*(axis@n))
        basis = np.stack([axis,n,np.cross(axis,n)])
        moulds.append((rest,mesh,mesh@axis,basis,mesh@basis.T))
    length = np.linalg.norm(joints[40]-joints[42])
    bodies = [a for a in (data.get("areas") or {}).values() if a.get("tipo")=="corpo" and a.get("pontos2d")]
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
        # A emenda da mão diz o lado: a do molde errado não se encaixa por rotação.
        fit = [sum(np.linalg.svd(m[0].T@x)[1]@[1,1,np.sign(np.linalg.det(m[0].T@x))] for x in rel) for m in moulds]
        left = bool(fit[1]>fit[0])
        rest,mesh,long,basis,local = moulds[left]
        sizes = np.linalg.norm(rel,axis=(1,2))/np.linalg.norm(rest)
        scale = np.median(sizes)
        if not np.isfinite(scale) or scale<=0:
            continue
        # Bone length is a single estimate for the shot; the edge is never an elbow.
        bone = scale*length
        dirs, turns, weak, bent = [],[],[],[]
        for k,(_,_,_,_,pixels) in enumerate(group):
            root = wrist[k,:2]*fs[k]/wrist[k,2]+center
            # Com o punho na borda ou fora dela, o recorte já não mostra para onde o braço vai.
            weak.append(bool(((root<.08*center)|(root>1.92*center)).any()))
            delta = pixels-root
            radius = np.linalg.norm(delta,axis=1)
            band = delta[(radius>=np.percentile(radius,18)) & (radius<=np.percentile(radius,75))]
            direction = unit(np.median(band,axis=0))
            tip = np.percentile(delta@direction,97)
            # O recorte pega o braço inteiro: com o cotovelo dobrado só o corpo diz onde o antebraço acaba.
            joint = elbow(bodies,ids[k],root,pixels)
            bent.append(joint is not None)
            if joint:
                direction,tip = unit(joint[0]-root),np.linalg.norm(joint[0]-root)
            # Choose a ray-plane angle supported by the silhouette and the wrist depth.
            clipped = ((pixels.min(0)<.044*center)&(direction<-.1) |
                       (pixels.max(0)>1.956*center)&(direction>.1)).any() and not joint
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
            score = error**2+(.25*(vectors@ray-joint[1])**2 if joint else .10*(vectors[:,2]+(.12 if clipped else 0))**2)
            if clipped and dirs and not weak[-1]:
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
            turns.append(basis@u@vt@rotations[k].T)
        weak,bent = np.array(weak),np.array(bent)
        if bent.mean()>.5:
            weak = ~bent
        if weak.any() and not weak.all():
            k = np.arange(len(dirs))
            dirs = unit(np.stack([np.interp(k,k[~weak],x[~weak]) for x in np.array(dirs).T],1))
        sigma = np.clip(data.get("fps",30)/30,.65,2.)
        forward = unit(smooth(np.array(dirs),1.45*sigma))
        # O braço segue o giro da mão: a menor rotação que leva o eixo dela até o antebraço, sem torcer o punho.
        roll = []
        for hand,to in zip(turns,forward):
            cross = np.cross(hand[0],to)
            bend = Rotation.from_rotvec(unit(cross)*np.arctan2(np.linalg.norm(cross),hand[0]@to))
            roll.append(bend.apply(hand[1]))
        roll = smooth(np.array(roll),1.8*sigma)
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
            sample["faces"] = [f[::-1] for f in parts["arm"][1]+bridge] if left else parts["arm"][1]+bridge
            sample["osso_estimado"] = [root.tolist(),(root+frame[0]*bone).tolist()]
            sample["mhr"] = "antebraco"
