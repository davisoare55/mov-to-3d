"""Verified extra surface trails for deforming objects.

Existing samples and their identities are immutable. An extra trail occupies
a separate column for its entire lifetime. A visible sample needs a local
corner, an independent reverse match, photometric support and an eroded target
mask. Its optical depth is explicitly inferred from nearby surface readings.
This is not an animal joint detector.
"""
import cv2 as cv
import numpy as np

from areas_layers import packed, bitmap
from areas_visual_set import SPECIES

NAMES = SPECIES | {"animal", "irregular object"}
ELIGIBLE = {"medida", "textura", "detectada", "recuperada"}
ERRORS = (ValueError, TypeError, KeyError, OSError, OverflowError, IndexError,
          RuntimeError, FloatingPointError, cv.error)
COLUMNS = 112
SLOTS = 65536


def read(path, start, n, size, source):
    """Use the same decoder and exact first-frame convention as the other sensors."""
    from areas_clip import seek
    cap = cv.VideoCapture(str(path))
    try:
        if not cap.isOpened() or not seek(cap, start, path):
            raise OSError("organic seek")
        images = []
        for i in range(n):
            ok, bgr = cap.read()
            if not ok or bgr.shape[1::-1] != tuple(source):
                raise OSError("organic decode")
            x = cv.resize(bgr, size, interpolation=cv.INTER_AREA)
            images.append(cv.cvtColor(x, cv.COLOR_BGR2GRAY))
        return images
    finally:
        cap.release()


def allowed(a, n):
    return (a.get("nome") in NAMES and a.get("movimento") == "organico" and a.get("tipo") == "objeto"
            and not any(a.get(k) for k in ("travada", "manual", "inicio", "ancoras_locais", "escala_previa",
                                            "cobertura_organica", "geometria", "contato", "fator_apoio"))
            and not any(r.get("estado") == "fixo" or r.get("forcado") for r in a.get("fixo", ()))
            and len(a.get("estado", ())) == n and a.get("recorte") and a.get("pontos_vivos")
            and "profundidade_lida" in a and "pontos_vivos" in a.get("mundo", {}))


def patch(gray, xy):
    t = np.arange(-3, 4, dtype=np.float32)
    p = (xy[:, 0, None, None]+t[None,None,:]) + np.zeros((1,7,1), np.float32)
    q = (xy[:, 1, None, None]+t[None,:,None]) + np.zeros((1,1,7), np.float32)
    samples = cv.remap(gray, p.reshape(-1,49), q.reshape(-1,49), cv.INTER_LINEAR).astype(np.float32)
    samples -= samples.mean(1,keepdims=True)
    return samples/np.maximum(1.,np.linalg.norm(samples,axis=1,keepdims=True))


def follow(a, b, p, mask, crop, origin):
    """Check local geometry and texture in both directions. No nearest-rival reassignment."""
    idx = np.zeros(len(p), bool)
    if len(p) == 0:
        return idx, p
    x,y,u,v = crop
    win = dict(winSize=(15,15),maxLevel=3,criteria=(3,19,.025))
    sub = np.float32([x,y])
    a0,b0 = a[y:v,x:u], b[y:v,x:u]
    q,ok,_ = cv.calcOpticalFlowPyrLK(a0,b0,p-sub,None,**win)
    if q is None:
        return idx,p
    r,back,_ = cv.calcOpticalFlowPyrLK(b0,a0,q,None,**win)
    if r is None:
        return idx,p
    q = q.reshape(-1,2)+sub
    r = r.reshape(-1,2)+sub
    h,w = mask.shape
    ok = ((ok.ravel()>0) & (back.ravel()>0) & (np.linalg.norm(r-p,axis=1)<.62)
          & np.all((q >= 4) & (q < [w-4,h-4]),axis=1))
    k = np.flatnonzero(ok)
    if len(k):
        i,j = np.rint(q[k]).astype(int).T
        k = k[mask[j,i]>0]
    if len(k):
        previous,current = patch(a,p[k]),patch(b,q[k])
        idx[k] = (((previous*current).sum(1)>.83) & ((origin[k]*current).sum(1)>.49))
    return idx,q


def propose(gray, mask, existing, active, rect, number):
    """Sample strong features only where the original observations leave a spatial gap."""
    x,y,r,b = rect
    left = mask[y:b,x:r].copy()
    radius = max(4, round(.092*np.sqrt(cv.countNonZero(left))))
    for pts in (existing,active):
        for u,v in np.rint(pts-[x,y]).astype(int):
            cv.circle(left,(int(u),int(v)),radius,0,-1)
    if not left.any() or number <= 0:
        return np.empty((0,2), np.float32)
    candidates = cv.goodFeaturesToTrack(gray[y:b,x:r],number,.012,radius,mask=left,blockSize=5)
    if candidates is None:
        return np.empty((0,2),np.float32)
    xy = candidates[:,0]+np.float32([x,y])
    h,w = mask.shape
    return xy[((xy>=4)&(xy<[w-4,h-4])).all(1)]


def sequences(frames, bits, use, old, seen, cuts):
    packed_masks,w,h = bits
    h0,w0 = frames[0].shape
    candidates = []
    live = []
    last = None
    for t,image in enumerate(frames):
        if not use[t] or t in cuts:
            live,last = [],None
        if not use[t]:
            continue
        pixels = bitmap(packed_masks[t],w,h)
        if (w,h)!=(w0,h0):
            pixels = cv.resize(pixels,(w0,h0),interpolation=cv.INTER_NEAREST_EXACT)
        mask = cv.erode(pixels,None,iterations=2)
        x,y,dx,dy = cv.boundingRect(mask)
        if min(dx,dy)<11 or not seen[t].any():
            live,last = [],None
            continue
        area = cv.countNonZero(mask)
        gap = max(3., .072*np.sqrt(area))
        rect = (x,y,x+dx,y+dy)
        occupied = old[t,seen[t]]
        if live:
            box = (max(0,min(x,last[0])-32),max(0,min(y,last[1])-32),
                   min(w0,max(rect[2],last[2])+32),min(h0,max(rect[3],last[3])+32))
            P = np.float32([candidates[k][1][-1] for k in live])
            origins = np.float32([candidates[k][2] for k in live])
            good,Q = follow(frames[t-1],image,P,mask,box,origins)
            chosen = []
            for j in np.flatnonzero(good):
                k = live[j]
                if any(np.linalg.norm(Q[j]-candidates[u][1][-1])<.42*gap for u in chosen):
                    continue
                candidates[k][1].append(Q[j])
                chosen.append(k)
            live = chosen
        active = np.float32([candidates[k][1][-1] for k in live]).reshape(-1,2)
        if len(live)<30 and (t%3==0 or len(live)<10):
            fresh = propose(image,mask,occupied,active,rect,30-len(live))
            if len(fresh):
                for xy,base in zip(fresh,patch(image,fresh)):
                    live.append(len(candidates))
                    candidates.append((t,[xy],base))
        last = rect
    return [(start,np.asarray(p)) for start,p,_ in candidates if len(p)>=5]


def earlier(frames,bits,active,uv,seen,cuts,span=12):
    """Newly visible texture can recover the beginning of a continuous trajectory.

    Only extend a first observation. A later re-entry cannot silently bridge a
    disappearance. All original observations and already-linked gaps are retained.
    """
    packed_masks,w,h=bits
    n=len(frames)
    h0,w0=frames[0].shape
    first=seen.argmax(0)
    xys={}
    next_rect=None
    live={}
    for t in range(n-1,-1,-1):
        if not active[t] or t+1 in cuts:
            live.clear()
            next_rect=None
        if not active[t]:
            continue
        mask=bitmap(packed_masks[t],w,h)
        if (w,h)!=(w0,h0):
            mask=cv.resize(mask,(w0,h0),interpolation=cv.INTER_NEAREST_EXACT)
        mask=cv.erode(mask,None,iterations=2)
        x,y,dx,dy=cv.boundingRect(mask)
        if min(dx,dy)<11:
            live.clear()
            next_rect=None
            continue
        rect=(x,y,x+dx,y+dy)
        if live:
            ids=np.array(sorted(live))
            box=(max(0,min(x,next_rect[0])-32),max(0,min(y,next_rect[1])-32),
                 min(w0,max(rect[2],next_rect[2])+32),min(h0,max(rect[3],next_rect[3])+32))
            base=np.float32([live[j][1] for j in ids])
            src=np.float32([live[j][0] for j in ids])
            valid,now=follow(frames[t+1],frames[t],src,mask,box,base)
            live.clear()
            occupied=uv[t,seen[t]]
            if valid.any():
                valid &= np.linalg.norm(now[:,None]-occupied,axis=2).min(1)>3.
            for k in np.flatnonzero(valid):
                j=ids[k]
                xys.setdefault(j,[]).append((t,now[k]))
                if first[j]-t<span:
                    live[j]=(now[k],base[k])
        if t+2<n and t and (t+1 not in cuts) and (t+2 not in cuts):
            born=np.flatnonzero((first==t)&seen[t:t+3].all(0))
            if len(born):
                p=uv[t,born].astype(np.float32)
                ids=np.flatnonzero(((p>=4)&(p<[w0-4,h0-4])).all(1))
                if len(ids):
                    i,j=np.rint(p[ids]).astype(int).T
                    ids=ids[mask[j,i]>0]
                if len(ids):
                    for k,baseline in zip(ids,patch(frames[t],p[ids])):
                        live[born[k]]=(p[k],baseline)
        next_rect=rect
    return {int(j):group for j,group in xys.items() if len(group)>=3}


def extend(a,d,bits,images,limit):
    """Add new evidence only. Validate source projection and world transform first."""
    from areas_place import _scene_scale
    n = len(images)
    world = d["mundo"]
    f = float(d["focal_px"])
    size = np.asarray(d["tamanho"])
    center = np.asarray(world["centro_px"])
    B = np.asarray(world["rotacao_camera"])
    C = np.asarray(world["origem_camera"])
    zoom = np.asarray(world["focal_px"])/f
    shot = np.asarray(world["tomada"])
    P = np.array(a["pontos_vivos"],float)
    X = np.array(a["mundo"]["pontos_vivos"],float)
    seen = np.array(a["visivel"],bool)
    measured = np.array(a["profundidade_lida"],bool)
    if (P.ndim!=3 or seen.ndim!=2 or P.shape!=X.shape or P.shape!=(n,seen.shape[1],3) or not 1<=P.shape[1]<=256
            or P.shape[:2]!=seen.shape or measured.shape!=seen.shape or zoom.shape!=(n,)
            or B.shape!=(n,3,3) or C.shape!=(n,3) or shot.shape!=(n,) or center.shape!=(2,)
            or not np.isfinite(f) or f<=0 or not np.isfinite(P).all() or not np.isfinite(X).all()
            or not np.isfinite(B).all() or not np.isfinite(C).all() or not np.isfinite(zoom).all()
            or not (zoom>0).all() or not (P[...,2][seen]>1.e-6).all() or not seen.any()
            or not np.isfinite(center).all() or not np.isfinite(size).all()
            or np.max(abs(B@B.transpose(0,2,1)-np.eye(3)))>.003 or np.min(np.linalg.det(B))<.995):
        return None
    active = np.isin(a["estado"],list(ELIGIBLE)) & (seen.sum(1)>=3)
    for w in ("black","white","repeated"):
        active[np.asarray(((d.get("tempo") or {}).get("alertas") or {}).get(w,()),int)] = False
    cuts = set(d.get("cortes",()))|set((np.flatnonzero(np.diff(shot))+1).tolist())
    scale = np.ones(n)
    for label in np.unique(shot):
        times = np.flatnonzero(shot==label)
        factors = _scene_scale(a,times,label)
        if factors is None:
            return None
        scale[times] = factors
    def to_world(x):
        v = x*scale[:,None,None]
        v[:,:,2] *= zoom[:,None]
        return v@B.transpose(0,2,1)+C[:,None]
    if not np.allclose(to_world(P)[seen],X[seen],rtol=.00005,atol=.00005):
        return None
    ratio = np.array(images[0].shape[::-1])/size
    uv = (P[...,:2]*f/np.maximum(P[...,2:],1.e-8)+center)*ratio
    if not np.isfinite(uv[seen]).all() or np.max(abs(uv[seen]))>4*max(size):
        return None
    reverse = earlier(images,bits,active,uv,seen,cuts)
    extra = seen.copy()
    XY = uv.copy()
    for j,samples in reverse.items():
        for i,xy in samples:
            extra[i,j] = True
            XY[i,j] = xy
    candidates = sequences(images,bits,active,XY,extra,cuts)
    if not candidates and not reverse:
        return None
    # Prefer persistent tracks that stay away from the existing point cloud.
    rank = []
    for start,x in candidates:
        ids = np.arange(start,start+len(x))
        dist = np.linalg.norm(uv[ids]-x[:,None],axis=2)
        nearest = np.where(seen[ids],dist,np.inf).min(1)
        if np.median(nearest)<3:
            continue
        rank.append((float(np.sum(np.minimum(22,nearest))),start,x))
    rank = sorted(rank,key=lambda r:-r[0])[:min(COLUMNS,limit//n)]
    if not rank and not reverse:
        return None
    new = np.zeros((n,len(rank),3))
    ok = np.zeros((n,len(rank)),bool)
    windows = []
    for k,(_,start,x) in enumerate(rank):
        ids = np.arange(start,start+len(x))
        dist = np.linalg.norm(uv[ids]-x[:,None],axis=2)
        weights = np.where(seen[ids],1./(9.+dist)**2,0.)
        z = np.sum(weights*P[ids,:,2],axis=1)/weights.sum(1)
        new[ids,k,:2] = (x/ratio-center)/f*z[:,None]
        new[ids,k,2] = z
        ok[ids,k] = True
        windows.append([int(start),int(ids[-1])])
    W = to_world(new)
    if not np.isfinite(W).all() or not np.isfinite(new).all() or not (new[...,2][ok]>0).all():
        return None
    W[~ok] = 0.
    amended = extra & ~seen
    if amended.any():
        if (measured&amended).any():
            return None
        for i in np.flatnonzero(amended.any(1)):
            q = XY[i,amended[i]]
            near = np.linalg.norm(uv[i,seen[i]][None]-q[:,None],axis=2)
            weight = 1./(9.+near)**2
            depth = weight @ P[i,seen[i],2]/weight.sum(1)
            P[i,amended[i],:2] = (q/ratio-center)/f*depth[:,None]
            P[i,amended[i],2] = depth
        X[amended] = to_world(P)[amended]
        if not np.isfinite(X).all() or not np.isfinite(P).all():
            return None
    recovered = [[j,int(samples[-1][0]),int(samples[0][0])] for j,samples in reverse.items()]
    summary = dict(inicio_coluna=int(seen.shape[1]),faixas=windows,
                   antecipadas=sorted(recovered),observacoes=int(ok.sum()+amended.sum()),
                   origem="fluxo_ida_volta_e_textura",profundidade="estimada_local")
    def add(rows, extra):
        return [row+tail for row,tail in zip(rows,extra.tolist())]
    return dict(pontos_vivos=add(P.tolist(),new),visivel=add(extra.astype(int).tolist(),ok.astype(int)),
                profundidade_lida=add(a["profundidade_lida"],np.zeros_like(ok,int)),
                mundo=dict(a["mundo"],pontos_vivos=add(X.tolist(),W)),
                cobertura_organica=summary)


def apply(d,cache,video):
    opt = d.get("opcoes") or {}
    n = int(d.get("quadros",0))
    if (not video or not opt.get("automatico") or opt.get("perfil")!="auto" or not opt.get("deformaveis")
            or opt.get("recuperacao")=="off" or not d.get("mundo") or not opt.get("apoios", True) or not 6<=n<=600):
        return {}
    source = d["tamanho"]
    side = max(source)
    if min(source)<64 or side>16384:
        return {}
    scale = min(1.,840/side,np.sqrt(132_000_000/(n*np.prod(source))))
    size = tuple(map(int,np.rint(np.asarray(source)*scale)))
    if min(size)<48:
        return {}
    budget = SLOTS
    found = {}
    images = None
    for key,a in d["areas"].items():
        if budget<6*n or len(found)>=4:
            break
        if not allowed(a,n):
            continue
        masks = packed(a,cache,n)
        if not masks or masks[1]*masks[2]*n>480_000_000:
            continue
        if images is None:
            images = read(video,d.get("primeiro_quadro",0),n,size,source)
        change = extend(a,d,masks,images,budget)
        if change:
            found[key] = change
            budget -= len(change["cobertura_organica"]["faixas"])*n
    for key,change in found.items():
        d["areas"][key].update(change)
    return {key:q["cobertura_organica"]["observacoes"] for key,q in found.items()}
