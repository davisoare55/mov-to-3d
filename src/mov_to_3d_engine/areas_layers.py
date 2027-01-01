"""Identidade das superfícies visíveis para o solver temporal de Gaussian 4D.

Um pixel indeciso continua coberto, sem virar âncora para outro alvo. Os índices
existem apenas durante o solve. O contrato TA4D continua binário (fundo/móvel).
"""
from pathlib import Path
from hashlib import sha256
import base64
import zlib
from zipfile import BadZipFile
import cv2
import numpy as np

UNKNOWN = 255
BODY = 1
PARTS = frozenset(("arm", "hand", "foot", "head", "face", "leg"))


# Orçamento do dado opcional no JSON. Os pontos medidos têm precedência.
LIMIT = 16 * 1024**2
MAX_RAW = 64 * 1024**2
MAX_COORD = 350000


def _signature(r,n):
    return [r["arquivo"],r["parte"],list(r["lados"]),n]


def encode(bits, r, budget=LIMIT):
    if bits.dtype != np.uint8 or bits.ndim!=2 or bits.nbytes>MAX_RAW or budget<64:
        return None
    raw = np.ascontiguousarray(bits)
    comp = zlib.compress(raw,level=2)
    if ((len(comp)+2)//3)*4 > budget:
        return None
    return dict(formato="mov3d-mask/1", origem=_signature(r,len(raw)),
                sha256=sha256(raw).hexdigest(), dados=base64.b64encode(comp).decode("ascii"))


def restore(a,n):
    """Leitura limitada, sem arquivos externos, pickle, expansão livre ou recorte de outro alvo."""
    p=a.get("mascara_incorporada")
    if not isinstance(a.get("recorte"),dict) or not isinstance(p,dict) or p.get("formato")!="mov3d-mask/1":
        return None
    try:
        r=a["recorte"]
        w,h=map(int,r["lados"])
        if (p["origem"]!=_signature(r,n) or n<1 or min(w,h)<1 or max(w,h)>16384 or w*h>33554432
                or not isinstance(p["dados"],str) or len(p["dados"])>LIMIT):
            return None
        stride=(w*h+7)//8
        cap=n*stride
        if cap>MAX_RAW:
            return None
        obj=zlib.decompressobj()
        data=obj.decompress(base64.b64decode(p["dados"],validate=True),cap+1)
        if (len(data)!=cap or not obj.eof or obj.unused_data or obj.unconsumed_tail
                or sha256(data).hexdigest()!=p["sha256"]):
            return None
        return np.frombuffer(data,dtype=np.uint8).reshape(n,stride),w,h
    except (zlib.error,KeyError,TypeError,ValueError,OverflowError):
        return None


def work_size(w, h, limit):
    scale = min(limit / max(h, w), 288 / np.sqrt(float(w) * h))
    return max(1, round(w * scale)), max(1, round(h * scale))


def packed(area, cache, n):
    """A cópia validada pertence à versão salva, inclusive ao reabrir com outro cache."""
    if area.get("mascara_incorporada") is not None:
        stored = restore(area, n)
        if stored is not None:
            return stored
    return _cached(area, cache, n)


def _cached(area, cache, n):
    """Lê só a série empacotada. Um arquivo opcional faltante não perde as outras áreas."""
    r = area.get("recorte")
    if not isinstance(r, dict) or not cache:
        return None
    try:
        w, h = map(int, r["lados"])
        if not (0 < w <= 16384 and 0 < h <= 16384 and w*h <= 33554432):
            return None
        root = Path(cache).resolve()
        path = root / Path(r["arquivo"]).name
        if path.is_symlink() or not path.is_file() or path.parent != root or path.suffix != ".npz":
            return None
        with np.load(path, allow_pickle=False) as data:
            bits = data[r["parte"]]
        if bits.dtype != np.uint8 or bits.shape != (n, (w*h + 7)//8):
            return None
        return bits, w, h
    except (BadZipFile, OSError, EOFError, ValueError, TypeError, KeyError, OverflowError):
        return None


def bitmap(row, w, h):
    return np.unpackbits(row, count=w*h).reshape(h, w)


def scale_mask(row, w, h, size):
    img = bitmap(row, w, h)
    if (w,h) == size:
        return img.astype(bool)
    return cv2.resize(img*255, size, interpolation=cv2.INTER_AREA) > 40


def clip_map(contours, size):
    """Somente observações 2D, inclusive furos. Nunca rasterizar a face oculta de uma malha."""
    if not isinstance(contours, list) or not 1 <= len(contours) <= 1024:
        return None
    paths = []
    for c in contours:
        if not isinstance(c, list) or not 3 <= len(c) <= 32768:
            return None
        try:
            p = np.asarray(c, dtype=float)
        except (TypeError, ValueError, OverflowError):
            return None
        if p.shape != (len(c),2) or not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
            return None
        paths.append(np.rint(16*(p*size-.5)).astype(np.int32))
    mask = np.zeros(size[::-1], np.uint8)
    cv2.fillPoly(mask, paths, 1, shift=4)
    return mask != 0


def observations(a, n, size):
    g = a.get("geometria") or {}
    guides = g.get("recorte_q6") if isinstance(g, dict) else None
    pieces = a.get("malha_parcial")
    if not isinstance(pieces,list) and not isinstance(guides,list):
        return
    start = int(a.get("inicio") or 0)
    states = a.get("estado") or []
    for t in range(n):
        i = t - start
        if i < 0 or (states and (i >= len(states) or states[i] in ("ausente","fora","perdida"))):
            continue
        polygons = None
        if isinstance(guides, list) and len(guides) == n:
            polygons = guides[t]
        elif isinstance(pieces,list) and i < len(pieces) and isinstance(pieces[i],dict):
            polygons = pieces[i].get("visivel_2d")
        mask = clip_map(polygons, size)
        if mask is not None:
            yield t, mask


def build(d, cache, size):
    """IDs por trilha, independentes da ordem do dicionário. União prévia preservada nos subpixels."""
    n = d["quadros"]
    result = union = original = None
    index = 2
    mapping = {}
    # A mesma silhueta de pessoa pode estar anexada ao rosto e às duas mãos.
    people = sum(a.get("tipo") == "corpo" or a.get("nome") == "person" for a in d["areas"].values() if isinstance(a,dict))
    for name, a in sorted(d["areas"].items()):
        if not isinstance(a,dict):
            continue
        row = packed(a,cache,n)
        kind = a.get("tipo")
        if row is None and kind not in ("corpo","objeto","animal"):
            continue
        if row is None and not (a.get("malha_parcial") or (a.get("geometria") or {}).get("recorte_q6")):
            continue
        anatomy = kind in ("corpo","mao","rosto") or a.get("nome") in PARTS or a.get("nome")=="person"
        label = BODY if anatomy and people <= 1 else min(index,UNKNOWN)
        if row is not None:
            bits,w,h = row
            if union is None:
                original = (w,h)
                union = bits.copy()
            elif original == (w,h):
                union |= bits
            seq = ((t,scale_mask(r,w,h,size)) for t,r in enumerate(bits) if np.any(r))
        else:
            seq = observations(a,n,size)
        added = False
        for t, on in seq:
            if not on.any():
                continue
            if result is None:
                result = np.zeros((n,*size[::-1]),np.uint8)
            arr = result[t]
            clash = on & (arr != 0) & (arr != label)
            arr[on] = label
            arr[clash] = UNKNOWN
            added = True
        if added:
            mapping[name] = label
            if label != BODY:
                index += 1
    if union is not None:
        for t,r in enumerate(union):
            if not np.any(r):
                continue
            on = scale_mask(r,*original,size)
            if result is None and on.any():
                result = np.zeros((n,*size[::-1]),np.uint8)
            if result is not None:
                result[t][on & (result[t] == 0)] = UNKNOWN
    return result, mapping


def combine(human, more):
    """Compatibilidade exata com máscaras binárias entregues pelos chamadores antigos."""
    if more is None:
        return human, None
    h,w = human.shape[1:]
    if more.dtype != np.uint8 or more.shape != human.shape or not np.any(np.bincount(more.ravel(),minlength=256)[2:UNKNOWN]):
        extra = np.stack([cv2.resize((m!=0).astype(np.uint8)*255, (w,h), interpolation=cv2.INTER_AREA)>40 for m in more])
        return human | extra, None
    labels = more.copy()
    labels[(human!=0) & (labels>1)] = UNKNOWN
    labels[(human!=0) & (labels==0)] = BODY
    mask = (labels!=0).astype(np.uint8)
    # Não alterar o caminho de uma única superfície sem sobreposição.
    if np.count_nonzero(np.bincount(labels.ravel(),minlength=256)[1:]) <= 1 and not (labels==UNKNOWN).any():
        return mask,None
    return mask,labels


def protect(depth, sculpted, owners, keys):
    """A borda expandida da malha humana não pode apagar a superfície de outro alvo."""
    if owners is not None:
        for j,t in enumerate(keys):
            occupied = (owners[t]>BODY) & (owners[t]<UNKNOWN)
            np.copyto(sculpted[j],depth[j],where=occupied)
    return sculpted


def match(source, target, x, y):
    """Correspondências válidas em coordenadas ópticas, sem cópia da borda."""
    valid = (x>=0) & (x<=source.shape[1]-1) & (y>=0) & (y<=source.shape[0]-1)
    lookup = cv2.remap(source,x,y,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=UNKNOWN)
    return valid & (target != UNKNOWN) & (lookup.reshape(target.shape)==target)


def sample(z, labels, target, x, y):
    # Uma vizinhança 2x2 mista não deve interpolar o Z da superfície de trás.
    near = cv2.remap(z,x,y,cv2.INTER_NEAREST,borderMode=cv2.BORDER_REPLICATE).reshape(target.shape)
    fluid = cv2.remap(z,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).reshape(target.shape)
    mixed = cv2.morphologyEx(labels,cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8))
    edge = cv2.remap(mixed,x,y,cv2.INTER_NEAREST,borderMode=cv2.BORDER_REPLICATE).reshape(target.shape)
    dist = np.where(edge>0,near,fluid)
    return dist, match(labels,target,x,y) & np.isfinite(dist) & (dist>0)


def follow(motion, t, end):
    """Verifica a identidade em cada passo, inclusive se o alvo some e volta."""
    x,y = motion.grid
    ids = motion.owners[t]
    ok = ids != UNKNOWN
    while t != end:
        other = t + (1 if t<end else -1)
        x,y = motion.chain(t,other,(x,y))
        ok &= match(motion.owners[other],ids,x,y)
        t = other
    return x,y,ok


def settle(motion, depth, doubt):
    """Ajuste de escala por ilha de visibilidade. Nunca aplicar o ganho de outra instância."""
    keys, (X,Y) = motion.keys, motion.grid
    labels = motion.owners[keys]
    counts = np.stack([np.bincount(m.ravel(), minlength=256) for m in labels])
    ids = np.flatnonzero(((counts>50).sum(0)>=2))
    ids = ids[(ids>0)&(ids<UNKNOWN)]
    if not len(ids):
        return depth
    edges = {i:[] for i in ids}
    for i,(l,r) in enumerate(zip(keys,keys[1:])):
        common = ids[(counts[i,ids]>50)&(counts[i+1,ids]>50)]
        if not len(common):
            continue
        x,y,ok = follow(motion,l,r)
        for label in common:
            q = (labels[i]==label) & ok
            if q.sum() < max(50,.35*min(counts[i,label],counts[i+1,label])):
                continue
            a,b = np.column_stack((X[q],Y[q]))[::7].copy(),np.column_stack((x[q],y[q]))[::7].copy()
            mat, inliers = cv2.estimateAffinePartial2D(a,b)
            if mat is None or inliers is None or inliers.mean()<.55:
                continue
            scale = float(np.hypot(*mat[0,:2]))
            zoom = float(motion.cam.f[r]/motion.cam.f[l])
            if not (.5<scale<2 and np.isfinite(zoom) and zoom>0):
                continue
            slack = .02+doubt(a,b,scale,np.sqrt(counts[i+1,label]/counts[i,label]))
            # Só confiar integralmente na escala de um recorte quase imóvel e completo.
            # Rotação fora do plano, deformação e oclusão também mudam a escala 2D.
            reliable = (inliers.mean()>.95 and len(a)*7>.90*max(counts[i,label],counts[i+1,label])
                        and abs(np.log(scale/zoom))<.015
                        and np.percentile(np.linalg.norm(b-a,axis=1),90)<.5)
            edges[label].append((i,np.log(zoom/scale),slack,reliable))
    out = depth.copy()
    for label,pairs in edges.items():
        if not pairs:
            continue
        # Sistema tridiagonal robusto. Uma ligação ausente separa dois trechos.
        from scipy.linalg import solve_banded
        base = np.zeros(len(keys))
        valid = np.zeros(len(keys),bool)
        for i in np.flatnonzero(counts[:,label]>50):
            v = depth[i][labels[i]==label]
            v = v[(v>0)&np.isfinite(v)]
            if len(v)>50:
                base[i] = np.log(np.median(v))
                valid[i] = True
        weights = np.zeros(len(keys)-1)
        rhs = np.zeros(len(keys))
        trusted = np.zeros(len(keys))
        for i,delta,sigma,reliable in pairs:
            if valid[i] and valid[i+1]:
                weights[i] = sigma**-2
                if reliable:
                    trusted[i:i+2] += weights[i]
                rhs[i] -= delta*weights[i]
                rhs[i+1] += delta*weights[i]
        diag = np.r_[weights,0] + np.r_[0,weights]
        w = np.full(len(keys),100.)
        for _ in range(15):
            A = np.array([np.r_[0,-weights],w+diag,np.r_[-weights,0]])
            fit = solve_banded((1,1),A,w*base+rhs)
            w = 100/(1+((fit-base)/.15)**2)
        for i in np.flatnonzero((diag>0)&valid):
            # Para pares multifatoriais, manter o sensor como fonte primária.
            amount = .2 + .8*min(1.,trusted[i]/diag[i])
            out[i][labels[i]==label] *= np.exp(amount*np.clip(fit[i]-base[i],-.2,.2))
    return out.astype(np.float32,copy=False)


def interpolate(motion,t,i):
    """Apoio temporal compatível, depois espacial da mesma instância. Sem prova, mantém estimativa fraca."""
    K = motion.keys
    a = (t-K[i])/(K[i+1]-K[i])
    ids = motion.owners[t]
    num = np.zeros_like(ids,np.float32)
    den = np.zeros_like(num)
    prior = np.zeros_like(num)
    for j,w in ((i,1-a),(i+1,a)):
        x,y,good = follow(motion,t,K[j])
        z,fair = sample(motion.depth[j],motion.owners[K[j]],ids,x,y)
        safe = np.log(np.where(np.isfinite(z)&(z>0),z,1.))
        weight = np.where(good & fair,w,0.).astype(np.float32)
        num += weight*safe
        den += weight
        prior += np.float32(w)*safe
    linked = den>0
    out = np.divide(num,den,out=prior,where=linked)
    lost = ~linked & (ids!=UNKNOWN)
    motion.coverage["sem_par"] += int(lost.sum())
    for label in np.flatnonzero(np.bincount(ids[lost],minlength=256)):
        good = linked & (ids==label)
        if not good.any():
            continue
        take = lost & (ids==label)
        _,near = cv2.distanceTransformWithLabels((~good).astype(np.uint8),cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
        table = np.zeros(near.max()+1,np.float32)
        table[near[good]] = out[good]
        out[take] = table[near[take]]
        motion.coverage["mesmo_alvo"] += int(take.sum())
    return np.exp(out).astype(np.float32)


def tangent(motion, t, ends, uv, points):
    """Velocity on a local plane for ambiguous, overlapping masks.

    Neither the identity nor Z of a neighbour is borrowed. Predict the projection
    of this point if still, then lift the reversible residual at *its own* Z.
    Require visual support from both neighbours, except at shot boundaries.
    """
    cam=motion.cam
    zero=np.zeros_like(points,dtype=float)
    if not len(uv) or not hasattr(cam,"to_camera") or not hasattr(cam,"project"):
        return zero
    u,v=uv.T
    here=motion.soft[t][v,u].astype(np.float32)
    eps,vel=[],[]
    for k,(x,y),_ in ends:
        if t==k:
            continue
        xx,yy=x[v,u],y[v,u]
        ok=((xx>=1)&(yy>=1)&(xx<=cam.w-2)&(yy<=cam.h-2))
        empty=np.where(ok,xx,0.).astype("f"),np.where(ok,yy,0.).astype("f")
        back=motion.chain(k,t,empty)
        cycle=np.hypot(back[0].ravel()-u,back[1].ravel()-v)
        target=cv2.remap(motion.soft[k],*empty,cv2.INTER_LINEAR).reshape(-1,3).astype("f")
        ok &= (cycle<1.45)&(np.abs(target-here).mean(1)<30)
        tag=cv2.remap(motion.owners[k],*empty,cv2.INTER_NEAREST).ravel()
        ok &= tag>0
        base,depth=cam.project(points,k)
        # Optical displacement left after subtracting camera and lens motion.
        dest=np.column_stack(empty)
        ok &= (depth>1e-6)&np.isfinite(depth)&np.isfinite(base).all(1)
        lift=cam.lift(dest,np.where(ok,depth,1),k)
        delta=(lift-points)/(k-t)
        ref=motion.at(t)[v,u]
        ok &= np.linalg.norm(delta,axis=1)<.08*ref
        eps.append(ok)
        vel.append(delta)
    if not eps:
        return zero
    valid=np.logical_and.reduce(eps)
    if len(vel)>1:
        disagreement=np.linalg.norm(vel[0]-vel[1],axis=1)
        limit=motion.at(t)[v,u]*1.8/cam.f[t]+.55*sum(np.linalg.norm(x,axis=1) for x in vel)
        valid &= disagreement<limit
    zero[valid]=np.mean(vel,axis=0)[valid]
    return zero


def fine_edges(owner, active, frame, *, skipped=False, flow=None):
    """Small moving tools and other thin silhouettes can fall between grid cells.
    Sample their actual, visible high-contrast pixels only. Limit both extra points
    and lifetime, never densifying an ambiguous overlap or another object's depth.
    """
    result = np.zeros_like(active, dtype=bool)
    if owner is None or not active.any():
        return result
    counts = np.bincount(owner.ravel(), minlength=256)
    edge = None
    for label in np.flatnonzero((counts>20) & (counts<.125*owner.size)):
        if not BODY<label<UNKNOWN:
            continue
        m = (owner==label).astype('uint8')
        (_, _), (a,b), _ = cv2.minAreaRect(cv2.findNonZero(m))
        if min(a,b)<2 or max(a,b)<2.3*min(a,b):
            continue
        if skipped:
            if flow is None or np.percentile(np.linalg.norm(flow[m!=0].astype('f'), axis=1),70)<1.15:
                continue
        if edge is None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            edge = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((3,3), np.uint8))>19
        dist = cv2.distanceTransform(m, cv2.DIST_L2, 3)
        result |= (m!=0) & (dist<=4.5) & active & edge
    if not skipped:
        result[1::3,1::3] = False
    if result.sum()>200:
        y,x = result.nonzero()
        keep = np.argsort(((x+171*y)*2654435761)%4294967296)[200:]
        result[y[keep],x[keep]] = False
    return result
