"""Consenso temporal em profundidade. Fundo e câmera são âncoras, nunca seguem o ator."""
import numpy as np
from scipy.sparse import diags, eye
from scipy.sparse.linalg import spsolve


def consensus(depth, evidence, weights):
    """Ajuste robusto de log-distância por intervalo contínuo com escala constante."""
    n = len(depth)
    if n < 5 or not np.isfinite(depth).all() or min(depth) <= 0:
        return np.ones(n)
    x = np.log(depth)
    D = diags([1., -2., 1.], [0, 1, 2], shape=(n-2,n), format="csr")
    # Regulariza aceleração, preservando rampas e mudanças sustentadas.
    A = D.T @ D
    lhs = eye(n, format="csr") + 3*A
    rhs = x.copy()
    for observation, weight in zip(evidence, weights):
        ok = np.isfinite(observation) & (observation > 0)
        if ok.sum() < 5:
            continue
        residual = np.zeros(n)
        residual[ok] = np.log(observation[ok])-x[ok]
        residual[ok] -= np.mean(np.clip(residual[ok], *np.quantile(residual[ok],[.15,.85])))
        w = weight*ok/(1+(residual/.04)**2)
        lhs += diags(w)
        rhs += w*(x+residual)
    delta = spsolve(lhs, rhs)-x
    return np.exp(np.clip(delta, -.012, .012))


def refine(result, z, trunk):
    """A malha translada ao longo do raio do tronco; não muda tamanho nem pose."""
    world = result["mundo"]
    C,R,shots = [np.asarray(world[k]) for k in ("origem_camera","rotacao_camera","tomada")]
    times = z["linhas"][:,0].astype(int)
    joints = z["juntas"]
    if joints.shape[1] < 15 or z["origin"].ndim not in (2,3):
        return z
    ref = joints[:,[5,6,9,10]].mean(1)
    good = np.array([t in trunk for t in times]) & (ref[:,2] > .1)
    signals = [np.array([trunk.get(t, (np.nan,))[0] for t in times])]
    for name, a in result["areas"].items():
        if a.get("tipo") not in ("mao","rosto"):
            continue
        points = a.get("mundo",{}).get("pontos3d")
        if points is None:
            continue
        obs = np.full(len(times), np.nan)
        for i,t in enumerate(times):
            j = t-int(a.get("inicio",0))
            if any(r.get("estado")=="fixo" and r["tomada"]==shots[t] for r in a.get("fixo",[])) or not 0<=j<len(points) or a["estado"][j] != "medida":
                continue
            q = np.asarray(points[j],float)
            if q.ndim!=2 or q.shape[-1]!=3:
                continue
            q = (q-C[t])@R[t]
            q = q[np.isfinite(q).all(1)&(q[:,2]>.1)]
            if len(q) and good[i]:
                pos = np.median(q,0)
                if np.linalg.norm(pos[:2]/pos[2]-ref[i,:2]/ref[i,2]) < .95/ref[i,2]:
                    obs[i] = pos[2]
        if np.isfinite(obs).sum() >= 5:
            signals.append(obs)
    depth = np.median(z["malha"][:,:,2],axis=1).astype(float)
    good &= np.isfinite(depth) & (depth>.1)
    shift = np.zeros_like(ref)
    split = (np.diff(times)!=1)|(np.diff(shots[times])!=0)|~good[1:]|~good[:-1]
    intervals = np.split(np.arange(len(times)), np.flatnonzero(split)+1)
    for ix in intervals:
        if len(ix)<5:
            continue
        # As mãos podem avançar em relação ao torso. Só corroboram o
        # componente rápido, sem converter essa diferença em translação.
        from scipy.ndimage import gaussian_filter1d
        evidence = []
        for obs in signals:
            r = obs[ix]-depth[ix]
            ok = np.isfinite(r)
            if ok.sum()<5:
                continue
            trend = gaussian_filter1d(np.interp(ix,ix[ok],r[ok]),2)
            evidence.append(depth[ix]+np.clip(r-trend,-.002*depth[ix],.002*depth[ix]))
        multiplier = consensus(depth[ix], evidence, [.25]*len(evidence))
        shift[ix] = ref[ix]*((depth[ix]/ref[ix,2])*(multiplier-1))[:,None]
    # Limitar a translação sem alternar entre correção completa e zero.
    after = joints+shift[:,None]
    with np.errstate(divide="ignore",invalid="ignore"):
        diff = after[:,:,:2]/after[:,:,2:] - joints[:,:,:2]/joints[:,:,2:]
        px = np.linalg.norm(diff,axis=2).max(1)*np.asarray(world["focal_px"])[times]
    shift[~np.isfinite(px)|(after[:,:,2].min(1)<=0)] = 0
    valid = np.isfinite(px) & (after[:,:,2].min(1) > 0)
    shift[valid] *= np.minimum(1.,1.95/np.maximum(px[valid],1e-9))[:,None]
    for ix in intervals:
        if len(ix)<5:
            continue
        before = depth[ix]
        after = before+shift[ix,2]
        if (np.ptp(after)>np.ptp(before)+1e-6 or
            np.linalg.norm(np.diff(after,2))>=np.linalg.norm(np.diff(before,2))):
            shift[ix] = 0
    result.setdefault("polimento",{})["consenso"] = dict(quadros=int(np.count_nonzero(shift[:,2])),fontes=len(signals)+1)
    for key in ("malha","juntas","origin"):
        z[key] += shift if z[key].ndim==2 else shift[:,None]
    return z


def anchors(d, lo, hi):
    """Amostras equilibradas por camada, no sistema de referência do mundo."""
    rows = [[] for _ in range(hi-lo)]
    for a in d["areas"].values():
        world = a.get("mundo") or {}
        key = next((k for k in ("pontos3d","centro","origem","pontos_vivos") if k in world),None)
        if not key:
            continue
        for t in range(lo,hi):
            i = t-int(a.get("inicio",0))
            if not 0<=i<min(len(world[key]),len(a.get("estado",[]))) or a["estado"][i] not in ("medida","textura","marcada"):
                continue
            p = np.asarray(world[key][i],float)
            if p.size%3:
                continue
            p = p.reshape(-1,3)
            if "visivel" in a and np.shape(a["visivel"][i])==(len(p),):
                p = p[np.asarray(a["visivel"][i],bool)]
            p = p[np.isfinite(p).all(1)]
            if len(p):
                rows[t-lo].extend(p[np.linspace(0,len(p)-1,4,dtype=int)])
    return rows


def bind(learner, rows, cam):
    """Penaliza desvios de projeção de todas as camadas durante o ajuste 4D."""
    import torch
    buf = np.zeros((len(rows),64,6),np.float32)
    for t,row in enumerate(rows):
        if not len(row):
            continue
        p = np.asarray(row)
        q = (p-cam.C[t])@cam.R[t]
        p,q = p[q[:,2]>.02],q[q[:,2]>.02]
        uv = q[:,:2]/q[:,2:]*cam.f[t]+cam.c
        keep = np.flatnonzero(((uv>=0)&(uv<[cam.w,cam.h])).all(1))
        if len(keep):
            ix = keep[np.linspace(0,len(keep)-1,64,dtype=int)]
            buf[t,:,:3],buf[t,:,3:5],buf[t,:,5] = p[ix],uv[ix],1
    if buf[:,:,5].any():
        learner.anchors = torch.as_tensor(buf,device=learner.dev)
    return int(buf[:,0,5].sum())
