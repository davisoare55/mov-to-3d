"""Refina R e t em conjunto só onde um fundo distribuído confirma uma falha local."""
import cv2
import numpy as np


def _residual(X,uv,R,t,K):
    xyz = X @ R.T + t
    with np.errstate(invalid="ignore", divide="ignore",over="ignore"):
        pred = xyz[:,:2]*K[0,0]/xyz[:,2:] + K[:2,2]
    return np.where(xyz[:,2]>1e-6,np.linalg.norm(pred-uv,axis=1),np.inf)


def _coverage(u,size):
    """Excluir fileiras colineares e manchas concentradas em um canto."""
    if len(u)<9:
        return False
    z = u / size
    if (np.ptp(z,axis=0) < .16).any():
        return False
    cells = np.floor(z*4).astype(int).clip(0,3)
    if len(np.unique(cells[:,0]+4*cells[:,1])) < 4:
        return False
    return cv2.contourArea(cv2.convexHull(z.astype(np.float32))) >= .038


def _proposal(X,obs,K,rot,t,idx):
    """Quatro reavaliações, controle fora do ajuste e custo limitado."""
    p = np.ascontiguousarray(X[idx],dtype=float)
    u = np.ascontiguousarray(obs[idx],dtype=float)
    if not _coverage(u,K[:2,2]*2):
        return None
    try:
        rv = cv2.Rodrigues(np.ascontiguousarray(rot,dtype=float))[0]
        tv = t.astype(float).reshape(3,1).copy()
        for _ in range(4):
            e = _residual(p,u,cv2.Rodrigues(rv)[0],tv.ravel(),K)
            good = e < max(1.2, min(max(90.,K[0,0]*.045), 2.2*np.median(e)))
            if good.sum() < max(18,len(u)*.52):
                return None
            rv,tv = cv2.solvePnPRefineLM(p[good],u[good],K,None,rv,tv,
                    criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,12,1e-8))
            if not np.isfinite(rv).all() or not np.isfinite(tv).all():
                return None
        if not _coverage(u[good],K[:2,2]*2):
            return None
        return cv2.Rodrigues(rv)[0],tv.ravel()
    except cv2.error:
        return None


def _improves(old,new):
    # Exigir redução na mediana sem sacrificar o lado mais difícil.
    if len(old)<9 or not np.isfinite(new).all():
        return False
    a,b = np.percentile(old,[50,90])
    c,d = np.percentile(new,[50,90])
    return c+.12 < .86*a and d <= b+.08 and np.mean(new<=old+.1)>=.65


def polish_camera(cam,bg,lens):
    """Copy on success. Preserve manual, tripod, cuts, uncertain or incomplete shots."""
    if not cam or not bg or cam.get("movimento") not in ("anda","misto"):
        return cam
    if cam.get("ajuste_conjunto") or not {"t","R","X","d","estado","erro_px"} <= cam.keys():
        return cam
    if "tracks" not in bg or "cls" not in bg:
        return cam
    n = len(cam["estado"])
    if n<7 or len(cam["erro_px"])!=n:
        return cam
    xyz,rs,ts = (np.asarray(cam[k],float) for k in ("X","R","t"))
    z = np.asarray(cam.get("zoom",np.ones(n)),float)
    tracks,cls = np.asarray(bg["tracks"]),np.asarray(bg["cls"])
    err = np.asarray(cam["d"])
    if (tracks.ndim!=3 or tracks.shape[1:]!=(n,2) or cls.shape!=(len(tracks),) or
        xyz.ndim!=2 or xyz.shape[1]!=3 or np.count_nonzero(cls==0)!=len(xyz) or
        err.shape!=(len(xyz),n) or z.shape!=(n,) or rs.shape!=(n,3,3) or ts.shape!=(n,3) or
        not np.isfinite(lens.f) or lens.f<=0 or np.any(lens.c<=0) or len(xyz)<40):
        return cam
    shots = np.searchsorted(lens.cuts,np.arange(n),side="right")
    active = np.isin(cam["estado"],["medida","detectada","estimada"]) & (z>0) & np.isfinite(z)
    active &= np.isfinite(rs).all((1,2)) & np.isfinite(ts).all(1)
    allowed = np.full(n,cam["movimento"]=="anda")
    for shot in cam.get("tomadas",()):
        lo,hi = shot["quadros"]
        allowed[max(0,lo):hi+1] = shot.get("movimento")=="anda" and not shot.get("ressalva")
    visible = np.flatnonzero(cls==0)
    valid3d = np.isfinite(xyz).all(1)
    # Reprojetar: as distâncias guardadas podem preceder um ajuste de lente.
    def take(i):
        uv = tracks[visible,i,:].astype(float)
        K = np.array([[lens.f*z[i],0.,lens.c[0]],[0.,lens.f*z[i],lens.c[1]],[0.,0.,1.]])
        keep = valid3d & (uv>=0).all(1) & (uv<lens.c*2).all(1)
        idx = np.flatnonzero(keep)
        old = _residual(xyz[idx],uv[idx],rs[i],ts[i],K)
        return K,uv,idx,old
    typical = np.full(n,np.nan)
    for i in np.flatnonzero(active & allowed):
        _,_,_,dist = take(i)
        if len(dist)>=40:
            typical[i]=np.median(dist)
    plan = []
    for i in range(2,n-2):
        if not np.isfinite(typical[i]) or typical[i]<1.25 or shots[i-2]!=shots[i+2]:
            continue
        flank = typical[i+np.array([-2,-1,1,2])]
        if not np.isfinite(flank).all() or typical[i]<1.45*np.median(flank)+.3:
            continue
        K,uv,idx,old = take(i)
        idx = idx[np.isfinite(old)&(old<min(max(140.,K[0,0]*.06),max(8.,4*typical[i])))]
        if len(idx)<40:
            continue
        order = np.random.default_rng(41).permutation(idx)
        judge, fit = order[::4],np.delete(order,np.arange(0,len(order),4))
        if not _coverage(uv[judge],2*lens.c):
            continue
        pose = _proposal(xyz,uv,K,rs[i],ts[i],fit)
        if pose is None:
            continue
        r,t = pose
        angle = np.arccos(np.clip((np.trace(r@rs[i].T)-1)*.5,-1.,1.))
        scale = np.median(xyz[idx]@rs[i,2]+ts[i,2])
        if angle>np.deg2rad(4.) or np.linalg.norm(t-ts[i])>.065*scale:
            continue
        before = _residual(xyz,uv,rs[i],ts[i],K)
        after = _residual(xyz,uv,r,t,K)
        if not all(_improves(before[k],after[k]) for k in (judge,fit)):
            continue
        # Um marcador ausente (-1) ou fora do sensor não tem erro medido.
        all_seen = np.isfinite(before) & (uv>=0).all(1) & (uv<2*lens.c).all(1)
        if not _improves(before[all_seen],after[all_seen]):
            continue
        # Não aumentar o salto de pose por troca de solução com paralaxe fraca.
        def rough(rot,trans):
            return (np.linalg.norm(rot-.5*(rs[i-1]+rs[i+1]))+
                    np.linalg.norm(trans-.5*(ts[i-1]+ts[i+1]))/scale)
        if rough(r,t)>rough(rs[i],ts[i])+.001:
            continue
        note = dict(quadro=i, ajuste=len(fit), controle=len(judge),
                    antes_px=round(float(np.median(before[judge])),5),
                    depois_px=round(float(np.median(after[judge])),5))
        plan.append((i,r,t,np.where(all_seen,after,np.nan),note))
    if not plan:
        return cam
    result = dict(cam,R=rs.copy(),t=ts.copy(),d=err.astype(float,copy=True),
                  erro_px=list(cam["erro_px"]),estado=list(cam["estado"]),ajuste_conjunto=[])
    for i,r,t,after,note in plan:
        result["R"][i],result["t"][i],result["d"][:,i] = r,t,after
        result["erro_px"][i] = float(np.nanmedian(after))
        result["estado"][i] = "estimada"
        result["ajuste_conjunto"].append(note)
    return result


def when_supported(camera, background, lens, options, world, cycle, log):
    """Mesmo caminho para análise automática e perfis com compartilhamento de apoio."""
    if (not camera or not options.share or options.recovery=="off"
            or not (cycle or (world and world.get("compartilhar")))
            or camera.get("manual") or camera.get("travada")):
        return camera
    candidate = polish_camera(camera,background,lens)
    if candidate is not camera:
        log(f"Câmera: posição e rotação ajustadas juntas em {len(candidate['ajuste_conjunto'])} quadros com controle de fundo")
    return candidate
