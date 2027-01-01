"""Decide se uma marca está presa ao cenário e calcula sua posição única no mundo.

Os quadros pares calculam a posição. Os ímpares, fora da conta, decidem se ela vale.
Preserva as medidas locais. O mundo incorpora as poses validadas.
"""
import numpy as np

GOOD = ("medida", "marcada", "textura", "recuperada")


def _local(a):
    if a["tipo"] == "superficie" and "vertices" in a:
        R, t = np.asarray(a["R"], float), np.asarray(a["t"], float)
        return np.einsum("tij,kj->tki", R, np.asarray(a["vertices"], float)) + t[:, None]
    if a["tipo"] == "objeto" and a.get("forma_rigida") != "esfera":
        if "pontos_vivos" in a:
            return np.asarray(a["pontos_vivos"], float)
        if "R" in a and "pontos" in a:
            return np.asarray(a["pontos"], float) @ np.asarray(a["R"], float).transpose(0,2,1) + np.asarray(a["t"])[:,None]
    if a["tipo"] in ("ponto", "objeto"):
        p = a["centro"] if "centro" in a else a.get("pontos3d")
        if p is not None:
            p = np.asarray(p, float)
            return p[:, None] if p.ndim == 2 else p
    return None


def _project(X, C, R, f, c):
    q = np.einsum("tji,tkj->tki", R, X[None] - C[:, None])
    z = np.where(q[..., 2:] > 1e-6, q[..., 2:], np.nan)
    return q[..., :2] / z * f[:, None, None] + c


def _meet(C, rays):
    """Ponto mais próximo de todos os raios e quanto os raios se abrem, em graus."""
    u = rays / np.linalg.norm(rays, axis=-1, keepdims=True)
    M = np.eye(3) - u[:, :, None] * u[:, None]
    H = M.sum(0)
    if np.linalg.cond(H) > 1e8:
        return None
    X = np.linalg.solve(H, np.einsum("tij,tj->i", M, C))
    v = X - C
    v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    return X, float(np.degrees(np.arccos(np.clip(v @ v[len(v) // 2], -1, 1))).max())


def _triangulate(C, R, f, c, O, seen, rounds=6):
    """Posição fixa de cada trilha (N,T,2) no mundo, resistente a leituras ruins, e a abertura em graus."""
    n, t = np.nonzero(seen & np.isfinite(O[...,0]))
    many = len(O)
    total = lambda v: np.stack([np.bincount(n, a, many) for a in v.reshape(len(n), -1).T], 1).reshape(many, *v.shape[1:])
    o, Ct = O[n,t], C[t]
    u = np.einsum("kij,kj->ki", R[t], np.concatenate([(o-c)/f[t][:,None], np.ones((len(n),1))], 1))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    M = np.eye(3)-u[:,:,None]*u[:,None]
    MC = np.einsum("kij,kj->ki", M, Ct)
    w = np.ones(len(n))
    X = np.full((many,3), np.nan)
    ok = seen.sum(1) >= 4
    for _ in range(rounds):
        H = total(w[:,None,None]*M)
        ok &= np.linalg.eigvalsh(H)[:,0] > 1e-9*np.maximum(np.bincount(n, w, many),1e-9)
        X[~ok] = np.nan
        X[ok] = np.linalg.solve(H[ok], total(w[:,None]*MC)[ok][...,None])[...,0]
        w = 1/(1+(np.minimum(_off(X, C, R, f, c, o, n, t), 1e6)/2)**2)
    v = X[n]-Ct
    v = np.nan_to_num(v/np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12))
    mid = total(v)
    mid /= np.maximum(np.linalg.norm(mid, axis=1, keepdims=True), 1e-12)
    low = np.ones(many)
    np.minimum.at(low, n, np.einsum("ki,ki->k", v, mid[n]))
    return X, 2*np.degrees(np.arccos(np.clip(low, -1, 1)))


def _misfit(X, C, R, f, c, O):
    """Distância em pixels entre cada ponto fixo projetado e a sua trilha. Atrás da câmera vale infinito."""
    out = np.full(O.shape[:2], np.nan)
    n, t = np.nonzero(np.isfinite(O[..., 0]))
    out[n, t] = _off(X, C, R, f, c, O[n, t], n, t)
    return out


def _off(X, C, R, f, c, o, n, t):
    """O mesmo erro, só nas leituras que existem: a tabela trilha x quadro é quase toda vazia."""
    q = np.einsum("kji,kj->ki", R[t], X[n]-C[t])
    z = q[:,2]
    e = np.linalg.norm(q[:,:2]/np.where(z>1e-6, z, np.nan)[:,None]*f[t][:,None]+c-o, axis=1)
    return np.where(np.isfinite(e), e, np.inf)


def main_plane(X, tol, tries=300):
    """Plano com mais apoio e a parte dos pontos que ele explica."""
    if len(X) < 6:
        return None
    rng = np.random.default_rng(0)
    ids = np.array([rng.choice(len(X), 3, replace=False) for _ in range(tries)])
    N = np.cross(X[ids[:,1]]-X[ids[:,0]], X[ids[:,2]]-X[ids[:,0]])
    size = np.linalg.norm(N, axis=1)
    good = size > 1e-12
    if not good.any():
        return None
    N, A = N[good]/size[good,None], X[ids[good,0]]
    d = np.abs(np.einsum("ki,nki->nk", N, X[:,None]-A[None]))
    k = d[:, np.argmax(np.sum(np.maximum(0, 1-(d/tol)**2), 0))] < tol
    for _ in range(3):
        if k.sum() < 6:
            return None
        m = X[k].mean(0)
        _, s, V = np.linalg.svd(X[k]-m, full_matrices=False)
        k = np.abs((X-m)@V[2]) < tol
    return (V[2], m, float(k.mean())) if s[1] > 1e-6 and k.sum() >= 6 else None


def on_plane(origin, rays, plane, middle):
    """Cantos onde os raios da marca tocam o plano. Plano quase de perfil: usa um plano de frente."""
    depth = float(np.median(middle))
    if plane is not None:
        n, m = plane[:2]
        den = rays@n
        if (np.abs(den) > .12*np.linalg.norm(rays, axis=1)).all():
            s = ((m-origin)@n)/den
            if (s > .4*depth).all() and (s < 2.5*depth).all():
                return origin+rays*s[:,None], True
    return origin+rays*depth, False


def anchor(result, a, shot, C, R, f, c, limit):
    """A marca está parada no cenário? Decide pelas próprias trilhas dela, cada uma com um ponto fixo.

    Não depende do contorno seguido em 2D: os cantos nascem dos raios da marca. Os quadros
    pares posicionam e os ímpares conferem. Devolve None quando não há dados para decidir.
    """
    if "obs" not in a or "marca" not in a:
        return None
    w = result["mundo"]
    fr = np.flatnonzero((np.asarray(w["tomada"])==shot) & (np.asarray(a["estado"])!="ausente"))
    mark = int(a["marca"]["quadro"])
    if mark not in fr:
        return None
    x, y, bw, bh = a["marca"]["caixa"]
    corners = np.array([[x,y],[x+bw,y],[x+bw,y+bh],[x,y+bh]], float)
    O = np.asarray(a["obs"], float)[:,fr]
    seen = np.isfinite(O[...,0])
    keep = seen.sum(1) >= 12
    O, seen = O[keep], seen[keep]
    if len(O) < 8:
        return None
    Cs, Rs, fs = C[fr], R[fr], f[fr]
    order = np.cumsum(seen, 1)
    train = seen & (order%2==0)
    X, angle = _triangulate(Cs, Rs, fs, c, O, train)
    use = np.isfinite(X).all(1) & (angle >= .5)
    if use.sum() < 8:
        return None
    X, O, test = X[use], O[use], (seen & ~train)[use]
    err = _misfit(X, Cs, Rs, fs, c, O)
    err[~test] = np.nan
    each = np.array([np.median(e[k]) for e,k in zip(err,test)])
    still = each <= limit
    share = float(still.mean())
    row = dict(tomada=int(shot), trilhas=len(X), trilhas_paradas=round(share,3))
    if share < .6:
        return dict(row, estado="movel")
    e = err[still]
    per = np.array([np.median(v[np.isfinite(v) | np.isinf(v)]) if (~np.isnan(v)).sum() >= 4 else np.nan for v in e.T])
    bad = np.nan_to_num(per, nan=0) > 2.5*limit
    med, p90 = np.quantile(e[~np.isnan(e)], [.5,.9], method="higher")
    row.update(quadros_teste=int(np.isfinite(per).sum()), teste_px=round(float(med),3), teste_p90_px=round(float(p90),3) if np.isfinite(p90) else None)
    # Três quadros seguidos fora do lugar: saiu do repouso, não vale a posição única.
    if med > limit or p90 > 2.5*limit or np.convolve(bad,np.ones(3),"valid").max(initial=0) >= 3 or np.isfinite(per).sum() < 6:
        return dict(row, estado="movel")
    X = X[still]
    i = int(np.flatnonzero(fr==mark)[0])
    q = np.einsum("ij,nj->ni", Rs[i].T, X-Cs[i])
    uv = q[:,:2]/np.maximum(q[:,2:],1e-9)*fs[i]+c
    inside = (q[:,2]>0) & (uv>=corners[0]).all(1) & (uv<=corners[2]).all(1)
    if inside.sum() < 6:
        return None
    P, z = X[inside], q[inside,2]
    rays = np.c_[(corners-c)/fs[i], np.ones(4)]@Rs[i].T
    plane = main_plane(P, .02*float(np.median(z)))
    V, flat = on_plane(Cs[i], rays, plane, z)
    row["plano"] = round(plane[2],3) if flat else 0.
    if not support(result, row, P, mark, C, R, f, c):
        return dict(row, estado="indefinido", motivo="profundidade incompatível com o cenário")
    if not flat or plane[2] < .6:
        row["mistura"] = True
    return dict(row, estado="fixo", ancorado=True, vertices=V)


def scene_points(result, shot):
    a = result["areas"].get("Cenario", {})
    x = np.asarray(a.get("pontos", []), float).reshape(-1,3)
    return x[np.asarray(a.get("tomada_por_ponto", np.zeros(len(x)))) == shot]


def support(result, row, X, t, C, R, f, c):
    """Controle de escala com a nuvem local, sem escolher a profundidade pela marca."""
    bg = scene_points(result, row["tomada"])
    if not len(bg):
        return True
    q = (bg-C[t]) @ R[t]
    p = (X-C[t]) @ R[t]
    if (p[:,2] <= 0).any():
        return False
    q = q[q[:,2]>0]
    uv = q[:,:2]/q[:,2:]*f[t]+c
    box = p[:,:2]/p[:,2:]*f[t]+c
    k = ((uv>=box.min(0)) & (uv<=box.max(0))).all(1)
    if k.sum()<10:
        return True
    z = np.median(q[k,2])
    ratio = float(np.median(p[:,2])/z)
    row.update(apoio_cenario=int(k.sum()),razao_profundidade=ratio)
    return .75 <= ratio <= 1.25


def steady(result, frames, limit):
    """O fundo confirma a câmera nesses quadros? Sem isso, um erro dela pareceria movimento da área."""
    e = result["areas"]["Camera"].get("erro_px")
    if e is None:
        return True
    e = np.array([np.nan if v is None else v for v in e], float)[frames]
    return not np.isfinite(e).any() or float(np.nanmedian(e)) <= .5*limit


def fixed_texture(tracks, frames, C, R, f, c, limit):
    """Check real feature tracks independently of the fitted object pose."""
    if tracks is None or len(frames) < 24:
        return None
    obs = np.asarray(tracks)[:, frames]
    seen = np.isfinite(obs).all(2)
    keep = seen.sum(1) >= 12
    if keep.sum() < 30:
        return None
    obs, seen = obs[keep].astype(float), seen[keep]
    train = seen & (np.cumsum(seen, axis=1) % 2 == 1)
    args = C[frames], R[frames], f[frames], c
    with np.errstate(all="ignore"):
        xyz, _ = _triangulate(*args, obs, train)
        err = _misfit(xyz, *args, obs)
    good = np.isfinite(err) & (err < limit)
    test = seen & ~train
    stable = (good & test).sum(1) > .65 * test.sum(1)
    coverage = seen.sum(0)
    reliable = coverage >= 5
    if stable.mean() < .85 or reliable.mean() < .55:
        return None
    # A sustained departure must not be hidden by a long stationary prefix.
    bad = reliable & ((good & seen).sum(0) < .4 * coverage)
    if np.any(np.convolve(bad.astype(int), np.ones(12), "valid") >= 9):
        return None
    return int(np.argmax((good & seen).sum(0)))


def classify(result, overrides=None, object_tracks=None):
    """Decide por tomada. Uma imposição guarda o diagnóstico automático."""
    w = result["mundo"]
    if "Camera" not in result["areas"]:
        return result
    C, R = np.asarray(w["origem_camera"],float), np.asarray(w["rotacao_camera"],float)
    f, shot = np.asarray(w["focal_px"],float), np.asarray(w["tomada"])
    c = np.asarray(result["tamanho"],float)/2
    limit = max(1.5,.004*max(c))
    for name,a in result["areas"].items():
        if a.get("modelo_cenario"):
            V=np.asarray(a["geometria"]["fixos"][0]["vertices"])
            # Reproject after any later camera refinement, including optical zoom.
            basis=R.transpose(0,2,1).copy()
            basis[:,2]*=(result["focal_px"]/f)[:,None]
            center=(basis@(V.mean(0)-C)[...,None])[...,0]
            a.update(R=basis,t=center,centro=center.copy())
            if "mundo" in a:
                a["mundo"]["centro"]=np.broadcast_to(V.mean(0),center.shape).copy()
            a["fixo"]=[dict(estado="fixo", tomada=int(shot[0]), vertices=V,
                            referencia=a["modelo_cenario"]["referencia"], ancorado=True)]
            continue
        P = _local(a)
        if P is None or P.ndim!=3 or not P.shape[1]:
            continue
        start = int(a.get("inicio",0))
        frames = start+np.arange(len(P))
        valid = np.isfinite(P).all(2) & (P[...,2]>0)
        if "visivel" in a:
            valid &= np.asarray(a["visivel"],bool)
        ok = np.isin(a["estado"],GOOD)
        if a["tipo"]=="objeto" and "centro" in a:
            ok &= np.isin(frames, [int(b[0]) for b in a.get("caixas", [])])
        rows = []
        for s in np.unique(shot[frames]):
            row=dict(tomada=int(s),estado="indefinido",motivo="poucos quadros medidos")
            rows.append(row)
            own=anchor(result,a,s,C,R,f,c,limit) if a["tipo"]=="superficie" else None
            k=np.flatnonzero(ok & (shot[frames]==s) & valid.any(1))
            g=frames[k]
            if len(k)>=12:
                walk=np.ptp(C[g],axis=0)
                if np.linalg.norm(walk)<np.radians(.5)*np.median(P[k,:,2][valid[k]]):
                    row["motivo"]="a câmera andou pouco para medir"
                else:
                    uv=P[k,:,:2]/np.maximum(P[k,:,2:],1e-9)*result["focal_px"]+c
                    ray=np.einsum("tij,tkj->tki",R[g],np.concatenate([(uv-c)/f[g,None,None],np.ones((*uv.shape[:2],1))],-1))
                    # Alternar observações válidas também funciona com detecções espaçadas.
                    train=np.arange(len(k))%2==0
                    pts,ids=[],[]
                    for j in range(P.shape[1]):
                        seen=valid[k,j]
                        if (seen & train).sum()<5 or (seen & ~train).sum()<4:
                            continue
                        h=_meet(C[g][train & seen],ray[train & seen,j])
                        if h is not None and h[1]>=.5:
                            pts.append(h[0]);ids.append(j)
                    if len(ids)>=max(1,int(np.ceil(.6*P.shape[1]))) and (a["tipo"]!="superficie" or len(ids)==4):
                        X=np.array(pts)
                        if a["tipo"]=="superficie":
                            m=X.mean(0)
                            _,width,axes=np.linalg.svd(X-m)
                            N=axes[2]
                            X-=((X-m)@N)[:,None]*N
                        err=np.linalg.norm(_project(X,C[g],R[g],f[g],c)-uv[:,ids],axis=-1)
                        mask=valid[k][:,ids] & ~train[:,None]
                        e=np.where(np.isfinite(err),err,np.inf)[mask]
                        med,p90=np.quantile(e,[.5,.9],method="higher")
                        row.pop("motivo")
                        row.update(quadros_teste=int(mask.any(1).sum()),teste_px=round(float(med),3) if np.isfinite(med) else None,
                                   teste_p90_px=round(float(p90),3) if np.isfinite(p90) else None)
                        if a["tipo"]=="superficie" and width[1]<1e-6:
                            row["motivo"]="plano degenerado"
                        elif med>limit or p90>2.5*limit:
                            row["estado"]="movel"
                            if not np.isfinite(med):
                                row["motivo"]="a posição fixa ficaria atrás da câmera"
                        elif a["tipo"]=="superficie" and not support(result,row,X,g[0],C,R,f,c):
                            row["motivo"]="profundidade incompatível com o cenário"
                        else:
                            row.update(estado="fixo",vertices=X)
                            if len(ids)!=P.shape[1]:
                                row["indices"]=ids
                    else:
                        row["motivo"]="paralaxe ou cobertura insuficiente"
            if own and own["estado"]!="movel":
                row.clear();row.update(own)
            elif row["estado"]=="movel" and a["tipo"]=="superficie" and "obs" in a and not steady(result,g,limit):
                row.update(estado="indefinido",motivo="a câmera não ficou firme o bastante para saber se a área se move")
            elif own and row["estado"]!="fixo":
                row.update({k:v for k,v in own.items() if k!="estado"})
            mode=(overrides or {}).get(name,"auto")
            if (mode == "auto" and row["estado"] == "movel" and a["tipo"] == "objeto"
                    and a.get("forma_rigida") != "esfera"
                    and not start and "pontos_vivos" not in a and object_tracks):
                ref = fixed_texture(object_tracks.get(name), g, C, R, f, c, limit)
                if ref is not None and valid[k[ref]].all():
                    t = g[ref]
                    X = P[k[ref]] * [1, 1, f[t]/result["focal_px"]]
                    row.update(estado="fixo", vertices=X@R[t].T+C[t], referencia=int(t),
                               textura_fixa=True, motivo="textura acompanha o cenário")
            if mode=="auto" and a.get("nome") in {"arm","foot","hand","left hand","right hand","leg"}:
                row.pop("vertices",None)
                row["estado"]="movel"
                row["motivo"]="parte articulada"
            phases=a.get("fases_movimento")
            if mode=="auto" and phases and len(phases)==len(frames):
                local=np.asarray(phases)[shot[frames]==s]
                from areas_interaction import mixed
                if mixed({"fases":local}):
                    row.pop("vertices",None)
                    row.update(estado="movel",motivo="movimento relativo em parte da tomada")
            if mode not in ("auto","fixo","movel"):
                raise ValueError("Modo inválido: "+mode)
            if mode!="auto":
                row.update(automatico=row["estado"],forcado=True)
                if mode=="movel":
                    row.pop("vertices",None);row["estado"]="movel"
                elif "vertices" not in row:
                    ref=np.flatnonzero((shot[frames]==s)&valid.any(1)&(np.asarray(a["estado"])!="ausente"))
                    if len(ref):
                        i=ref[0];t=frames[i]
                        X=P[i,valid[i]]*[1,1,f[t]/result["focal_px"]]
                        if a["tipo"]=="superficie":
                            if len(X)!=4:
                                continue
                            N=np.linalg.svd(X-X.mean(0))[2][2]
                            X-=((X-X.mean(0))@N)[:,None]*N
                            support(result,row,X@R[t].T+C[t],t,C,R,f,c)
                            X/=max(row.get("razao_profundidade",1.),1e-9)
                        if len(X)!=P.shape[1]:
                            row["indices"]=np.flatnonzero(valid[i]).tolist()
                        row.update(estado="fixo",vertices=X@R[t].T+C[t],referencia=int(t))
        a["fixo"]=rows
    return result


def anchor_camera(result, background):
    """Correção lateral pequena. Só aceita ganho fora das marcas em observações
    excluídas do solve_travel. A primeira câmera de cada tomada continua na origem."""
    from areas_sensor import FUNDO
    w=result["mundo"]
    camera=result["areas"].get("Camera",{})
    if "X" not in camera or "teste_px" not in camera or "t" not in camera:
        return False
    C,R,f,shots=(np.asarray(w[key]) for key in ("origem_camera","rotacao_camera","focal_px","tomada"))
    c=np.asarray(result["tamanho"])/2
    keep=background["cls"]==FUNDO
    O=background["tracks"][keep]
    hold=np.random.default_rng(0).random(background["tracks"].shape[:2])[keep]<.12
    X=np.asarray(camera["X"])
    if len(X)!=len(O):
        return False
    reports=[]
    for s in np.unique(shots):
        frames=np.flatnonzero(shots==s)
        delta=np.zeros_like(C,dtype=float)
        count=np.zeros(len(C))
        outside=np.ones(len(X),bool)
        used=[]
        for name,a in result["areas"].items():
            if a["tipo"]!="superficie":
                continue
            row=next((r for r in a.get("fixo",[]) if r["tomada"]==s and r["estado"]=="fixo" and r.get("automatico","fixo")=="fixo"),None)
            if not row:
                continue
            V=np.asarray(row["vertices"])
            P=_local(a)
            i=frames-int(a.get("inicio",0))
            k=(i>=0)&(i<len(P))
            t=frames[k];i=i[k]
            seen=np.isin(np.asarray(a["estado"])[i],GOOD)
            t=t[seen];p=P[i[seen]]
            if not len(t):
                continue
            uv=p[:,:,:2]/p[:,:,2:]*result["focal_px"]+c
            pred=_project(V,C[t],R[t],f[t],c)
            z=np.einsum("ti,ti->t",V.mean(0)-C[t],R[t,:,2])
            offset=np.median(pred-uv,axis=1)
            ok=np.isfinite(offset).all(1)&(np.linalg.norm(offset,axis=1)<5)&(z>0)
            delta[t[ok]]+=np.einsum("tij,tj->ti",R[t[ok],:,:2],offset[ok]*z[ok,None]/f[t[ok],None])
            count[t[ok]]+=1
            outside &= ~(((O[:,t]>=uv.min(1)-12)&(O[:,t]<=uv.max(1)+12)).all(2).any(1))
            used.append(name)
        if not used:
            continue
        delta*=.2/np.maximum(count,1)[:,None]
        delta[frames[0]]=0
        j,t=np.where(hold & outside[:,None] & (count>0)[None] & np.isfinite(O).all(2) & np.isfinite(X).all(1)[:,None])
        report=dict(tomada=int(s),apoios=used,reserva_externa=len(t),aplicado=False)
        reports.append(report)
        if len(t)<40:
            continue
        def error(cam):
            p=np.einsum("tji,tj->ti",R[t],X[j]-cam[t])
            return np.linalg.norm(p[:,:2]/np.maximum(p[:,2:],1e-9)*f[t,None]+c-O[j,t],axis=1)
        e0,e1=error(C),error(C+delta)
        before,after=np.quantile(e0,[.5,.9]),np.quantile(e1,[.5,.9])
        report.update(antes_px=before,depois_candidato_px=after)
        if after[0]<before[0]-.001 and after[1]<=before[1] and np.mean(np.log1p(e1**2))<np.mean(np.log1p(e0**2)):
            C[frames]+=delta[frames]
            camera["t"][frames]=-np.einsum("tji,tj->ti",R[frames],C[frames])
            report["aplicado"]=True
    camera["apoio_planos"]=reports
    return any(r["aplicado"] for r in reports)


def apply_fixed(result):
    """Materializa a pose fixa no mundo e preserva as medidas locais originais."""
    w=result["mundo"]
    shots=np.asarray(w["tomada"])
    for name,a in result["areas"].items():
        world=a.get("mundo",{})
        for row in a.get("fixo",[]):
            if row["estado"]!="fixo":
                continue
            V=np.asarray(row["vertices"])
            s=row["tomada"]
            i=np.flatnonzero(shots[int(a.get("inicio",0)):][:len(a["estado"])]==s)
            if "movel_desde" in row:
                i=i[i+int(a.get("inicio",0))<row["movel_desde"]]
            if not len(i):
                continue
            if row.get("ancorado") and np.ptp(np.asarray(w["focal_px"])[i])<1e-6*result["focal_px"] and abs(w["focal_px"][i[0]]/result["focal_px"]-1)<1e-6:
                # As medidas locais passam a descrever a mesma área parada, vista por cada câmera.
                C,Q=np.asarray(w["origem_camera"],float)[i],np.asarray(w["rotacao_camera"],float)[i]
                a["vertices"]=V-V.mean(0)
                a["R"],a["t"]=np.array(a["R"],float),np.array(a["t"],float)
                a["R"][i]=Q.transpose(0,2,1)
                a["t"][i]=np.einsum("tji,tj->ti",Q,V.mean(0)-C)
            if "base" in world and len(V)>=3:
                local=np.asarray(a.get("vertices",a.get("pontos")),float)
                local=local[row.get("indices",slice(None))]
                B=(np.linalg.pinv(local-local.mean(0),rcond=1e-6)@(V-V.mean(0))).T
                if a["tipo"]=="superficie":
                    u=np.cross(local[1]-local[0],local[3]-local[0])
                    v=np.cross(V[1]-V[0],V[3]-V[0])
                    B+=np.outer(v,u)/max(np.linalg.norm(v)*np.linalg.norm(u),1e-12)
                world["base"][i]=B
                world["origem"][i]=V.mean(0)-B@local.mean(0)
            elif "centro" in world:
                world["centro"][i]=V[0]
                if a.get("forma_rigida") == "esfera" and "origem" in world:
                    world["origem"][i]=V[0]
            elif "pontos3d" in world:
                world["pontos3d"][i]=V[0]
                if "normal" in world:
                    world["normal"][i]=world["normal"][i[0]]
            elif "pontos_vivos" in world:
                ids=row.get("indices",np.arange(len(V)))
                world["pontos_vivos"][np.ix_(i,ids)]=V
            for plane in w.get("planos_origem",[]):
                if plane["area"]==name and plane["tomada"]==s:
                    plane["vertices"]=V


def calibrate(result, depth):
    """Escala dos mapas pelos pontos de fundo. Ajuste por entidade só se
    os quadros-chave reservados confirmarem a melhora da distância estimada."""
    if depth is None or "Cenario" not in result["areas"]:
        return
    w=result["mundo"]
    C,R,f,shots=(np.asarray(w[key]) for key in ("origem_camera","rotacao_camera","focal_px","tomada"))
    c=np.asarray(result["tamanho"])/2
    for s in np.unique(shots):
        X=scene_points(result,s)
        refs=[]
        for j,t in enumerate(depth.f):
            if shots[t]!=s:
                continue
            q=(X-C[t])@R[t]
            q=q[q[:,2]>0]
            uv=q[:,:2]/q[:,2:]*f[t]+c
            ok=((uv>=1)&(uv<2*c-1)).all(1)
            if ok.sum()<20:
                continue
            z=depth.raw(j,uv[ok])
            valid=(z>0)&np.isfinite(z)
            if valid.sum()>=20:
                refs.append((j,t,np.median(q[ok,2][valid]/z[valid])))
        if len(refs)<4:
            continue
        for name,a in result["areas"].items():
            if a["tipo"] not in ("corpo","rosto","mao","objeto") or any(r["tomada"]==s and r["estado"]=="fixo" and "movel_desde" not in r for r in a.get("fixo",[])):
                continue
            world=a["mundo"]
            start=int(a.get("inicio",0))
            key=next((k for k in ("pontos3d","pontos_vivos","centro","origem") if k in world),None)
            if key is None:
                continue
            change=next((r["movel_desde"] for r in a.get("fixo",[]) if r["tomada"]==s and "movel_desde" in r),0)
            ratios=[]
            for j,t,scale in refs:
                i=t-start
                if t<change or not 0<=i<len(a["estado"]) or a["estado"][i]=="ausente":
                    continue
                if key=="centro" and not any(int(box[0])==t for box in a.get("caixas",[])):
                    continue
                P=np.asarray(world[key][i]).reshape(-1,3)
                if "visivel" in a:
                    P=P[np.asarray(a["visivel"][i],bool)]
                q=(P-C[t])@R[t]
                q=q[q[:,2]>0]
                uv=q[:,:2]/q[:,2:]*f[t]+c
                ok=((uv>=1)&(uv<2*c-1)).all(1)
                if not ok.any():
                    continue
                z=depth.raw(j,uv[ok])*scale
                v=z/q[ok,2]
                v=v[np.isfinite(v)&(v>.25)&(v<4)]
                if len(v):
                    ratios.append((t,np.median(v)))
            if len(ratios)<4:
                continue
            times,values=np.array(ratios).T
            fit=np.arange(len(times))%2==0
            test=~fit
            factor=np.median(values[fit])
            before=np.abs(np.log(values[test]))
            after=np.abs(np.log(values[test]/factor))
            accept=np.median(after)+.005<np.median(before) and np.max(after)<=np.max(before)
            a.setdefault("ajuste_cenario",[]).append(dict(tomada=int(s),fator=float(factor),aplicado=bool(accept),
                reservas=int(test.sum()),erro_log_antes=float(np.median(before)),erro_log_depois=float(np.median(after))))
            if not accept:
                continue
            ix=np.flatnonzero(shots[start:start+len(a["estado"])]==s)
            ix=ix[ix+start>=change]
            center=C[ix+start]
            if world[key].ndim==3:
                center=center[:,None]
            world[key][ix]=center+(world[key][ix]-center)*factor
            if "base" in world:
                world["base"][ix]*=factor


def refine_feet(result):
    """Reduz oscilação de profundidade em apoio provável. Calcula com os
    calcanhares e só aceita se a deriva das pontas dos pés também cair."""
    w=result["mundo"]
    for ground in w.get("alinhamento",[]):
        if ground["estado"]!="automatico":
            continue
        A=np.asarray(ground["rotacao"])
        origin=np.asarray(ground["origem"])
        for a in result["areas"].values():
            if a["tipo"]!="corpo":
                continue
            P=a["mundo"]["pontos3d"]
            time=int(a.get("inicio",0))+np.arange(len(P))
            C=np.asarray(w["origem_camera"])[time]
            local=(P-origin)@A.T
            height=np.abs(local[:,29:31,1].mean(1)-local[:,0,1])
            valid=(np.asarray(w["tomada"])[time]==ground["tomada"]) & (np.asarray(a["estado"])=="medida")
            valid &= np.asarray(a["visivel"],bool)[:,29:33].all(1)
            valid &= (np.abs(local[:,29:31,1])<.06*height[:,None]).all(1)
            ids=np.flatnonzero(valid)
            for ix in np.split(ids,np.flatnonzero(np.diff(ids)>1)+1):
                if len(ix)<12:
                    continue
                h=height[ix].mean()
                heels=P[ix,29:31]
                if np.max(np.linalg.norm(np.diff(heels,axis=0),axis=2))>.06*h:
                    continue
                center=heels.mean(1)
                ray=center-C[ix]
                from scipy.ndimage import gaussian_filter1d
                delta=gaussian_filter1d(center,2,axis=0)-center
                scale=1+np.sum(delta*ray,axis=1)/np.maximum(np.sum(ray*ray,axis=1),1e-12)
                if np.max(abs(scale-1))>.02:
                    continue
                alt=C[ix,None]+(P[ix]-C[ix,None])*scale[:,None,None]
                def score(points):
                    toes=(points[:,31:33]-origin)@A.T
                    step=np.linalg.norm(np.diff(toes[:,:,[0,2]],axis=0),axis=2)
                    return np.array([np.median(step),np.quantile(step,.9),np.abs(toes[:,:,1]).mean()])/h
                old,new=score(P[ix]),score(alt)
                accept=bool(new[0]<old[0]*.99 and (new<=old).all())
                a.setdefault("apoio_pes",[]).append(dict(quadros=time[ix[[0,-1]]],aplicado=accept,
                    antes=old,candidato=new,unidade="fração da altura corporal: passo mediano, P90, altura média absoluta"))
                if accept:
                    P[ix]=alt
                    factors=a.setdefault("fator_apoio",np.ones(len(P)))
                    factors[ix]=scale


def scene_model(row, camera, lens):
    """Fit a single world solid to sparse silhouettes. Validate on unused views."""
    import cv2
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    from areas_profiles import laptop
    from areas_card import SHAPES

    name = row["nome"]
    if (name != "laptop" and name not in SHAPES) or not camera or "t" not in camera or len(lens.cuts):
        return None
    size = np.asarray(row["medidas"], float)
    ids = np.flatnonzero(row["tem"] & (size[:, 0] > 0))
    if len(ids) < 24:
        return None
    Q = np.asarray(camera["R"], float)
    R = Q.transpose(0, 2, 1)
    C = -(R @ np.asarray(camera["t"])[..., None])[..., 0]
    f = lens.f * np.asarray(camera.get("zoom", np.ones(len(Q))))
    c = np.asarray(lens.c)
    boxes = size[:, 3:7]
    if "m" not in row or "escala" not in row or not np.isfinite(C).all() or not np.isfinite(f).all() or (f <= 0).any():
        return None
    # Reserve alternate detections, including views at both ends of the shot.
    pool = ids[::2]
    whole = pool[((boxes[pool, :2] > 5) & (boxes[pool, 2:] < 2 * c - 5)).all(1)]
    if len(whole) < 6:
        return None

    def sample(ix, n):
        return ix[np.linspace(0, len(ix) - 1, min(n, len(ix))).astype(int)]

    train = np.union1d(sample(ids[::2], 24), sample(whole, 10))
    angles = np.arange(24) * np.pi / 12
    dirs = np.array([np.cos(angles), np.sin(angles)])
    edges = []
    valid = []
    used = []
    for i in train:
        contours = cv2.findContours(row["m"][i].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        if not contours:
            continue
        hull = cv2.convexHull(np.vstack(contours))[:, 0].astype(float) / row["escala"]
        support = hull[np.argmax(hull @ dirs, axis=0)]
        edges.append((support * dirs.T).sum(1))
        valid.append(((support > 5) & (support < 2 * c - 5)).all(1))
        used.append(i)
    if len(used) < 8:
        return None
    t = np.asarray(used)
    edges = np.asarray(edges)
    valid = np.asarray(valid)
    rays = np.c_[(size[whole, 1:3] - c) / f[whole, None], np.ones(len(whole))]
    meet = _meet(C[whole], (R[whole] @ rays[..., None])[..., 0])
    if meet is None or meet[1] < 1 or not np.isfinite(meet[0]).all():
        return None
    center = meet[0]
    i = whole[len(whole) // 2]
    span = np.linalg.norm(boxes[:, 2:] - boxes[:, :2], axis=1)
    scale = np.median(span[whole] * np.linalg.norm(center - C[whole], axis=1) / f[whole]) * 0.8
    if not np.isfinite(scale) or scale <= 0 or (span[t] <= 0).any():
        return None
    if name == "laptop":
        _, v, faces = laptop()
    else:
        a = SHAPES[name][0]
        v = np.array([[x * a, y, z] for z in (-0.025, 0.025) for x, y in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5))])
        faces = [[3, 2, 1, 0], [4, 5, 6, 7]] + [[j, (j + 1) % 4, 4 + (j + 1) % 4, 4 + j] for j in range(4)]
    v = v - v.mean(0)

    def model(x):
        return (v @ Rotation.from_rotvec(x[3:6]).as_matrix().T) * np.exp(x[6]) + x[:3]

    def residual(x):
        local = (model(x)[None] - C[t, None]) @ R[t]
        uv = local[:, :, :2] * f[t, None, None] / np.maximum(local[:, :, 2:], 1e-5) + c
        delta = ((uv @ dirs).max(1) - edges) / span[t, None]
        return np.where(valid, delta, np.minimum(delta, 0)).ravel()

    candidates = []
    best = None
    for angle, tilt in [(a, b) for a in (0, 90, 180, 270) for b in (-65, 25, 115, 205)] if name == "laptop" else [(a, b) for a in (0, 90) for b in (-60, 0, 60)]:
        r = Rotation.from_matrix(R[i]) * Rotation.from_euler("zx", [angle, tilt], degrees=True)
        x = np.r_[center, r.as_rotvec(), np.log(scale)]
        fit = least_squares(residual, x, bounds=([-np.inf] * 6 + [x[6] - 2], [np.inf] * 6 + [x[6] + 2]), loss="soft_l1", f_scale=0.04, max_nfev=45)
        candidates.append(fit)
        if best is None or fit.cost < best.cost:
            best = fit
    V = model(best.x)
    if name == "laptop":
        # A convex hull alone cannot distinguish the hinge from the outer rim.
        # Fit the two panels jointly on sparse views, with one opening angle.
        from scipy.optimize import minimize
        from areas_perspective import overlap as mask_overlap

        pick = sample(t, 6)
        masks = [cv2.resize(row["m"][j].astype(np.uint8), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_NEAREST) for j in pick]

        def hinged(z):
            vertices = v.copy() + laptop_center
            vertices[:8] = vertices[:8] @ Rotation.from_euler("x", z[7]).as_matrix().T
            return (vertices - laptop_center) @ Rotation.from_rotvec(z[3:6]).as_matrix().T * np.exp(z[6]) + z[:3]

        laptop_center = laptop()[1].mean(0)

        def cost(z):
            image = _project(hinged(z), C[pick], R[pick], f[pick], c) * row["escala"] * 0.5
            if not np.isfinite(image).all():
                return 2.0
            return 1 - np.mean([mask_overlap(m, u, faces) for m, u in zip(masks, image)])

        # A hull can look identical with the hinge on the side. Compare both
        # filled panels before discarding any plausible orientation.
        best = min(candidates, key=lambda candidate: (cost(np.r_[candidate.x, 0.0]), candidate.cost))
        V = model(best.x)
        initial = np.r_[best.x, 0.0]
        radius = np.r_[np.repeat(np.exp(best.x[6]) * 0.12, 3), 0.35, 0.35, 0.35, 0.18, 0.4]
        improved = minimize(cost, initial, method="Powell", bounds=list(zip(initial - radius, initial + radius)), options=dict(maxfev=240, xtol=0.002))
        if improved.fun < cost(initial):
            V = hinged(improved.x)
    local = (V[None] - C[:, None]) @ R
    if (local[ids, :, 2] <= 0).any():
        return None
    uv = local[:, :, :2] * f[:, None, None] / np.maximum(local[:, :, 2:], 1e-5) + c
    lo = np.maximum(uv.min(1), 0)
    hi = np.minimum(uv.max(1), 2 * c)
    inter = np.maximum(0, np.minimum(hi, boxes[:, 2:]) - np.maximum(lo, boxes[:, :2])).prod(1)
    union = np.maximum(hi - lo, 0).prod(1) + (boxes[:, 2:] - boxes[:, :2]).prod(1) - inter
    overlap = inter / np.maximum(union, 1)
    return V, faces, overlap, ids, t


def static_target(raw, row, camera, lens):
    """A rigid scene anchor is an estimate, never an independent pose observation."""
    if not camera or raw["nome"] not in ("laptop", "cell phone", "phone", "smartphone", "tablet", "tv", "screen", "monitor", "picture frame"):
        return None
    if "trilhas" not in raw or "R" not in camera or "t" not in camera or len(lens.cuts):
        return None
    tracks = np.asarray(raw["trilhas"], float)
    seen = np.isfinite(tracks).all(2)
    keep = seen.sum(1) >= 12
    if keep.sum() < 6:
        return None
    tracks, seen = tracks[keep], seen[keep]
    Q = np.asarray(camera["R"], float)
    R = Q.transpose(0, 2, 1)
    C = -(R @ np.asarray(camera["t"])[..., None])[..., 0]
    f = lens.f * np.asarray(camera.get("zoom", np.ones(len(Q))))
    if not np.isfinite(C).all() or not np.isfinite(f).all() or (f <= 0).any():
        return None
    train = seen & (np.cumsum(seen, 1) % 2 == 1)
    X, _ = _triangulate(C, R, f, lens.c, tracks, train)
    errors = _misfit(X, C, R, f, lens.c, tracks)
    limit = max(2.0, 0.012 * max(lens.c))
    if not np.median(errors[seen & ~train]) <= limit:
        return None
    # Reject sustained independent motion, including pickup near the end.
    bad = (seen.sum(0) >= 5) & ((errors > limit * 3).sum(0) > 0.7 * seen.sum(0))
    if np.convolve(bad.astype(int), np.ones(4), "valid").max() >= 4:
        return None
    model = scene_model(raw, camera, lens)
    if model is None:
        return None
    V, faces, overlap, ids, t = model
    test = ids[1::2]
    if not np.isfinite(overlap[test]).all() or np.median(overlap[test]) < 0.70 or np.min(overlap[test]) < 0.30:
        return None
    from areas_perspective import overlap as mask_overlap

    check = test[np.linspace(0, len(test) - 1, min(12, len(test))).astype(int)]
    image = _project(V, C[check], R[check], f[check], lens.c) * raw["escala"]
    if not np.isfinite(image).all() or np.max(np.abs(image)) > 1e7:
        return None
    match = [mask_overlap(raw["m"][j].astype(np.uint8), u, faces) for j, u in zip(check, image)]
    if np.median(match) < 0.70 or min(match) < 0.40:
        return None
    origin = V.mean(0)
    local = V - origin
    center = (Q @ (origin - C)[..., None])[..., 0]
    visible = np.flatnonzero(row["tem"])
    states = np.where(((V[None] - C[:, None]) @ R)[:, :, 2].min(1) > 0, "estimada", "ausente").tolist()
    return dict(
        tipo="objeto",
        nome=row["nome"],
        movimento="rigido",
        pontos=local,
        caixas=np.c_[visible, row["medidas"][visible, 3:]],
        recorte=row["recorte"],
        conferencia=row["conferencia"],
        estado=states,
        erro_px=[None] * len(Q),
        centro=center.copy(),
        R=Q.copy(),
        t=center,
        modelo_cenario=dict(referencia=int(t[0]), amostras=len(t), verificados=len(test)),
        geometria=dict(vertices=local, faces=faces, metodo="modelo_cenario", estimada=True, fixos=[dict(tomada=0, vertices=V, quadros_fora=[])]),
    )


def local_anchors(raw, camera, lens):
    """Keep independently verified world solids when a full shot fails."""
    from types import SimpleNamespace
    if raw.get("nome") not in ("laptop", "cell phone", "phone", "smartphone", "tablet", "tv", "screen", "monitor", "picture frame"):
        return []
    if not camera or not all(k in camera for k in ("R","t")) or not all(k in raw for k in ("trilhas","tem","m","medidas","escala")):
        return []
    n = len(camera["R"])
    if n < 24 or len(raw["tem"]) != n:
        return []
    focal = SimpleNamespace(c=lens.c, f=lens.f, cuts=[])
    result = []
    cuts = sorted({0,n,*(int(i) for i in lens.cuts if 0 < i < n)})
    for begin, end in zip(cuts,cuts[1:]):
        # Overlap rejected windows, never replace a model already accepted.
        start = begin
        while start + 24 <= end:
            stop = end if end - start <= 55 else start + 50
            sl = slice(start,stop)
            start += 10
            if np.count_nonzero(raw["tem"][sl]) < 24:
                continue
            sub = dict(raw,trilhas=np.asarray(raw["trilhas"])[:,sl],
                       **{k:raw[k][sl] for k in ("tem","medidas","m")})
            cam = {k:np.asarray(camera[k])[sl] for k in ("R","t","zoom") if k in camera}
            try:
                fixed = static_target(sub,sub,cam,focal)
            except (ValueError,np.linalg.LinAlgError,FloatingPointError):
                continue
            if not fixed or "ausente" in fixed["estado"]:
                continue
            guide = fixed["geometria"]
            result.append(dict(inicio=sl.start,fim=stop,vertices=guide["fixos"][0]["vertices"],
                               faces=guide["faces"],estimada=True))
            start = stop
    return select_anchors(result, raw, camera, lens)


def select_anchors(candidates, raw, camera, lens):
    """Choose one rigid mesh per shot. Never extrapolate through contrary evidence."""
    from areas_perspective import overlap

    if not candidates:
        return []
    Q = np.asarray(camera["R"], float)
    R = Q.transpose(0, 2, 1)
    C = -(R @ np.asarray(camera["t"])[..., None])[..., 0]
    f = lens.f * np.asarray(camera.get("zoom", np.ones(len(Q))))
    cuts = sorted({0, len(Q), *(int(i) for i in lens.cuts if 0 < i < len(Q))})
    result = []
    for begin, end in zip(cuts, cuts[1:]):
        pool = [a for a in candidates if begin <= a["inicio"] < a["fim"] <= end]
        if not pool:
            continue
        if raw["nome"] == "laptop" and len(pool) > 1:
            # A folded or inverted lid can score well on silhouette alone.
            views = np.array([a["vertices"] for a in pool])
            axes = views[:, [0, 11]] - views[:, [3]]
            axes /= np.maximum(1e-9, np.linalg.norm(axes, axis=2, keepdims=True))
            agree = (np.einsum("ikd,jkd->ijk", axes, axes) >= .65).all(2)
            votes = agree.sum(1)
            if votes.max() < 2 or not agree[votes == votes.max()][:, votes == votes.max()].all():
                continue
            pool = [a for a, v in zip(pool, votes) if v == votes.max()]
        ix = np.arange(begin, end)
        seen = np.asarray(raw["tem"][begin:end], bool)
        best = 0
        selected = []
        for a in pool:
            image = _project(np.asarray(a["vertices"]), C[ix], R[ix], f[ix], lens.c) * raw["escala"]
            valid = np.isfinite(image).all((1, 2)) & (np.abs(image) < 1e7).all((1, 2))
            scores = np.zeros(len(ix))
            for j in np.flatnonzero(valid & seen):
                scores[j] = overlap(raw["m"][ix[j]].astype(np.uint8, copy=False), image[j], a["faces"])
            # Extend only over connected visible support. Bridge short dropouts
            # between matching views, never a measured displacement or a cut.
            ok = scores >= .60
            hits = np.flatnonzero(ok)
            for l, r in zip(hits, hits[1:]):
                if 1 < r-l <= 9 and valid[l:r].all() and not seen[l+1:r].any():
                    ok[l:r] = True
            runs = []
            for l, r in np.diff(np.r_[False, ok, False].astype(int)).nonzero()[0].reshape(-1, 2):
                if r-l < 8 or begin+r <= a["inicio"] or begin+l >= a["fim"]:
                    continue
                if np.count_nonzero(scores[l:r] >= .70) < 5:
                    continue
                runs.append(dict(a, inicio=int(begin+l), fim=int(begin+r)))
            weight = sum(scores[x["inicio"]-begin:x["fim"]-begin].sum() for x in runs)
            if weight > best:
                best, selected = weight, runs
        if selected and "trilhas" in raw:
            _continue_static(selected, raw, C, R, f, lens.c, begin, end)
        result.extend(selected)
    return result


def _continue_static(runs, raw, C, R, f, c, begin, end):
    """Accept partial views only with matching independent feature motion."""
    from areas_perspective import overlap
    tracks = np.asarray(raw["trilhas"])
    points = _project(np.asarray(runs[0]["vertices"]), C, R, f, c)
    scale = raw["escala"]
    for run, step, key in [(runs[0], -1, "inicio"), (runs[-1], 1, "fim")]:
        i = run[key] - int(step > 0)
        while begin <= i+step < end:
            j = i+step
            if not raw["tem"][j] or not np.isfinite(points[j]).all() or np.max(np.abs(points[j])) > 1e7:
                break
            flow = tracks[:,j] - tracks[:,i]
            valid = np.isfinite(flow).all(1)
            if valid.sum() < 8:
                break
            target = tracks[valid,i]
            nearest = np.linalg.norm(target[:,None]-points[i],axis=2).argmin(1)
            delta = points[j,nearest]-points[i,nearest]
            tolerance = max(3., .009*max(c))
            if np.median(np.linalg.norm(delta-flow[valid],axis=1)) > tolerance:
                break
            if overlap(raw["m"][j].astype(np.uint8,copy=False), points[j]*scale, run["faces"]) < .50:
                break
            run[key] += step
            i = j
        # A small local camera residual may remain during a rapid pan.
        # Keep the world mesh intact. Store a view-only rigid estimate separately.
        import cv2
        uv = points[i]
        for _ in range(24):
            j = i + step
            if not begin <= j < end or not raw["tem"][j] or not np.isfinite(points[j]).all():
                break
            a, b = tracks[:,i], tracks[:,j]
            good = np.isfinite(a).all(1) & np.isfinite(b).all(1)
            if good.sum() < 10:
                break
            M, support = cv2.estimateAffinePartial2D(a[good], b[good], ransacReprojThreshold=max(3., .004*max(c)))
            if M is None or support.mean() < .65 or not .85 < np.linalg.norm(M[0,:2]) < 1.18:
                break
            target = uv @ M[:,:2].T + M[:,2]
            if np.linalg.norm(target.mean(0)-points[j].mean(0)) > .16*max(c):
                break
            local = (np.asarray(run["vertices"])-C[j]) @ R[j]
            center = local.mean(0)
            fit, _ = cv2.estimateAffinePartial2D(points[j], target, method=cv2.LMEDS)
            if fit is None or not .86 < np.linalg.norm(fit[0,:2]) < 1.16:
                break
            ratio = np.linalg.norm(fit[0,:2])
            if fit[0,0]/ratio < .97:
                break
            offset = local-center
            offset[:,:2] = offset[:,:2] @ (fit[:,:2]/ratio).T
            z = center[2]/ratio
            offset += np.r_[(fit[:,:2] @ (center[:2]*f[j]/center[2]+c)+fit[:,2]-c)*z/f[j],z]
            if np.min(offset[:,2]) <= 1e-5:
                break
            candidate = offset[:,:2]*f[j]/offset[:,2:] + c
            if not np.isfinite(candidate).all() or np.max(np.abs(candidate)) > 1e7:
                break
            mask = raw["m"][j].astype(np.uint8,copy=False)
            if overlap(mask,candidate*scale,run["faces"]) < .50:
                break
            run.setdefault("vista_estimada",{})[str(j)] = offset @ R[j].T + C[j]
            run[key] += step
            uv, i = candidate, j
        _edge_support(run, raw, C, R, f, c, begin, end, step, key)


def _edge_support(run, raw, C, R, f, c, begin, end, step, key):
    """Follow the visible silhouette without treating a clipped side as a dimension."""
    import cv2
    from areas_perspective import overlap
    i = run[key] - int(step > 0)
    vertices = np.asarray(run["vertices"])
    prev = np.asarray(run.get("vista_estimada", {}).get(str(i), vertices))
    shift = ((prev - vertices) @ R[i]).mean(0)
    missing = 0
    for _ in range(60):
        j = i + step
        if not begin <= j < end:
            break
        local = (vertices - C[j]) @ R[j]
        if not np.isfinite(local).all() or local[:,2].min() <= 1e-5:
            break
        h,w = raw["m"][j].shape
        s = min(1., 192/max(h,w))
        mask = cv2.resize(raw["m"][j].astype(np.uint8), None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
        scale = raw["escala"]*s
        z = np.median(local[:,2])
        unit = z/(f[j]*scale)
        def project(delta):
            return ((local[:,:2]+delta[:2])*f[j]/(local[:,2:]+delta[2]) + c)*scale
        uv = project(shift)
        if not np.isfinite(uv).all() or np.abs(uv).max()>1e6:
            break
        if not raw["tem"][j]:
            lo, hi = uv.min(0), uv.max(0)
            size = np.array(mask.shape[::-1])
            visible = np.maximum(0, np.minimum(hi,size)-np.maximum(lo,0))
            if missing >= 8 or visible.prod() > .12*np.maximum(hi-lo,1).prod():
                break
            missing += 1
        else:
            missing = 0
            if cv2.countNonZero(mask)<12:
                break
            best = (-1.,shift)
            for radius in (3.,1.):
                center = best[1]
                for x in (-radius,0.,radius):
                    for y in (-radius,0.,radius):
                        for dz in (0., -.009*radius, .009*radius):
                            delta = center + np.array([x*unit,y*unit,dz*z])
                            if abs(delta[2])>.28*z or local[:,2].min()+delta[2]<=1e-5: continue
                            score = overlap(mask,project(delta),run["faces"]) - .009*np.linalg.norm(delta-shift)/unit
                            if score > best[0]:
                                best = score,delta
            if best[0] < .49 or np.linalg.norm(best[1][:2])/unit > .16*max(mask.shape):
                break
            shift = best[1]
        run.setdefault("vista_estimada",{})[str(j)] = vertices + shift @ R[j].T
        run[key] += step
        i = j


def ease_anchor_edges(data):
    """Ease view orientation at handoffs with identical indexed topology."""
    import cv2
    world = data.get("mundo", {})
    if "origem_camera" not in world:
        return
    C, R = (np.asarray(world[k]) for k in ("origem_camera","rotacao_camera"))
    for area in data["areas"].values():
        g = area.get("geometria") or {}
        for run in area.get("ancoras_locais", []):
            if g.get("faces") != run["faces"] or not all(k in g for k in ("vertices","R","t")):
                continue
            v = np.asarray(run["vertices"])
            if np.shape(g["vertices"]) != v.shape:
                continue
            views = run.setdefault("vista_estimada", {})
            for i, step in ((run["inicio"],1),(run["fim"]-1,-1)):
                if not 0 <= i-step < len(C) or i-step in (data.get("cortes") or []) or i in (data.get("cortes") or []):
                    continue
                idx = i-(area.get("inicio") or 0)
                if not 0 <= idx < min(len(g["R"]),len(g["t"])) or i in (g.get("sem_suporte") or []):
                    continue
                rot, t = np.asarray(g["R"][idx]), np.asarray(g["t"][idx])
                if rot.shape!=(3,3) or t.shape!=(3,):
                    continue
                target = np.asarray(g["vertices"]) @ rot.T + t
                source = (np.asarray(views.get(str(i),v))-C[i]) @ R[i]
                if not np.isfinite(target).all() or min(target[:,2])<=0:
                    continue
                x = source-source.mean(0)
                y = target-target.mean(0)
                if np.linalg.norm(y)<1e-8:
                    continue
                y *= np.linalg.norm(x)/np.linalg.norm(y)
                u,_,vt = np.linalg.svd(x.T @ y)
                matrix = u @ np.diag([1,1,np.linalg.det(u@vt)]) @ vt
                axis = cv2.Rodrigues(matrix)[0]
                offset = target.mean(0)*np.linalg.norm(x)/np.linalg.norm(target-target.mean(0))-source.mean(0)
                if np.linalg.norm(axis)>1.2 or np.linalg.norm(offset)>.5*source[:,2].mean():
                    continue
                n = min(10,(run["fim"]-run["inicio"])//2)
                for k in range(n):
                    j = i+k*step
                    q = (np.asarray(views.get(str(j),v))-C[j]) @ R[j]
                    weight = (1-k/n)**2*(1+2*k/n)
                    fit = (q-q.mean(0)) @ cv2.Rodrigues(axis*weight)[0]+q.mean(0)+weight*offset
                    if fit[:,2].min()>1e-5:
                        views[str(j)] = (fit @ R[j].T+C[j]).tolist()


def recover_entry(data, cache):
    """Back-project a supported rigid pose only into adjoining clipped masks."""
    from pathlib import Path
    world = data.get("mundo") or {}
    if not all(k in world for k in ("origem_camera","rotacao_camera","focal_px","centro_px","tomada")):
        return
    C,R,f,c,shots = [np.asarray(world[k],float) for k in
        ("origem_camera","rotacao_camera","focal_px","centro_px","tomada")]
    for a in data["areas"].values():
        g,q = a.get("geometria") or {},a.get("recorte")
        if not q or not a.get("ancoras_locais") or not g.get("sem_suporte") or a.get("inicio"):
            continue
        if not all(k in g for k in ("R","t","vertices","faces")):
            continue
        missing=set(g["sem_suporte"])
        i=next((j for j in range(len(C)) if j not in missing),0)
        if not i or i>=min(len(g["R"]),len(g["t"])) or any(b["inicio"]<=i for b in a["ancoras_locais"]):
            continue
        path=Path(cache)/Path(q["arquivo"]).name
        if not path.is_file(): continue
        w,h=q["lados"]
        with np.load(path,allow_pickle=False) as z:
            bits=z[q["parte"]]
        if len(bits)!=len(C): continue
        start=i
        masks={}
        while start>max(0,i-30) and shots[start-1]==shots[i]:
            mask=np.unpackbits(bits[start-1],count=w*h).reshape(h,w)
            if mask.sum()<24 or not (mask[:2].any() or mask[-2:].any() or mask[:,:2].any() or mask[:,-2:].any()):
                break
            start-=1
            masks[start]=mask
        if start==i: continue
        rot,t=np.asarray(g["R"][i],float),np.asarray(g["t"][i],float)
        if rot.shape!=(3,3) or t.shape!=(3,): continue
        factor=next((x["fator"] for x in a.get("ajuste_cenario",[]) if x.get("aplicado") and x["tomada"]==shots[i]),1.)
        v=(np.asarray(g["vertices"])@rot.T+t)*factor@R[i].T+C[i]
        run=dict(inicio=i,fim=i,vertices=v,faces=g["faces"],entrada_estimada=True)
        raw=dict(m=masks,tem=np.ones(len(C),bool),escala=w/data["tamanho"][0])
        _edge_support(run,raw,C,R,f,c,start,i,-1,"inicio")
        if run["inicio"]<i:
            run["vertices"]=v.tolist()
            run["vista_estimada"]={k:x.tolist() for k,x in run["vista_estimada"].items()}
            a["ancoras_locais"].insert(0,run)
def refine_anchor_views(data, cache):
    """Fit one bounded rigid correction across nearby views, without altering world vertices."""
    import cv2
    from pathlib import Path
    from areas_perspective import overlap

    radius = 5
    world = data.get("mundo") or {}
    keys = ("origem_camera", "rotacao_camera", "focal_px", "centro_px")
    if not all(k in world for k in keys):
        return
    C, R, f, c = [np.asarray(world[k], float) for k in keys]
    for a in data["areas"].values():
        q = a.get("recorte")
        runs = [b for b in a.get("ancoras_locais", []) if b["fim"] - b["inicio"] >= 12 and len(b["vertices"]) in (8, 16)]
        if not q or not runs:
            continue
        path = Path(cache) / Path(q["arquivo"]).name
        if not path.is_file():
            continue
        w, h = q["lados"]
        with np.load(path, allow_pickle=False) as z:
            bits = z[q["parte"]]
        if len(bits) != len(C):
            continue
        scale = min(1.0, 384 / max(w, h))
        factor = scale * w / data["tamanho"][0]
        for run in runs:
            start, end = run["inicio"], run["fim"]
            if not 0 <= start < end <= len(C) or any(start < cut < end for cut in data.get("cortes", [])):
                continue
            views = run.setdefault("vista_estimada", {})
            faces = run["faces"]
            samples = {}

            def pose(local, x):
                center = local[2:4].mean(0) if len(local) == 16 else local.mean(0)
                size = np.linalg.norm(np.ptp(local, axis=0))
                return (local - center) @ cv2.Rodrigues(x[:3])[0] + center + x[3:] * size

            from functools import lru_cache

            @lru_cache(maxsize=12)
            def mask_at(i):
                mask = np.unpackbits(bits[i], count=w * h).reshape(h, w)
                return cv2.resize(mask, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)

            def score(i, x):
                local, mask = samples[i][0], mask_at(i)
                v = pose(local, x)
                if v[:, 2].min() <= 1e-5:
                    return 0.0
                uv = (v[:, :2] * f[i] / v[:, 2:] + c) * factor
                if not np.isfinite(uv).all() or np.abs(uv).max() > 1e6:
                    return 0.0
                return overlap(mask, uv, faces)

            zero = np.zeros(6)
            base = {}
            for i in range(start, end):
                mask = mask_at(i)
                if cv2.countNonZero(mask) < 120:
                    continue
                v = np.asarray(views.get(str(i), run["vertices"]), float)
                samples[i] = ((v - C[i]) @ R[i],)
                base[i] = score(i, zero)
            keys_i = list(range(start, end, 5)) + [end - 1]
            fitted = []
            for i in sorted(set(keys_i)):
                ids = [j for j in range(max(start, i - radius), min(end, i + radius + 1)) if 0.64 <= base.get(j, 0)]
                x = zero.copy()
                if len(ids) >= 3 and base.get(i, 0) >= 0.64:
                    ids = ids[:: max(1, len(ids) // 4)]

                    def merit(z):
                        return sum(score(j, z) - base[j] for j in ids) / len(ids) - 0.008 * np.linalg.norm(z[:3]) - 0.12 * np.linalg.norm(z[3:])

                    best = 0.0
                    for step in (0.22, 0.14, 0.09, 0.05, 0.025, 0.0125):
                        for axis in (1, 0, 2, 5, 3, 4):
                            old = x.copy()
                            for sign in (-1, 1):
                                y = old.copy()
                                y[axis] += sign * step * (0.32 if axis >= 3 else 1)
                                if np.linalg.norm(y[:3]) > 0.40 or np.linalg.norm(y[3:]) > 0.13:
                                    continue
                                s = merit(y)
                                if s > best + 0.0005:
                                    best, x = s, y
                    if best < 0.012 or sum(score(j, x) >= base[j] for j in ids) < 0.75 * len(ids):
                        x = zero.copy()
                fitted.append((i, x))
            proposals = {}
            for (l, x), (r, y) in zip(fitted, fitted[1:]):
                for i in range(l, r + int(r == end - 1)):
                    if base.get(i, 0) < 0.6:
                        continue
                    t = (i - l) / (r - l)
                    z = (1 - t) * x + t * y
                    if score(i, z) > base[i] + 0.002:
                        proposals[i] = z
            # Taper both sides of unsupported intervals, leaving hidden observations alone.
            accepted = {}
            for i, z in proposals.items():
                distance = min((abs(i - j) for j in range(max(start, i - 4), min(end, i + 5)) if j not in proposals), default=4)
                if start > 0:
                    distance = min(distance, i - start)
                if end < len(C):
                    distance = min(distance, end - 1 - i)
                z = z * (distance / 4)
                if score(i, z) > base[i]:
                    accepted[i] = z
            # Reject sharp changes in projected correction, not true camera motion.
            def displacement(i, z):
                u = samples[i][0]
                v = pose(u, z)
                return (v[:, :2]/v[:, 2:] - u[:, :2]/u[:, 2:]) * f[i]
            limit = min(data["tamanho"]) * .009
            for attempt in range(5):
                shifts = {i:displacement(i,z) for i,z in accepted.items()}
                jumps = [i for i in range(start+1,end) if i in shifts or i-1 in shifts
                         if np.linalg.norm(shifts.get(i,0)-shifts.get(i-1,0),axis=1).max()>limit]
                if not jumps: break
                if attempt == 4:
                    # Discard whole unstable intervals, never individual spikes.
                    for j in jumps:
                        for i,step in ((j,1),(j-1,-1)):
                            while i in accepted:
                                del accepted[i]
                                i+=step
                    break
                for i in list(accepted):
                    dist = min(min(abs(i-j),abs(i-j+1)) for j in jumps)
                    if dist<6:
                        accepted[i] *= dist/6
                        if dist==0 or score(i,accepted[i])<=base[i]:
                            del accepted[i]
            for i,z in accepted.items():
                views[str(i)] = (pose(samples[i][0], z) @ R[i].T + C[i]).tolist()
            if a.get("nome") != "laptop" or len(run["vertices"]) != 16:
                continue
            # Only a full silhouette can support a depth correction along the hinge ray.
            shifts = {i: displacement(i,z) for i,z in accepted.items()}
            rays = {}
            for i in samples:
                u = (np.asarray(views.get(str(i), run["vertices"])) - C[i]) @ R[i]
                if u[:, 2].min() <= 0:
                    continue
                mask = mask_at(i)
                x, y, w0, h0 = cv2.boundingRect(mask)
                if min(x, y, mask.shape[1]-x-w0, mask.shape[0]-y-h0) < 3:
                    continue
                ray = u[2:4].mean(0)
                def support(t):
                    v = u - ray * t
                    if v[:, 2].min() <= 1e-5:
                        return 0.
                    uv = (v[:, :2] * f[i] / v[:, 2:] + c) * factor
                    if uv.min() < 2 or np.any(uv.max(0) >= np.array(mask.shape[::-1])-2):
                        return 0.
                    return overlap(mask, uv, faces)
                initial = support(0.)
                if initial >= .76:
                    t = max((0., .02, .04, .06, .08), key=support)
                    rays[i] = t if support(t) > initial + .009 else 0.
            for i in rays:
                window = [rays.get(j, 0.) for j in range(max(start,i-4),min(end,i+5))]
                t = min(np.median(window), np.mean(window))
                if t <= 0 or not rays[i]:
                    continue
                distance = min((abs(i-j) for j in range(max(start,i-5),min(end,i+6)) if not rays.get(j)),default=5)
                t = min(t, rays[i], .012 * distance)
                u = (np.asarray(views.get(str(i), run["vertices"])) - C[i]) @ R[i]
                def uv(a):
                    return (a[:, :2]*f[i]/a[:, 2:] + c)*factor
                original = uv(u)
                initial = overlap(mask_at(i), original, faces)
                for fraction in (1., .75, .5, .25):
                    v = u - u[2:4].mean(0)*t*fraction
                    candidate = uv(v)
                    if overlap(mask_at(i),candidate,faces) <= initial:
                        continue
                    delta = (candidate - original)/factor
                    shift = shifts.get(i, 0) + delta
                    if all(np.linalg.norm(shift-shifts.get(j,0), axis=1).max() <= limit
                           for j in (i-1,i+1) if start <= j < end):
                        shifts[i] = shift
                        views[str(i)] = (v @ R[i].T + C[i]).tolist()
                        break
            # Fine alignment on fully visible laptop bases at segmentation resolution.
            prior_views = views.copy()
            prior_shifts = shifts.copy()
            for i in sorted(rays) if max(w,h)<=1536 else ():
                if not all(j in rays for j in range(max(start,i-2), min(end,i+3))):
                    continue
                u = (np.asarray(views.get(str(i), run["vertices"])) - C[i]) @ R[i]
                mask = np.unpackbits(bits[i], count=w*h).reshape(h,w)
                def project(v):
                    return (v[:, :2]*f[i]/v[:, 2:]+c)*w/data["tamanho"][0]
                p = project(u)
                contour = cv2.convexHull(cv2.findNonZero(mask)).reshape(-1,2)
                targets = []
                for j,k,other in ((10,9,11),(11,8,10)):
                    axes = p[j]-p[[k,other]]
                    sizes = np.linalg.norm(axes,axis=1)
                    if sizes.min()<24:
                        break
                    direction = (axes/sizes[:,None]).sum(0)
                    near = contour[np.linalg.norm(contour-p[j],axis=1)<.28*sizes.min()]
                    if not len(near) or np.linalg.norm(direction)<.8:
                        break
                    dots = near@direction
                    targets.append(near[dots>=dots.max()-1].mean(0))
                if len(targets)!=2 or np.linalg.norm(u[3]-u[2]) < 1e-8:
                    continue
                def error(uv):
                    return np.linalg.norm(uv[10:12]-targets,axis=1).sum()/np.linalg.norm(p[11]-p[8])
                initial = overlap(mask,p,faces)
                from scipy.optimize import least_squares
                def articulated(x):
                    a=u[3]-u[2]
                    z=u.copy()
                    z[:8]=(u[:8]-u[2])@cv2.Rodrigues(a*x[6]/np.linalg.norm(a))[0]+u[2]
                    return pose(z,x[:6])
                def residual(x):
                    q=project(articulated(x))
                    return np.r_[(q[10:12]-targets).ravel(),.45*(q[:4]-p[:4]).ravel(),x*18]
                x=least_squares(residual,np.zeros(7),bounds=(-.22,.22),max_nfev=16).x
                for fraction in (1.,.75,.5,.25,.125):
                    v=articulated(x*fraction)
                    candidate=project(v)
                    if v[:,2].min()<=0 or error(candidate)>=error(p) or overlap(mask,candidate,faces)<initial-.012:
                        continue
                    shift=shifts.get(i,0)+(candidate-p)*data["tamanho"][0]/w
                    if all(np.linalg.norm(shift-shifts.get(j,0),axis=1).max()<=limit
                           for j in (i-1,i+1) if start<=j<end and (j<i or j not in rays)):
                        shifts[i]=shift
                        views[str(i)]=(v@R[i].T+C[i]).tolist()
                        break
            # Roll back an unstable run if a later frame lost corner support.
            for i in reversed(sorted(rays)):
                if i+1 >= end or str(i) not in views:
                    continue
                if np.linalg.norm(shifts.get(i,np.zeros((16,2)))-shifts.get(i+1,0),axis=1).max() > limit:
                    shifts[i] = prior_shifts.get(i, np.zeros((16,2)))
                    if str(i) in prior_views:
                        views[str(i)] = prior_views[str(i)]
                    else:
                        views.pop(str(i))
