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
    if a["tipo"] == "objeto":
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
            ok = np.isin(frames,[int(b[0]) for b in a.get("caixas",[])]) & (np.asarray(a["estado"])!="ausente")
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
                    and not start and "pontos_vivos" not in a and object_tracks):
                ref = fixed_texture(object_tracks.get(name), g, C, R, f, c, limit)
                if ref is not None and valid[k[ref]].all():
                    t = g[ref]
                    X = P[k[ref]] * [1, 1, f[t]/result["focal_px"]]
                    row.update(estado="fixo", vertices=X@R[t].T+C[t], referencia=int(t),
                               textura_fixa=True, motivo="textura acompanha o cenário")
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
