"""Apoios automáticos. As trilhas de controle nunca entram no motor."""
import numpy as np
from areas_sensor import FUNDO


def split(data):
    ids=np.arange(len(data["cls"]))
    bg=ids[data["cls"]==FUNDO]
    count=len(bg)//8
    hold=np.random.default_rng(761).choice(bg,count,replace=False)
    keep=np.ones(len(ids),bool)
    keep[hold]=False
    train=dict(data,indice_original=ids[keep])
    for k in ("tracks","cls","seed"):
        if k in data:
            train[k]=data[k][keep]
    return train,data["tracks"][hold].astype(float)


def pose(cam):
    R=cam["R"]
    C=-(R.transpose(0,2,1)@cam.get("t",np.zeros((len(R),3)))[:,:,None])[:,:,0]
    return R,C


def rays(cam,lens,p,t):
    q=lens.ray(p)
    q[:,:2]/=cam["zoom"][t,None]
    return np.einsum("kji,kj->ki",cam["R"][t],q)


def controls(obs,cam,lens,frames):
    """Gabarito congelado. Uma metade determina a referência apenas para
    avaliação, a outra mede o erro. Nenhum desses raios é entregue ao ajuste."""
    from areas_static import _meet
    R,C=pose(cam)
    rows=[]
    for track in obs:
        t=frames[np.isfinite(track[frames]).all(1)]
        if len(t)<12:
            continue
        a,b=t[::2],t[1::2]
        u=rays(cam,lens,track[a],a)
        h=_meet(C[a],u)
        if h is None or h[1]<.35:
            # Sem paralaxe só se mede direção, em distância normalizada.
            if np.linalg.norm(np.ptp(C[a],axis=0))>1e-6:
                continue
            X=np.median(u,axis=0)
        else:
            X=h[0]
        z=np.sum(R[b,2]*(X-C[b]),axis=1)
        if np.min(z)>1e-6:
            rows.append((np.broadcast_to(X,(len(b),3)),b,track[b]))
    if len(rows)<8:
        return None
    return tuple(np.concatenate(v) for v in zip(*rows))


def score(ref,cam,lens):
    X,t,uv=ref
    R,C=pose(cam)
    q=np.einsum("kij,kj->ki",R[t],X-C[t])
    if np.min(q[:,2])<=1e-6 or not np.isfinite(q).all():
        return None
    e=np.linalg.norm((lens.project(q)-lens.c)*cam["zoom"][t,None]+lens.c-uv,axis=1)
    world=C[t]+rays(cam,lens,uv,t)*q[:,2:]
    drift=np.linalg.norm(world-X,axis=1)/np.linalg.norm(X-C[t],axis=1)
    return dict(n=len(t),mediana_px=np.median(e),p90_px=np.quantile(e,.9),
                perda=np.mean(np.log1p(e**2)),deriva_pct=100*np.median(drift))


def improves(before,after):
    return bool(before and after and before["n"]==after["n"] and
                all(after[k]<=before[k] for k in ("mediana_px","p90_px","perda","deriva_pct"))
                and after["perda"]<before["perda"]-1e-7)


def departure(error,limit):
    # Três observações seguidas confirmam a mudança na primeira delas.
    bad=error>limit
    i=np.flatnonzero(bad[:-2]&bad[1:-1]&bad[2:])
    return int(i[0]) if len(i) else len(error)


def classify_tracks(D,cam,lens,fr):
    """Suporte finito por trilha. Um alvo pego deixa de votar no primeiro desvio."""
    from areas_static import _meet
    R,C=pose(cam)
    ids=np.flatnonzero(D["cls"]==FUNDO)
    index=D.get("indice_original",np.arange(len(D["cls"])))
    X=cam.get("X")
    limit=max(1.5,.004*max(lens.c))
    rows=[]
    members=[]
    for k,idx in enumerate(np.r_[ids,np.flatnonzero(D["cls"]!=FUNDO)]):
        p=D["tracks"][idx]
        t=fr[np.isfinite(p[fr]).all(1)]
        if not len(t):
            continue
        row=dict(trilha=int(index[idx]),estado="indefinido",inicio=int(t[0]),fim=int(t[-1]))
        rows.append(row)
        if len(t)<12 or X is None or np.linalg.norm(np.ptp(C[t],axis=0))<1e-7:
            continue
        u=rays(cam,lens,p[t],t)
        def errors(x):
            v=np.einsum("kij,kj->ki",R[t],x-C[t])
            uv=v[:,:2]/np.maximum(v[:,2:],1e-7)*lens.f*cam["zoom"][t,None]+lens.c
            return np.linalg.norm(uv-p[t],axis=1)
        x=X[k] if k<len(ids) else np.full(3,np.nan)
        e=errors(x) if np.isfinite(x).all() else np.full(len(t),np.inf)
        end=departure(e,2.5*limit)
        if end<12 or np.median(e)>limit:
            for m in (12,24,len(t)):
                if m>len(t):
                    continue
                h=_meet(C[t[:m:2]],u[:m:2])
                if h is None or h[1]<.5:
                    continue
                a=errors(h[0])
                if np.median(a[1:m:2])<=limit and departure(a,2.5*limit)>=m:
                    x,e,end=h[0],a,departure(a,2.5*limit)
                    break
            else:
                h=_meet(C[t],u)
                if h and h[1]>=.5 and np.median(e)>limit:
                    row["estado"]="movel"
                continue
        if np.linalg.norm(np.ptp(C[t[:end]],axis=0))<.009*np.median(np.linalg.norm(x-C[t[:end]],axis=1)):
            continue
        if end<len(t):
            row["movel_desde"]=int(t[end])
        weight=min(1.,end/30)/(1+(np.median(e[:end])/limit)**2)
        row.update(estado="fixo",peso=float(weight))
        if k<len(ids) and (len(fr)==len(p) or len(t)==np.isfinite(p).all(1).sum()):
            members.append((k,idx,t[:end],x,weight,row))
    return rows,members


def discover(members):
    """Grupos espaciais com posição comum no tempo e planos por consenso robusto."""
    if len(members)<12:
        return [],[]
    P=np.array([m[3] for m in members])
    weight=np.array([m[4] for m in members])
    scale=np.median(np.linalg.norm(P,axis=1))
    from scipy.spatial import cKDTree
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse import coo_matrix
    dist,neighbors=cKDTree(P).query(P,k=12,distance_upper_bound=.065*scale)
    a,b=np.where(np.isfinite(dist))
    graph=coo_matrix((np.ones(len(a)),(a,neighbors[a,b])),shape=(len(P),len(P)))
    total,labels=connected_components(graph,directed=False)
    groups=[]
    planes=[]
    rng=np.random.default_rng(179)
    for label in range(total):
        ids=np.flatnonzero(labels==label)
        if len(ids)<12:
            continue
        groups.append(ids)
        for _ in range(6):
            if len(ids)<12:
                break
            A=P[ids]
            r=A[rng.integers(len(ids),size=(96,3))]
            normals=np.cross(r[:,1]-r[:,0],r[:,2]-r[:,0])
            norm=np.linalg.norm(normals,axis=1)
            normals/=np.maximum(norm[:,None],1e-12)
            residual=np.abs(A@normals.T-(normals*r[:,0]).sum(1))
            votes=(residual<.006*scale).T@weight[ids]
            votes[norm<1e-8*scale**2]=0
            inlier=residual[:,np.argmax(votes)]<.006*scale
            j=ids[inlier]
            if len(j)<12 or votes.max()==0:
                break
            center=np.average(P[j],axis=0,weights=weight[j])
            _,w,axes=np.linalg.svd((P[j]-center)*np.sqrt(weight[j,None]),full_matrices=False)
            if w[1]>.012*scale*np.sqrt(len(j)) and w[2]<.25*w[1]:
                planes.append((j,center,axes[-1]))
            ids=ids[~inlier]
    return groups,planes


def proposal(D,cam,lens,fr,members,groups,planes):
    from areas_solve import rodrigues
    R,C=pose(cam)
    X=cam["X"].copy()
    active=np.zeros(len(members),bool)
    for g in groups:
        active[g]=True
    for j in np.flatnonzero(active):
        k,_,_,x,_,_=members[j]
        X[k]=x
    for g,center,n in planes:
        for j in g:
            k,idx,t,x,weight,_=members[j]
            # Interseção com o plano ao longo da direção média de observação.
            ray=x-C[t].mean(0)
            denom=ray@n
            if abs(denom)<.2*np.linalg.norm(ray):
                continue
            ratio=((center-x)@n)/denom
            if abs(ratio)<.025:
                X[k]=x+ratio*ray
    votes=[[] for _ in R]
    for j,(k,idx,t,x,w,_) in enumerate(members):
        if active[j]:
            for f in t:
                votes[f].append((k,idx,w))
    newR=R.copy()
    newt=cam["t"].copy()
    for f in fr[1:]:
        if len(votes[f])<12:
            continue
        k,i,w=zip(*votes[f])
        q=(X[list(k)]-C[f])@R[f].T
        if np.min(q[:,2])<=1e-6:
            continue
        u,v=(q[:,:2]/q[:,2:]).T
        F=lens.f*cam["zoom"][f]
        err=D["tracks"][list(i),f]-(lens.c+np.c_[u,v]*F)
        w=np.array(w)/(1+(np.linalg.norm(err,axis=1)/1.5)**2)
        z=1/q[:,2]
        J=np.stack([np.c_[-u*v,1+u*u,-v,z,z*0,-u*z],
                    np.c_[-1-v*v,u*v,u,0*z,z,-v*z]],1).reshape(-1,6)*F
        H=J.T*np.repeat(w,2)
        M=H@J
        step=np.linalg.solve(M+np.diag(.01*np.diag(M)+1e-6),H@err.ravel())
        if np.max(np.abs(J@step))>4:
            continue
        delta=rodrigues(.5*step[None,:3])[0]
        newR[f]=delta@R[f]
        newt[f]=delta@cam["t"][f]+.5*step[3:]
    return dict(cam,R=newR,t=newt,X=X)


def cycle(D,cam,lens,hold,enabled,on_accept=None):
    from areas_solve import quality
    shots=lens.shots(len(cam["R"]))
    logs=[]
    for s in np.unique(shots):
        fr=np.flatnonzero(shots==s)
        ref=controls(hold,cam,lens,fr)
        before=score(ref,cam,lens) if ref else None
        log=dict(tomada=int(s),antes=before,depois=before,passadas=[])
        logs.append(log)
        if not enabled:
            continue
        for turn in range(3):
            rows,members=classify_tracks(D,cam,lens,fr)
            groups,planes=discover(members)
            log.update(trilhas=rows,grupos=[[members[i][5]["trilha"] for i in g] for g in groups],
                       planos=[dict(normal=n,origem=c,trilhas=[members[i][5]["trilha"] for i in g]) for g,c,n in planes])
            if turn==2 or not before or not groups:
                log["parada"]="limite" if turn==2 else ("sem reserva" if not before else "sem grupo com paralaxe")
                break
            alt=proposal(D,cam,lens,fr,members,groups,planes)
            new=score(ref,alt,lens)
            ok=improves(before,new)
            log["passadas"].append(dict(candidato=new,aceita=ok))
            if not ok:
                log["parada"]="sem ganho, mantida solução anterior"
                break
            cam=alt
            log["depois"]=before=new
            O=D["tracks"][D["cls"]==FUNDO]
            d=cam["d"].copy()
            for t in fr:
                q=cam["X"]@cam["R"][t].T+cam["t"][t]
                uv=(lens.project(q)-lens.c)*cam["zoom"][t]+lens.c
                d[:,t]=np.linalg.norm(uv-O[:,t],axis=1)
            cam["d"]=d
            cam["estado"],cam["erro_px"],cam["pontos"]=quality(d)
            if on_accept:
                on_accept(cam)
    return dict(cam,ciclo=logs)


def changing_targets(result):
    """Confirma o trecho inicial com quadros alternados. Não extrapola
    o repouso se a posição observada se afasta por três medições."""
    from areas_static import _local, _project, classify, GOOD
    w=result["mundo"]
    C,R,f,shots=(np.asarray(w[k]) for k in ("origem_camera","rotacao_camera","focal_px","tomada"))
    c=np.asarray(result["tamanho"])/2
    limit=max(1.5,.004*max(c))
    for key,a in result["areas"].items():
        if not a.get("fixo"):
            continue
        p=_local(a)
        times=int(a.get("inicio",0))+np.arange(len(p))
        valid=np.isin(a["estado"],GOOD)
        if "centro" in a and a["tipo"]=="objeto":
            valid &= np.isin(times,[int(b[0]) for b in a.get("caixas",[])])
        for row in a["fixo"]:
            if row.get("forcado") or row.get("ancorado") or row.get("textura_fixa"):
                continue
            ix=np.flatnonzero(valid & (shots[times]==row["tomada"]))
            if len(ix)<15:
                continue
            t=times[ix]
            for n in (12,24,48,96):
                if n+3>len(ix):
                    break
                prefix=dict(a,estado=np.where(times<t[n],a["estado"],"ausente"))
                prefix.pop("obs",None)    # aqui vale o contorno seguido, não as trilhas soltas
                trial=dict(result,areas={"Camera":result["areas"]["Camera"],key:prefix})
                if "Cenario" in result["areas"]:
                    trial["areas"]["Cenario"]=result["areas"]["Cenario"]
                classify(trial)
                fit=next(r for r in prefix["fixo"] if r["tomada"]==row["tomada"])
                if fit["estado"]!="fixo":
                    continue
                ids=fit.get("indices",slice(None))
                q=p[ix][:,ids]
                uv=q[:,:,:2]/np.maximum(q[:,:,2:],1e-8)*result["focal_px"]+c
                err=np.linalg.norm(_project(fit["vertices"],C[t],R[t],f[t],c)-uv,axis=-1)
                seen=np.isfinite(err)&(q[:,:,2]>0)
                if "visivel" in a:
                    seen &= np.asarray(a["visivel"],bool)[ix][:,ids]
                bad=(err>2.5*limit)&seen
                j=departure(bad.sum(1)/np.maximum(1,seen.sum(1)),.5)
                if n<=j<len(ix):
                    # Refinar de novo com todas as medidas anteriores à saída.
                    prefix["estado"]=np.where(times<t[j],a["estado"],"ausente")
                    classify(trial)
                    stable=next(r for r in prefix["fixo"] if r["tomada"]==row["tomada"])
                    if stable["estado"]!="fixo":
                        continue
                    pred=_project(stable["vertices"],C[t[j:j+3]],R[t[j:j+3]],f[t[j:j+3]],c)
                    if stable.get("indices")!=fit.get("indices") or not np.all(
                        (((np.linalg.norm(pred-uv[j:j+3],axis=-1)>2.5*limit)&seen[j:j+3]).sum(1)
                         >.5*seen[j:j+3].sum(1))):
                        continue
                    row.clear()
                    row.update(stable,movel_desde=int(t[j]))
                    break


def target_states(result, targets):
    """Classificação diagnóstica de um alvo ou articulação. Nunca imobiliza
    o corpo inteiro porque um punho ficou em repouso."""
    from areas_static import classify
    w=result["mundo"]
    shots=np.asarray(w["tomada"])
    n=len(shots)
    for target in targets:
        states=["indefinido"]*n
        target["movimento_cena"]=states
        if "id" not in target or "pixels" not in target:
            continue
        area=result["areas"][target["id"]]
        rows=area.get("fixo")
        if not rows:
            pixels=np.asarray([p if p is not None else [np.nan,np.nan] for p in target["pixels"]],float)
            q=(pixels-np.asarray(result["tamanho"])/2)/result["focal_px"]
            proxy=dict(tipo="ponto",centro=np.c_[q,np.ones(n)],
                       estado=["medida" if s in ("medida","recuperada","detectada","textura","marcada")
                               else "ausente" for s in target["estados"]])
            trial=dict(result,areas={"Camera":result["areas"]["Camera"],"alvo":proxy})
            classify(trial)
            changing_targets(trial)
            rows=proxy["fixo"]
        for row in rows:
            for t in np.flatnonzero(shots==row["tomada"]):
                if target["pixels"][t] is not None:
                    states[t]="movel" if t>=row.get("movel_desde",n) else row["estado"]
