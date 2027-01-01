"""Conferência de poses cilíndricas contra a silhueta. Nunca atravessa cortes."""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def overlap(mask, points, f, center, scale, count=None):
    if not np.isfinite(points).all() or points[:, 2].min() <= 0:
        return 0.
    pixels = (points[:, :2] / points[:, 2:] * f + center) * scale
    if abs(pixels).max() > 1e6:
        return 0.
    hull = cv2.convexHull(np.rint(pixels).astype(np.int32))
    x,y,w,h = cv2.boundingRect(hull)
    x0,y0 = max(x,0),max(y,0)
    x1,y1 = min(x+w,mask.shape[1]),min(y+h,mask.shape[0])
    if x0 >= x1 or y0 >= y1:
        return 0.
    r = np.zeros((y1-y0,x1-x0),np.uint8)
    cv2.fillConvexPoly(r,hull-np.array([x0,y0],np.int32),1)
    hit = np.count_nonzero(r & mask[y0:y1,x0:x1])
    if count is None:
        count = np.count_nonzero(mask)
    return float(hit / max(1,count+np.count_nonzero(r)-hit))


def gaps(weak, present, cuts):
    for lo,hi in zip([0,*cuts],[*cuts,len(present)]):
        edges = np.flatnonzero(np.diff(np.r_[0,present[lo:hi],0]))+lo
        for a,b in zip(edges[::2],edges[1::2]):
            ids = np.flatnonzero(weak[a:b])+a
            if not len(ids):
                continue
            end = a
            for group in np.split(ids,np.flatnonzero(np.diff(ids)>12)+1):
                if len(group)<8 or group[-1]-group[0]>100:
                    continue
                # Até 255 quadros de contexto. Inclua a volta ao apoio se couber.
                stop = min(b,group[-1]+161)
                start = max(end,stop-255)
                if start > group[0]-24:
                    start = max(end,group[0]-44)
                    stop = min(b,start+255)
                if group[0]-start>=23 and stop-group[-1]>=24:
                    yield start,stop,int(group[0]),int(group[-1]+1)
                    end=stop


def merge(base, alt, masks, lens, scale, start, end, zoom=None):
    """Combine uma só janela, com fase comum e transição contínua nos apoios."""
    n=len(masks)
    oldR,oldt,model = base
    R,t,other,ok=alt
    if not (8<=start<end<=n-8 and ok[start:end].mean()>=.7):
        return None
    ratio=np.ptp(model[:,1])/max(1e-9,np.ptp(other[:,1]))
    if not np.isfinite(ratio) or ratio<=0:
        return None
    t=t*ratio
    if not np.isfinite(t).all() or not np.isfinite(R).all() or np.min(t[:,2])<=0:
        return None
    support=np.r_[start-8:start,end:end+8]
    delta=R[support].transpose(0,2,1)@oldR[support]
    valid=ok[support] & (delta[:,1,1]>.65)
    if valid.sum()<6:
        return None
    delta=delta[valid]
    phase=np.mean(np.exp(1j*np.arctan2(delta[:,0,2]-delta[:,2,0],delta[:,0,0]+delta[:,2,2])))
    if abs(phase)<.65:
        return None
    R=R@Rotation.from_rotvec([0,np.angle(phase),0]).as_matrix()
    f=np.arange(n)
    mix=np.clip(np.minimum((f-start+22)/20,(end+21-f)/20),0,1)
    mix*=mix*(3-2*mix)
    diff=Rotation.from_matrix(R@oldR.transpose(0,2,1)).as_rotvec()
    outR=Rotation.from_rotvec(mix[:,None]*diff).as_matrix()@oldR
    outt=oldt+mix[:,None]*(t-oldt)
    ix=np.flatnonzero(mix>0)
    if len(ix)==0 or ix[0]==0 or ix[-1]==n-1:
        return None
    focal=np.full(n,lens.f,dtype=float)
    if zoom is not None:
        if np.shape(zoom)!=(n,) or not np.isfinite(zoom).all() or np.min(zoom)<=0:
            return None
        focal*=zoom
    counts={i:np.count_nonzero(masks[i]) for i in ix}
    def scores(rot,pos):
        return np.array([overlap(masks[i],model@rot[i].T+pos[i],focal[i],lens.c,scale,counts[i]) for i in ix])
    before,after=scores(oldR,oldt),scores(outR,outt)
    core=(ix>=start)&(ix<end)
    if (np.median((after-before)[core])<.07 or after[core].mean()<.63
            or np.min(after-before)<-.1 or np.mean(after)<np.mean(before)):
        return None
    jumps=Rotation.from_matrix(outR[1:]@outR[:-1].transpose(0,2,1)).magnitude()
    if np.max(jumps[ix[0]-1:ix[-1]+1])>np.radians(40):
        return None
    refine_center(masks,model,outR,outt,ix,after,counts,focal,lens.c,scale,core)
    return ix,outR,outt,before,after


def retry_round(card, row, lens, z, camera, cuts):
    """Retoma a estampa de ambos os lados de uma perda longa com imagem disponível."""
    from areas_round import solve_round
    from copy import copy
    masks=row['m']
    if len(masks)<55 or row.get('fino'):
        return
    present=masks.any((1,2))
    for lo,hi,p,q in gaps(~card['bons'],present,cuts):
        sl=slice(lo,hi)
        part=dict(row,m=masks[sl])
        for key in ('recortes','maos'):
            part[key]={int(f-lo):v for f,v in (row.get(key) or {}).items() if lo<=f<hi}
        if row.get('zoom') is not None:
            part['zoom']=row['zoom'][sl]
        local=copy(lens)
        local.cuts=()
        cam={k:camera[k][sl] for k in ('R','t') if k in camera} if camera is not None else None
        alt=solve_round(part,local,z[sl],cam)
        if not alt:
            continue
        candidate=merge((card['R'][sl],card['t'][sl],card['pontos']),
                        (alt['R'],alt['t'],alt['pontos'],alt['bons']),masks[sl],local,row['escala'],p-lo,q-lo,part.get('zoom'))
        if candidate is None:
            continue
        ids,rot,pos,_,_=candidate
        card['R'][ids+lo]=rot[ids]
        card['t'][ids+lo]=pos[ids]
        card['bons'][ids+lo]=False
        card['erro_px'][ids+lo]=np.nan


def retain(data):
    """Retém a âncora só com retorno confirmado e reprojeções compatíveis dos dois lados."""
    from areas_place import _kept
    world=data.get('mundo')
    if not world or data.get('opcoes',{}).get('recuperacao')=='off':
        return
    for area in data['areas'].values():
        g=area.get('geometria') or {}
        events=[e for e in (area.get('recuperacao') or {}).get('eventos',[]) if e.get('estado')=='aceita']
        if not events or not g.get('fixos') or area.get('inicio',0):
            continue
        absent=np.array(area['estado'])=='ausente'
        edges=np.flatnonzero(np.diff(np.r_[0,absent,0]))
        for lock in g['fixos']:
            row=next((r for r in area.get('fixo',[]) if r.get('estado')=='fixo' and r['tomada']==lock['tomada']),None)
            if not row or not row.get('vertices'):
                continue
            check=dict(row)
            last=check.pop('movel_desde',len(absent))
            kept=_kept(data,world,area,check)
            confirmed=set(lock.get('quadros_fora',[]))
            for a,b in zip(edges[::2],edges[1::2]):
                if not a or b>=len(absent) or not all(i in kept for i in range(a,b)):
                    continue
                if not any(e.get('perda',a+1)<=a and 0<=e.get('referencia',-1)<a and b<=e.get('retorno',-1)<=b+4 for e in events):
                    continue
                if b<=last:
                    confirmed.update(range(a,b))
                    continue
                if a<last or g.get('metodo')!='cilindro':
                    continue
                # Um objeto classificado como móvel pode ter voltado ao apoio anterior.
                # Não extrapolar em caso de contato com uma mão ou disputa de identidade.
                if any(x.get('nome')=='hand' and any(s!='ausente' for s in x['estado'][a-1:b+1]) for x in data['areas'].values()):
                    continue
                if any(e.get('trilhas_em_conflito',0) for e in events if b<=e.get('retorno',-1)<=b+4):
                    continue
                # A mesma malha mundial evita alterar a escala no reencontro.
                if not any(a<=v['quadro']<b for k in ('apoio_mao','continuidade') for v in g.get(k,[])):
                    confirmed.update(range(a,b))
            if confirmed:
                lock['quadros_fora']=sorted(confirmed)

def refine_center(masks,model,R,t,ix,scores,counts,focal,center,scale,core):
    """Só reduz oscilação lateral se o contorno observado também melhorar."""
    accel=lambda v: np.linalg.norm(np.diff(v,n=2,axis=0),axis=1)
    pos=t[ix].copy()
    for j in np.flatnonzero(core & (scores>=.70)):
        if j<2 or j>=len(ix)-2 or min(scores[j-1],scores[j+1])<.65:
            continue
        i=ix[j]
        # Corrige o resíduo entre vizinhos, não a velocidade da peça.
        delta=(pos[j-1,:2]+pos[j+1,:2])*.5-pos[j,:2]
        length=np.linalg.norm(delta)*focal[i]*scale/pos[j,2]
        if not .35<=length<=8:
            continue
        trial=pos[j].copy()
        trial[:2]+=delta*min(.7,2./length)
        window=pos[j-2:j+3].copy()
        a=accel(window)
        window[2]=trial
        b=accel(window)
        if b.mean()>=a.mean() or b.max()>a.max():
            continue
        score=overlap(masks[i],model@R[i].T+trial,focal[i],center,scale,counts[i])
        if score>scores[j]+.001:
            pos[j]=trial
            scores[j]=score
    t[ix]=pos


def refine_resting_cans(data, cache):
    """Disambiguate tilt before hand contact using separate views of the same support."""
    from pathlib import Path
    world = data.get("mundo") or {}
    if not cache or data.get("cortes") or len(world.get("alinhamento") or []) != 1:
        return
    ground = world["alinhamento"][0]
    if ground.get("estado") != "automatico" or ground.get("rotacao") is None:
        return
    hands = [int(b[0]) for a in data["areas"].values()
             if a.get("nome") in ("hand", "left hand", "right hand") for b in a.get("caixas", [])]
    if not hands:
        return
    end = min(hands)
    for a in data["areas"].values():
        g = a.get("geometria") or {}
        locks = g.get("fixos") or []
        fixed = a.get("fixo") or []
        if (g.get("metodo") != "cilindro" or len(locks)!=1 or len(fixed)!=1 or a.get("inicio")
                or fixed[0].get("forcado") or fixed[0].get("estado")!="fixo"
                or "R" in g or not a.get("recorte") or not 12 <= (fixed[0].get("movel_desde") or 0) < end-16):
            continue
        try:
            q=a["recorte"]
            with np.load(Path(cache)/Path(q["arquivo"]).name, allow_pickle=False) as z:
                bits=z[q["parte"]]
            _rest_axis(world,a,np.asarray(ground["rotacao"])[1],bits,end,data["tamanho"])
        except (OSError, ValueError, KeyError, IndexError, TypeError, cv2.error, np.linalg.LinAlgError):
            continue


def _rest_axis(world,a,down,bits,end,size):
    from scipy.optimize import least_squares
    from areas_static import _project
    g=a["geometria"]
    v=np.asarray(g["vertices"])
    lock=g["fixos"][0]
    V=np.asarray(lock["vertices"])
    row=a["fixo"][0]
    split=row["movel_desde"]
    if v.shape!=(96,3) or V.shape!=v.shape or not np.array_equal(v,a["pontos"]):
        return
    w,h=a["recorte"]["lados"]
    scale=w/size[0]
    center=np.asarray(world["centro_px"])
    C,Q,F=(np.asarray(world[k]) for k in ("origem_camera","rotacao_camera","focal_px"))
    R,t=np.asarray(a["R"]),np.asarray(a["t"])
    if end>len(bits) or len(set(world["tomada"]))!=1 or not np.allclose(F,F[0]):
        return
    ids=np.array([int(i) for i,x,y,r,b in a["caixas"] if i<end and min(x,y,size[0]-r,size[1]-b)>5],int)
    if min(sum(ids<split),sum(ids>=split))<10:
        return
    def sample(ix,n):
        return ix[np.linspace(0,len(ix)-1,min(n,len(ix))).astype(int)]
    def mask(i):
        return np.unpackbits(bits[i],count=w*h).reshape(h,w)
    train=sample(ids[::2],28)
    test=sample(ids[1::2],24)
    dirs=np.arange(16)*np.pi/8
    dirs=np.array([np.cos(dirs),np.sin(dirs)])
    obs=[]
    for i in train:
        pts=cv2.findNonZero(mask(i))
        if pts is None:return
        obs.append((cv2.convexHull(pts)[:,0]@dirs).max(0))
    def model(x):
        return v@Rotation.from_rotvec(x[3:6]).as_matrix().T*np.exp(x[6])+x[:3]
    def loss(x):
        p=_project(model(x),C[train],Q[train],F[train],center)*scale
        return ((p@dirs).max(1)-obs).ravel()
    initial=Rotation.align_vectors([down],[[0.,1.,0.]])[0]
    fit=least_squares(loss,np.r_[V.mean(0),initial.as_rotvec(),0.],loss="soft_l1",f_scale=3,max_nfev=35)
    axis=Rotation.from_rotvec(fit.x[3:6]).as_matrix()[:,1]
    if axis@down<.94 or np.median(abs(fit.fun))>4 or abs(fit.x[6])>.35:return
    # Preserve the label's spin and the existing top/bottom convention.
    def swing(old):
        target=axis if old@axis>=0 else -axis
        return Rotation.align_vectors([target],[old])[0].as_rotvec()
    old=V[-24:].mean(0)-V[:24].mean(0)
    if abs(old@axis)>.94*np.linalg.norm(old):return
    fitted=(V-V.mean(0))@Rotation.from_rotvec(swing(old/np.linalg.norm(old))).as_matrix().T
    fitted*=np.linalg.norm(model(fit.x)[0]-model(fit.x)[-24])/np.linalg.norm(fitted[0]-fitted[-24])
    fitted+=model(fit.x).mean(0)
    updated=R.copy()
    for i in range(split,end):
        weight=min(1.,(end-i)/10)
        updated[i]=Rotation.from_rotvec((Q[i].T@swing(Q[i]@R[i,:,1]))*weight).as_matrix()@R[i]
    # At a side border only the opposite rim is observable. Do not use
    # the midpoint of a clipped box as the cylinder centre.
    shifted=t.copy()
    for j,x,y,r,b in a["caixas"]:
        i=int(j)
        if not split<=i<end or (x<=2)==(r>=size[0]-2):continue
        pts=v@updated[i].T+t[i]
        if pts[:,2].min()<=0:return
        px=pts[:,0]/pts[:,2]*F[i]+center[0]
        dx=(r-1/scale-px.max()) if x<=2 else (x-px.min())
        if abs(dx)>.10*np.ptp(px):continue
        shift=dx*t[i,2]/F[i]*min(1.,(end-i)/10)
        m=mask(i)
        if overlap(m,pts+[shift,0,0],F[i],center,scale)>overlap(m,pts,F[i],center,scale):
            shifted[i,0]+=shift
    results=[]
    for i in test:
        m=mask(i)
        pair=[(p-C[i])@Q[i] for p in (V,fitted)] if i<split else [v@R[i].T+t[i],v@updated[i].T+t[i]]
        results.append([overlap(m,p,F[i],center,scale) for p in pair])
    before,after=np.asarray(results).T
    if min(after)<.68 or min(after-before)<-.04 or np.mean(after-before)<.01:return
    lock["vertices"]=row["vertices"]=fitted.tolist()
    g["R"],g["t"]=updated.tolist(),shifted.tolist()
    g["apoio_multivista"]=dict(ate=end-1,amostras=len(train),verificados=len(test))
