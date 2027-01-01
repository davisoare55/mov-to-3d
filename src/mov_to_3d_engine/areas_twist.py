"""Relative twist of axial guides. No assumed markings, color, pose or camera path.

Only compare measurements within one uninterrupted, supported track. Axial
transport remains the default whenever the surface has no stable texture.
"""
import numpy as np
import cv2 as cv
from scipy.spatial.transform import Rotation

STEPS = 144
DY = 2*np.pi/STEPS


def atlas(v,kind):
    """Equal arc-length samples of the fitted cross section, not a catalog model."""
    v=np.asarray(v,float)
    if v.ndim!=2 or v.shape[1]!=3 or not np.isfinite(v).all() or not 8<=len(v)<=1024:
        return None
    rho=np.hypot(v[:,0],v[:,2])
    extent=np.ptp(v,axis=0).max()
    if extent<=0 or kind not in ('cone','egg','torus'):
        return None
    raw=np.column_stack((v[:,1],rho))
    profile=raw[np.r_[True,np.linalg.norm(np.diff(raw,axis=0),axis=1)>1.e-6*extent]]
    if not 4<=len(profile)<=64:
        return None
    if kind=='torus':
        profile=np.vstack((profile,profile[0]))
    ds=np.linalg.norm(np.diff(profile,axis=0),axis=1)
    if ds.min()<1.e-7*extent:
        return None
    lengths=np.r_[0,ds.cumsum()]
    grid=(np.arange(28)+.5)*lengths[-1]/28
    y,radius=[np.interp(grid,lengths,column)[:,None] for column in profile.T]
    dy,dr=(np.gradient(col,axis=0) for col in [y,radius])
    norm=np.hypot(dy,dr)
    angle=np.arange(STEPS)*DY
    sn,cs=np.sin(angle),np.cos(angle)
    ones=np.ones_like(sn)
    points=np.stack([radius*sn,y*ones,radius*cs],-1)
    normals=np.stack([dy/norm*sn,-dr/norm*ones,dy/norm*cs],-1)
    return points,normals


def sample(shape,image,mask,r,t,f,pp):
    """Pull texture from the camera into the current guide's angular coordinates."""
    if shape is None or mask.shape!=image.shape[:2] or min(cv.boundingRect(mask)[2:])<24:
        return None
    xyz,normals=shape
    p=xyz@r.T+t
    if p[...,2].min()<=0 or not 0<f<1e8:
        return None
    uv=(p[:,:,:2]/p[:,:,2:]*f+pp).astype(np.float32)
    facing=-((normals@r.T)*p).sum(2)/np.linalg.norm(p,axis=2)
    inner=cv.erode(mask,np.ones((5,5),np.uint8))
    visible=(facing>.36)&(cv.remap(inner,uv,None,cv.INTER_NEAREST)>0)
    if visible.sum()<210:
        return None
    # The rear wall inside a torus can be front-facing but hidden by its rim.
    x,y=np.rint(uv).astype(np.int32).transpose(2,0,1)
    h,w=image.shape[:2]
    idx=y[visible]*w+x[visible]
    if idx.min()<0 or idx.max()>=w*h:
        return None
    z=np.full(h*w,np.inf,np.float32)
    np.minimum.at(z,idx,p[visible,2])
    front=cv.erode(z.reshape(h,w),np.ones((3,3),np.uint8)).ravel()[idx]
    visible[visible]=p[visible,2]<=front+.065*np.ptp(xyz,axis=(0,1)).max()
    if visible.sum()<192:
        return None
    if image.ndim>2:
        image=cv.cvtColor(image,cv.COLOR_BGR2GRAY)
    # Local contrast is stable under broad changes in exposure or light direction.
    high=image.astype(np.float32)-cv.GaussianBlur(image,(0,0),2.4)
    values=cv.remap(high,uv,None,cv.INTER_LINEAR)
    values-=((values*visible).sum(1)/np.maximum(visible.sum(1),1))[:,None]
    values*=visible
    power=np.linalg.norm(values)/np.sqrt(visible.sum())
    if power<5. or (np.abs(values)>6).sum()<60:
        return None
    values=np.clip(values/power,-3,3)
    # Two sets of rings. The first selects, the second independently verifies.
    sides=np.arange(len(values))//4%2
    data=np.stack((visible,values,values*values)).astype('f')
    return np.fft.rfft(data[:,np.argsort(sides)].reshape(3,2,14,STEPS),axis=-1)


def estimate(a,b,span):
    """Sub-bin angle from normalized circular correlation, verified on other rings."""
    if a is None or b is None:
        return None
    A,B,C=np.conj(a);D,E,F=b
    moments=np.stack((A*D,B*E,C*D,A*F)).sum(axis=-2)
    n,ab,aa,bb=np.fft.irfft(moments,n=STEPS,axis=-1)
    usable=(n>72)&(aa>30)&(bb>30)
    value=np.where(usable,ab/np.sqrt(np.maximum(aa*bb,1.)),-1.)
    bound=min(22,5*span+1)
    offsets=np.arange(-bound,bound+1)
    candidates=value[:,offsets]
    pick=np.argmax(candidates,axis=1)
    if abs(pick[1]-pick[0])>1 or min(pick)==0 or max(pick)==len(offsets)-1:
        return None
    score=np.min(candidates[np.arange(2),pick])
    if score<.57:
        return None
    mean=candidates.mean(0)
    best=int(mean.argmax())
    if best==0 or best==len(offsets)-1:
        return None
    if mean[best]-np.max(mean[np.abs(np.arange(len(mean))-best)>2])<.085:
        return None
    l,v,r=mean[best-1:best+2]
    peak=offsets[best]+.5*(r-l)/max(2*v-l-r,.0001)
    return float(peak*DY), float(score)


def fit(obs):
    """Fit relative motion with closure constraints, validate on unused intervals."""
    n=len(obs)
    if n<9:
        return None
    fitrows=[];judge=[]
    for span in (1,2,4,3,6):
        for i in range(n-span):
            p=estimate(obs[i],obs[i+span],span)
            if p is not None:
                (judge if span in (3,6) else fitrows).append((i,i+span,*p))
    if len(fitrows)<n or len(judge)<max(4,.45*n):
        return None
    from scipy.sparse import csr_matrix,diags
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse.linalg import spsolve
    i,j,delta,quality=np.asarray(fitrows).T
    i=i.astype(int);j=j.astype(int)
    # No branch can borrow an arbitrary phase from an unconnected observation.
    if connected_components(csr_matrix((np.ones(len(i)),(i,j)),shape=(n,n)),directed=False,return_labels=False)>1:
        return None
    A=csr_matrix((np.tile([-1.,1.],len(i)),(np.repeat(np.arange(len(i)),2),np.column_stack((i,j)).ravel())),shape=(len(i),n))[:,1:]
    w=quality**2
    for _ in range(3):
        M=A.T@diags(w)
        angle=spsolve(M@A,M@delta)
        w=quality**2/np.hypot(1,(A@angle-delta)/.023)
    curve=np.r_[0.,angle]
    if (not np.isfinite(curve).all() or np.max(abs(np.diff(curve)))>.224
            or np.quantile(abs(np.diff(curve,2)),.95)>.067
            or np.ptp(curve)<np.deg2rad(6)):
        return None
    old=np.array([abs(d) for u,v,d,q in judge])
    new=np.array([abs(curve[v]-curve[u]-d) for u,v,d,q in judge])
    if (np.median(new)+.01>=.65*np.median(old) or np.quantile(new,.90)>.039
            or np.mean(new<=old+.006)<.82 or np.max(new)>.097):
        return None
    return curve, dict(ajuste=len(fitrows),controle=len(judge),
        antes_graus=round(float(np.degrees(np.median(old))),3),
        depois_graus=round(float(np.degrees(np.median(new))),3))


def supported_edges(curve):
    """Require an extra observation for an isolated spin impulse on an end.

    Edges have fewer temporal constraints. Re-anchor a rejected endpoint at
    its neighbour rather than extrapolating angular velocity across a gap.
    """
    clipped=np.asarray(curve,float).copy()
    skipped=[]
    if len(clipped)>=6:
        dx=np.diff(clipped)
        for endpoint,peers,direction in ((0,dx[1:5],1),(-1,dx[-5:-1],-1)):
            motion=dx[endpoint]
            ref=np.median(peers)
            spread=1.4826*np.median(abs(peers-ref))
            if abs(motion-ref)>max(.031,4.*spread) and (motion*ref<0 or abs(motion)>2.25*abs(ref)):
                clipped[endpoint]=clipped[endpoint+direction]
                skipped.append(endpoint%len(curve))
    return clipped-clipped[0],skipped


def verified_segments(obs, first, end):
    """Partition a continuous interval only at texture loss or failed closure.

    A short edge or a reflection must not reject a long run on either side.
    Each accepted piece still needs the same independent held-out checks.
    """
    if end-first < 9:
        return
    found = fit(obs[first:end])
    if found is not None:
        yield first,end,*found
    elif end-first >= 18:
        middle = (first+end)//2
        yield from verified_segments(obs,first,middle+1)
        yield from verified_segments(obs,middle,end)


def refine_contour(g,kind,obs,scores,valid,shots,R,t,V,f,c,bits,w,h):
    """Accumulate *relative* phase on contiguous, image-supported outlines.

    Retain the transported phase when the texture becomes unobservable. The
    tangent basis may be arbitrary after an absence. Never report a measurement
    across the gap or pretend to know an object's absolute longitude.
    """
    import areas_reproject as proxy
    from areas_layers import bitmap
    ids=np.flatnonzero(valid)
    splits=(np.diff(ids)>1)|(np.diff(np.asarray(shots)[ids])!=0)
    corrected=R.copy()
    receipts=[]
    carried=[]
    for run in np.split(ids,np.flatnonzero(splits)+1):
        if len(run)<9:
            continue
        visible=run[[obs[i] is not None for i in run]]
        if len(visible)<9:
            continue
        start=int(run[0])
        trial=np.zeros(len(run))
        active=np.zeros(len(run),bool)
        records=[]
        for part in np.split(visible,np.nonzero(np.diff(visible)!=1)[0]+1):
            for first,end,curve,details in verified_segments(obs,int(part[0]),int(part[-1])+1):
                curve,excluded=supported_edges(curve)
                if np.ptp(curve)<np.deg2rad(6):
                    continue
                if 0 in excluded:
                    curve=curve[1:]
                    first+=1
                if len(curve)-1+(0 in excluded) in excluded:
                    curve=curve[:-1]
                    end-=1
                if len(curve)<9:
                    continue
                # Validate again on the new support. Do not publish the score
                # of a longer window if one of its edges was discarded.
                if excluded:
                    selected=fit(obs[first:end])
                    if selected is None:
                        continue
                    curve,details=selected
                    if supported_edges(curve)[1]:
                        continue
                trial[first-start:end-start]+=curve
                trial[end-start:]+=curve[-1]
                active[first-start:end-start]=True
                records.append(dict(inicio=first,fim=end-1,angulo_relativo_rad=curve.round(7).tolist(),
                                    origem="textura_do_contorno",**details))
        if not records:
            continue
        candidate=R[run]@Rotation.from_euler("y",trial[:,None]).as_matrix()
        jumps=Rotation.from_matrix(candidate[1:]@candidate[:-1].transpose(0,2,1)).magnitude()
        if np.max(jumps)>.38:
            continue
        delta=[]
        for j,i in enumerate(run):
            if abs(trial[j])<1.e-7 or scores[i]<=0:
                continue
            mask=bitmap(bits[i],w,h)
            score=proxy.score(proxy.project(V,candidate[j],t[i],f[i],c),g["faces"],mask,kind=="torus")
            delta.append(score-scores[i])
        if not delta or min(delta)<-.018 or np.mean(delta)<-.004:
            continue
        corrected[run]=candidate
        carried.extend(int(k) for k in run[~active&(abs(trial)>1.e-7)])
        receipts.extend(records)
    if receipts:
        g.update(R=corrected.tolist(),giro_axial="textura_relativa",
                 giro_por_textura=receipts,base_sem_giro=g["R"],
                 giro_transportado=carried,referencia_axial="relativa_por_trecho")


def refine(a,data,cache,video):
    """Add relative surface motion only to a guide whose axial spin was unknown.

    Missing observations split the solve. There is no absolute twist measurement
    at re-entry. Preserve raw rotations, translation, state and the previous
    transported guide so each decision can be audited or reversed.
    """
    import areas_layers as layers
    import areas_reproject as proxy
    from areas_clip import seek
    g=a.get("geometria") or {}
    opt=data.get("opcoes") or {}
    kind=proxy.METHOD.get(g.get("metodo"))
    n=data.get("quadros",0)
    if (kind not in ("cone","egg","torus") or not video or not 9<=n<=600 or
            a.get("tipo")!="objeto" or a.get("movimento")!="rigido" or a.get("inicio",0)!=0 or
            a.get("manual") or a.get("travada") or g.get("giro_axial")!="indeterminado" or
            any(k in g for k in ("giro_superficie","apoio_mao","fixos","apoio","giro_por_textura")) or
            any(q.get("estado")=="fixo" for q in (a.get("fixo") or [])) or
            not opt.get("apoios",True) or opt.get("recuperacao")=="off" or not opt.get("automatico")):
        return
    masks=layers.packed(a,cache,n)
    if masks is None:
        return
    bits,w,h=masks
    sizes=np.asarray(data["tamanho"],float)
    if (sizes.shape!=(2,) or not (sizes>0).all() or w*h*n>1000000000 or
            abs(w/sizes[0]-h/sizes[1])>2/min(sizes)):
        return
    world=data["mundo"]
    R,t,V=(np.asarray(g[k],float) for k in ("R","t","vertices"))
    faces=g["faces"]
    f=np.asarray(world["focal_px"],float)*w/sizes[0]
    c=np.asarray(world["centro_px"],float)*[w,h]/sizes
    shots=world["tomada"]
    if (R.shape!=(n,3,3) or t.shape!=(n,3) or len(shots)!=n or f.shape!=(n,) or
            len(a["estado"])!=n or c.shape!=(2,) or not np.isfinite(c).all() or
            not np.isfinite(f).all() or (f<=0).any() or len(faces)>2048):
        return
    sample_grid=atlas(V,kind)
    if sample_grid is None:
        return
    valid=(np.isfinite(t).all(1)&np.isfinite(R).all((1,2))&(t[:,2]>0))
    # Only proper rotations can transport texture. Bound the entries before
    # evaluating a batched triple product, also for partially corrupt clips.
    valid &= (np.max(abs(R),axis=(1,2))<=1.001)
    safe=np.where(valid[:,None,None],R,0.)
    det=np.einsum("ij,ij->i",safe[:,0],np.cross(safe[:,1],safe[:,2]))
    valid &= (abs(det-1.)<=.001)&(np.max(abs(safe.transpose(0,2,1)@safe-np.eye(3)),axis=(1,2))<=.001)
    contour=(g.get("encaixe_contorno") or {}).get("referencia")=="mascara" and g.get("sem_suporte") is not None
    valid &= np.isin(a["estado"],(["medida","detectada","recuperada","estimada","textura"]
                                    if contour else ["medida","detectada"]))
    invalid=set(g.get("quadros_interpolados",()))|set(g.get("sem_suporte",()))
    if contour:
        # A 6-DoF estimate can coexist with a verified observed mask. Missing
        # guides split the reference. Interpolated poses cannot vote for spin.
        valid &= ~np.isin(np.arange(n),g["sem_suporte"])
    if valid.sum()<9:
        return
    obs=[None]*n
    scores=np.zeros(n)
    stream=cv.VideoCapture(str(video))
    try:
        if not seek(stream,data.get("primeiro_quadro",0),video):
            return
        for i in range(n):
            ok,img=stream.read()
            if not ok:
                return
            if not valid[i] or i in invalid or not bits[i].any():
                continue
            mask=layers.bitmap(bits[i],w,h)
            x,y,dx,dy=cv.boundingRect(mask)
            if min(x,y,w-x-dx,h-y-dy)<2 or min(dx,dy)<24:
                continue
            if (V@R[i,2]+t[i,2]<=1.e-6).any():
                continue
            score=proxy.score(proxy.project(V,R[i],t[i],f[i],c),faces,mask,kind=='torus')
            if score<.84:
                continue
            scores[i]=score
            gray=cv.cvtColor(cv.resize(img,(w,h),interpolation=cv.INTER_AREA),cv.COLOR_BGR2GRAY)
            obs[i]=sample(sample_grid,gray,mask,R[i],t[i],f[i],c)
    finally:
        stream.release()
    if contour:
        refine_contour(g,kind,obs,scores,valid,shots,R,t,V,f,c,bits,w,h)
        return
    out=R.copy()
    info=[]
    # Solve complete contiguous measured runs. An interruption is a new origin.
    ids=np.flatnonzero([o is not None for o in obs])
    if len(ids)<9:
        return
    breaks=(np.diff(ids)>1)|(np.diff(np.array(shots)[ids])!=0)
    runs=np.split(ids,np.flatnonzero(breaks)+1)
    for run in runs:
        first,last=int(run[0]),int(run[-1])
        if len(run)<9:
            continue
        found=fit(obs[first:last+1])
        if found is None:
            continue
        shifts,hint=found
        corrected=R[run]@Rotation.from_euler("y",shifts[:,None]).as_matrix()
        # A measured neighbour with no independent texture is still visible.
        # Do not create a snap back to the original basis on a weak last frame.
        if last+1<n and shots[last+1]==shots[last] and valid[last+1] and abs(shifts[-1])>.05:
            continue
        if np.max(Rotation.from_matrix(corrected[1:]@corrected[:-1].transpose(0,2,1)).magnitude())>.38:
            continue
        changes=[]
        for j,i in enumerate(run):
            after=proxy.score(proxy.project(V,corrected[j],t[i],f[i],c),faces,layers.bitmap(bits[i],w,h),kind=='torus')
            changes.append(after-scores[i])
        if min(changes)<-.018 or np.mean(changes)<-.004:
            continue
        info.append(dict(inicio=first,fim=last,angulo_relativo_rad=shifts.round(7).tolist(),**hint))
        out[run]=corrected
    if info:
        g.update(R=out.tolist(),giro_axial="textura_relativa",giro_por_textura=info,base_sem_giro=g["R"])
