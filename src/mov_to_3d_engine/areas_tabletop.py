"""Resolve the relative scale of a rigid object sliding on a surveyed surface.

The ground is used only to orient the axes. An elevated, two-dimensional
support must also be visible in the fixed point map, surrounding the track.
Neither the object name, the movie nor the nominal dimensions enter this test.
Use a single factor, never snap individual frames to the support.
"""
import cv2
import numpy as np


def rotation(r):
    return (np.isfinite(r).all() and np.max(np.abs(r @ r.swapaxes(-1,-2)-np.eye(3)))<.003
            and np.min(np.linalg.det(r))>.996)


def floor_frame(d):
    m=d['mundo']
    n=int(d['quadros'])
    if n<45 or n>18000 or d.get("cortes") or len(m.get("alinhamento") or ())!=1:
        return
    row=m['alinhamento'][0]
    if row.get('estado')!='automatico':
        return
    A=np.asarray(row['rotacao'],float)
    shot=m['tomada']
    if len(shot)!=n or len(set(shot))!=1 or row["tomada"]!=shot[0] or A.shape!=(3,3) or not rotation(A):
        return
    C=np.asarray(m['origem_camera'],float)
    B=np.asarray(m['rotacao_camera'],float)
    f=np.asarray(m['focal_px'],float)
    if (C.shape!=(n,3) or B.shape!=(n,3,3) or f.shape!=(n,) or
            not rotation(B) or not np.isfinite(C).all() or not np.isfinite(f).all() or
            np.min(f)<=0 or np.ptp(f)>.004*np.mean(f) or
            np.max(np.abs(f/float(d['focal_px'])-1))>.005):
        return
    if (d["areas"]["Camera"].get("movimento")!="anda" or
            d['areas']['Camera']['estado']!=['medida']*n):
        return
    points=d['areas']['Cenario']
    X=np.asarray(points['pontos'],float)
    at=np.asarray(points['tomada_por_ponto'])
    if X.ndim!=2 or X.shape[1]!=3 or at.shape!=(len(X),) or len(X)>1_000_000:
        return
    X=X[(at==shot[0])&np.isfinite(X).all(1)]
    if len(X)<192:
        return
    # Deterministic decimation independent of contiguous frame order.
    if len(X)>30000:X=X[np.linspace(0,len(X)-1,30000,dtype=int)]
    floor=float(np.asarray(row["origem"],float) @ A[1])
    if not np.isfinite(floor) or floor<=np.max(C@A[1]):
        return
    return X@A.T,C@A.T,A@B,floor,shot[0]


def _centers(values,tol,minimum):
    """Disjoint supported levels, independent of the estimated object depth."""
    y=np.sort(values)
    levels=[]
    for _ in range(4):
        if len(y)<minimum:break
        count=np.searchsorted(y,y+tol*2)-np.arange(len(y))
        j=int(np.argmax(count))
        if count[j]<minimum:break
        c=float(np.median(y[j:j+count[j]]))
        levels.append(c)
        y=y[abs(y-c)>3*tol]
    return levels


def _enclosed(group,track,radius):
    uv=np.ascontiguousarray(group[:,[0,2]],np.float32)
    hull=cv2.convexHull(uv)
    if cv2.contourArea(hull)<8*radius**2:
        return False
    sample=track[np.linspace(0,len(track)-1,13,dtype=int)][:,[0,2]]
    if min(cv2.pointPolygonTest(hull,tuple(p),True) for p in sample)<-.1*radius:
        return False
    # Reject tracks over a void between disconnected patches (a distant
    # shelf at the right height is not evidence of a table underneath).
    for p in sample:
        step=(uv-p)/radius
        near=step[(step**2).sum(1)<16.]
        if len(near)<7 or np.min(np.linalg.norm(near,axis=1))>2.2:
            return False
        angles=np.sort(np.arctan2(near[:,1],near[:,0]))
        if np.max(np.diff(np.r_[angles,angles[0]+2*np.pi]))>np.pi*1.17:
            return False
    return True


def _candidate(a,scene):
    X,C,B,floor,shot=scene
    n=len(C)
    if (a.get("tipo")!="objeto" or a.get('movimento')!='rigido' or a.get("inicio") or
            a.get('manual') or a.get('travada') or a.get("fator_apoio") is not None or
            a.get("apoio_multivista") or a.get("contato") or a.get("ancoras_locais") or
            a.get("malha_parcial") or a.get('escala_previa') or
            a.get('estado')!=['medida']*n or
            any(r.get("aplicado") for r in a.get('ajuste_cenario') or ()) or
            not any(r.get('tomada')==shot and r.get('estado')=='movel' for r in a.get("fixo") or ()) or
            any(r.get("estado")=="fixo" or r.get("forcado") for r in a.get('fixo') or ())):
        return
    g=a['geometria']
    if any(g.get(k) for k in ('R','t','fixos','sem_suporte','quadros_interpolados','continuidade')):
        return
    V=np.asarray(g['vertices'],float)
    P=np.asarray(a["pontos"],float)
    rot=np.asarray(a['R'],float)
    pos=np.asarray(a['t'],float)
    q=np.asarray(a['centro'],float)
    if (rot.shape!=(n,3,3) or pos.shape!=(n,3) or q.shape!=(n,3) or not rotation(rot)
            or not np.isfinite(pos).all() or not np.isfinite(q).all() or np.min(q[:,2])<=0
            or any(v.ndim!=2 or v.shape[1]!=3 or not minimum<=len(v)<=4096 or not np.isfinite(v).all()
                   for v,minimum in [(P,32),(V,12)])):
        return
    # Sample at most 500 positions for the footprint check. Do not scale
    # a sequence if measured centers at the remaining times disagree.
    take=np.unique(np.linspace(0,n-1,min(n,500),dtype=int))
    local=(B@rot)[take,1]
    horizon=(B[:,1]*pos).sum(1)[take]
    depth=np.median(q[:,2])
    tol=.006*depth
    center=(B@q[:,:,None])[:,:,0]
    if np.ptp(C[:,1])<.025*depth or not .1*depth<floor-np.median(C[:,1])<1.5*depth:
        return
    profile=local@V.T
    radius=float(np.median(np.linalg.norm(V-np.median(V,axis=0),axis=1)))
    if not .015*depth<radius<.31*depth:
        return
    # Robust near-contact surface. Outlying hull vertices must not dominate.
    foot=horizon+np.percentile(profile,95,axis=1)
    sensed=horizon+np.percentile(local@P.T,95,axis=1)
    if (np.min(foot)<.05*depth or np.min(sensed)<.05*depth or
            np.percentile(abs(sensed-foot),90)>.28*radius):
        return
    H=C[take,1];bottom=(foot+sensed)*.5
    fit=np.arange(len(take))%3!=1
    test=~fit
    if np.ptp(H[test])<.02*depth or np.ptp(bottom[fit])<.02*depth:
        return
    implied=-float(np.polyfit(bottom[fit],H[fit],1)[0])
    if not .48<implied<1.95:
        return
    elevated=X[(X[:,1]>np.max(H)+tol*4)&(X[:,1]<floor-5*tol)]
    if len(elevated)<120:return
    idx=np.arange(len(elevated))%3!=1
    accepted=[]
    for h in _centers(elevated[idx,1],tol,80):
        group=elevated[(~idx)&(np.abs(elevated[:,1]-h)<tol)]
        if len(group)<34:continue
        height=float(np.median(group[:,1]))
        if abs(height-h)>.40*tol or np.percentile(np.abs(group[:,1]-h),75)>.76*tol:
            continue
        scale=float(np.median((h-H[fit])/bottom[fit]))
        if not .51<scale<1.88 or abs(scale-1)<.09 or abs(implied/scale-1)>.075:
            continue
        error=abs(scale*bottom[test]+H[test]-height)
        old=abs(bottom[test]+H[test]-height)
        spread=np.std(bottom[test]+H[test])
        after=np.std(scale*bottom[test]+H[test])
        if (np.median(error)>.28*np.median(old) or np.percentile(error,95)>.62*tol or
                np.max(error)>tol or after>.48*spread or spread<.23*tol):
            continue
        track=C+center*scale
        if (np.ptp(track[:,1])>.14*radius*scale or
                np.linalg.norm(np.ptp(track[:,[0,2]],axis=0))<.55*radius*scale):
            continue
        surface=elevated[np.abs(elevated[:,1]-h)<tol]
        if not _enclosed(surface,track,radius*scale):continue
        accepted.append(dict(metodo="plano_elevado_multivista",estimado=True,tomada=int(shot),
                             fator=scale,reservas=int(test.sum()),pontos_reserva=len(group),
                             desvio_antes=float(spread),desvio_depois=float(after),
                             residual_p95=float(np.percentile(error,95))))
    if len(accepted)==1:return accepted[0]


def apply(d):
    opt=d.get('opcoes') or {}
    if not opt.get('apoios') or opt.get('recuperacao')=='off' or opt.get('solidos') is False:
        return 0
    errors=(KeyError,ValueError,TypeError,IndexError,ZeroDivisionError,OverflowError,AttributeError,cv2.error,np.linalg.LinAlgError)
    try:
        scene=floor_frame(d)
    except errors:
        return 0
    if scene is None:
        return 0
    count=0
    for a in d['areas'].values():
        if not isinstance(a,dict) or a.get("tipo")!="objeto":continue
        try:
            result=_candidate(a,scene)
            if result is None:continue
            k=result["fator"]
            changes=dict(apoio_multivista=result,fator_apoio=[k]*len(a["estado"]))
            if isinstance(a.get("distancia_camera"),dict) and a["distancia_camera"].get("valor"):
                before=a["distancia_camera"]
                changes["distancia_camera"]=dict(before,valor=[None if v is None else float(v)*k for v in before["valor"]])
            a.update(changes)
            count+=1
        except errors:
            continue
    return count
