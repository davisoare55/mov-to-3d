"""Bounded motion behind an occluder. Only the orbit sees hypothetical geometry.

Estimate in world coordinates, never in the moving or zooming image. Keep the
original samples and the original state. In particular no prediction can become
an input to the next prediction, a re-identification or the camera solve.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from areas_place import _scene_scale, _physical_samples, _verified_gaps
from areas_continuity import _join

SEEN = ("medida","textura","marcada","recuperada")


def valid_bases(r):
    return (np.isfinite(r).all() and np.min(np.linalg.det(r))>.995 and
            np.max(np.abs(r @ r.transpose(0,2,1)-np.eye(3)))<.005)


def sides(q,length,unit,limit):
    """Constant speed check on *independent* left and right observations."""
    v=np.diff(q,axis=0)
    # Displacement, including the jump over the gap, expressed per frame.
    v[2]/=length+1
    error=np.max(np.linalg.norm(np.diff(v,axis=0),axis=-1))/unit
    speed=np.max(np.linalg.norm(v,axis=-1))/unit
    miss=np.max(np.linalg.norm((v[[1,3]]-v[2])*(length+1),axis=-1))/unit
    if not np.all(np.isfinite([error,speed,miss])) or speed>limit or error>.11 or miss>.58:
        return None
    return max(error/.11,miss/.58)


def motion(positions, rotations, length, radius, fps):
    """Fit a short, supported run using a local rotation chart, including 180° wrap."""
    if (not 1<=length<=min(30,round(.7*fps)) or np.shape(positions)!=(6,3) or
            np.shape(rotations)!=(6,3,3) or not np.isfinite(radius) or radius<1e-7 or
            not valid_bases(rotations) or not np.isfinite(positions).all()):
        return None
    reference=rotations[2]
    rv=Rotation.from_matrix(rotations@reference.T).as_rotvec()
    if np.max(np.linalg.norm(rv,axis=1))>2.35:
        return None
    linear=sides(positions,length,radius,.50)
    angular=sides(rv,length,1.,.25)
    if linear is None or angular is None:
        return None
    q=_join(positions,length)
    r=Rotation.from_rotvec(_join(rv,length)).as_matrix()@reference
    u=np.arange(1,length+1)/(length+1)
    penalty=max(linear,angular)
    # Reliability indicator, not a probability. Weakest sample is in the middle.
    score=(.87-.32*penalty)*np.exp(-np.minimum(u,1-u)*(length+1)/(.60*fps))
    return q,r,score


def _border_run(a,first,begin,end,state,w,h):
    """An exit beyond a sensor boundary, never an unexplained in-frame loss."""
    if end-begin<1 or begin-first<5 or not all(x in SEEN for x in state[begin-first-5:begin-first]):
        return False
    boxes={int(b[0]):np.array(b[1:5],float) for b in a.get("caixas",[]) if len(b)==5 and begin-3<=b[0]<begin}
    if any(i not in boxes for i in range(begin-3,begin)):
        return False
    b=np.stack([boxes[i] for i in range(begin-3,begin)])
    dims=np.array([w,h])
    if not np.isfinite(b).all() or np.any(b[:,2:]<=b[:,:2]):
        return False
    ctr=(b[:,2:]+b[:,:2])*.5
    delta=np.diff(ctr,axis=0)
    size=b[-1,2:]-b[-1,:2]
    return bool(np.any(((b[-1,:2]<=.008*dims)&(delta.max(0)<-.015*size))|
                       ((b[-1,2:]>=.992*dims)&(delta.min(0)>.015*size))))


def _poses(a,w,ids,shot,zoom,cam,center):
    # Some image-space guides already use physical focal lengths.
    g=a["geometria"]
    meter=np.ones_like(zoom) if "sem_suporte" in g else zoom
    if any(t in (g.get("plano_estimado") or ()) for t in ids):
        return None
    solved=_physical_samples(a,ids,shot,meter)
    if solved is None:
        return None
    r,x,s=solved
    return (cam[ids]@x[...,None])[...,0]+center[ids],cam[ids]@r,s


def _outbound(x,r,unit,n):
    """Predict at most a few outgoing samples using only preceding measurements."""
    v=np.diff(x,axis=0)
    a=Rotation.from_matrix(r[1:]@r[:-1].transpose(0,2,1)).as_rotvec()
    speed=np.linalg.norm(v,axis=1)/unit
    jitter=np.linalg.norm(np.diff(v,axis=0),axis=1)/unit
    if (max(speed)>.38 or max(jitter)>.045 or np.linalg.norm(a,axis=1).max()>.16
            or np.linalg.norm(np.diff(a,axis=0),axis=1).max()>.055):
        return None
    k=np.arange(1,n+1)
    left=x[-1]+np.median(v,axis=0)*k[:,None]
    rot=Rotation.from_rotvec(np.median(a,axis=0)*k[:,None]).as_matrix()@r[-1]
    return left,rot,.51*np.exp(-.33*k)


def track(data,a):
    opt=data.get("opcoes") or {}
    w=data.get("mundo") or {}
    g=a.get("geometria") or {}
    if (not opt.get("automatico") or not opt.get("apoios",True) or opt.get("recuperacao")=="off"
            or not w or not g.get("vertices") or not a.get("estado") or a.get("tipo")!="objeto" or
            a.get("movimento")!="rigido" or a.get("manual") or a.get("travada") or a.get("escala_previa")
            or g.get("fixos") or g.get("na_mao") or g.get("apoio_mao") or g.get("continuidade")
            or any(x.get("estado")=="fixo" or x.get("forcado") for x in a.get("fixo",()))):
        return []
    n=int(data["quadros"])
    fps=float(data.get("fps",30.))
    first=int(a.get("inicio") or 0)
    state=a["estado"]
    v=np.asarray(g["vertices"],float)
    if (v.ndim!=2 or v.shape[1]!=3 or not 4<=len(v)<=8192 or not np.isfinite(v).all() or
            not 1<=fps<=240 or first<0 or first+len(state)>n or n<6):
        return []
    radius=float(np.linalg.norm(v-v.mean(0),axis=1).max())
    if radius<1e-7:
        return []
    shots=np.asarray(w["tomada"])
    zoom=np.asarray(w["focal_px"],float)/float(data["focal_px"])
    camera=data["areas"]["Camera"]
    cs=np.asarray(camera["estado"])
    cam=np.asarray(w["rotacao_camera"],float)
    center=np.asarray(w["origem_camera"],float)
    if (cs.shape!=(n,) or zoom.shape!=(n,) or shots.shape!=(n,) or cam.shape!=(n,3,3) or
            center.shape!=(n,3) or not np.isfinite(zoom).all() or zoom.min()<=0 or
            not np.isfinite(center).all() or camera.get("manual") or camera.get("travada")):
        return []
    verified={(l,h) for l,h,_ in _verified_gaps(data,a)}
    blocked=set(g.get("sem_suporte") or ())|set(g.get("quadros_interpolados") or ())
    blocked.update((a.get("validacao") or {}).get("previsoes",()))
    bad={q["retorno"] for q in (a.get("recuperacao") or {}).get("eventos",())
         if q.get("estado")!="aceita" and q.get("retorno") is not None}
    missing=np.asarray(state)=="ausente"
    edges=np.flatnonzero(np.diff(np.r_[False,missing,False]))+first
    out=[]
    for start,end in edges.reshape(-1,2).tolist():
        shot=int(shots[start])
        supported=(start,end) in verified and end-start<=min(30,round(.7*fps))
        if end in bad:
            continue
        if supported:
            ids=np.r_[start-3:start,end:end+3]
            stop=end
        elif _border_run(a,first,start,end,state,*data["tamanho"]):
            ids=np.arange(start-5,start)
            stop=min(start+min(5,max(1,round(.12*fps))),end)
        else:
            continue
        span=slice(ids[0],max(ids[-1]+1,stop))
        if (blocked.intersection(ids) or not valid_bases(cam[span]) or
                not np.all(shots[span]==shot) or not np.all(cs[span]=="medida")
                or any(span.start<cut<span.stop for cut in data.get("cortes",()))):
            continue
        measured=_poses(a,w,ids,shot,zoom,cam,center)
        if measured is None:
            continue
        pos,rot,scale=measured
        inside=np.arange(start,stop)
        other=_scene_scale(a,inside-first,shot)
        if other is None:
            continue
        scales=np.r_[scale,other]
        if np.max(scales)>1.07*np.min(scales):
            continue
        unit=radius*np.median(scale)
        pred=(motion(pos,rot,len(inside),unit,fps) if supported else _outbound(pos,rot,unit,len(inside)))
        if pred is None:
            continue
        x,r,conf=pred
        tr=cam[inside].transpose(0,2,1)
        t=(tr@(x-center[inside])[...,None])[...,0]/other[:,None]
        if np.min(t[:,2])<=radius or not np.isfinite(t).all():
            continue
        R=tr@r
        if not supported:
            # The projected centre must continue out of the same field of view.
            dim=np.asarray(data["tamanho"],float)
            uv=t[:,:2]/t[:,2:]*np.asarray(w["focal_px"])[inside,None]+dim/2
            margin=np.min(np.minimum(uv,dim-uv)/dim,axis=1)
            if np.any(np.diff(margin)>.003) or margin[-1]>.025:
                continue
        R[:,2]/=zoom[inside,None]
        t[:,2]/=zoom[inside]
        for k,j in enumerate(inside):
            out.append(dict(quadro=int(j),R=R[k].tolist(),t=t[k].tolist(),suporte=round(float(conf[k]),4),
                            fonte="retorno_verificado" if supported else "saida_prevista"))
    return out


def apply(data):
    result={}
    for key,a in data.get("areas",{}).items():
        try:
            rows=track(data,a)
            if rows:
                a["geometria"]["continuidade"]=rows
                result[key]=len(rows)
        except (ValueError,IndexError,KeyError,TypeError,OverflowError,ZeroDivisionError,np.linalg.LinAlgError) as exc:
            data.setdefault("avisos",[]).append("Continuidade 3D indisponível · "+type(exc).__name__)
    return result
