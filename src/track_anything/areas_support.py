"""Transferência conservadora do movimento em pixels entre alvos próximos."""
import numpy as np


def share(areas, focal, cuts=()):
    tracks = {}
    for key,a in areas.items():
        if a.get("tipo")!="objeto" or "centro" not in a or not len(a.get("caixas",[])):
            continue
        p=np.asarray(a["centro"],float)
        if p.ndim!=2 or len(p)!=len(a["estado"]):continue
        boxes=np.asarray(a["caixas"],float)
        radius=np.median(np.linalg.norm(boxes[:,3:5]-boxes[:,1:3],axis=1))/2
        uv=focal*p[:,:2]/np.maximum(p[:,2:],1e-6)
        tracks[key]=(uv,(np.array(a["estado"])=="medida") & (p[:,2]>0) & np.isfinite(uv).all(1),radius)
    for key,(x,ok,r) in tracks.items():
        a=areas[key]
        state=np.array(a["estado"])
        shot=np.searchsorted(cuts,np.arange(len(x)),side="right")
        edges=np.flatnonzero(np.diff(np.r_[False,state=="estimada",False]))
        for lo,hi in edges.reshape(-1,2):
            if not lo or hi>=len(x) or hi-lo>5 or not(ok[lo-1] and ok[hi]) or shot[lo-1]!=shot[hi]:continue
            t=np.arange(lo,hi)
            w=((t-lo+1)/(hi-lo+1))[:,None]
            best=None
            for other,(y,seen,s) in tracks.items():
                if other==key or len(y)!=len(x) or not seen[lo-1:hi+1].all():continue
                near=np.linalg.norm(x-y,axis=1)<1.35*(r+s)
                valid=near & seen & ok & (shot==shot[lo])
                if not(valid[lo-1] and valid[hi]):continue
                # Ocultar centros medidos em janelas vizinhas e comparar à interpolação.
                j=np.flatnonzero(valid[1:-1]&valid[:-2]&valid[2:])+1
                j=j[abs(j-lo)<=35]
                if len(j)<10:continue
                residual=lambda u:u[j]-(u[j-1]+u[j+1])/2
                dx,dy=residual(x),residual(y)
                err=lambda z:float(np.mean(np.linalg.norm(z,axis=1)))
                before,after=err(dx),err(dx-.5*dy)
                if after>=.9*before or after>=before-.05:continue
                delta=.5*(y[t]-(1-w)*y[lo-1]-w*y[hi])
                if np.max(np.linalg.norm(delta,axis=1))>r*.15:continue
                if best is None or after<best[0]:best=after,other,delta,before
            if best is None:continue
            after,other,delta,before=best
            shift=delta*np.asarray(a["centro"])[t,2:3]/focal
            for field in ("centro","t"):
                if field in a:
                    value=np.array(a[field],float,copy=True)
                    value[t,:2]+=shift
                    a[field]=value
            a.setdefault("apoios_movimento",[]).append(dict(fonte=other,inicio=int(lo),fim=int(hi-1),teste_px=[before,after]))
