"""Polimento local, antes de derivar coordenadas de mundo. Nunca atravessa cortes."""
import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.spatial import cKDTree

def norm(x):
    return np.linalg.norm(x,axis=-1)

def spikes(x, valid, shots, rotation=False):
    """Procura duas acelerações opostas separadas por 1 ou 2 quadros."""
    x=np.asarray(x,float)
    if len(x)<12:return
    ok=np.asarray(valid,bool)&np.isfinite(x).reshape(len(x),-1).all(1)
    if rotation:
        z=R.from_matrix(np.where(ok[:,None,None],x,np.eye(3)))
        v=(z[:-1].inv()*z[1:]).as_rotvec()
    else:v=np.diff(x,axis=0)
    dv=np.diff(v,axis=0)
    found=[]
    for n in (1,2):
        i=np.arange(5,len(x)-n-5);j=i+n
        good=ok[i[:,None]+np.arange(-5,n+5)].all(1)&(shots[i-5]==shots[j+4])
        scale=np.maximum(np.median(norm(dv[i[:,None]+[-5,-4,-3,n+1,n+2,n+3]]),1),.005 if rotation else .001)
        u=v[i-1]-v[i-2];b=v[j-1]-v[j]
        score=np.minimum(norm(u),norm(b))/scale
        good &= (score>5)&((u*b).sum(1)<-.72*norm(u)*norm(b))&(norm(u+b)<4*scale)
        found.extend(zip(score[good],i[good],j[good]))
    used=set()
    for score,l,r in sorted(found,reverse=True):
        if used.intersection(range(l-1,r+1)):continue
        used.update(range(l,r))
        w=np.arange(1,r-l+1)[:,None]/(r-l+1)
        if rotation:
            d=(z[l-1].inv()*z[r]).as_rotvec()
            p=(z[l-1]*R.from_rotvec(w*d)).as_matrix()
        else:p=(1-w)*x[l-1]+w*x[r]
        yield l,r,p,float(score)

def project(p,f,c):
    return c+f*p[...,:2]/np.maximum(p[...,2:],1e-7)

def refine(out,lens,background):
    log=[]
    cam=out.get("Camera",{})
    zoom=np.asarray(cam.get("zoom",np.ones(len(cam.get("estado",[])))))
    def mark(name,key,i,a):
        log.append([name,key,int(i+a.get("inicio",0))])
        a["estado"][i]="estimada"
    for name,a in out.items():
        if "estado" not in a or len(a["estado"])<12:continue
        start=int(a.get("inicio",0));n=len(a["estado"])
        shots=np.searchsorted(lens.cuts,start+np.arange(n),side="right")
        valid=np.isin(a["estado"],["medida","detectada","estimada"])
        a["estado"]=list(a["estado"])
        if "pontos3d" in a and "pontos2d" in a:
            x=np.array(a["pontos3d"],float);u=np.asarray(a["pontos2d"],float)
            if x.ndim!=3 or x.shape[:2]!=u.shape[:2]:continue
            vis=np.asarray(a.get("visivel",np.ones(x.shape[:2])),bool)&valid[:,None]&(x[:,:,2]>0)
            links={b:h for h,b in a.get("ossos",[])}
            if x.shape[1]==21:links={j:(j-1 if (j-1)%4 else 0) for j in range(1,21)}
            y=x.copy()
            for j in range(x.shape[1]):
                for l,r,p,_ in spikes(x[:,j],vis[:,j],shots):
                    for i,q in enumerate(p,l):
                        w=(i-l+1)/(r-l+1);choices=[q];h=links.get(j)
                        if h is not None and vis[l-1:r+1,h].all():
                            rel=x[[l-1,r],j]-x[[l-1,r],h]
                            bone=x[i,h]+(1-w)*rel[0]+w*rel[1]
                            choices.extend([bone,(bone+q)/2])
                            if name=="Corpo" and x.shape[1]==33:
                                ids=[k for k in range(27,33) if (j<25 or k%2!=j%2) and vis[l-2:r+2,k].all()]
                                if ids:
                                    feet=x[:,ids].copy()
                                    if "t" in cam and "R" in cam:
                                        sl=slice(start,start+n)
                                        feet[:,:,2]*=zoom[sl,None]
                                        feet=(feet-np.asarray(cam["t"])[sl,None])@np.asarray(cam["R"])[sl]
                                    stable=(norm(feet[l-1]-feet[l-2])<.05)&(norm(feet[r+1]-feet[r])<.05)&(norm(feet[r]-feet[l-1])<.05*(r-l+1))
                                    if stable.any():
                                        delta=feet[i]-(1-w)*feet[l-1]-w*feet[r]
                                        shift=delta[stable].mean(0)
                                        if "t" in cam and "R" in cam:
                                            shift=cam["R"][i+start]@shift
                                            shift[2]/=zoom[i+start]
                                        s=q+shift
                                        choices.extend([s,(s+bone)/2])
                            length=norm(rel).mean()
                            d=np.array(choices)-x[i,h]
                            choices.extend(x[i,h]+d*length/np.maximum(norm(d)[:,None],1e-8))
                            choices=[pt for pt in choices if abs(norm(pt-x[i,h])-length)<=max(.005,.12*length)]
                        if not choices:continue
                        points=np.asarray(choices)
                        errors=norm(project(points,lens.f,lens.c)-u[i,j])
                        old=norm(project(x[i,j],lens.f,lens.c)-u[i,j])
                        best=errors.argmin()
                        if points[best,2]>0 and errors[best]+.5<.85*old:
                            y[i,j]=points[best];mark(name,str(j),i,a)
            a["pontos3d"]=y
        if "R" not in a or "t" not in a:continue
        boxes={int(row[0]):np.asarray(row[1:5]).reshape(2,2).mean(0) for row in a.get("caixas",[])}
        for key in ("t","R"):
            x=np.array(a[key],float)
            if len(x)!=n:continue
            for l,r,p,score in spikes(x,valid,shots,key=="R"):
                for i,new in enumerate(p,l):
                    if name=="Camera":
                        if "X" not in a or background is None:continue
                        obs=background["tracks"][background["cls"]==0,i]
                        X=np.asarray(a["X"])
                        if len(obs)!=len(X):continue
                        def residual(t,rot):
                            pts=X@rot.T+t
                            return norm(project(pts,lens.f*zoom[i],lens.c)-obs)
                        before=residual(a["t"][i],a["R"][i])
                        after=residual(new,a["R"][i]) if key=="t" else residual(a["t"][i],new)
                        mask=np.isfinite(before+after)
                        if mask.sum()<12 or np.median(after[mask])+.1>=.9*np.median(before[mask]):continue
                        a["d"][:,i]=after
                        a["erro_px"][i]=float(np.median(after[mask]))
                    elif key=="t" and "centro" in a and i in boxes:
                        old=np.asarray(a["centro"][i]);candidate=old+new-x[i]
                        if candidate[2]<=0:continue
                        e=norm(project(np.array([old,candidate]),lens.f,lens.c)-boxes[i])
                        if not e[1]+1<.8*e[0]:continue
                        a["centro"][i]=candidate
                    else:
                        # Sem correspondência independente: só reparar estimativas muito discrepantes.
                        if score<9 or a["estado"][i]!="estimada":continue
                        if "centro" in a:
                            offset=np.asarray(a["centro"][i])-a["t"][i]
                            a["centro"][i]=new+offset if key=="t" else a["t"][i]+new@x[i].T@offset
                    x[i]=new;mark(name,key,i,a)
            a[key]=x
    return log

def mesh(z,shots):
    """Só reconstrói a malha completa se a maioria das juntas saltou junto."""
    frames=z["linhas"][:,0].astype(int)
    groups=np.cumsum(np.r_[0,(np.diff(frames)!=1)|(np.diff(np.asarray(shots)[frames])!=0)])
    votes={}
    for joint in z["juntas"].transpose(1,0,2):
        for l,r,_,_ in spikes(joint,np.ones(len(frames),bool),groups):
            votes[l,r]=votes.get((l,r),0)+1
    corrected=[]
    for (l,r),count in sorted(votes.items(),key=lambda row:-row[1]):
        if count<=z["juntas"].shape[1]//2 or any(int(f) in corrected for f in frames[l-1:r+1]):continue
        pose=z["pose"]
        left=R.from_quat(pose[l-1,:,3:7]);right=R.from_quat(pose[r,:,3:7])
        for i in range(l,r):
            w=(i-l+1)/(r-l+1)
            for key in ("juntas","malha","pose","origin"):
                a=z[key];a[i]=(1-w)*a[l-1]+w*a[r]
            pose[i,:,3:7]=(left*R.from_rotvec(w*(left.inv()*right).as_rotvec())).as_quat()
            corrected.append(int(frames[i]))
    return corrected

def audit(d,b,lo,hi):
    """Distância de alvos ao suporte móvel. Não usa superfícies inventadas."""
    cloud=b.get("brief")
    if not cloud or "label" not in cloud:return {"quadros":0}
    m=d["mundo"];samples=[]
    for i in range(lo,hi):
        dt=i-lo-cloud["born"]
        good=(cloud["label"]>0)&(cloud["opacity"]*np.exp(-.5*(dt/np.maximum(cloud["life"],1e-6))**2)>.05)
        if not good.any():continue
        targets=[]
        for a in d["areas"].values():
            j=i-int(a.get("inicio",0))
            if not 0<=j<len(a.get("estado",[])) or a["estado"][j]=="ausente":continue
            k=np.asarray(a.get("fator_apoio",[]))      # mesma posição que o app desenha
            k=(k[j] if len(k)>j else 1)*next((r["fator"] for r in a.get("ajuste_cenario") or [] if r["aplicado"] and r["tomada"]==m["tomada"][i]),1)
            if "centro" in a:targets.append(np.array(a["centro"][j],float)*k)
            elif a.get("tipo")=="corpo":targets.extend(np.array(a["pontos3d"][j],float)*k)
        if not targets:continue
        points=np.asarray(targets,float)
        points=points[np.isfinite(points).all(1)&(points[:,2]>0)]
        if not len(points):continue
        points[:,2]*=m["focal_px"][i]/d["focal_px"]
        world=points@np.asarray(m["rotacao_camera"][i]).T+m["origem_camera"][i]
        xyz=cloud["xyz"][good]+cloud["v"][good]*dt[good,None]
        samples.append(float(np.median(cKDTree(xyz).query(world)[0])))
    if not samples:return {"quadros":0}
    median=float(np.median(samples))
    threshold=median+max(.03,6*1.4826*np.median(np.abs(np.array(samples)-median)))
    return {"quadros":len(samples),"distancia_mediana":median,
            "divergencias":int(np.count_nonzero(np.array(samples)>threshold))}
