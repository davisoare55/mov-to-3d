"""Shape priors for segmented guides only. Raw tracking stays untouched."""
from pathlib import Path
import numpy as np
import cv2
from scipy.ndimage import median_filter, gaussian_filter1d
from scipy.spatial.transform import Rotation
from areas_progress import report


def laptop():
    keys=np.array([[x,y,z] for y,z in [(-.62,.16),(0,0),(0,-.68)] for x in (-.5,.5)])
    v=[]; faces=[]
    for a,b,delta in [(0,2,[0,0,.025]),(2,4,[0,.04,0])]:
        ring=keys[[a,a+1,b+1,b]]
        i=len(v)
        v.extend(ring);v.extend(ring+delta)
        faces.extend([[i+3,i+2,i+1,i],[i+4,i+5,i+6,i+7]])
        for j in range(4):
            k=(j+1)%4
            faces.append([i+j,i+k,i+4+k,i+4+j])
    return keys,np.array(v),faces


def smooth(samples):
    x=median_filter(samples,size=(3,1),mode='nearest')
    return gaussian_filter1d(x,.85,axis=0,mode='nearest')


def fit(data,a,masks):
    from areas_bottle import fit as bottle
    from areas_laptop import fit as panels
    n,h,w=masks.shape
    camera=data['mundo']
    scale=w/data['tamanho'][0]
    focal=np.asarray(camera['focal_px'])*scale
    shots=np.asarray(camera['tomada'])
    is_pc=a['nome']=='laptop'
    if is_pc:
        keys,v,faces=laptop()
        rows=[panels(m) for m in masks]
    else:
        if len(set(shots))!=1:return
        v,faces,rows=bottle(masks, fps=data["fps"])
    R=np.tile(np.eye(3),(n,1,1));t=np.zeros((n,3))
    supported=np.zeros(n,bool)
    for i,row in enumerate(rows):
        if row is None or not np.isfinite(row).all():continue
        f=focal[i]
        if is_pc:
            K=np.array([[f,0,w/2],[0,f,h/2],[0,0,1.]])
            ok,r,u=cv2.solvePnP(keys,np.asarray(row,float),K,None,flags=cv2.SOLVEPNP_SQPNP)
            if not ok or u[2,0]<.7:continue
            err=np.linalg.norm(cv2.projectPoints(keys,r,u,K,None)[0][:,0]-row,axis=1)
            if err.mean()>.15*np.linalg.norm(np.ptp(row,axis=0)):continue
            R[i]=cv2.Rodrigues(r)[0];t[i]=u[:,0]
        else:
            x,y,height,angle=row
            R[i]=Rotation.from_euler('z',-angle).as_matrix()
            t[i]=[(x-w/2)/height,(y-h/2)/height,f/height]
        supported[i]=True
    ids=np.flatnonzero(supported)
    if len(ids)<max(4,n*.35):return
    # Interpolate only short losses in the same shot, in image coordinates.
    good=np.zeros(n,bool)
    for group in np.split(ids,np.flatnonzero((np.diff(ids)>max(2,data['fps']*.75))|(np.diff(shots[ids])!=0))+1):
        if len(group)<3:continue
        frames=np.arange(group[0],group[-1]+1)
        q=Rotation.from_matrix(R[group]).as_quat()
        q[1:]*=np.cumprod(np.where((q[1:]*q[:-1]).sum(1)<0,-1,1))[:,None]
        p=t[group].copy()
        p[:,:2]*=focal[group,None]/p[:,2:]
        p[:,2]=np.log(p[:,2])
        values=smooth(np.stack([np.interp(frames,group,c) for c in np.c_[p,q].T],1))
        rot=values[:,3:]
        if np.any(np.linalg.norm(rot,axis=1)<.1):continue
        R[frames]=Rotation.from_quat(rot).as_matrix()
        t[frames,2]=np.exp(values[:,2])
        t[frames,:2]=values[:,:2]*t[frames,2:]/focal[frames,None]
        good[frames]=True
    if not good.any():return
    ref=np.asarray(a['t'],float)[:,2]
    valid=good & (ref>0)
    if not valid.any():return
    size=np.median(ref[valid]/t[valid,2])
    a['geometria']=dict(metodo='paineis' if is_pc else 'perfil',estimada=True,
        vertices=(v*size).tolist(),faces=faces,R=R.tolist(),t=(t*size).tolist(),
        quadros_interpolados=np.flatnonzero(good & ~supported).tolist(),
        sem_suporte=np.flatnonzero(~good).tolist(),ajustes=int((good & supported).sum()))


def attach(data,cache):
    if not cache:return
    for a in data['areas'].values():
        q=a.get('recorte')
        if (not q or a.get('nome') not in ('bottle','laptop') or not a.get('geometria')
                or a.get('forma_rigida')=='cilindro' or any(x.get('estado')=='fixo' for x in a.get('fixo',[]))):continue
        file=Path(cache)/Path(q['arquivo']).name
        if not file.is_file():continue
        report('Ajuste por silhuetas · '+a['nome']+'|Silhouette fit · '+a['nome'])
        try:
            w,h=q['lados']
            with np.load(file,allow_pickle=False) as z:
                bits=z[q['parte']]
            if len(bits)!=data['quadros'] or len(a['t'])!=len(bits):continue
            fit(data,a,np.unpackbits(bits,axis=1,count=w*h).reshape(-1,h,w))
        except (ValueError,KeyError,OSError,cv2.error,IndexError,np.linalg.LinAlgError) as exc:
            data.setdefault('avisos',[]).append('Ajuste por silhueta indisponível · '+a['nome']+' · '+type(exc).__name__)
