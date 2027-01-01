"""Untextured leaves and panels. Fit real image edges, never the mask alone.

An object outline only chooses the search bands. Independent stripes are kept
out of each line fit. The camera pose is accepted only if all four sides retain
support, the same polarity and a consistent projected physical rectangle.
"""
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import areas_planar as P


@dataclass
class Side:
    line: np.ndarray
    pixels: np.ndarray
    control: np.ndarray
    sign: int
    strength: float
    coverage: float
    def residual(self,a,b):
        normal=P.unit(b-a)[::-1]*[1.,-1.]
        return (self.pixels-a)@normal


@dataclass
class Border:
    q: np.ndarray
    sides: tuple

    @property
    def control(self):
        return np.concatenate([s.control for s in self.sides])

    def errors(self,q):
        return np.concatenate([s.residual(a,b) for s,a,b in zip(self.sides,q,np.roll(q,-1,axis=0))])


@lru_cache(12)
def votes(radius):
    # Limit the angle compared to the proposed outline. No high-frequency
    # maxima are needed in the normal direction of an untextured sheet.
    grid=np.linspace(-radius,radius,2*radius+1)
    a,b=np.meshgrid(grid,grid)
    mask=np.abs(a-b)<min(21.,1.55*radius)
    x=np.linspace(.05,.95,78)
    s=(a[mask][:,None]*(1-x)+b[mask][:,None]*x).round().astype(int)
    return x,s+radius+3


def side(gray,a,b,sign=0):
    h,w=gray.shape
    length=np.linalg.norm(b-a)
    if length<44:
        return
    radius=min(17,max(5,int(.047*length)))
    along,idx=votes(radius)
    normal=P.unit(b-a)[::-1]*[1.,-1.]
    base=a+(b-a)*along[:,None]
    across=np.arange(-radius-3,radius+4)
    coords=base[:,None,:]+across[None,:,None]*normal
    src=cv2.remap(gray,coords.astype('f'),None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    f=cv2.GaussianBlur(src.astype('f'),(5,1),.91)
    diff=np.zeros_like(f)
    diff[:,2:-2]=f[:,4:]-f[:,:-4]
    valid=((coords>2)&(coords<[w-3,h-3])).all(2)
    diff[~valid]=0.
    ids=np.arange(len(base))
    check=ids%3==1
    sx=ids[~check];sy=idx[:,~check]
    hough=diff[sx,sy]
    candidates=[]
    for polar in ((sign,) if sign else (-1,1)):
        v=np.maximum(0.,polar*hough-1.1)
        v=v/(5.+v)+np.minimum(.45,v*.005)
        weight=.75+.25*np.exp(-((sy-radius-3)/7.)**2)
        count=(v*weight).mean(1)
        i=int(count.argmax())
        candidates.append((count[i],i,polar))
    level,i,polar=max(candidates)
    if level<.15:
        return
    # Re-localise a peak near the hypothesis, fitting only training stripes.
    pos=np.clip(idx[i,:,None]+np.arange(-4,5),0,diff.shape[1]-1)
    val=polar*diff[ids[:,None],pos]
    k=np.argmax(val,axis=1)
    j=pos[ids,k]
    strength=val[ids,k]
    ok=(strength>=2.9)&(k>0)&(k<8)
    if ok.sum()<15 or (ok&~check).sum()<10:
        return
    lower,center,upper=(polar*diff[ids,(j+d).clip(0,diff.shape[1]-1)] for d in (-1,0,1))
    offset=.5*(upper-lower)/np.maximum(.05,2*center-upper-lower)
    pixels=base+(j-radius-3+offset.clip(-.5,.5))[:,None]*normal
    train=ok&~check
    for _ in range(3):
        if train.sum()<10 or np.ptp(along[train])<.18:
            return
        p=pixels[train]
        u,v,x,y=cv2.fitLine(p.astype("f"),cv2.DIST_HUBER,1.45,.02,.01).ravel().astype(float)
        e=np.array([v,-u,y*u-x*v])
        r=np.abs(pixels@e[:2]+e[2])
        train=ok&~check&(r<2.25)
    held=ok&check
    if held.sum()<4 or np.ptp(along[held])<.16:
        return
    if np.median(r[held])>1.42 or np.percentile(r[held],80)>2.4:
        return
    seen=train|held
    return Side(e,pixels[seen],check[seen],int(polar),float(np.median(strength[seen])),float(np.ptp(along[train])))


def locate(gray,q,signs=(0,0,0,0)):
    q=np.asarray(q,float)
    if not P.quad_ok(q,gray.shape[::-1],44) or np.any(q<1) or np.any(q>=gray.shape[::-1]):
        return
    group=[]
    for a,b,sign in zip(q,np.roll(q,-1,axis=0),signs):
        s=side(gray,a,b,sign)
        if s is None:return
        group.append(s)
    if len(group)!=4 or sum(s.coverage>.47 for s in group)<3:
        return
    eq=np.array([s.line for s in group])
    p=np.cross(np.roll(eq,1,axis=0),eq)
    if np.min(np.abs(p[:,2]))<1e-4:
        return
    fit=p[:,:2]/p[:,2:]
    if not P.quad_ok(fit,gray.shape[::-1],42):
        return
    if np.max(np.linalg.norm(fit-q,axis=1))>min(30.,.13*np.sqrt(P.area(q))):
        return
    return Border(fit,tuple(group))


def fit(border,model,K,prior):
    """Constrain one 3D pose using signed line distances, not artificial corners."""
    _,_,V,_=model
    training=~border.control
    if np.sum(training)<31:
        return
    def view(x):
        a=cv2.Rodrigues(x[:3])[0]
        p=V@a.T+x[3:]
        u=p@K.T
        return a,p,u[:,:2]/np.maximum(u[:,2:],1.e-6)
    def loss(x):
        return border.errors(view(x)[-1])[training]
    old_r,old_c=prior[:2]
    x0=np.r_[cv2.Rodrigues(old_r)[0].reshape(3),old_c]
    out=least_squares(loss,x0,loss="soft_l1",f_scale=1.55,max_nfev=22,
                      x_scale='jac',ftol=1.e-6,gtol=1.e-6)
    a,p,q=view(out.x)
    if not np.isfinite(q).all() or p[:,2].min()<=.001:
        return
    c=out.x[3:]
    if (Rotation.from_matrix(a@old_r.T).magnitude()>.17 or abs(np.log(c[2]/old_c[2]))>.115
            or np.min(a[:,2]@P.rays(q,K).T)<.1):
        return
    if np.max(np.linalg.norm(q-border.q,axis=1))>min(20.,max(3.,.047*np.sqrt(P.area(q)))):
        return
    quality=[]
    for s,v,w in zip(border.sides,q,np.roll(q,-1,axis=0)):
        err=np.abs(s.residual(v,w))[s.control]
        quality.append(np.median(err))
        if np.median(err)>2.65 or np.percentile(err,80)>4.:
            return
    if np.mean(quality)>1.7:return
    return a,c,p,q,float(np.mean(quality))


def owned(mask,q):
    if mask is None or mask.ndim!=2:
        return False
    image=np.zeros_like(mask,np.uint8)
    cv2.fillConvexPoly(image,np.rint(q).astype("i"),1)
    a=np.count_nonzero(image)
    b=np.count_nonzero(mask)
    if a<1000 or b<1000:return False
    overlap=np.count_nonzero(mask&image)
    return overlap>=.75*max(a,b)


def recover(clip,mark,K,lo,hi):
    """A short verified run on a labelled, bounded object. Stop on loss.
    No extrapolation or long range identity transfer from blank paper alone.
    """
    if (mark.mask is None or not mark.hints or len(mark.hints)<3 or
            mark.crop is not None or not mark.bounded or not lo<=mark.ref<hi):
        return
    ref=mark.ref
    seed=locate(clip.gray[ref],mark.q)
    if seed is None or not owned(mark.mask(ref),seed.q):
        return
    normal=P.normal_for_rectangle(seed.q,K[ref])
    model=P.plane(seed.q,K[ref],normal,mark.extent)
    if model is None:return
    center,a,V,_=model
    signs=tuple(s.sign for s in seed.sides)
    poses={ref:(a,center,V@a.T+center,seed.q,0.)}
    observations={ref:seed}
    for step in (-1,1):
        prior=poses[ref]
        speed=np.zeros((4,2))
        for i in range(ref+step,hi if step==1 else lo-1,step):
            mask=mark.mask(i)
            if mask is None or not mask.any():break
            estimate=prior[3]+speed
            seeds=[estimate]
            if i in mark.hints:
                hint=min((np.roll(mark.hints[i],j,axis=0) for j in range(4)),key=lambda v:np.linalg.norm(v-estimate))
                if np.max(np.linalg.norm(hint-estimate,axis=1))<.145*np.sqrt(P.area(estimate)):
                    seeds.append(hint)
            best=None
            for q in seeds:
                try:
                    border=locate(clip.gray[i],q,signs)
                    if border is None or not owned(mask,border.q):continue
                    change=np.max(np.linalg.norm(border.q-estimate,axis=1))
                    if change>.118*np.sqrt(P.area(estimate)):continue
                    hit=fit(border,model,K[i],prior)
                    if hit is not None and (best is None or hit[-1]<best[-1][-1]):
                        best=border,hit
                        if hit[-1]<.88:break
                except P.BAD:
                    continue
            if best is None:break
            observations[i],poses[i]=best
            speed=.78*(poses[i][3]-prior[3])+.22*speed
            prior=poses[i]
    if len(poses)>=4:
        return observations,poses,model


def select(clip,mark,K,lo,hi):
    """Try bounded in-shot views. Refuse an isolated contour or a curved turn."""
    from dataclasses import replace
    if mark.mask is None or not mark.hints or not mark.bounded or mark.crop is not None:
        return
    frames=sorted(t for t in mark.hints if lo<=t<hi)
    if len(frames)<3:
        return
    indices=np.unique(np.linspace(0,len(frames)-1,min(7,len(frames)),dtype=int))
    best=None
    for t in dict.fromkeys([mark.ref]+[frames[i] for i in indices]):
        if best is not None and t in best[2]:
            continue
        try:
            job=replace(mark,ref=t,q=mark.hints[t])
            sol=recover(clip,job,K,lo,hi)
        except P.BAD:
            continue
        if not sol:continue
        evidence,poses,model=sol
        if best is None or len(poses)>len(best[2]):
            best=(job,evidence,poses,model)
        if len(poses)>=max(hi-lo-1,6):
            break
    return best
