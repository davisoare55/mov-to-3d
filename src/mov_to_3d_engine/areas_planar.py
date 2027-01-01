"""Metric-up-to-scale planar measurements shared by surfaces and sub-surfaces.

The image transform, the rigid interpretation and the optional parent-relative
transform are separate. A planar homography alone never sets metric distance.
No interpolation, extrapolation from a parent, mask-only pose or cross-cut fit.
"""
from dataclasses import dataclass
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

BAD=(ValueError,KeyError,IndexError,TypeError,ZeroDivisionError,OverflowError,
     FloatingPointError,np.linalg.LinAlgError,cv2.error)


def area(q):
    return abs(cv2.contourArea(np.asarray(q,np.float32)))


def project(q,H):
    a=np.asarray(q,float)
    p=a@H[:2,:2].T+H[:2,2]
    d=a@H[2,:2]+H[2,2]
    if np.min(np.abs(d))<1e-7 or np.min(d)*np.max(d)<0:
        raise ValueError("horizon")
    return p/d[:,None]


def quad_ok(q,image,least=14.):
    w,h=image
    if np.shape(q)!=(4,2) or not np.isfinite(q).all() or np.max(np.abs(q))>6*max(w,h):
        return False
    a=np.roll(q,-1,axis=0)-q
    b=np.roll(a,-1,axis=0)
    length=np.linalg.norm(a,axis=1)
    return bool(length.min()>=least and length.max()<=3*max(w,h)
                and np.min((a[:,0]*b[:,1]-a[:,1]*b[:,0])/(length*np.roll(length,-1)))>.065
                and area(q)>=2*least**2 and np.all(q.max(0)>0) and np.all(q.min(0)<[w,h]))


def unit(q):
    length=np.linalg.norm(q)
    if not np.isfinite(length) or length<1e-9:
        raise ValueError("normal")
    return q/length


def rays(q,K):
    return np.column_stack((q,np.ones(len(q))))@np.linalg.inv(K).T


def square(q):
    return cv2.getPerspectiveTransform(np.float32([[0,0],[1,0],[1,1],[0,1]]),np.float32(q))


def normal_for_rectangle(q,K):
    """A rectangle prior is allowed only for a bounded face with orthogonal edges."""
    P=np.linalg.inv(K)@square(q)
    x,y=unit(P[:,0]),unit(P[:,1])
    if abs(np.dot(x,y))>.155:
        return None
    n=unit(np.cross(x,y))
    gain=rays(q,K)@n
    if np.min(gain)<.125 or np.ptp(gain)>2.8*np.min(gain):
        return None
    return n


def consensus_normal(measures,K,anchor):
    """Local plane normal for an arbitrary rectangular *selection* on a slanted surface.
    Distinct views must agree on one of the homography decompositions.
    """
    votes=[]
    keys=sorted(measures)
    for j in np.linspace(0,len(keys)-1,min(28,len(keys)),dtype=int):
        i=keys[j]
        if i==anchor:
            continue
        A=np.linalg.solve(K[i],measures[i].H@K[anchor])
        s=np.linalg.svd(A,compute_uv=False)
        if s[-1]<1e-8 or s[0]/s[-1]<1.035:
            continue
        count,_,_,ns=cv2.decomposeHomographyMat(A,np.eye(3))
        group=[]
        for n in ns[:count]:
            z=n.reshape(3)
            if z[2]>.13 and np.isfinite(z).all():
                group.append(unit(z))
        if group:
            votes.append(np.array(group))
    if len(votes)<4:
        return None
    candidates=np.vstack(votes)
    distances=np.stack([np.min(np.linalg.norm(group[None]-candidates[:,None],axis=2),axis=1) for group in votes])
    i=np.argmin(np.mean(np.minimum(distances,.16),axis=0))
    close=[g[(g@candidates[i]).argmax()] for g,dist in zip(votes,distances[:,i]) if dist<.115]
    if len(close)<max(4,.60*len(votes)):
        return None
    winner=unit(np.median(np.array(close),axis=0))
    rivals=np.linalg.norm(candidates-winner,axis=1)>.22
    if rivals.any() and np.sum(distances[:,rivals]<.115,axis=0).max()>=.94*len(close):
        return None
    return winner


@dataclass
class Observation:
    H: np.ndarray
    source: np.ndarray
    image: np.ndarray
    control: np.ndarray
    error: float
    span: float
    recovered: bool=False


def measure(q,x,y,ids,image,tolerance=1.55):
    """Fit on a spatial sample and reserve independent observed correspondences."""
    x,y=np.asarray(x,float),np.asarray(y,float)
    ids=np.asarray(ids,int)
    if (len(ids)<14 or x.shape!=y.shape or x.shape!=(len(ids),2)
            or not np.isfinite(x).all() or not np.isfinite(y).all()):
        return None
    # The split depends only on feature index, before any robust fit.
    held=(ids%5)==2
    if (~held).sum()<10 or held.sum()<3:
        return None
    H,inlier=cv2.findHomography(x[~held],y[~held],cv2.RANSAC,tolerance,maxIters=1100,confidence=.997)
    if H is None or inlier is None or inlier.sum()<9 or inlier.mean()<.51 or not np.isfinite(H).all():
        return None
    train=np.flatnonzero(~held)[inlier.ravel()!=0]
    # Use normalized, symmetric coverage rather than trusting a feature clump.
    local=project(x,np.linalg.inv(square(q)))
    xy=local[train]
    span=area(cv2.convexHull(np.float32(xy)).reshape(-1,2))
    if span<.104 or np.any(np.ptp(xy,axis=0)<.36):
        return None
    H,_=cv2.findHomography(x[train],y[train],0)
    if H is None or not np.isfinite(H).all():
        return None
    panel=project(q,H)
    if not quad_ok(panel,image,least=8.) or not .035<area(panel)/area(q)<14.:
        return None
    errors=np.linalg.norm(project(x,H)-y,axis=1)
    if np.median(errors[held])>tolerance or np.percentile(errors[held],70)>2.2*tolerance:
        return None
    control=held&(errors<2.2*tolerance)
    if control.sum()<3:
        return None
    keep=np.zeros(len(ids),bool);keep[train]=True;keep|=control
    if (np.min(np.ptp(local[control],axis=0))<.12 or np.max(np.ptp(local[control],axis=0))<.31):
        return None
    return Observation(H,x[keep],y[keep],control[keep],float(np.median(errors[held])),float(min(span,1.)))


def plane(q,K,normal,z):
    if normal is None or not .0001<z<1e4:
        return None
    direction=rays(q,K)
    n=unit(normal)
    den=direction@n
    if den.min()<.07 or den.max()>4*den.min():
        return None
    dist=float(direction.mean(0)@n)*z
    v=direction*(dist/den)[:,None]
    c=v.mean(0)
    dx=unit(v[1]-v[0])
    basis=np.column_stack((dx,unit(np.cross(n,dx)),n))
    local=(v-c)@basis
    local[:,2]=0
    return (c,basis,local,dist)


def pose(opts,obs,K0,K,q,previous=None,anchor=False):
    """Disambiguate the two IPPE branches using validation pixels, depth and continuity."""
    center,basis,V,distance=opts
    rays0=rays(obs.source,K0)
    den=rays0@basis[:,2]
    if np.min(den)<.05:
        return None
    features=(rays0*(distance/den)[:,None]-center)@basis
    features[:,2]=0
    valid=obs.control
    x=np.ascontiguousarray(features[~valid],float)
    y=np.ascontiguousarray(obs.image[~valid],float)
    if len(x)<8 or valid.sum()<3:
        return None
    candidates=[]
    if anchor:
        pairs=[(cv2.Rodrigues(basis)[0],center[:,None].copy())]
    else:
        _,rr,tt,_=cv2.solvePnPGeneric(x,y,K,None,flags=cv2.SOLVEPNP_IPPE)
        pairs=list(zip(rr,tt))
    target=project(q,obs.H)
    for r,t in pairs:
        if not np.isfinite([r,t]).all():
            continue
        if not anchor:
            r,t=cv2.solvePnPRefineLM(x,y,K,None,r.copy(),t.copy(),
                                       criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,12,1e-8))
        A=cv2.Rodrigues(r)[0];pos=t.ravel()
        p=V@A.T+pos
        if not np.isfinite(p).all() or p[:,2].min()<=1e-4 or np.dot(A[:,2],unit(pos))<.055:
            continue
        xy=features[valid]@A.T+pos
        if np.min(xy[:,2])<=0:
            continue
        proj=xy@K.T
        err=np.linalg.norm(proj[:,:2]/proj[:,2:]-obs.image[valid],axis=1)
        cam=p@K.T
        uv=cam[:,:2]/cam[:,2:]
        drift=np.linalg.norm(uv-target,axis=1)
        if (np.median(err)>1.85 or np.percentile(err,80)>3.6 or
                np.max(drift)>max(2.8,np.sqrt(area(target))*.037)):
            continue
        fit=np.median(err)+.16*np.mean(drift)
        penalty=0.
        if previous is not None:
            gap,old_r,old_p=previous
            change=Rotation.from_matrix(A@old_r.T).magnitude()
            if gap<4 and (change>.41*gap or abs(np.log(pos[2]/old_p[2]))>.35*gap):
                continue
            penalty=.45*min(change/max(gap,1),1.)
        candidates.append((float(fit+penalty),A,pos,p,uv,float(np.median(err))))
    if not candidates:
        return None
    candidates.sort(key=lambda item:item[0])
    best=candidates[0]
    if len(candidates)>1:
        a,b=candidates[:2]
        change=Rotation.from_matrix(a[1]@b[1].T).magnitude()
        if b[0]-a[0]<.075 and change>.21:
            return None
    return best[1:]


def decompose(measures,K,ref,q,z,normal=None,rectangular=True):
    if ref not in measures or len(measures)<3:
        return {},None
    if normal is None and rectangular:
        normal=normal_for_rectangle(q,K[ref])
    if normal is None:
        normal=consensus_normal(measures,K,ref)
    model=plane(q,K[ref],normal,z)
    if model is None:
        return {},None
    poses={}
    for direction in (1,-1):
        previous=None
        for i in sorted((t for t in measures if (t-ref)*direction>=0),reverse=direction<0):
            try:
                item=pose(model,measures[i],K[ref],K[i],q,None if previous is None else
                          (abs(i-previous[0]),*previous[1:]),i==ref)
            except BAD:
                item=None
            if item is not None:
                poses[i]=item
                previous=(i,item[0],item[1])
    return poses,model



def fixed_model(observations,K,B,C,ref,q,support):
    """Recover the plane's inverse depth in camera-map units by multi-view parallax.
    A screen or paper moving independently must fail held-out reprojection even
    if it occupied most of the parent at the reference time.
    """
    if B is None or C is None or support is None or not support[ref]:
        return None
    good=sorted(t for t in observations if t!=ref and support[t])
    if len(good)<6:
        return None
    mats=[];rhs=[];groups=[]
    for k in np.unique(np.linspace(0,len(good)-1,min(42,len(good)),dtype=int)):
        t=good[k];obs=observations[t]
        W=B[t].T@B[ref]
        delta=B[t].T@(C[ref]-C[t])
        x=rays(obs.source,K[ref])
        target=obs.image
        p=x@W.T@K[t].T
        v=K[t]@delta
        # Eliminate projective depth without fitting the check points.
        A=x[:,None,:]*(v[:2]-target*v[2])[:,:,None]
        y=target*p[:,2:]-p[:,:2]
        ids=np.flatnonzero(~obs.control)[::max(1,len(x)//60)]
        mats.append(A[ids].reshape(-1,3));rhs.append(y[ids].ravel())
        groups.append((y[obs.control],A[obs.control],target[obs.control]))
    A=np.vstack(mats);y=np.concatenate(rhs)
    if np.percentile(np.abs(y),80)<2.5:
        return None
    w=np.ones(len(y))
    for _ in range(5):
        z,_,rank,s=np.linalg.lstsq(A*w[:,None],y*w,rcond=None)
        if rank<3 or s[-1]/s[0]<.002:
            return None
        w=1/np.sqrt(1+((A@z-y)/1.5)**2)
    inv=rays(q,K[ref])@z
    if not np.isfinite(inv).all() or inv.min()<1.e-4 or inv.max()>1.e4 or inv.max()>3*inv.min():
        return None
    tests=[np.median(np.linalg.norm(m@z-b,axis=1)) for b,m,_ in groups]
    if np.median(tests)>.92 or np.percentile(tests,90)>1.7:
        return None
    model=plane(q,K[ref],z,1./np.mean(inv))
    if model is None:
        return None
    c,basis,V,dist=model
    return model,(V@basis.T+c)@B[ref].T+C[ref],B[ref]@basis,z


def fixed_pose(model,obs,t,K,B,C,ref):
    """The camera map is a proposal. The current pixels make the decision."""
    (_,_,local,_),world,basis,z=model
    r=B[t].T@basis
    p=(world-C[t])@B[t];c=p.mean(0)
    if p[:,2].min()<=1e-5 or c@r[:,2]<=.06*np.linalg.norm(c):
        return None
    proj=p@K[t].T
    uv=proj[:,:2]/proj[:,2:]
    x=rays(obs.source,K[ref]);inv=x@z
    if inv.min()<1e-5:
        return None
    xyz=((x/inv[:,None])@B[ref].T+C[ref]-C[t])@B[t]
    proj=xyz@K[t].T
    if proj[:,2].min()<1e-5:
        return None
    err=np.linalg.norm(proj[:,:2]/proj[:,2:]-obs.image,axis=1)
    held=np.median(err[obs.control])
    if held>1.35 or np.percentile(err,80)>2.25:
        return None
    return r,c,p,uv,float(held)


def stabilize(patch,observations,K,B,C,support,lo,hi,masks=None):
    """Fixed surfaces may return after a long absence, even with little texture."""
    ref=patch.ref
    model=fixed_model(observations,K,B,C,ref,patch.q,support)
    if model is None:
        return {},None
    table={}
    for t in range(lo,hi):
        if not support[t]:
            continue
        try:
            obs=observations.get(t)
            if obs is None:
                p=(model[1]-C[t])@B[t]
                if p[:,2].min()<=1.e-5:
                    continue
                uv=p@K[t].T
                obs=patch.propose(t,uv[:,:2]/uv[:,2:],masks(t) if masks else None)
                if obs is None:
                    continue
                obs.recovered=True
            fit=fixed_pose(model,obs,t,K,B,C,ref)
            if fit is not None:
                table[t]=fit
                observations[t]=obs
        except BAD:
            continue
    if ref not in table or len(table)<6 or len(table)<.88*len(observations):
        return {},None
    return table,model[0]


def region(poses,model,ref,q,K):
    """Restrict a verified physical surface to an interior selection or sub-plane."""
    if ref not in poses or model is None:
        return {},None
    inner=plane(q,K[ref],model[1][:,2],model[3]/float(rays(q,K[ref]).mean(0)@model[1][:,2]))
    if inner is None:
        return {},None
    c,U,V,_=inner
    shift=model[1].T@(c-model[0])
    relative=model[1].T@U
    out={}
    for i,(A,pos,_,_,error) in poses.items():
        r=A@relative;center=A@shift+pos
        xyz=V@r.T+center
        if np.min(xyz[:,2])<=1e-5:
            continue
        uv=xyz@K[i].T
        out[i]=(r,center,xyz,uv[:,:2]/uv[:,2:],error)
    return out,inner
