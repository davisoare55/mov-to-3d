"""Local planar tracker with an immutable anchor and independent reacquisition.
Lucas-Kanade only proposes pixel correspondences. Every accepted frame is
checked against the original texture and spatially separate control features.
"""
from functools import lru_cache
import cv2
import numpy as np
import areas_planar as P


class Frames:
    def __init__(self,gray):
        self.gray=gray
        self.size=gray[0].shape[::-1]
        self.sift=cv2.SIFT_create(nfeatures=2200,contrastThreshold=.013)
        self.features=lru_cache(8)(self._features)
        self.small=lru_cache(3)(lambda i:cv2.pyrDown(self.gray[i]))

    def _features(self,i):
        pts,desc=self.sift.detectAndCompute(self.gray[i],None)
        return np.float32([k.pt for k in pts]).reshape(-1,2),desc


def bidirectional(a,b):
    if a is None or b is None or min(len(a),len(b))<10:
        return []
    def select(x,y):
        out={}
        for pair in cv2.BFMatcher().knnMatch(x,y,k=2):
            if len(pair)==2 and pair[0].distance < .76*pair[1].distance:
                out[pair[0].queryIdx]=pair[0].trainIdx
        return out
    ab=select(a,b);ba=select(b,a)
    return [(k,v) for k,v in ab.items() if ba.get(v)==k]


def warp(im,A,size):
    return cv2.warpPerspective(im,A,size,flags=cv2.WARP_INVERSE_MAP|cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT,borderValue=0)


def _score(x,y):
    a=x.astype(np.float32);b=y.astype(np.float32)
    a-=a.mean();b-=b.mean()
    den=np.sqrt(np.sum(a*a)*np.sum(b*b))
    return float(np.sum(a*b)/den) if den>1e-3 else -1.


def exposed(size,q,others):
    """Exclude nested moving faces from the parent's reference only.
    Containment masks features. It does not establish a physical link.
    """
    out=None
    for child in others:
        if not P.quad_ok(child,size) or P.area(child)>.80*P.area(q):
            continue
        # If the inner panels almost tile their container, keep exposed
        # structure at this level and suppress the moving details inside it.
        if any(P.area(p)<.70*P.area(child) and P.area(p)>.05*P.area(child)
               and cv2.intersectConvexConvex(np.float32(child),np.float32(p))[0]>.86*P.area(p)
               for p in others):
            continue
        overlap=cv2.intersectConvexConvex(np.float32(q),np.float32(child))[0]
        if overlap<.76*P.area(child):
            continue
        if out is None:
            out=np.ones(size[::-1],np.uint8)
        cv2.fillConvexPoly(out,np.rint(child).astype('i'),0)
    if out is None:
        return None
    return cv2.erode(out,np.ones((11,11),np.uint8))!=0


class Patch:
    def __init__(self,clip,ref,q,own=None):
        self.clip=clip;self.ref=ref;self.q=np.asarray(q,float)
        if not 0<=ref<len(clip.gray) or not P.quad_ok(self.q,clip.size):
            raise ValueError("unsupported mark")
        edge=np.linalg.norm(np.roll(self.q,-1,axis=0)-self.q,axis=1)
        scale=min(1.,420./edge.max())
        w,h=np.maximum(28,np.rint((edge[:2]+edge[2:])*.5*scale).astype(int))
        self.size=int(w+22),int(h+22)
        self.box=np.float32([[11,11],[w+11,11],[w+11,h+11],[11,h+11]])
        self.A=cv2.getPerspectiveTransform(self.box,self.q.astype("f"))
        self.own=own
        self.reference=self.rectify(ref,self.A)
        mask=np.zeros_like(self.reference);mask[15:-15,15:-15]=255
        if own is not None:
            full=warp(np.asarray(own,np.uint8)*255,self.A,self.size)
            mask[cv2.erode(full,np.ones((3,3),np.uint8))<235]=0
        if (mask!=0).sum()<250:
            raise ValueError("empty patch")
        data=self.reference[mask!=0]
        self.texture=np.percentile(data,85)-np.percentile(data,15)
        self.flat=self.texture<36
        self.base=self.contrast(self.reference)
        uv=cv2.goodFeaturesToTrack(self.base,230,.0028,max(3.3,.02*min(w,h)),mask=mask,blockSize=4)
        if uv is None or len(uv)<14:
            raise ValueError("not enough independent texture")
        self.uv=uv.reshape(-1,2)
        self.x=P.project(self.uv,self.A)
        self.ids=np.arange(len(uv))
        self.refmask=mask
        self.desc=None
        self.searches=0

    def rectify(self,i,A):
        # Low-pass before reducing: subpixel shifts in wood grain and ruled paper
        # otherwise dominate the image gradient and hide real translation.
        scale=P.area(P.project(self.box,A))/P.area(self.box)
        if scale>2.15:
            return warp(self.clip.small(i),np.diag([.5,.5,1.])@A,self.size)
        return warp(self.clip.gray[i],A,self.size)

    def contrast(self,frame):
        if not self.flat:
            return frame
        f=cv2.GaussianBlur(frame,(5,5),1.)
        slow=cv2.GaussianBlur(f,(0,0),5.)
        return cv2.addWeighted(f,3.0,slow,-3.0,128.)

    def propose(self,t,prior,own=None):
        """Warp current appearance back to the reference before solving flow."""
        if not P.quad_ok(prior,self.clip.size,least=7):
            return None
        T=cv2.getPerspectiveTransform(self.box,prior.astype('f'))
        now=self.contrast(self.rectify(t,T))
        p=self.uv.reshape(-1,1,2)
        last=min(2,max(0,int(np.log2(min(self.size)/34))))
        params=dict(winSize=(17,17),maxLevel=last,criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,22,.011))
        q,ok,_=cv2.calcOpticalFlowPyrLK(self.base,now,p,None,**params)
        if q is None:
            return None
        back,good,_=cv2.calcOpticalFlowPyrLK(now,self.base,q,None,**params)
        if back is None:
            return None
        reliable=(ok.ravel()==1)&(good.ravel()==1)&(np.linalg.norm((back-p)[:,0],axis=1)<1.14)
        next_xy=P.project(q[:,0],T)
        reliable&=(next_xy>2).all(1)&(next_xy<np.array(self.clip.size)-3).all(1)
        if own is not None:
            x,y=next_xy.round().astype(int).T
            reliable[reliable]&=own[y[reliable],x[reliable]]!=0
        if reliable.sum()<14:
            return None
        track=P.measure(self.q,self.x[reliable],next_xy[reliable],self.ids[reliable],self.clip.size)
        if track is None:
            return None
        # Photometry is checked in cells independent of fit features. Occluded
        # cells need not agree but the visible cells must span both dimensions.
        fine=self.rectify(t,track.H@self.A)
        check=cv2.GaussianBlur(self.reference,(5,5),1.) if self.flat else self.reference
        if self.flat:
            fine=cv2.GaussianBlur(fine,(5,5),1.)
        squares=[]
        width,height=self.size
        for i in range(4):
            for j in range(4):
                s=(slice(12+i*(height-24)//4,12+(i+1)*(height-24)//4),
                   slice(12+j*(width-24)//4,12+(j+1)*(width-24)//4))
                good=(self.refmask[s]>0)&(fine[s]!=0)
                if good.mean()<.32:
                    continue
                x,y=check[s][good],fine[s][good]
                if x.std()>=3.2 and _score(x,y)>.59:
                    squares.append((i,j))
        if len(squares)<4 or min(np.ptp(np.array(squares),axis=0))<1:
            return None
        return track

    def check_projection(self,t,uv):
        """Check a proposed warp on the selected interior, without fitting to it.
        All match points are held out here. Low-texture wood can support a known
        motion without having enough distinct features to fit eight parameters.
        Repeating parallel grain alone cannot supply the second direction.
        """
        if not P.quad_ok(uv,self.clip.size,least=8.):
            return None
        T=cv2.getPerspectiveTransform(self.box,uv.astype('f'))
        if not hasattr(self,'probe'):
            def low(x):
                a=cv2.GaussianBlur(x.astype('f'),(11,11),1.72)
                return np.uint8(np.clip((a-cv2.GaussianBlur(a,(0,0),6.))*7.0+128,0,255))
            a=low(self.reference)
            points=cv2.goodFeaturesToTrack(a,90,.014,7.,mask=self.refmask,blockSize=7)
            self.probe=(low,a,points)
        low,a,points=self.probe
        if points is None or len(points)<6:
            return None
        b=low(self.rectify(t,T))
        args=dict(winSize=(17,17),maxLevel=0,minEigThreshold=1e-5)
        y,good,_=cv2.calcOpticalFlowPyrLK(a,b,points,None,**args)
        if y is None:
            return None
        back,valid,_=cv2.calcOpticalFlowPyrLK(b,a,y,None,**args)
        if back is None:
            return None
        # Verify actual corner-like detail, not a uniform gradient or a
        # coincident moving mask. For labelled matches errors are sensor pixels.
        good=good.ravel().astype(bool)&valid.ravel().astype(bool)
        good&=np.linalg.norm((back-points)[:,0],axis=1)<.89
        uv0=points[:,0]
        dest=P.project(y[:,0],T)
        good&=(dest>4).all(1)&(dest<np.array(self.clip.size)-5).all(1)
        error=np.linalg.norm(dest-P.project(uv0,T),axis=1)
        plausible=good&(error<2.35)
        keep=[]
        for j in np.flatnonzero(plausible):
            x0,y0=uv0[j].round().astype(int)
            A=a[y0-7:y0+8,x0-7:x0+8]
            B=b[y0-7:y0+8,x0-7:x0+8]
            if A.std()>4. and _score(A,B)>.64:
                keep.append(j)
        if len(keep)<max(5,.22*len(points)) or len(keep)<.50*good.sum():
            return None
        xy=uv0[keep]
        span=P.area(cv2.convexHull(xy).reshape(-1,2))/P.area(self.box)
        if span<.076 or np.any(np.ptp(xy,axis=0)<.29*np.ptp(self.box,axis=0)):
            return None
        H=T@np.linalg.inv(self.A)
        return P.Observation(H,P.project(xy,self.A),dest[keep],np.ones(len(keep),bool),
                             float(np.median(error[keep])),float(span))

    def recover(self,t):
        if self.desc is None:
            ref=self.clip.gray[self.ref]
            mask=np.zeros_like(ref)
            cv2.fillConvexPoly(mask,self.q.round().astype('i'),255)
            if self.own is not None:
                mask[self.own==0]=0
            keys,desc=self.clip.sift.detectAndCompute(ref,mask)
            self.desc=(np.float32([x.pt for x in keys]).reshape(-1,2),desc)
        a,da=self.desc
        b,db=self.clip.features(t)
        match=bidirectional(da,db)
        self.searches+=1
        if len(match)<8:
            return None
        x,y=np.array(match).T
        H,m=cv2.findHomography(a[x],b[y],cv2.RANSAC,2.0)
        if H is None or m is None or m.sum()<7 or m.mean()<.65:
            return None
        return P.project(self.q,H)

    def track(self,lo,hi,masks=None,hints=None):
        if not 0<=lo<=self.ref<hi<=len(self.clip.gray):
            raise ValueError("invalid shot")
        result={self.ref:P.Observation(np.eye(3),self.x,self.x,self.ids%5==2,0.,1.)}
        for direction,stop in ((1,hi-1),(-1,lo)):
            last=self.q.copy();speed=np.zeros_like(last);lost=0
            for i in range(self.ref+direction,stop+direction,direction):
                mask=masks(i) if masks else None
                if mask is not None and mask.sum()<40:
                    lost+=1
                    continue
                try:
                    obs=None
                    if lost<8 or lost%3==0:
                        obs=self.propose(i,last+min(lost+1,3)*speed,mask)
                    if obs is None and lost<3:
                        obs=self.propose(i,last,mask)
                    if obs is None and hints and i in hints:
                        hint=hints[i]
                        aligned=min((np.roll(hint,j,axis=0) for j in range(4)),key=lambda q:np.linalg.norm(q-last))
                        obs=self.propose(i,aligned,mask)
                    if obs is None and (lost<2 or lost%3==0):
                        new=self.recover(i)
                        if new is not None:
                            obs=self.propose(i,new,mask)
                            if obs is None and P.quad_ok(new,self.clip.size):
                                last=new;speed=np.zeros_like(last)
                    if obs is None:
                        lost+=1
                        continue
                    panel=P.project(self.q,obs.H)
                    # A corner is never allowed to jump into a different instance
                    # on the basis of an unconfirmed single prediction.
                    if not lost and np.max(np.linalg.norm(panel-last,axis=1))>.8*np.sqrt(P.area(last)):
                        lost+=1
                        continue
                    obs.recovered=lost>0
                    if not lost:
                        speed=.72*(panel-last)+.28*speed
                    else:
                        speed=np.zeros_like(last)
                    last=panel;lost=0
                    result[i]=obs
                except P.BAD:
                    lost+=1
        # Recover the other side of a hole using a measured neighbour, still
        # matching the immutable reference. Never bridge it by interpolation.
        keys=np.array(sorted(result))
        for left,right in zip(keys[:-1],keys[1:]):
            if right-left<2:
                continue
            step=-1 if left>=self.ref else 1
            i=int(right if step==-1 else left)
            other=int(left if step==-1 else right)
            last=P.project(self.q,result[i].H)
            before=result.get(i-step)
            speed=last-P.project(self.q,before.H) if before else np.zeros_like(last)
            for j in range(i+step,other,step):
                try:
                    mask=masks(j) if masks else None
                    if mask is not None and mask.sum()<40:
                        break
                    obs=self.propose(j,last+speed,mask)
                    if obs is None:
                        break
                    now=P.project(self.q,obs.H)
                    if np.max(np.linalg.norm(now-last,axis=1))>.8*np.sqrt(P.area(last)):
                        break
                    obs.recovered=True
                    result[j]=obs
                    speed=.72*(now-last)+.28*speed
                    last=now
                except P.BAD:
                    break
        return result



def overlap(a,b):
    return max(0.,cv2.intersectConvexConvex(np.float32(a),np.float32(b))[0])


def winding(q):
    q=np.float32(q).reshape(4,2)
    if cv2.contourArea(q,oriented=True)<0:
        q=q[::-1]
    return np.roll(q,-np.argmin(q.sum(1)),0).astype(float)


def lines(gray):
    rows=cv2.createLineSegmentDetector().detect(gray)[0]
    if rows is None:
        return np.empty((0,2,2))
    p=rows.reshape(-1,2,2)
    return p[np.linalg.norm(p[:,0]-p[:,1],axis=1)>18.]


def align(q,segments):
    """Four long nearby edges anchor the corners independently of a hand or shadow."""
    if len(segments)<4:
        return q,0
    equations=[]
    a,b=segments[:,0],segments[:,1]
    seen=0
    for start,end in zip(q,np.roll(q,-1,axis=0)):
        direction=P.unit(end-start);length=np.linalg.norm(end-start)
        normal=direction[::-1]*[1,-1]
        foot=(segments-start)@direction
        across=np.abs((segments-start)@normal)
        common=np.minimum(length,foot.max(1))-np.maximum(0,foot.min(1))
        margin=min(5.,max(2.2,.026*length))
        ok=(common>.32*length)&(across.max(1)<margin)&(np.abs((a-b)@normal)<.05*common)
        if ok.any():
            i=np.argmax(np.where(ok,common/length-.14*across.mean(1),-100.))
            normal=P.unit((b[i]-a[i]).astype(float))[::-1]*[1,-1]
            equations.append([*normal,-np.dot(normal,a[i])]);seen+=1
        else:
            equations.append([*normal,-np.dot(normal,start)])
    if seen<2:
        return q,seen
    vertices=np.cross(np.roll(equations,1,axis=0),equations)
    if np.min(np.abs(vertices[:,2]))<1e-6:
        return q,seen
    corrected=vertices[:,:2]/vertices[:,2:]
    if np.max(np.linalg.norm(corrected-q,axis=1))>6:
        return q,seen
    return corrected,seen


def detect(gray,K,minimum=.013):
    """Propose bounded sheets, panels, doors, drawers and display surfaces.
    A contour is a search region. Only multi-frame evidence can promote it.
    """
    if gray.ndim!=2 or gray.dtype!=np.uint8 or min(gray.shape)<48:
        return []
    smooth=cv2.GaussianBlur(gray,(5,5),1.3)
    edge=cv2.Canny(smooth,27,65)
    masks=[edge,cv2.morphologyEx(edge,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))]
    cut,binary=cv2.threshold(smooth,0,255,cv2.THRESH_OTSU)
    masks.append(binary)
    quantiles=np.percentile(smooth[::3,::3],[18,40,68,86,96])
    levels=np.unique(np.round(np.r_[quantiles,cut*.75,cut+(255-cut)*.70]).astype(int))
    for value in levels:
        if 6<value<250 and abs(value-cut)>3:
            masks.append(np.uint8(smooth>value))
    h,w=gray.shape
    proposals=[]
    for mask in masks:
        contours=cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]
        for c in contours:
            a=cv2.contourArea(c)
            if not minimum*h*w<a<.9*h*w:
                continue
            if len(proposals)>=80:
                break
            d=cv2.arcLength(c,True)
            for eps in (.011,.020):
                v=cv2.approxPolyDP(c,eps*d,True)
                if len(v)==4:
                    break
            if len(v)!=4 or not cv2.isContourConvex(v) or abs(cv2.contourArea(v)/a-1)>.081:
                continue
            q=winding(v)
            if np.any(q<2) or np.any(q>np.array([w,h])-3) or not P.quad_ok(q,(w,h),30.):
                continue
            if any(np.max(np.linalg.norm(known-q,axis=1))<1.5 for known in proposals):
                continue
            proposals.append(q)
    if not proposals:
        return []
    segments=lines(smooth)
    ranked=[]
    for q in proposals:
        fit,strong=align(q,segments)
        if not P.quad_ok(fit,(w,h),26.) or P.normal_for_rectangle(fit,K) is None:
            continue
        # A thick border often yields multiple concentric quads. Prefer its
        # external supported boundary and suppress coincident inner borders.
        if strong<2:
            continue
        ranked.append((fit,P.area(fit),strong))
    ranked.sort(key=lambda v:v[1]*(1+.025*v[2]),reverse=True)
    unique=[]
    for q,a,strong in ranked:
        if not any(overlap(q,p)>.79*max(a,P.area(p)) for p in unique):
            unique.append(q)
    out=[]
    for q in unique:
        # Prefer the individual leaves of an open folder to one unsupported
        # plane spanning two independent normals. A surrounding cabinet stays.
        sub=[p for p in unique if .25<P.area(p)/P.area(q)<.70 and overlap(p,q)>.94*P.area(p)]
        if any((P.area(p)+P.area(r))>.95*P.area(q) and overlap(p,r)<.04*P.area(q)
               and min(np.max(np.linalg.norm(p[[i-1,i]]-r[[j,j-1]],axis=1))
                       for i in range(4) for j in range(4))<min(6.,.03*np.sqrt(P.area(q)))
               for k,p in enumerate(sub) for r in sub[k+1:]):
            continue
        out.append(q)
    return out


def cover_selection(mark,faces):
    """Find the smallest supported enclosing face. Never expand across a child."""
    a=P.area(mark)
    candidates=[q for q in faces if P.area(q)>1.02*a and overlap(q,mark)>.986*a]
    if not candidates:
        return None
    q=min(candidates,key=P.area)
    if any(P.area(p)<.8*P.area(q) and .12*a<overlap(mark,p)<.97*a for p in faces):
        return None
    return q
