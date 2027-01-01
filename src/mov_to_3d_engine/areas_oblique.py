"""Partial planar supports and axial foreshortening. All poses are estimates."""
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation


def hull(mask):
    cs=cv2.findContours(mask,0,2)[0]
    if not cs or max(map(cv2.contourArea,cs))<600:return
    return cv2.convexHull(max(cs,key=cv2.contourArea)).reshape(-1,2).astype(float)


def planes(p,w,h,phone):
    x,y=p.T
    span=np.ptp(x)
    if span<48:return
    if phone:
        if y.max()<h-8 or np.ptp(y)<55:return
        o=p[np.argmin(y)]
        a=p[np.argmin(x+.15*y)]
        b=p[np.argmax(x-.18*y)]
        if not (a[0]<o[0]-40 and b[0]>o[0]+28 and b[1]>o[1]+20):return
        # Extend the rounded corners to the intersection of their tangents.
        d=a-o
        e=b-o
        if abs(d@e)/np.linalg.norm(d)/np.linalg.norm(e)>.7:return
        # A clipped long edge constrains direction only. Its visible length
        # must never weight the temporal fit or determine the phone scale.
        if b[1]>=h-3 or b[0]>=w-3:return
        return o+np.array([0,-5]),e*1.10,d/np.linalg.norm(d)
    if span<100:return
    o=p[np.argmax(y-.12*x)]
    b=p[np.argmax(x+.10*y)]
    if b[0]-o[0]<.32*span or o[1]-b[1]<.10*span or o[1]>h-4:return
    # Hinge direction from the near edge, never the cut at the image boundary.
    near=p[(x<o[0]-.12*span)&(y<o[1]-.1*span)&(y>o[1]-.82*span)]
    if not len(near):near=p[(x<o[0]-.1*span)&(y<o[1]-.1*span)]
    if not len(near):return
    d=near-o
    slope=np.median(d[:,1]/d[:,0])
    if not .5<slope<2.6:return
    return o,b-o,np.array([-1.,-slope])


def pose(row,f,c,v,phone,slope=.445):
    o,x,y=row
    ray=np.r_[(o-c)/f,1.]
    # A clipped plane leaves a depth ambiguity. Use an oblique table prior.
    slope=-.55 if phone else slope
    u=np.r_[x/np.linalg.norm(x),0.]+ray*slope
    u/=np.linalg.norm(u)
    if abs(ray@u)<.07:return
    b=np.r_[y/np.linalg.norm(y),0.]
    b-=ray*((b@u)/(ray@u))
    b/=np.linalg.norm(b)
    if phone:
        R=np.stack((u,b,np.cross(u,b)),1)
        pivot=np.array([v[:,0].min(),v[:,1].min(),np.median(v[:,2])])
        length=np.ptp(v[:,0])
    else:
        R=np.stack((b,np.cross(-u,b),-u),1)
        pivot=v[3]
        length=np.linalg.norm(v[11]-pivot)
    depth=length*(f/np.linalg.norm(x)*np.linalg.norm(u[:2]-ray[:2]*u[2])-u[2])
    t=ray*depth-R@pivot
    if (v@R.T+t)[:,2].min()<=.01:return
    return R,t


def compact(mask):
    p=hull(mask)
    if p is None:return
    (x,y),(a,b),_=cv2.minAreaRect(p.astype('f'))
    if min(a,b)<25 or min(a,b)<.45*max(a,b):return
    return np.array([x,y,min(a,b),max(a,b)])


def axial(g,masks,F,c,shots):
    v=np.asarray(g['vertices'])
    length=np.ptp(v[:,1])
    diameter=np.ptp(v[:,0])
    if not length>2*diameter>0:return
    ids=np.array(g.get('quadros_interpolados',[]),int)
    for group in np.split(ids,np.where(np.diff(ids)!=1)[0]+1):
        if len(group)<3:continue
        a,b=group[0]-1,group[-1]+1
        if a<0 or b>=len(masks) or shots[a]!=shots[b]:continue
        samples=[(i,compact(masks[i])) for i in group]
        good=[(i,p) for i,p in samples if p is not None]
        if len(good)<.6*len(group):continue
        times,raw=zip(*good)
        profile=gaussian_filter1d(np.stack([np.interp(group,times,col) for col in np.array(raw).T],1),1.2,axis=0)
        for i in range(max(0,a-5),min(len(masks),b+6)):
            if shots[i]!=shots[a] or not masks[i].any():continue
            x,y,width,height=profile[np.clip(i-group[0],0,len(group)-1)]
            k=min(1,(i-a+6)/7,(b-i+6)/7)
            if i<=a or i>=b:
                p=hull(masks[i])
                if p is None:continue
                (x,y),(a1,b1),_=cv2.minAreaRect(p.astype('f'))
                height=max(a1,b1)
                width=max(min(a1,b1),.85*width)
            z=F[i]*diameter/width
            ray=np.r_[(np.array([x,y])-c)/F[i],1.]
            axis=np.asarray(g['R'][i])[:,1]
            look=ray/np.linalg.norm(ray)
            lateral=axis-look*(look@axis)
            norm=np.linalg.norm(lateral)
            if norm<1e-6:continue  # already axial, no measurable transverse direction
            lateral/=norm
            sine=np.clip((height-width*.74)*diameter/(length*width),.07,.87)
            target=lateral*sine-look*np.sqrt(1-sine*sine)
            rot=Rotation.align_vectors(target[None],axis[None])[0]
            R=Rotation.from_rotvec(k*rot.as_rotvec()).as_matrix()@g['R'][i]
            t=ray*z-R@np.array([0.,.15*length,0.])
            g['R'][i]=R.tolist()
            g['t'][i]=((1-k)*np.array(g['t'][i])+k*t).tolist()
            g.setdefault('inclinacao_estimada',[]).append(int(i))


def align(g,bits,size,F,c,shots,phone):
    w,h=size
    v=np.asarray(g['vertices'])
    rows={}
    for i,packed in enumerate(bits):
        if i in g.get('sem_suporte',[]):continue
        p=hull(np.unpackbits(packed,count=w*h).reshape(h,w))
        if p is None:continue
        row=planes(p,w,h,phone)
        if row is not None:rows[i]=np.array(row)
    keys=np.array(sorted(rows),int)
    for group in np.split(keys,np.where((np.diff(keys)>3)|(np.diff(shots[keys])!=0))[0]+1):
        if len(group)<5:continue
        accepted={}
        values=gaussian_filter1d(np.array([rows[i] for i in group]),1.,axis=0)
        if phone:
            # Interpolate short-edge size in log space around a stable local
            # trend. Leave the projected centre and real zoom free to move.
            edge=values[:,1]
            size_px=np.linalg.norm(edge,axis=1)
            if min(size_px)<1:continue
            from scipy.ndimage import median_filter
            trend=median_filter(np.log(size_px),size=5,mode='nearest')
            edge *= (np.exp(trend)/size_px)[:,None]
        for j in range(group[0],group[-1]+1):
            row=np.array([np.interp(j,group,z) for z in values.reshape(len(group),6).T]).reshape(3,2)
            if j in g.get('sem_suporte',[]):continue
            mask=np.unpackbits(bits[j],count=w*h).reshape(h,w)
            options=[]
            from areas_perspective import overlap
            panels=[cv2.convexHull(v[:,:2].astype('f'),returnPoints=False).ravel()] if phone else [[0,1,2,3],[8,9,10,11]]
            small=cv2.resize(mask,(w//3,h//3),interpolation=cv2.INTER_NEAREST)
            for slope in ([.5] if phone else np.arange(.35,.86,.025)):
                fit=pose(row,F[j],c,v,phone,slope)
                if fit is None:continue
                R,t=fit
                xyz=v@R.T+t
                uv=c+xyz[:,:2]*F[j]/xyz[:,2:]
                score=overlap(small,uv/3,panels)
                if not phone:
                    # Screen must rise above the hinge, not lie across the keys.
                    if uv[0,1]>=uv[3,1] or uv[0,0]>uv[3,0]+.03*w:continue
                    score-=.1*abs(slope-.55)
                options.append((score,R,t,slope))
            if not options:continue
            score,R,t,slope=max(options,key=lambda x:x[0])
            if score<(.55 if phone else .47):continue
            g['R'][j]=R.tolist()
            g['t'][j]=t.tolist()
            g.setdefault('plano_estimado',[]).append(j)
            accepted[j]=(row,slope)
        if phone:continue
        # Regularize the ambiguous depth slope, keeping the observed near edge.
        ids=np.array(sorted(accepted),int)
        for run in np.split(ids,np.where(np.diff(ids)!=1)[0]+1):
            if len(run)<5:continue
            stable=gaussian_filter1d([accepted[j][1] for j in run],2.,mode='nearest')
            axes=gaussian_filter1d(np.stack([accepted[j][0][2] for j in run]),2.,axis=0)
            for j,slope,axis in zip(run,stable,axes):
                row=accepted[j][0].copy()
                row[2]=axis
                fit=pose(row,F[j],c,v,False,slope)
                if fit is None:continue
                R,t=fit
                xyz=v@R.T+t
                uv=c+xyz[:,:2]*F[j]/xyz[:,2:]
                if uv[0,1]>=uv[3,1] or uv[0,0]>uv[3,0]+.03*w:continue
                g['R'][j],g['t'][j]=R.tolist(),t.tolist()


def contours(mask, *, epsilon=2.):
    cs=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
    return [(cv2.approxPolyDP(c,epsilon,True).reshape(-1,2)/np.array(mask.shape[::-1])).tolist()
            for c in sorted(cs,key=cv2.contourArea,reverse=True)[:5] if cv2.contourArea(c)>60]


def apply(data,cache):
    from pathlib import Path
    from areas_card import PHONES
    world=data.get('mundo')
    if not world or not cache:return
    for a in data['areas'].values():
        g=a.get('geometria') or {}
        q=a.get('recorte')
        phone=a.get('nome') in PHONES
        laptop=g.get('metodo')=='paineis' and len(g['vertices'])==16
        bottle=g.get('metodo')=='perfil' and a.get('nome')=='bottle'
        if not q or not (phone or laptop or bottle) or g.get('fixos') or len(g.get('R',[]))!=data['quadros']:continue
        source=Path(cache)/Path(q['arquivo']).name
        if not source.is_file():continue
        w,h=q['lados']
        with np.load(source,allow_pickle=False) as z:bits=z[q['parte']]
        if len(bits)!=data['quadros']:continue
        s=w/data['tamanho'][0]
        F=np.asarray(world['focal_px'])*s
        c=np.array(world['centro_px'])*s
        shots=np.asarray(world['tomada'])
        if bottle:
            masks=np.unpackbits(bits,axis=1,count=w*h).reshape(-1,h,w)
            axial(g,masks,F,c,shots)
            g['frente_2d']=[contours(m) for m in masks]
        else:
            align(g,bits,(w,h),F,c,shots,phone)
            bidirectional(g,bits,(w,h),F,c,shots,phone)
            if laptop or phone:
                # Only visible pixels occlude the body, never a predicted plane.
                g['frente_2d']=[contours(np.unpackbits(b,count=w*h).reshape(h,w)) if i not in g.get('sem_suporte',[]) else [] for i,b in enumerate(bits)]
            if laptop:
                g['base_visivel']=[contours(cv2.dilate(np.unpackbits(b,count=w*h).reshape(h,w),np.ones((19,19),np.uint8))) for b in bits]


def bidirectional(g,bits,size,F,c,shots,phone):
    """Compare rigid poses against visible silhouettes in both time directions."""
    from areas_perspective import overlap
    w,h=size
    v=np.asarray(g['vertices'],float)
    panels=[np.arange(len(v)//2)[::3]] if phone else [[0,1,2,3],[8,9,10,11]]
    masks={}
    poses={}
    for i,b in enumerate(bits):
        if i in g.get('sem_suporte',[]) or F[i]<=0:continue
        m=cv2.resize(np.unpackbits(b,count=w*h).reshape(h,w),(w//4,h//4),interpolation=cv2.INTER_NEAREST)
        if m.sum()<100:continue
        R,t=np.asarray(g['R'][i]),np.asarray(g['t'][i])
        if R.shape!=(3,3) or t.shape!=(3,) or not np.isfinite(t).all() or t[2]<=0:continue
        masks[i]=m
        poses[i]=(R,t)
    def quality(i,R,t):
        q=v@R.T+t
        if q[:,2].min()<.02:return -1.
        uv=(c+F[i]*q[:,:2]/q[:,2:])/4
        if not np.isfinite(uv).all() or np.ptp(uv,axis=0).max()>max(w,h)/2:return -1.
        score=overlap(masks[i],uv,panels)
        if not phone and np.ptp(v[:,2])>.01 and (R.T@t)[1]<0:
            score-=.12
        return score
    for order in (sorted(poses),sorted(poses,reverse=True)):
        prev=None
        for i in order:
            R,t=poses[i]
            start=best=quality(i,R,t)
            if not phone and (R.T@t)[1]<0 and np.ptp(v[:,2])>.01:
                ray=t/np.linalg.norm(t)
                alt=(np.eye(3)-2*np.outer(ray,ray))@R@np.diag([-1.,1.,1.])
                score=quality(i,alt,t)
                if score>best:R,best=alt,score
            if prev is not None and abs(prev-i)==1 and shots[i]==shots[prev]:
                r,u=poses[prev]
                score=quality(i,r,u)
                if score>best+.02:R,t,best=r,u,score
            prev=i
            if best<.86:
                for step in (.16,.08,.04,.02,.01):
                    for axis in np.eye(3):
                        for sign in (-1,1):
                            delta=axis*sign*step
                            for r,u in ((R,t+delta*t[2]*[.25,.25,.65]),(cv2.Rodrigues(delta)[0]@R,t)):
                                score=quality(i,r,u)
                                if score>best+.002:R,t,best=r,u,score
            if best>max(.52,start+.025):
                poses[i]=(R,t)
                g['R'][i]=R.tolist()
                g['t'][i]=t.tolist()
                if i not in g.setdefault('plano_estimado',[]):g['plano_estimado'].append(i)
    # Only smooth an isolated jump if the adjacent poses agree and the
    # interpolated rigid object still explains the visible pixels.
    for i in sorted(poses):
        if i-1 not in poses or i+1 not in poses or not shots[i-1]==shots[i]==shots[i+1]:continue
        left,a=poses[i-1]
        right,b=poses[i+1]
        R,t=poses[i]
        change=Rotation.from_matrix(right@left.T).as_rotvec()
        if np.linalg.norm(change)>.28 or np.linalg.norm(a-b)>.12*a[2]:continue
        mid=Rotation.from_rotvec(change*.5).as_matrix()@left
        center=(a+b)*.5
        if quality(i,mid,center)>=max(.65,quality(i,R,t)-.014):
            g['R'][i],g['t'][i]=mid.tolist(),center.tolist()
            if i not in g.setdefault('plano_estimado',[]):g['plano_estimado'].append(i)
