"""Disambiguate a single human performer from another moving subject.

Use the same independent segmentation as body reconstruction. Neither
estimated coordinates nor anatomy are transferred from the other subject.
An ambiguous frame has no new observations. No trained weights are bundled.
"""
from collections import Counter

import cv2
import numpy as np

TORSO=np.array([11,12,23,24])
SEGMENTS=np.array([[11,12],[11,23],[12,24],[23,24],[11,13],[12,14],[23,25],[24,26]])


def unique(people,n):
    """Require a repeated single-person detection and reject ambiguous crowd shots."""
    from areas_visual_set import frames
    v=dict(people or ()).get("person")
    if v is None or not 9<=n<=600:
        return False
    labels=frames(v)
    prob=np.asarray(v["obj"])[:,2]
    strong=(prob>=.72)&(labels>=0)&(labels<n)
    counts=Counter(labels[strong].tolist())
    return len(counts)>=3 and max(counts.values())==1


def person_region(mask):
    """A single dominant connected component, possibly missing hands or feet."""
    a=np.asarray(mask,np.uint8)
    if a.ndim!=2 or not a.any():
        return None
    count,parts,stats,_=cv2.connectedComponentsWithStats(a,connectivity=8)
    if count<2:
        return None
    top=int(stats[1:,4].argmax()+1)
    x,y,w,h,num=map(int,stats[top])
    if min(w,h)<8 or max(w,h)<32 or num<max(130,.70*stats[1:,4].sum()) or num>.65*a.size:
        return None
    if w>1.75*h:
        return None
    main=(parts==top).astype(np.uint8)
    radius=max(2,round(.04*max(w,h)))
    padded=cv2.dilate(main,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,)*2))
    return (x,y,w,h),padded


def support(observation,score,mask,size):
    """Trunk and independent limb interiors visible in this subject's silhouette."""
    h,w=mask.shape
    p=observation*[w,h]/size
    visible=(score>.48)&np.isfinite(p).all(1)&(p>=0).all(1)&(p<[w,h]).all(1)
    if visible.sum()<6 or visible[TORSO].sum()<2:
        return 0.,0.,0.
    def frac(j):
        return float(mask[j[:,1].astype(int),j[:,0].astype(int)].mean())
    centre=TORSO[visible[TORSO]]
    bones=SEGMENTS[visible[SEGMENTS].all(1)]
    links=frac(p[bones].mean(1)) if len(bones)>1 else 0.
    return frac(p[centre]),links,frac(p[visible])


def rivals(rows,i,pose,size):
    """Only a confident conflicting instance can veto a detection without a human mask."""
    p=np.asarray(pose,float)[TORSO]
    if not np.isfinite(p).all():
        return False
    for r in rows:
        m=r["m"][i]
        h,w=m.shape
        q=p*[w,h]/size
        inside=np.all((q>=0)&(q<[w,h]),axis=1)
        if inside.sum()>=3:
            x,y=q[inside].astype(int).T
            if (m[y,x]>0).sum()>=3:
                return True
    return False


def replacement(detect,image,region,size):
    """Independent crops at two scales. Require agreement on shoulders, hips and limbs."""
    rect,mask=region
    x,y,w,h=rect
    mh,mw=mask.shape
    x,y,w,h=np.asarray([x,y,w,h])*np.tile(size/[mw,mh],2)
    if max(w,h)<65 or min(w,h)<18:
        return None
    center=np.array([x+.5*w,y+.5*h])
    candidates=[]
    for scale in (1.34,1.78,1.12):
        length=max(w,h)*scale
        origin=center-.5*length
        k=length/384.
        crop=cv2.warpAffine(image,np.array([[k,0,origin[0]],[0,k,origin[1]]]),(384,384),
                            flags=cv2.WARP_INVERSE_MAP|cv2.INTER_LINEAR,borderValue=(82,82,82))
        output=detect(crop)
        if output is None:
            continue
        p,W,s=output
        if p.shape!=(33,2) or W.shape!=(33,3) or s.shape!=(33,):
            continue
        if not all(np.isfinite(r).all() for r in (p,W,s)) or (s>.55).sum()<12 or (s[TORSO]>.59).sum()<3:
            continue
        p=p*length+origin
        core,bones,hits=support(p,s,mask,size)
        if core<.75 or hits<.79 or bones<.79:
            continue
        span=np.ptp(p[s>.55],axis=0).max()/max(w,h)
        if not .46<span<1.33:
            continue
        for first,other,conf in candidates:
            common=(s>.55)&(conf>.55)
            dev=np.linalg.norm(p-first,axis=1)/max(w,h)
            if (common.sum()>=11 and np.median(dev[common])<.045 and np.quantile(dev[common],.85)<.095
                    and np.max(dev[TORSO])<.085):
                mix=(p+first)*.5
                score=np.minimum(s,conf)
                score[(dev>.10)|~((mix>=0)&(mix<size)).all(1)]=0.
                # The world joints must belong to a single detected pose.
                best=W if np.mean(s[TORSO])>np.mean(conf[TORSO]) else other
                return mix,best,score
        candidates.append((p,W,s))
    return None


def outside(mask,seq,p,score,size):
    """Suppress isolated interior poses only between two exits on the same edge.

    A segmentation dropout within the frame is not evidence of an exit.
    Require two shrinking/growing silhouettes, with a visible return.
    """
    empty=seq[~mask[seq].any(axis=(1,2))]
    h,w=mask.shape[1:]
    def boundary(i):
        x,y,dx,dy=cv2.boundingRect(mask[i].astype(np.uint8))
        edges=np.array([x,y,w-x-dx,h-y-dy])
        return set(np.flatnonzero(edges<=2).tolist()) if dx*dy>=30 else set()
    bad=[]
    for missing in np.split(empty,np.where(np.diff(empty)>1)[0]+1):
        if len(missing)<5 or missing[0]-2<seq[0] or missing[-1]+2>seq[-1]:
            continue
        a,b=missing[0]-1,missing[-1]+1
        if not boundary(a)&boundary(b):
            continue
        if mask[a].sum()>.85*mask[a-1].sum() or mask[b].sum()>.85*mask[b+1].sum():
            continue
        for i in missing[1:-1]:
            pts=p[i,TORSO]/size
            if (score[i,TORSO]>.5).sum()>=2 and ((pts>.12)&(pts<.88)).all():
                bad.append(int(i))
    return bad


def occluded(p,s,masks,others,size):
    """Do not let a visible animal count as a visible human extremity."""
    blocked=[]
    for i in np.flatnonzero((s>.5).any(1)):
        info=person_region(masks[i])
        if info is None:
            continue
        rect,main=info
        uv=p[i]/size
        present=(s[i]>.5)&(uv>=0).all(1)&(uv<1).all(1)
        js=np.flatnonzero(present & (np.arange(33)>=11))
        if not len(js):
            continue
        x,y=(uv[js]*main.shape[::-1]).astype(int).T
        js=js[main[y,x]==0]
        if not len(js):
            continue
        for other in others:
            layer=np.asarray(other["m"][i],np.uint8)
            x,y=(uv[js]*layer.shape[::-1]).astype(int).T
            inside=js[layer[y,x]!=0]
            for j in inside:
                if s[i,j]>.5:
                    blocked.append([int(i),int(j)])
                    s[i,j]=0.
    return blocked


def _on(layer,points,size,padding=0.):
    """Look up pixels inside a mask, optionally within a local image-space radius."""
    h,w=layer.shape
    xy=np.asarray(points)*[w,h]/size
    if not np.isfinite(xy).all() or not ((xy>=0)&(xy<[w,h])).all():
        return None
    x,y=xy.astype(int).T
    if padding<=0:
        return layer[y,x]>0
    dx,dy=np.ceil(padding*np.array([w,h])/size).astype(int)
    return np.array([bool(np.any(layer[max(0,b-dy):b+dy+1,max(0,a-dx):a+dx+1]))
                     for a,b in zip(x,y)])


def _orphan_parts(p,s,blocked,masks,others,size):
    """A point between paws can miss both silhouettes. Require its whole limb to be lost."""
    by_frame={}
    for i,j in blocked:
        by_frame.setdefault(i,set()).add(j)
    for i,drop in by_frame.items():
        if (s[i,TORSO]>.5).sum()<3 or not np.isfinite(p[i]).all():
            continue
        span=float(np.linalg.norm(p[i,11:13].mean(0)-p[i,23:25].mean(0)))
        if not 28<=span<=.65*max(size):
            continue
        for start,stop in ((13,23),(25,33)):
            for side in (0,1):
                limb=list(range(start+side,stop,2))
                missing=drop.intersection(limb)
                keep=[j for j in limb if s[i,j]>.5]
                if len(missing)<2 or not keep:
                    continue
                support=_on(masks[i],p[i,limb],size,.12*span)
                if support is None or support.any():
                    continue
                for j in keep:
                    near=_on(masks[i],p[i,[j]],size,.32*span)
                    if near is None or near.any():
                        continue
                    for row in others:
                        layer=row['m'][i]
                        overlaps=_on(layer,p[i,sorted(missing)],size)
                        close=_on(layer,p[i,[j]],size,.34*span)
                        if overlaps is not None and overlaps.sum()>=2 and close is not None and close[0]:
                            yield i,j,limb[1:],span
                            break


def _flow_patch(first,last,seeds,span,scale):
    """Verify an extremity on the image, including a round trip for every probe."""
    window=int(scale*min(span,325))|1
    cfg=dict(winSize=(window,window),maxLevel=2,minEigThreshold=1.e-4)
    src=np.ascontiguousarray(seeds,dtype=np.float32)
    dst,seen,error=cv2.calcOpticalFlowPyrLK(first,last,src,None,**cfg)
    if (dst is None or not seen.all() or not np.isfinite(dst).all()
            or not (error<=22).all()):
        return None
    back,ok,photo=cv2.calcOpticalFlowPyrLK(last,first,dst,None,**cfg)
    if (back is None or not ok.all() or not (photo<=22).all()
            or not (np.linalg.norm(back-src,axis=1)<=max(1.4,.009*span)).all()):
        return None
    step=dst-src
    if (np.max(np.linalg.norm(step,axis=1))>.42*span
            or np.max(np.linalg.norm(step-np.median(step,axis=0),axis=1))>.14*span):
        return None
    return dst


def isolated_tip(p,s,blocked,masks,others,size,shot):
    """A lone fingertip or toe beside an occluder is not a sighting on its own.

    Require an obscured wrist/ankle, the very same point hidden on both
    neighbours, and the same foreground subject across all three frames.
    """
    missing=set(map(tuple,blocked))
    for t,j in blocked:
        if j not in (17,18,19,20,21,22,29,30,31,32):
            continue
        i=t+1
        if (i+1>=len(p) or shot[t]!=shot[i+1] or (i+1,j) not in missing
                or (i,j) in missing or s[i,j]<=.5 or (s[i,TORSO]>.5).sum()<3):
            continue
        parent=(15 if j<23 else 27)+(j%2==0)
        if (i,parent) not in missing:
            continue
        span=float(np.linalg.norm(p[i,11:13].mean(0)-p[i,23:25].mean(0)))
        if not 28<=span<=.65*max(size):
            continue
        point=p[i,[j]]
        near=_on(masks[i],point,size,.32*span)
        if near is None or near.any():
            continue
        for other in others:
            m=other["m"]
            if all(_on(m[k],p[k,[q]],size).all() for k,q in
                   ((t,j),(i,parent),(i+1,j))) and _on(m[i],point,size,.12*span).all():
                yield [int(i),int(j)]
                break


def recover_extremity(p,s,blocked,masks,others,size,cuts,frames):
    """Check two scales and two earlier detections. No chained or cross-cut repairs."""
    claim=list(_orphan_parts(p,s,blocked,masks,others,size))
    tasks={}
    shot=np.searchsorted(sorted(cuts),np.arange(len(p)),side="right")
    lost=list(isolated_tip(p,s,blocked,masks,others,size,shot))
    for i,j,probes,span in claim:
        if [i,j] not in lost:
            lost.append([int(i),int(j)])
        if j not in probes or span<64:
            continue
        for sign in (-1,1):
            before=i+sign
            older=i+sign*2
            if not 0<=older<len(p) or shot[i]!=shot[older]:
                continue
            if not (s[[before,older]][:,probes]>.56).all():
                continue
            if np.linalg.norm(p[before,j]-p[i,j])<.30*span:
                continue
            valid=True
            for t in (before,older):
                pts=p[t,probes]
                hit=_on(masks[t],pts,size)
                if (hit is None or hit.sum()<2 or not _on(masks[t],pts,size,.10*span).all()
                        or np.max(np.ptp(pts,axis=0))<.07*span):
                    valid=False
                    break
            if valid and np.max(np.linalg.norm(p[before,probes]-p[older,probes],axis=1))<.35*span:
                tasks.setdefault(max(i,older),[]).append((i,j,probes,span,before,older))
    # A long, unsupported occlusion cannot be solved by repeating a propagation.
    for i,j in lost:
        s[i,j]=0
    if not tasks or len(tasks)>48 or np.prod(size)>10_000_000:
        return lost,[]
    need=sorted({t for k in tasks for t in range(k-2,k+1)})
    recent={}
    proposals={}
    count=0
    for t,frame in frames(need.copy()):
        if count>=len(need) or t!=need[count] or frame.shape[1::-1]!=tuple(size):
            raise ValueError("Invalid extremity verification frame")
        count+=1
        recent={k:v for k,v in recent.items() if k>=t-2}
        recent[t]=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        for i,j,ids,span,prev,older in tasks.get(t,[]):
            candidates=[]
            if not (s[[prev,older]][:,ids]>.56).all():
                continue
            # Use distinct windows even for high-resolution footage.
            for scale in (.19,.24):
                xy=_flow_patch(recent[prev],recent[i],p[prev,ids],span,scale)
                if xy is None:break
                hit=_on(masks[i],xy,size)
                if hit is None or hit.sum()<2 or not _on(masks[i],xy,size,.09*span).all():break
                if any(_on(row['m'][i],xy,size).any() for row in others):break
                candidates.append(xy)
            if len(candidates)!=2:continue
            a,b=candidates
            if (np.linalg.norm(a-b,axis=1)>.045*span).any():continue
            # Back-track the independent earlier detection to check that the two
            # source observations were on the same moving structure.
            prior=_flow_patch(recent[older],recent[prev],p[older,ids],span,.19)
            if prior is None or np.max(np.linalg.norm(prior-p[prev,ids],axis=1))>.15*span:
                continue
            point=(a[ids.index(j)]+b[ids.index(j)])*.5
            if np.linalg.norm(point-p[i,j])>.23*span:
                proposals.setdefault((i,j),[]).append((point,span))
    if count!=len(need):
        raise ValueError("Incomplete extremity verification")
    confirmed=[]
    for (i,j),candidates in proposals.items():
        points=np.asarray([a for a,_ in candidates])
        if np.linalg.norm(np.ptp(points,axis=0))>.12*candidates[0][1]:
            continue
        p[i,j]=points.mean(0)
        s[i,j]=.55
        confirmed.append([int(i),int(j)])
    return [key for key in lost if key not in confirmed],confirmed


def align_sides(p,w,s,cuts):
    """Correct isolated left/right limb exchanges, verified on separate distal joints.

    A turn that persists, any unsupported neighbour, and mixed hypotheses are
    retained. The frames can never cross an edit. Swap complete triplets
    (pixels, relative 3D and confidence) rather than synthesizing a joint.
    """
    history=[]
    n=len(p)
    valid=np.isfinite(p).all((1,2))&((s[:,TORSO]>.5).sum(1)>=3)
    unchanged=p.copy()
    pairs=((np.arange(13,23),[13,14,15,16]),(np.arange(25,33),[25,26,27,28]))
    for ids in np.split(np.arange(n),np.unique([int(c) for c in cuts if 0<c<n]).astype(int)):
        for i in ids[1:-1]:
            if not valid[i-1:i+2].all():
                continue
            origin=unchanged[i-1:i+2,TORSO].mean(1)
            span=np.median(np.linalg.norm(unchanged[i-1:i+2,11:13].mean(1)-unchanged[i-1:i+2,23:25].mean(1),axis=1))
            if span<10 or np.max(np.linalg.norm(np.diff(origin,axis=0),axis=1))>.65*span:
                continue
            for joint,probes in pairs:
                if not (s[i-1:i+2,probes]>.55).all() or not (s[i-1:i+2,joint[4:]]>.5).all():
                    continue
                inv=joint.reshape(-1,2)[:,::-1].reshape(-1)
                points=unchanged[i-1:i+2,joint]-origin[:,None]
                ref=points[[0,2]]
                swap=unchanged[i,inv]-origin[1]
                prior=np.linalg.norm(points[1]-ref,axis=2)/span
                next_=np.linalg.norm(swap-ref,axis=2)/span
                # Knee/elbow and ankle/wrist fit, toes/fingers verify.
                if all((np.median(prior[:,part],axis=1)>.31).all() and
                       (np.median(next_[:,part],axis=1)<.45*np.median(prior[:,part],axis=1)).all()
                       for part in (slice(0,4),slice(4,None))) and np.quantile(next_,.85)<.42:
                    p[i,joint]=p[i,inv]
                    w[i,joint]=w[i,inv]
                    s[i,joint]=s[i,inv]
                    history.append([int(i),int(joint[0])])
    return history


def plan(body,mask,others,size,cuts,qualified=None):
    """Select uncertain frames only in shots with reliable joint-mask associations."""
    p,W,s=body
    n=len(p)
    if (len(mask)!=n or p.shape!=(n,33,2) or W.shape!=(n,33,3) or s.shape!=(n,33)
            or size.shape!=(2,) or not (size>0).all() or not np.isfinite(size).all()
            or any(len(o["m"])!=n for o in others)):
        return {},set()
    recover={}
    reject=set()
    for seq in np.split(np.arange(n),np.unique([int(c) for c in cuts if 0<c<n]).astype(int)):
        matched=[]
        conflict=[]
        missing=[]
        for i in seq.tolist():
            exists=np.isfinite(p[i]).all() and (s[i]>.5).sum()>=6
            info=person_region(mask[i])
            if info is None:
                if exists and rivals(others,i,p[i],size):
                    conflict.append(i)
                continue
            if not exists:
                missing.append(i)
                continue
            core,bones,hits=support(p[i],s[i],info[1],size)
            if core>=.75 and hits>=.7 and bones>=.6:
                matched.append(i)
            elif (core<=.25 and hits<.46 and bones<.4) or (core<=.5 and rivals(others,i,p[i],size)):
                conflict.append(i)
        if len(matched)<max(4,.12*len(seq)) or len(conflict)>.32*len(seq):
            continue
        if qualified is not None:
            qualified.update(seq.tolist())
        reject.update(conflict)
        reject.update(outside(mask,seq,p,s,size))
        for i in missing+conflict:
            region=person_region(mask[i])
            if region is None:
                continue
            x,y,w,h=region[0]
            mh,mw=region[1].shape
            if min(x,y,mw-x-w,mh-y-h)>=2:
                recover[i]=region
    return recover,reject


def retry(body,mask,others,size,cuts,frames,detector):
    """Transactional change. Incomplete decode or invalid detector leaves input untouched."""
    qualified=set()
    recover,reject=plan(body,mask,others,np.asarray(size),cuts,qualified)
    if not qualified:
        return None
    P,W,S=[np.array(v,dtype=np.float32,copy=True) for v in body]
    choices={}
    if recover:
        for i,frame in frames(sorted(recover)):
            if i not in recover or i in choices or frame.shape[1::-1]!=tuple(size):
                raise ValueError("Inconsistent person verification frame")
            choices[i]=replacement(detector,frame,recover[i],np.asarray(size))
        if set(choices)!=set(recover):
            raise ValueError("Incomplete person verification")
    rejected=sorted(reject)
    P[rejected]=np.nan
    W[rejected]=np.nan
    S[rejected]=0.
    changed=[]
    for i,proposal in choices.items():
        if proposal is not None:
            P[i],W[i],S[i]=proposal
            changed.append(i)
    # A well-tracked torso can still have an ankle on a foreground animal.
    # Exclude unqualified shots, even if another shot needed a retry.
    scope=np.array([i in qualified for i in range(len(P))])
    local=S.copy()
    local[~scope]=0.
    blocked=occluded(P,local,mask,others,np.asarray(size))
    extra,flow=recover_extremity(P,local,blocked,mask,others,np.asarray(size),cuts,frames)
    blocked.extend(extra)
    swaps=align_sides(P,W,local,cuts)
    S[scope]=local[scope]
    if not (changed or rejected or blocked or swaps):
        return None
    return (P,W,S),dict(recortes_confirmados=sorted(changed),conflitos=rejected,
                        juntas_ocultas=blocked,extremos_por_fluxo=flow,trocas_isoladas=swaps,
                        criterio="segmentacao_independente_e_duas_escalas")


def improve(video,data,people,ready,rows,cuts,cache):
    from areas_visual_set import SPECIES
    from areas_seat import person_mask
    from areas_sensor import MODELS
    from areas_clip import seek
    from contextlib import ExitStack
    n=int(data["n"])
    others=[r for r in rows if r["nome"] in SPECIES and r.get("m") is not None]
    if (not others or not unique(people,n) or "bodies_extra" in data or
            not (MODELS/"pose_landmarker_heavy.task").is_file()):
        return None
    mask=person_mask(video,data["first"],np.searchsorted(cuts,np.arange(n),"right"),people,ready,cache)
    if mask is None or mask.ndim!=3 or mask.size>160000000:
        return None
    def frames(ids):
        cap=cv2.VideoCapture(str(video))
        try:
            if not seek(cap,int(data["first"]),video):
                raise ValueError("Person verification seek failed")
            target=set(ids)
            for f in range(ids[-1]+1):
                if not cap.grab():
                    return
                if f in target:
                    ok,im=cap.retrieve()
                    if not ok:
                        return
                    yield f,im
        finally:
            cap.release()
    prev=None
    def detector(frame):
        nonlocal prev
        import mediapipe as mp
        if prev is None:
            v=mp.tasks.vision
            cfg=v.PoseLandmarkerOptions(base_options=mp.tasks.BaseOptions(
                model_asset_path=str(MODELS/"pose_landmarker_heavy.task")),running_mode=v.RunningMode.IMAGE,
                min_pose_detection_confidence=.30,min_pose_presence_confidence=.40)
            prev=stack.enter_context(v.PoseLandmarker.create_from_options(cfg))
        res=prev.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)))
        if not res.pose_landmarks:
            return None
        return (np.array([[l.x,l.y] for l in res.pose_landmarks[0]]),
                np.array([[l.x,l.y,l.z] for l in res.pose_world_landmarks[0]]),
                np.array([min(l.visibility,l.presence) for l in res.pose_landmarks[0]]))
    with ExitStack() as stack:
        return retry((data["body"],data["body_world"],data["body_score"]),mask,others,
                     data["size"],cuts,frames,detector)
