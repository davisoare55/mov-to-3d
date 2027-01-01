"""Local evidence for elongated tools, flexible lines and supported objects."""
import cv2 as cv
import numpy as np

CORD = {"wire","cable","earphones","wired earphones","earbuds","rope","cord","string"}
ROD = {"pen","pencil","marker","stylus","straw","rod","syringe","stick"}
PAGE = {"sheet of paper","paper","page"}
EXTRA = ("pen","wired earphones","cable","sheet of paper")


def proposals(items, explicit):
    """Use repeated independent observations; a borderline hit cannot create a track alone."""
    items=list(items)
    result=[]
    for name,d in items:
        hits={int(r[0]) for r in d["obj"] if r[2]>=.75}
        if name in explicit or len(hits)>=min(2,len(d["frames"])):
            result.append((name,d))
        elif name in {"car", "bus", "truck", "animal", "dog", "cat", "bird", "horse", "camel", "goat"} and "shape" in d:
            # Corroborate weaker detections on separate frames, never on duplicate masks.
            keep = np.array([row[2] >= .56 and np.unpackbits(bits).sum() >= .005 * np.prod(d["shape"])
                             for row, bits in zip(d["obj"], d["obj_masks"])], dtype=bool)
            if len(set(d["obj"][keep, 0])) >= 2 and d["obj"][keep, 2].max() >= .65:
                result.append((name, dict(d, obj=d["obj"][keep], obj_masks=d["obj_masks"][keep])))
        elif hits and name in CORD|ROD|PAGE|{"book"}:
            keep=d["obj"][:,2]>=.50
            if len(set(d["obj"][keep,0]))>=2:
                result.append((name,dict(d,obj=d["obj"][keep],obj_masks=d["obj_masks"][keep])))
    books=[d for name,d in result if name=="book" and "shape" in d]
    for name,d in items:
        if name not in PAGE or any(k in PAGE for k,_ in result):
            continue
        pair=paired_pages(d,books)
        if pair:
            result.append((name,dict(d,obj=d["obj"][pair],obj_masks=d["obj_masks"][pair])))
    # Keep independent animals. Drop generic double detections and anatomy nested in a species mask.
    species = [(name,d) for name,d in result if name in {"dog","cat","horse","goat","camel","bird"}]
    def nested(name,d):
        if name in explicit or name not in {"head","foot","animal"} or "shape" not in d:
            return False
        matched=set()
        for row,bits in zip(d["obj"],d["obj_masks"]):
            f=d["frames"][int(row[0])]
            count=np.unpackbits(bits).sum()
            for _,other in species:
                if not np.array_equal(d["shape"],other["shape"]):continue
                if any(other["frames"][int(r[0])]==f and np.unpackbits(bits & b).sum()>.8*count
                       for r,b in zip(other["obj"],other["obj_masks"])):
                    matched.add(f)
                    break
                # Do not suppress distinct animals or human heads in mixed shots.
            else:
                return False
        return len(matched)>=2
    return [(name,d) for name,d in result if not nested(name,d)]


def paired_pages(d,books):
    """Two distinct leaves can corroborate one another inside a verified open book."""
    if "shape" not in d:
        return []
    for book in books:
        if not np.array_equal(book["shape"],d["shape"]):
            continue
        for row,bits in zip(book["obj"],book["obj_masks"]):
            if row[2]<.8:
                continue
            t=book["frames"][int(row[0])]
            area=int(np.unpackbits(bits).sum())
            if area<.04*np.prod(d["shape"]):
                continue
            candidates=[]
            for j,(obj,leaf) in enumerate(zip(d["obj"],d["obj_masks"])):
                if obj[2]<.5 or d["frames"][int(obj[0])]!=t:
                    continue
                size=int(np.unpackbits(leaf).sum())
                if not .10*area<=size<=.8*area or np.unpackbits(leaf & bits).sum()<.92*size:
                    continue
                for i,other,n in candidates:
                    shared=int(np.unpackbits(other & leaf).sum())
                    if shared<=.05*min(size,n) and size+n-shared>=.62*area:
                        return [i,j]
                candidates.append((j,leaf,size))
    return []


def axis(mask,minimum=4.2):
    # Measure the long axis and thickness separately. Reject clipped tips,
    # broad cards, branched curves and fragments without enough filled sections.
    x,y,w,h=cv.boundingRect(np.ascontiguousarray(mask,dtype=np.uint8))
    if min(w,h)<3 or max(w,h)<20 or x<1 or y<1 or x+w>=mask.shape[1] or y+h>=mask.shape[0]:
        return None
    v,u=np.nonzero(mask[y:y+h,x:x+w])
    if len(u)<40:return None
    pts=np.column_stack([u+x,v+y]).astype(np.float32)
    (cx,cy),(a,b),angle=cv.minAreaRect(pts)
    if min(a,b)<2 or max(a,b)<minimum*min(a,b) or len(u)<.46*a*b:return None
    theta=np.deg2rad(angle+(90 if b>a else 0))
    e=np.array([np.cos(theta),np.sin(theta)])
    return np.r_[cx,cy,e,max(a,b),min(a,b)]


def rod_pose(row,lens,z):
    # Foreshortening estimates inclination. Axial roll remains unobservable.
    from areas_place import _can
    n=len(z)
    visible=np.flatnonzero(row["tem"])
    if len(visible)<4:return None
    seed=visible[::max(1,len(visible)//16)]
    if sum(axis(row["m"][i]) is not None for i in seed)<max(2,.22*len(seed)):return None
    R=np.repeat(np.eye(3)[None],n,axis=0)
    T=np.zeros((n,3));states=["ausente"]*n
    length=[];ratio=[];found={}
    for i in visible:
        q=axis(row["m"][i])
        if q is None or not np.isfinite(z[i]) or z[i]<=0:continue
        q[[0,1,4,5]]/=row["escala"]
        if row.get("zoom") is not None:
            gain=float(row["zoom"][i])
            if not np.isfinite(gain) or gain<=0:continue
            q[:2]=lens.c+(q[:2]-lens.c)/gain
            q[4:]/=gain
        found[i]=q
        length.append(q[4]*z[i]/lens.f);ratio.append(q[5]/q[4])
    if len(found)<4:return None
    # Relax elongation only inside a continuous track already confirmed as a rod.
    shots=lens.shots(n)
    strong=np.array(sorted(found))
    continuity=np.cumsum(~np.asarray(row["tem"],bool))
    for i in visible:
        if i in found or not np.any((shots[strong]==shots[i]) & (continuity[strong]==continuity[i]) & (np.abs(strong-i)<=24)):
            continue
        q=axis(row["m"][i],minimum=1.65)
        if q is None or not np.isfinite(z[i]) or z[i]<=0:continue
        gain=float(row["zoom"][i]) if row.get("zoom") is not None else 1.
        if not np.isfinite(gain) or gain<=0:continue
        q[[0,1,4,5]]/=row["escala"]
        q[:2]=lens.c+(q[:2]-lens.c)/gain
        q[4:]/=gain
        found[i]=q
    size=float(np.median(length))
    aspect=float(np.percentile(ratio,15))
    model=_can(.5*aspect,1.,np.zeros(3))
    prev=None;last=-10
    groups=[];signs={}
    for i in sorted(found):
        q=found[i];e=q[2:4]
        if prev is None or shots[i]!=shots[last] or i-last>3:
            groups.append([])
        elif e@prev<0:e*=-1
        groups[-1].append(i)
        # Distinguish the nearer end with robust transverse widths, not a single tip pixel.
        points=cv.findNonZero(np.ascontiguousarray(row["m"][i],dtype=np.uint8)).reshape(-1,2)
        pts=points[::max(1,len(points)//3000)]
        u=pts@e;v=pts@np.array([-e[1],e[0]])
        u=(u-u.min())/max(1.,np.ptp(u))
        widths=[np.ptp(v[(u>=k)&(u<k+.2)]) if np.any((u>=k)&(u<k+.2)) else 0 for k in (.12,.68)]
        signs[i]=(widths[0]-widths[1])/max(1.,sum(widths))
        prev=e;last=i
    for group in groups:
        ratios=np.array([aspect*found[i][4]/found[i][5] for i in group])
        last=prev_angle=None
        for j,i in enumerate(group):
            q=found[i];e=q[2:4]
            side=np.array([e[1],-e[0],0.])
            window=ratios[max(0,j-2):j+3]
            s=.4*ratios[j]+.6*np.median(window)
            # A nearly side-on cylinder gives no reliable tilt from small width changes.
            tilt=np.arccos(np.clip((s-.84*aspect)/(.86-.84*aspect),0,1))
            vote=sum(signs[k] for k in group[max(0,j-4):j+5])
            direction=1 if vote>=0 else -1
            if last is not None and tilt>.12 and abs(prev_angle)>.12:
                direction=np.sign(prev_angle)
            angle=direction*tilt
            if last is not None and i-last==1:
                angle=np.clip(angle,prev_angle-.26,prev_angle+.26)
            # Solve perspective using projected ring extrema. The midpoint of the
            # silhouette differs from the physical centre for a receding cylinder.
            center=q[:2].copy()
            distance=lens.f*max(.15,np.cos(angle))/q[4]
            for _ in range(6):
                ray=lens.ray(center)
                along=np.r_[e,0.]*np.cos(angle)+ray*np.sin(angle)
                along/=np.linalg.norm(along)
                normal=np.cross(side,along);normal/=np.linalg.norm(normal)
                mat=np.column_stack((np.cross(along,normal),along,normal))
                body=model@mat.T
                distance=max(distance,.03-body[:,2].min())
                uv=lens.project(body+ray*distance)
                local=(uv-q[:2])@np.column_stack((e,side[:2]))
                lo,hi=local.min(0),local.max(0)
                center-=.8*np.column_stack((e,side[:2]))@((hi+lo)*.5)
                distance*=np.clip((hi[0]-lo[0])/q[4],.75,1.35)
            R[i]=mat;T[i]=lens.ray(center)*distance*size
            states[i]="detectada"
            if last is not None and 1<i-last<=3 and R[last,:,1]@mat[:,1]>.88 and np.linalg.norm(T[i]-T[last])<.6*size:
                for k in range(last+1,i):
                    t=(k-last)/(i-last)
                    u,_,v=np.linalg.svd(R[last]*(1-t)+t*mat)
                    R[k]=u@v
                    T[k]=(1-t)*T[last]+t*T[i];states[k]="estimada"
            last=i;prev_angle=angle
    return dict(R=R,t=T,centro=T.copy(),movimento="rigido",estado=states,
                pontos=model*size,
                forma_rigida="haste",origem_rotacao=["contorno" if s=="detectada" else "ligacao" for s in states],
                eixo_estimado=True)


def phases(rows,tracks,classes,cuts,size):
    """Compare masked track motion to a robust independent background transform."""
    if not rows:return
    bg=np.asarray(tracks)[np.asarray(classes)==0]
    n=len(rows[0]["tem"]); boundary=set(cuts)
    for r in rows:r["fases"]=["incerto" if t else "ausente" for t in r["tem"]]
    if len(bg)<12:return
    threshold=max(1.,max(size)*.002)
    for i in range(1,n):
        if i in boundary:continue
        ok=np.isfinite(bg[:,i-1:i+1]).all((1,2))
        a,b=bg[ok,i-1],bg[ok,i]
        if len(a)<12:continue
        keep=np.ones(len(a),bool)
        for r in rows:
            if not r["tem"][i-1]:continue
            x,y=np.rint(a*r["escala"]).astype(int).T
            m=r["m"][i-1];h,w=m.shape
            k=(x>=0)&(x<w)&(y>=0)&(y<h)
            keep[k]&=~m[y[k],x[k]].astype(bool)
        if keep.sum()<12:continue
        H,inlier=cv.estimateAffinePartial2D(a[keep],b[keep],ransacReprojThreshold=threshold,maxIters=150)
        if H is None or inlier.sum()<max(10,keep.sum()*.55):continue
        for r in rows:
            if not (r["tem"][i] and r["tem"][i-1]):continue
            obs=r["trilhas"][:,i-1:i+1]
            obs=obs[np.isfinite(obs).all((1,2))]
            if len(obs)<4:continue
            err=np.linalg.norm(obs[:,1]-(obs[:,0]@H[:,:2].T+H[:,2]),axis=1)
            if np.median(err)>threshold*1.4:r["fases"][i]="movel"
            elif np.percentile(err,75)<threshold*.6:r["fases"][i]="fixo"
    for r in rows:
        values=r["fases"].copy()
        for start,end in zip([0,*sorted(boundary)],[*sorted(boundary),n]):
            for j in range(start,end):
                if values[j]=="ausente":continue
                window=values[max(start,j-2):min(end,j+3)]
                if values[j] in ("fixo","movel") and window.count(values[j])<2:r["fases"][j]="incerto"


def mixed(row):
    phases=np.asarray(row.get("fases",[]))
    if len(phases)<10:return False
    return all(np.max(np.convolve(phases==state,np.ones(6),mode="valid"))>=5 for state in ("movel","fixo"))


def thin_seed(items, found):
    """Propose one previously unnamed stem only with repeated shape and grip evidence."""
    if any(k in ROD for k,_ in found):return
    hand=next((d for k,d in items if k=="hand"),None)
    if not hand or "thumbs" not in hand or "obj_masks" not in hand or not len(hand["obj"]):return
    h,w=map(int,hand["shape"])
    groups={}
    for j,im in enumerate(hand["thumbs"]):
        candidates=[bits for r,bits in zip(hand["obj"],hand["obj_masks"]) if int(r[0])==j and r[2]>.6]
        if not candidates:continue
        ph,pw=im.shape[:2]
        near=cv.dilate(cv.resize(np.unpackbits(candidates[0],count=h*w).reshape(h,w),(pw,ph),interpolation=0),np.ones((11,11),np.uint8))
        hsv=cv.cvtColor(im,cv.COLOR_BGR2HSV)
        hue=hsv[:,:,0].astype(np.int16)
        for color in range(0,180,15):
            raw=((abs((hue-color+90)%180-90)<12)&(hsv[:,:,1]>60)).astype(np.uint8)
            mask=cv.morphologyEx(raw,cv.MORPH_CLOSE,np.ones((5,5),np.uint8))
            for c in cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]:
                if cv.contourArea(c)<.004*ph*pw:continue
                m=cv.drawContours(np.zeros_like(mask),[c],-1,1,-1)
                a=axis(m)
                if a is None or a[4]<.16*max(ph,pw) or a[4]/a[5]<5 or a[5]<4:continue
                contact=(m&near).sum()/m.sum()
                if contact>.9:continue
                groups.setdefault(color,{}).setdefault(j,(m,a,contact))
    for group in sorted(groups.values(),key=len,reverse=True):
        if len(group)<3 or not any(x[2]>.06 for x in group.values()):continue
        if not any(abs(x[1][2:4]@y[1][2:4])<.90 for x in group.values() for y in group.values()):continue
        obj=[];bits=[]
        for j,(m,a,_) in group.items():
            M=cv.resize(m,(w,h),interpolation=0)
            x,y,b,l=cv.boundingRect(M)
            obj.append([j,0,.65,x,y,x+b,y+l]);bits.append(np.packbits(M))
        found.append(("rod",dict(hand,obj=np.array(obj,np.float32),obj_masks=np.stack(bits))))
        return


def planar_sections(masks,scale,cuts):
    """A planar guide ends on a fold, an occlusion, a crop or a shot boundary."""
    out=[];last=None
    for i,m in enumerate(masks):
        if i in cuts:last=None
        polys=cv.findContours(np.ascontiguousarray(m,dtype=np.uint8),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
        if not polys:
            out.append(None);last=None;continue
        c=max(polys,key=cv.contourArea)
        q=cv.approxPolyDP(c,.018*cv.arcLength(c,True),True)
        if (len(q)!=4 or not cv.isContourConvex(q) or cv.contourArea(q)<.025*m.size
                or (q<1).any() or (q>=np.array(m.shape[::-1])-1).any()
                or abs(cv.contourArea(q)-m.sum())>.08*m.sum()):
            out.append(None);last=None;continue
        q=q[:,0].astype(float)
        if cv.contourArea(q.astype(np.float32),oriented=True)<0:q=q[::-1]
        if last is None:q=np.roll(q,-np.argmin(q.sum(1)),0)
        else:q=min((np.roll(q,k,0) for k in range(4)),key=lambda x:np.linalg.norm(x-last))
        last=q
        out.append((q/scale).round(3).tolist())
    return out


def motion_grid(d,brief,lo,hi):
    """Sparse projected motion and relative depth. Never include invented fill."""
    grid=np.zeros((hi-lo,32,32,2),np.float32)
    if not brief or 'label' not in brief or not len(brief['xyz']):return grid
    world=d['mundo'];size=np.array(d['tamanho'],float)
    born=np.asarray(brief['born'])
    if not np.all(np.diff(born)>=0):return grid
    for j in range(hi-lo):
        i=lo+j
        if d['areas']['Camera']['estado'][i]!='medida':continue
        a,b=np.searchsorted(born,[j-1.5,j+1.5])
        sel=slice(a,b,max(1,(b-a)//5000))
        dt=j-born[sel]
        opacity=brief['opacity'][sel]*np.exp(-.5*(dt/np.maximum(brief['life'][sel],1e-6))**2)
        v=brief['v'][sel]
        xyz=brief['xyz'][sel]+v*dt[:,None]
        R=np.asarray(world['rotacao_camera'][i]);f=world['focal_px'][i]
        p=(xyz-world['origem_camera'][i])@R
        q=p+v@R
        ok=(brief['label'][sel]>0)&(opacity>.15)&(p[:,2]>1e-5)&(q[:,2]>1e-5)
        p,q=p[ok],q[ok]
        uv=p[:,:2]/p[:,2:]
        xy=uv*f/size+.5
        speed=np.linalg.norm((uv-q[:,:2]/q[:,2:])*f,axis=1)
        ok=(xy>=0).all(1)&(xy<1).all(1)&(speed>max(size)*.001)
        x,y=(xy[ok]*32).astype(int).T
        ids=32*y+x
        counts=np.bincount(ids,minlength=1024)
        grid[j,:,:,0]=np.where(counts>=3,counts,0).reshape(32,32)
        grid[j,:,:,1]=(np.bincount(ids,weights=p[ok,2],minlength=1024)/np.maximum(counts,1)).reshape(32,32)
    return grid


def prior_path(cache,video,start,n):
    from areas_sensor import signature
    from pathlib import Path
    return Path(cache)/('movimento4d-'+signature(video,int(start),int(n),'regional1',None,1)+'.npz')


def filter_background(data,grid,cuts):
    # A 4D vote alone never removes evidence. Check independently against
    # consensus optical motion, limit removals and keep the original tracks.
    tracks=data['tracks'];n=tracks.shape[1]
    if grid.shape!=(n,32,32,2) or not np.isfinite(grid).all():return data
    bg=np.flatnonzero(data['cls']==0)
    result=None;size=np.asarray(data['size']);eps=.002*size.max()
    for i in range(1,n):
        if i in cuts or not grid[i,:,:,0].any():continue
        points=tracks[bg,i-1:i+1]
        good=np.isfinite(points).all((1,2))&(points[:,1]>=0).all(1)&(points[:,1]<size).all(1)
        ids=bg[good]
        if len(ids)<25:continue
        a,b=points[good,0],points[good,1]
        x,y=(32*b/size).astype(int).T
        support=grid[i,y,x]
        moving=(support[:,0]>=3)&(support[:,1]>0)
        if not moving.any() or moving.mean()>.4:continue
        M,ok=cv.estimateAffinePartial2D(a[~moving],b[~moving],ransacReprojThreshold=eps,maxIters=150)
        if M is None or ok.sum()<max(12,.65*(~moving).sum()):continue
        reject=moving&(np.linalg.norm(a@M[:,:2].T+M[:,2]-b,axis=1)>eps*1.5)
        if reject.any():
            if result is None:result=tracks.copy()
            result[ids[reject],i]=np.nan
    return data if result is None else dict(data,tracks=result)


def separate_leaves(rows,cache,cuts):
    """Before a turnover both page hypotheses can describe the same surface.
    Keep the additional identity only during independently visible intervals.
    """
    from pathlib import Path
    from areas_masks import containment
    from areas_sensor import digest,save_part
    result=[]
    for r in rows:
        candidates=[o for o in result if o["nome"]==r["nome"] and r["nome"] in PAGE]
        if not candidates:
            result.append(r)
            continue
        keep=r["tem"].copy()
        for o in candidates:
            both=np.flatnonzero(keep & o["tem"])
            for i in both:
                if containment(r["m"][i],o["m"][i])>.25:
                    keep[i]=False
        t=np.flatnonzero(keep)
        if not len(t):
            continue
        for run in np.split(t,np.flatnonzero((np.diff(t)>1)|np.isin(t[1:],cuts))+1):
            if len(run)<4:
                keep[run]=False
        if not keep.any():
            continue
        if not np.array_equal(keep,r["tem"]):
            rec=r["recorte"]
            path=Path(cache)/("alvo-"+digest("leaves1",rec["arquivo"],rec["parte"],keep)+".npz")
            r["m"][~keep]=False
            packed=np.packbits(r["m"].reshape(len(keep),-1),axis=1)
            save_part(path,{"m0":packed})
            r["tem"]=keep
            r["recorte"]=dict(rec,arquivo=path.name,parte="m0")
            r["conferencia"]=[x for x in r["conferencia"] if keep[int(x[0])]]
        result.append(r)
    return result


def protect_occlusion(area, row, others, lens, fps):
    """Recover rigid pose from two matching silhouettes and a tracked foreground.
    Keep measurements separate: no invented pixels, contacts or feature tracks.
    """
    if area.get("movimento")!="rigido" or "R" not in area or "m" not in row or not others:
        return
    masks=row["m"]
    n=len(masks)
    if len(area["estado"])!=n or n<5:return
    scale=row["escala"]
    zoom=np.asarray(row.get("zoom") if row.get("zoom") is not None else np.ones(n))
    sizes=np.array([cv.countNonZero(np.asarray(x,np.uint8)) for x in masks])
    shots=lens.shots(n)
    radius=max(4,round(fps*1.6))
    R,T=area["R"],area["t"]
    used=[]; partial=set(); checked_until=-1
    for i in range(2,n-2):
        if not sizes[i] or shots[i]!=shots[i-1] or i<checked_until:continue
        left=np.arange(max(0,i-radius),i)
        left=left[shots[left]==shots[i]]
        peak=sizes[left].max()
        if peak<100 or sizes[i]>.87*peak:continue
        a=left[sizes[left]>=.96*peak][-1]
        right=np.arange(i+1,min(n,a+radius+1))
        good=right[(shots[right]==shots[a]) & (sizes[right]>=.96*peak)]
        if not len(good):continue
        b=good[0]
        if not sizes[a:b+1].all() or any(area["estado"][k] in ("ausente","estimada") for k in (a,b)):continue
        if not (0<T[a][2] and .85<T[b][2]/T[a][2]<1.18 and np.linalg.norm(R[b]-R[a])<.55):continue
        if not np.all((zoom[a:b+1]>.95*zoom[a]) & (zoom[a:b+1]<1.05*zoom[a])):continue
        anchors=[cv.minAreaRect(cv.findNonZero(np.asarray(masks[k],np.uint8))) for k in (a,b)]
        c=np.array([x[0] for x in anchors])
        dims=np.array([sorted(x[1],reverse=True) for x in anchors])
        if dims.min()<4 or np.any(abs(dims[1]/dims[0]-1)>.12) or np.linalg.norm(c[1]-c[0])>.6*dims[0,0]:continue
        box=cv.boxPoints(anchors[0])
        e=max(np.diff(box,axis=0),key=np.linalg.norm)/dims[0,0]
        axes=np.array([e,[-e[1],e[0]]]).T
        checked_until=b
        for k in range(i,b):
            if sizes[k]>.92*peak or sizes[k]<.055*peak:continue
            m=np.asarray(masks[k],np.uint8)
            cover=np.zeros_like(m)
            for other in others:
                if other.shape==masks.shape:cover |= np.asarray(other[k],np.uint8)
            if not cover.any() or np.count_nonzero(cover&m)>.25*sizes[k]:continue
            t=(k-a)/(b-a)
            expected=c[0]*(1-t)+c[1]*t
            pts=(cv.findNonZero(m).reshape(-1,2)-expected)@axes
            low,high=pts.min(0),pts.max(0)
            half=(dims[0]*(1-t)+dims[1]*t)/2
            if np.any(high-low>2.35*half):continue
            # Pin the surviving edge. Score only the predicted missing portion.
            shift=np.where(abs(low+half)<abs(high-half),low+half,high-half)
            shift=np.where(high-low>1.75*half,(high+low)/2,shift)
            delta=axes@shift
            if np.linalg.norm(delta)>.19*dims[0,0]:continue
            pos=expected+delta
            offset=np.rint(pos-c[0]).astype(int)
            x,y,w,h=cv.boundingRect(np.asarray(masks[a],np.uint8))
            x1,y1=x+offset[0],y+offset[1]
            if x1<0 or y1<0 or x1+w>m.shape[1] or y1+h>m.shape[0]:continue
            template=np.asarray(masks[a][y:y+h,x:x+w],bool)
            hit=m[y1:y1+h,x1:x1+w].astype(bool)
            missing=template & ~hit
            if (hit&template).sum()<.78*sizes[k] or not missing.any():continue
            blocked=cover[y1:y1+h,x1:x1+w]
            fraction=np.count_nonzero(missing&blocked)/missing.sum()
            if fraction>=.25:partial.add(k)
            if fraction<.68:continue
            u,_,v=np.linalg.svd((1-t)*R[a]+t*R[b])
            rot=u@v
            trans=(1-t)*T[a]+t*T[b]
            trans[:2]+=delta*trans[2]/(scale*lens.f*zoom[k])
            local=R[a].T@(area["centro"][a]-T[a])
            R[k],T[k]=rot,trans
            area["centro"][k]=trans+rot@local
            area["estado"][k]="estimada"
            if "origem_rotacao" in area:area["origem_rotacao"][k]="ligacao"
            used.append(int(k))
    for a,b in zip(sorted(used),sorted(used)[1:]):
        if not 1<b-a<=round(.25*fps) or shots[a]!=shots[b]:continue
        if not all(k in partial for k in range(a+1,b)):continue
        if np.linalg.norm(R[a]-R[b])>.35 or np.linalg.norm(T[a]-T[b])>.1*T[a][2]:continue
        for k in range(a+1,b):
            t=(k-a)/(b-a)
            u,_,v=np.linalg.svd((1-t)*R[a]+t*R[b])
            R[k]=u@v
            T[k]=(1-t)*T[a]+t*T[b]
            area["centro"][k]=T[k]+R[k]@R[a].T@(area["centro"][a]-T[a])
            area["estado"][k]="estimada"
            if "origem_rotacao" in area:area["origem_rotacao"][k]="ligacao"
            used.append(k)
    if used:area["oclusao_parcial"]=sorted(used)


def reconnect_flexible(area, pixels, cuts, max_gap=8, blend=1., stretch=.12):
    """Join mutually unique local continuations. Never mark hidden samples visible."""
    seen=np.asarray(area["visivel"],bool)
    n,width=seen.shape
    if not width or area.get("reconexoes_locais"):return
    start=seen.argmax(0)
    end=n-1-seen[::-1].argmax(0)
    shot=np.searchsorted(cuts,np.arange(n),side="right")
    stable=(seen.sum(0)>=2) & (end-start+1==seen.sum(0))
    candidates=[]
    for j in np.flatnonzero(stable):
        a=end[j]
        for b in np.unique(start[stable & (start>a+1) & (start<=a+max_gap+1)]):
            if shot[a]!=shot[b] or "ausente" in area["estado"][a:b+1]:continue
            support=np.flatnonzero(seen[a:b+1].all(0))
            if len(support)<3:continue
            x=pixels[a,j]
            dist=np.linalg.norm(pixels[a,support]-x,axis=1)
            pick=dist.argsort()[:7]
            near=support[pick[dist[pick]<100]]
            if len(near)<3:continue
            flow=pixels[b,near]-pixels[a,near]
            move=np.median(flow,axis=0)
            spread=np.median(np.linalg.norm(flow-move,axis=1))
            if blend and len(near)>=4:
                # Estimate rotation and bounded stretch about the missing sample.
                left=pixels[a,near]-x
                right=pixels[b,near]-x
                w=1/(16+np.linalg.norm(left,axis=1))**2
                w/=w.sum()
                u,v=w@left,w@right
                p,q=left-u,right-v
                den=w@(p*p).sum(1)
                if den>4:
                    c=w@(p*q).sum(1)/den
                    s=w@(p[:,0]*q[:,1]-p[:,1]*q[:,0])/den
                    mag=np.hypot(c,s)
                    if .65<mag<1.45 and c>.5:
                        mat=np.array([[c,s],[-s,c]])*np.clip(mag,1-stretch,1+stretch)/mag
                        err=np.median(np.linalg.norm(q-p@mat,axis=1))
                        pred=v-u@mat
                        # Allow wider turns only with consistent support on all neighbours.
                        residual=np.linalg.norm(q-p@mat,axis=1)
                        limit=min(32.,max(15.,dist.min())) if residual.max()<.5 else 15.
                        if err<spread*.8 and np.linalg.norm(pred-move)<limit:
                            move=move+blend*(pred-move)
                            spread=(1-blend)*spread+blend*err
            if spread>5:continue
            for k in np.flatnonzero(stable & (start==b)):
                y=pixels[b,k]
                error=np.linalg.norm(y-x-move)
                if error>min(12,6+spread*2):continue
                # Reject jumps to an already visible neighbour or a crossing strand.
                if np.linalg.norm(pixels[b,near]-y,axis=1).min()<error:continue
                if dist.min()<error:continue
                candidates.append((float(error+.45*(b-a)),int(j),int(k)))
    joins=[]
    for score,j,k in sorted(candidates):
        if any(s<score+2 and (u==j or v==k) and (u,v)!=(j,k) for s,u,v in candidates):continue
        joins.append((j,k))
    if not joins:return
    parent=np.arange(width)
    fields=[(area,key) for key in ("visivel","profundidade_lida","pontos_vivos") if key in area]
    if "pontos_vivos" in area.get("mundo",{}):fields.append((area["mundo"],"pontos_vivos"))
    arrays=[np.asarray(obj[key]).copy() for obj,key in fields]
    links=[]
    for j,k in sorted(joins,key=lambda pair:start[pair[1]]):
        root=parent[j]
        parent[k]=root
        for arr in arrays:arr[seen[:,k],root]=arr[seen[:,k],k]
        links.append((root,int(end[j]),int(start[k])))
    keep=parent==np.arange(width)
    for (obj,key),arr in zip(fields,arrays):obj[key]=arr[:,keep].tolist()
    index=np.cumsum(keep)-1
    area["reconexoes_locais"]=[[int(index[r]),a,b] for r,a,b in links]


def reconnect_scene(data):
    for area in data["areas"].values():
        if area.get("movimento")!="organico" or "visivel" not in area:continue
        xyz=np.asarray(area["pontos_vivos"],float)
        if xyz.ndim!=3 or not xyz.size:continue
        pixels=xyz[:,:,:2]*data["focal_px"]/np.maximum(xyz[:,:,2:],1e-8)
        pixels*=720./min(data["tamanho"])
        offset=int(area.get("inicio",0))
        reconnect_flexible(area,pixels,np.asarray(data["cortes"])-offset,max(2,round(data["fps"]*.27)))
