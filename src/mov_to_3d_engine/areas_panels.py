"""Planar tracking on the Mac: per-shot reference patches, optional common frames.

A supported physical face has an independent pose even if its bounding polygon
is inside another target. Hierarchy is extra metadata, never a motion constraint.
"""
from dataclasses import dataclass
from functools import lru_cache
import cv2
import numpy as np
import areas_planar as P
import areas_planar_track as T
import areas_panel_edges as boundaries
import areas_layers as layers
from areas_clip import seek
from areas_progress import report

MATERIALS=frozenset(("sheet of paper","sheet","paper","page","book","notebook","table","desk",
                      "drawer","card","panel","picture","poster","cabinet","screen","laptop",
                      "monitor","cell phone","phone","tablet","tv","door","board","box","window"))
SUPPORT=("medida","recuperada","marcada","textura")
MAX_PLANES=8
TEMP_LIMIT=256*1024**2
MAX_ROWS=36000
SAFE=P.BAD+(OSError,)


@dataclass
class Mark:
    ref: int
    q: np.ndarray
    origin: str
    extent: float=1.
    bounded: bool=True
    mask: object=None
    hints: object=None
    crop: object=None
    alternate: object=None
    limits: object=None
    manual: bool=False


@dataclass
class Panel:
    mark: Mark
    obs: dict
    poses: dict
    model: tuple
    scale: str
    fixed: bool=False
    parent: str=None
    reason: str=None
    id: str=None
    method: str="textura"
    # Optional measured enclosure of a manual crop. Used only to relate faces.
    enclosure: object=None


def calibration(d,size):
    n=int(d["quadros"])
    world=d.get("mundo") or {}
    base=float(d["focal_px"])
    f=np.array(world.get("focal_px",[base]*n),float)
    dims=np.asarray(d["tamanho"],float)
    if n<1 or not np.isfinite(base) or base<=0 or f.shape!=(n,) or not np.isfinite(f).all() or f.min()<=0:
        raise ValueError("lente")
    if dims.shape!=(2,) or not np.isfinite(dims).all() or dims.min()<2:
        raise ValueError("sensor")
    scale=np.array(size,float)/dims
    if abs(scale[0]/scale[1]-1.)>.012:
        raise ValueError("proporção")
    K=np.broadcast_to(np.eye(3),(n,3,3)).copy()
    K[:,0,0]=f*scale[0]; K[:,1,1]=f*scale[1]
    K[:,:2,2]=np.asarray(size,float)/2
    B,C,seen=None,None,None
    camera=d["areas"].get("Camera") or {}
    if not (camera.get("manual") or camera.get("travada")):
        try:
            rot=np.asarray(world['rotacao_camera'],float)
            origin=np.asarray(world['origem_camera'],float)
            state=np.asarray(camera["estado"])
            if rot.shape==(n,3,3) and origin.shape==(n,3) and state.shape==(n,):
                valid=np.isfinite(rot).all((1,2)) & np.isfinite(origin).all(1) & (state=="medida")
                valid &= np.max(np.abs(rot@rot.transpose(0,2,1)-np.eye(3)),axis=(1,2))<.003
                valid &= np.linalg.det(rot)>.99
                B,C,seen=rot,origin,valid
        except P.BAD:
            pass
    return K,scale,f/base,B,C,seen


def spans(d):
    n=int(d['quadros'])
    shots=np.asarray((d.get('mundo') or {}).get('tomada',np.zeros(n,dtype=int)))
    if shots.shape!=(n,):
        raise ValueError("tomadas")
    delimiters={0,n}
    delimiters.update(int(x) for x in d.get("cortes",()) if 0<int(x)<n)
    delimiters.update((np.flatnonzero(shots[1:]!=shots[:-1])+1).tolist())
    at=sorted(delimiters)
    return list(zip(at,at[1:]))


def owner(area,cache,n,size):
    source=layers.packed(area,cache,n)
    if source is None:
        return None
    rows,w,h=source
    if len(rows)!=n:
        return None
    @lru_cache(2)
    def read(t):
        return layers.scale_mask(rows[t],w,h,size)
    return read


def extent(area,t,zoom):
    i=t-int(area.get("inicio") or 0)
    g=area.get("geometria") or {}
    state=area.get("estado") or []
    if 0<=i<len(state) and state[i] in SUPPORT:
        for rows in (g.get("t"),area.get("t"),area.get("centro")):
            if rows and i<len(rows) and rows[i] and len(rows[i])==3:
                z=float(rows[i][2])*zoom[t]
                if .001<z<1000:
                    return z
    return 1.


def anchors(a,lo,hi,size,scale,K,zoom):
    """Contours seed the search only. The plane must be reacquired by appearance."""
    n=len(K)
    for t,q in enumerate(a.get("planos_observados") or ()):
        if q is None or not lo<=t<hi:
            continue
        panel=T.winding(np.array(q,float)*scale)
        if P.quad_ok(panel,size,22):
            yield 0,t,panel
    g=a.get("geometria") or {}
    if g.get("metodo")!="paineis" or len(g.get("vertices") or ())!=16:
        return
    v=np.asarray(g["vertices"],float)
    if v.shape!=(16,3) or len(g.get("R") or ())!=n or len(g.get("t") or ())!=n:
        return
    excluded=set(g.get("sem_suporte",()))|set(g.get("quadros_interpolados",()))
    for t in range(lo,hi):
        if t in excluded or (a.get("estado") or ["ausente"]*n)[t] not in SUPPORT:
            continue
        p=v@np.array(g["R"][t]).T+g["t"][t]
        p[:,2]*=zoom[t]
        for j,first in enumerate((0,8)):
            xyz=p[first:first+4]
            if xyz[:,2].min()<=0:
                continue
            uv=xyz@K[t].T
            panel=T.winding(uv[:,:2]/uv[:,2:])
            if P.quad_ok(panel,size,24) and np.all(panel>=0) and np.all(panel<size):
                yield j,t,panel


def windows(hits,lo,hi):
    """Do not connect two sightings across a long interval by contour alone."""
    keys=sorted(hits)
    breaks=[(a+b)//2+1 for a,b in zip(keys,keys[1:]) if b-a>26]
    for start,end in zip([lo]+breaks,breaks+[hi]):
        views={t:hits[t] for t in keys if start<=t<end}
        if views:
            yield start,end,views


def reference(hits,clip,masks,K):
    """Prefer spatially distributed texture that agrees with nearby frames.
    A large but motion-blurred or occluded outline is not a good keyframe.
    """
    keys=sorted(hits)
    large=max(keys,key=lambda i:P.area(hits[i]))
    if len(keys)<5:
        return large
    probed=[keys[j] for j in np.linspace(0,len(keys)-1,min(14,len(keys)),dtype=int)]
    quality=[]
    for t in dict.fromkeys([large]+probed):
        q=hits[t]
        if P.normal_for_rectangle(q,K[t]) is None:
            continue
        try:
            patch=T.Patch(clip,t,q,masks(t) if masks else None)
            if patch.texture<10:
                continue
            ranks=[]
            for j in (t+1,t-1,t+3,t-3):
                if j not in hits:
                    continue
                # Undo any cyclic permutation introduced by a rotated contour.
                nxt=min((np.roll(hits[j],i,axis=0) for i in range(4)),key=lambda a:np.linalg.norm(a-q))
                obs=patch.propose(j,nxt,masks(j) if masks else None)
                if obs is not None:
                    ranks.append(obs.span*np.sqrt(len(obs.source))/(1.+obs.error))
            if len(ranks)>=2:
                score=np.sqrt(P.area(q))*np.sum(ranks)/4.
                quality.append((score,t))
        except P.BAD:
            continue
    return max(quality)[1] if quality else large


def queue_marks(rows,manual,lo,budget):
    """Do not let multiple sightings of a single mask crowd out entire faces.

    First-frame rectangles have an independent appearance model. A later
    encounter is only joined by verified texture, never by a common name.
    Keep distinct mask-only sightings as fallback when texture is insufficient.
    """
    top=list(manual)
    rest=[]
    for s in rows:
        if s.ref==lo and s.limits is None:
            top.append(s)
        else:
            rest.append(s)
    # One opportunity per labelled surface before repeating another label.
    # Preserve the original order of the first proposals for each surface.
    seen={s.origin for s in top if s.origin}
    retries=[]
    for s in rest:
        if s.origin and s.origin in seen:
            retries.append(s)
        else:
            top.append(s)
            if s.origin:
                seen.add(s.origin)
    return (top+retries)[:budget]


def covered(mark,found):
    """A re-detection inside a solved, continuous segment adds no new plane."""
    if mark.manual or mark.limits is None or not mark.hints or not mark.origin:
        return False
    for p in found:
        if p.mark.origin!=mark.origin or p.mark.manual or mark.ref not in p.poses:
            continue
        keys=sorted(mark.hints)
        stride=max(1,len(keys)//21)
        views=keys[::stride]
        coincident=0
        for t in views:
            if t not in p.poses:
                continue
            a,b=mark.hints[t],p.poses[t][3]
            if T.overlap(a,b)>.81*max(P.area(a),P.area(b)):
                coincident+=1
        if coincident>=max(3,.72*len(views)):
            return True
    return False


def candidates(d,clip,lo,hi,cache,cal):
    K,scale,zoom,*_=cal
    size=clip.size;n=len(K)
    rows=[];ready={}
    @lru_cache(12)
    def shapes(t):
        return T.detect(clip.gray[t],K[t])
    indexes=np.unique(np.linspace(lo,hi-1,min(9,hi-lo),dtype=int))
    def alternate(ref,mark):
        # An enclosing face can be cropped in the marked frame. Keep only
        # proposals seen again within this shot, and try the closest ones first.
        tracked=[]
        for t in sorted((int(j) for j in indexes if j!=ref),key=lambda t:abs(t-ref)):
            for p in shapes(t):
                if P.area(p)<P.area(mark)*1.26:
                    continue
                if T.overlap(p,mark)<.5*P.area(mark):
                    continue
                tracked.append((t,p))
        return [(t,p) for t,p in tracked if any(k!=t and
                 T.overlap(p,q)>.62*max(P.area(p),P.area(q)) for k,q in tracked)][:3]
    manual=[]
    for key,a in d["areas"].items():
        if not isinstance(a,dict) or a.get("planar") or a.get("travada"):
            continue
        try:
            if a.get("tipo")=="superficie" and a.get("marca"):
                info=a["marca"];ref=int(info["quadro"])
                if not lo<=ref<hi:
                    continue
                x,y,w,h=map(float,info["caixa"])
                if w<5 or h<5:
                    continue
                mark=np.array([[x,y],[x+w,y],[x+w,y+h],[x,y+h]])*scale
                c=np.array(size)/2
                q=c+(mark-c)*zoom[ref]
                if not P.quad_ok(q,size,21):
                    continue
                face=T.cover_selection(q,shapes(ref))
                manual.append(Mark(ref,q if face is None else face,key,extent(a,ref,zoom),
                                   face is not None,crop=q if face is not None else None,
                                   alternate=alternate(ref,q) if face is None else None,manual=True))
                continue
            if not d.get("opcoes",{}).get("automatico"):
                continue
            if a.get("tipo")!="objeto" or a.get("nome") not in MATERIALS or a.get("manual"):
                continue
            m=owner(a,cache,n,size)
            if m is not None:ready[key]=m
            views={}
            for j,t,q in anchors(a,lo,hi,size,scale,K,zoom):
                views.setdefault(j,{})[t]=q
            for group in views.values():
                for start,end,hits in windows(group,lo,hi):
                    if len(rows)>=MAX_PLANES:
                        break
                    ref=reference(hits,clip,m,K)
                    q=hits[ref]
                    better=[p for p in shapes(ref) if T.overlap(q,p)>.78*max(P.area(q),P.area(p))]
                    if better:q=max(better,key=lambda p:T.overlap(p,q))
                    rows.append(Mark(ref,q,key,extent(a,ref,zoom),True,m,hits,limits=(start,end)))
        except SAFE:
            continue
    if d.get("opcoes",{}).get("automatico"):
        # The earliest well-exposed view is deterministic. Post-cut views cannot
        # seed a previous shot. Subsequent confirmed detections may seed a sheet
        # which was not in view in the first frame.
        later=[]
        for t in indexes:
            ref=int(t)
            faces=shapes(ref)
            for q in faces:
                match=None
                for key,read in ready.items():
                    area=read(ref)
                    if area is None or area.sum()<.24*P.area(q):
                        continue
                    inside=np.zeros(area.shape,np.uint8)
                    cv2.fillConvexPoly(inside,np.rint(q).astype("i"),1)
                    score=(inside & area).sum()/max(1,inside.sum())
                    if score>.68 and (match is None or score>match[0]):
                        match=score,key,read
                if ref>lo and match is None:
                    # Also consider unlabelled surfaces entering late. A second
                    # distinct frame must support a similar outline. This is a
                    # proposal only. Confirmation still requires unseen pixels.
                    if not any(T.overlap(q,s.q)>.57*max(P.area(s.q),P.area(q)) for s in rows+manual):
                        later.append((ref,q))
                    continue
                key=match[1] if match else None
                if any((s.ref==ref and s.limits is None and T.overlap(s.q,q)>.76*max(P.area(s.q),P.area(q)))
                      or (ref>lo and s.origin==key and key is not None) for s in rows):
                    continue
                depth=extent(d["areas"][key],ref,zoom) if key else 1.
                rows.append(Mark(ref,q,key,depth,True,match[2] if match else None))
            if len(rows)+len(manual)>=MAX_PLANES:
                break
        for ref,q in later:
            if len(rows)+len(manual)>=MAX_PLANES:
                break
            if any(T.overlap(q,s.q)>.57*max(P.area(s.q),P.area(q)) for s in rows+manual):
                continue
            if any(t!=ref and T.overlap(q,p)>.69*max(P.area(q),P.area(p)) for t,p in later):
                rows.append(Mark(ref,q,None))
    # A previous mark retains its meaning. Detections may add an independent
    # layer, never mutate the user's area/rectangle or force it onto a floor.
    return queue_marks(rows,manual,lo,MAX_PLANES),shapes


def solve(clip,mark,other,K,B,C,support,lo,hi):
    if mark.limits is not None:
        lo=max(lo,mark.limits[0]);hi=min(hi,mark.limits[1])
    if hi-lo<3 or not lo<=mark.ref<hi:
        return None
    try:
        primary=_direct(clip,mark,other,K,B,C,support,lo,hi)
    except P.BAD:
        primary=None
    if primary is not None:
        return primary
    edge=boundaries.select(clip,mark,K,lo,hi)
    if edge is not None:
        job,evidence,motion,model=edge
        return Panel(job,evidence,motion,model,"relativa" if job.extent==1. else
                     "aproximada_pelo_alvo",method="bordas")
    if not mark.alternate:
        return None
    for ref,q in mark.alternate:
        try:
            candidate=Mark(ref,q,None,mark.extent)
            edges=T.detect(clip.gray[ref],K[ref])
            whole=_direct(clip,candidate,edges,K,B,C,support,lo,hi)
            if not whole or mark.ref not in whole.poses:
                continue
            r,c,_,uv,_=whole.poses[mark.ref]
            if T.overlap(mark.q,uv)<.98*P.area(mark.q):
                continue
            # Rebase at the actual edit time. The alternate reference is never
            # substituted for the user's rectangle and cannot move it in time.
            at=(c,r,whole.model[2],float(c@r[:,2]))
            views,model=P.region(whole.poses,at,mark.ref,mark.q,K)
            patch=T.Patch(clip,mark.ref,mark.q)
            poses={};obs={}
            for t,v in views.items():
                sample=patch.check_projection(t,v[3])
                if sample is None:
                    continue
                H=P.square(v[3])@np.linalg.inv(P.square(mark.q))
                err=np.linalg.norm(P.project(sample.source,H)-sample.image,axis=1)
                residual=np.median(err[sample.control])
                if residual<=1.45 and np.percentile(err,80)<2.35:
                    poses[t]=(*v[:4],float(residual))
                    obs[t]=sample
            if mark.ref in poses and len(poses)>=9 and any(t+1 in poses and t+2 in poses for t in poses):
                return Panel(mark,obs,poses,model,whole.scale,whole.fixed,enclosure=whole.poses)
        except P.BAD:
            continue
    return None


def _direct(clip,mark,other,K,B,C,support,lo,hi):
    q=mark.q
    skin=mark.mask(mark.ref) if mark.mask else None
    own=T.exposed(clip.size,q,other)
    if skin is not None:
        own=skin if own is None else own & skin
    patch=T.Patch(clip,mark.ref,q,own)
    if patch.texture<10 and mark.hints and mark.mask and not mark.manual:
        control=patch.propose(mark.ref,mark.q,skin)
        if control is None:
            return None
    measures=patch.track(lo,hi,mark.mask,mark.hints)
    if len(measures)<3:
        return
    fixed,scale=False,"relativa" if mark.extent==1. else "aproximada_pelo_alvo"
    poses,model=P.stabilize(patch,measures,K,B,C,support,lo,hi,mark.mask)
    if poses:
        fixed=True;scale="mapa_da_camera"
    else:
        poses,model=P.decompose(measures,K,mark.ref,q,mark.extent,rectangular=mark.bounded)
    if not poses or mark.ref not in poses:
        return
    enclosure=poses if mark.crop is not None else None
    if mark.crop is not None:
        # Extra texture outside the selection may support its plane, but at
        # least some texture inside must independently agree. Otherwise a
        # moving sticker glued on top can be locked to its background.
        poses,model=P.region(poses,model,mark.ref,mark.crop,K)
        valid={}
        for t,v in poses.items():
            obs=measures[t]
            local=P.project(obs.source,np.linalg.inv(P.square(mark.crop)))
            inside=((local>=0)&(local<=1)).all(1)
            if inside.sum()>=4 and (obs.control&inside).any():
                valid[t]=v
        poses=valid
    if len(poses)<min(9,max(3,(hi-lo)//5)) or mark.ref not in poses:
        return
    if not any(i+1 in poses and i+2 in poses for i in poses):
        return
    return Panel(mark,measures,poses,model,scale,fixed,enclosure=enclosure)



def samples(first,second,count=27):
    keys=sorted(first.poses.keys() & second.poses.keys())
    return [keys[j] for j in np.unique(np.linspace(0,len(keys)-1,min(len(keys),count),dtype=int))]


def extent_at(panel,t):
    return (panel.enclosure or panel.poses)[t]


def seam(child,parent,common):
    """One and the same physical shared edge must remain visible in multiple views."""
    if len(common)<5:
        return
    a=np.stack([extent_at(child,t)[3] for t in common])
    b=np.stack([extent_at(parent,t)[3] for t in common])
    edges=np.array([[3,0],[0,1],[1,2],[2,3]])
    A=a[:,edges];B=b[:,edges[:,::-1]]
    dist=np.linalg.norm(A[:,:,None]-B[:,None],axis=-1).max(-1)
    x=np.linalg.norm(A[:,:,0]-A[:,:,1],axis=-1)
    y=np.linalg.norm(B[:,:,0]-B[:,:,1],axis=-1)
    length=np.minimum(x[:,:,None],y[:,None,:])
    ok=(dist<np.maximum(2.6,.048*length)) & (length>26.)
    i,j=np.unravel_index(np.argmax(ok.sum(0)),(4,4))
    if ok[:,i,j].mean()<.76:
        return
    ca=extent_at(child,common[0])[2][edges[i]]
    pa=extent_at(parent,common[0])[2][edges[j]]
    factor=np.linalg.norm(pa[0]-pa[1])/np.linalg.norm(ca[0]-ca[1])
    if not .05<factor<20:
        return
    # Angles are estimated independently. A hinge may turn, but its joining
    # endpoints should agree after ONE scale adjustment, not one per frame.
    residual=[]
    for t in common:
        p=extent_at(parent,t)[2][edges[j,::-1]]
        q=extent_at(child,t)[2][edges[i]]*factor
        residual.append(np.linalg.norm(q-p,axis=1).max()/np.linalg.norm(p[0]-p[1]))
    if np.percentile(residual,70)<.31:
        return float(factor)


def rescale(child,k,kind):
    if (not np.isfinite(k) or not .01<k<100. or
            any(np.min(item[2][:,2])*k<.0002 or np.max(item[2][:,2])*k>1.e4 for item in child.poses.values())):
        return False
    c,b,v,d=child.model
    child.model=(c*k,b,v*k,d*k)
    child.poses={i:(a,x*k,p*k,uv,e) for i,(a,x,p,uv,e) in child.poses.items()}
    if child.enclosure:
        child.enclosure={i:(a,x*k,p*k,uv,e) for i,(a,x,p,uv,e) in child.enclosure.items() if i in child.poses}
    child.scale=kind
    return True


def composite_surface(candidate,found):
    """A folded sheet may look like a single rectangle when it flattens.

    Suppress an extra, less persistent rectangle only when two better supported
    faces tile it, share an edge and demonstrably turn relative to each other.
    """
    if candidate.fixed or candidate.mark.manual or candidate.mark.origin is not None:
        return False
    t=candidate.mark.ref
    q=candidate.poses[t][3];total=P.area(q)
    parts=[]
    for child in found:
        if (child is candidate or t not in child.poses or child.mark.origin is not None or
                len(child.poses)<=len(candidate.poses)):
            continue
        a=child.poses[t][3]
        area=P.area(a)
        if .15*total<area<.81*total and T.overlap(a,q)>.9*area:
            for other in parts:
                b=other.poses[t][3]
                if T.overlap(a,b)>.075*total or T.overlap(a,q)+T.overlap(b,q)-T.overlap(a,b)<.845*total:
                    continue
                common=samples(child,other)
                if len(common)<8 or seam(child,other,common) is None:
                    continue
                turns=[child.poses[j][0][:,2]@other.poses[j][0][:,2] for j in common]
                if np.count_nonzero(np.asarray(turns)<.978)>=4:
                    return True
            parts.append(child)
    return False


def network(found,existing):
    """Only link to an earlier accepted surface, producing an acyclic graph."""
    used=set(existing);seq=0
    panels=[]
    # Parent before child. A stable order per shot keeps IDs through
    # changes of apparent size, including a fold turning toward the camera.
    queue=sorted((p for p in found if not composite_surface(p,found)),
                 key=lambda v:-P.area(extent_at(v,v.mark.ref)[3]))
    for i,s in enumerate(queue):
        options=[]
        for parent in panels:
            common=samples(s,parent)
            if len(common)<5:
                continue
            k=None if s.fixed and parent.fixed else seam(s,parent,common)
            if k is not None:
                options.append((0.,parent.id,k,"borda_compartilhada",common))
                continue
            ins=[];ratio=[]
            for t in common:
                a,b=extent_at(s,t)[3],extent_at(parent,t)[3]
                ins.append(T.overlap(a,b)/P.area(a))
                ratio.append(P.area(b)/P.area(a))
            # There is no physical-parent claim from image inclusion alone.
            if (np.median(ratio)>1.12 and np.mean(np.asarray(ins)>.74)>.60
                    and (s.mark.origin is None or s.mark.origin==parent.mark.origin
                         or (s.mark.manual and parent.mark.manual))):
                options.append((np.median(ratio),parent.id,None,"contencao_visual",common))
        if options:
            _,key,k,kind,common=min(options,key=lambda o:(o[0],o[1]))
            parent=next(p for p in panels if p.id==key)
            s.parent=key;s.reason=kind
            if not s.fixed and s.scale=="relativa":
                if k is not None:
                    rescale(s,k,"borda_comum_estimada")
                else:
                    # Use the ray at ONE jointly seen reference frame only. A
                    # drawer remains free to leave the plane and change depth.
                    t=min(common,key=lambda j:abs(s.mark.ref-j))
                    A,c=parent.poses[t][:2]
                    denom=float(s.poses[t][1]@A[:,2])
                    if denom>1.e-5:
                        rescale(s,float(c@A[:,2])/denom,"referencia_no_plano_estimada")
        while True:
            seq+=1
            key=("Subplano_" if s.parent else "Plano_")+str(seq)
            if key not in used:break
        used.add(key);s.id=key
        panels.append(s)
    return panels


def as_area(panel,lookup,cal):
    K,scale,zoom,B,C,support=cal
    n=len(K);ref=panel.mark.ref
    state=['ausente']*n
    check=[None]*n;controls=[None]*n
    xy=np.zeros((n,4,2));xyz=np.zeros((n,4,3))
    angles=np.broadcast_to(np.eye(3),(n,3,3)).copy()
    trans=np.zeros((n,3));H=[None]*n;relative=[None]*n
    origin=panel.mark.origin
    parent=lookup.get(panel.parent)
    v=panel.model[2]
    z=np.zeros((n,3))
    raw=panel.poses[ref][3]/scale
    source=np.linalg.inv(P.square(raw))
    timeline=[None]*n
    for t,(a,c,p,uv,e) in sorted(panel.poses.items()):
        angles[t]=a;angles[t,2]/=zoom[t]
        trans[t]=c;trans[t,2]/=zoom[t]
        xy[t]=uv/scale
        xyz[t]=p;xyz[t,:,2]/=zoom[t]
        is_return=t!=ref and t-(1 if t>ref else -1) not in panel.poses
        state[t]="recuperada" if is_return else "medida"
        if t==ref and panel.mark.manual:
            state[t]="marcada"
        # Residual units are sensor pixels. No error is inferred for the seed.
        check[t]=None if t==ref else round(float(e/scale.min()),4)
        controls[t]=int(panel.obs[t].control.sum())
        M=P.square(xy[t])@source
        if abs(M[2,2])>1e-9:
            H[t]=(M/M[2,2]).tolist()
        z[t]=a[:,2]
        if support is not None and support[t]:
            timeline[t]=dict(R=(B[t]@a).round(9).tolist(),t=(B[t]@c+C[t]).round(9).tolist())
        if parent is not None and t in parent.poses:
            pr,pc=parent.poses[t][:2]
            relative[t]=dict(R=(pr.T@a).round(9).tolist(),t=(pr.T@(c-pc)).round(9).tolist())
    patch=dict(origem=origin,referencia=ref,pai=panel.parent,relacao=panel.reason,
               contexto_da_marca=panel.enclosure is not None,
               marca_original=panel.mark.manual,metodo=panel.method,unidade_erro="distancia_normal_px" if panel.method=="bordas" else "reprojecao_px",
               escala=panel.scale,fixo_no_mapa=panel.fixed,controles=controls,
               homografias=H,normal_camera=z.round(9).tolist(),mundo=timeline)
    if parent is not None:
        patch["relativo"]=relative
    return dict(tipo="superficie",inicio=0,estado=state,erro_px=check,
                vertices=v.tolist(),faces=[[0,1,2],[0,2,3]],R=angles.tolist(),t=trans.tolist(),
                pontos2d=xy.round(5).tolist(),pontos3d=xyz.tolist(),planar=patch)


def process(d,gray,cache=None):
    """All-or-nothing attachment. Original areas, manual marks and lens are immutable."""
    n=int(d["quadros"])
    if len(gray)!=n or n<3 or not gray or gray[0].ndim!=2:
        raise ValueError("leitura incompleta")
    clip=T.Frames(gray)
    if any(frame.shape!=gray[0].shape or frame.dtype!=np.uint8 for frame in gray):
        raise ValueError("quadro incompatível")
    cal=calibration(d,clip.size);K,_,_,B,C,support=cal
    out={};skipped=0
    for lo,hi in spans(d):
        if hi-lo<3:continue
        jobs,shapes=candidates(d,clip,lo,hi,cache,cal)
        found=[]
        for i,mark in enumerate(jobs):
            if n*(1+len(found)+len(out))>MAX_ROWS:
                skipped+=1
                continue
            if covered(mark,found):
                skipped+=1
                continue
            report('Planos independentes|Independent planes',i,len(jobs))
            try:
                others=shapes(mark.ref)
                s=solve(clip,mark,others,K,B,C,support,lo,hi)
            except SAFE:
                s=None
            if s is None:
                skipped+=1
                continue
            duplicate=False
            for other in found:
                common=samples(s,other,10)
                # Manual jobs come first. Two explicit marks may refer to
                # distinct regions on one face. Don't draw a third automatic
                # copy when it matches an already measured selection.
                if len(common)<3 or (s.mark.manual and other.mark.manual):
                    continue
                ious=[T.overlap(s.poses[t][3],other.poses[t][3])/max(P.area(s.poses[t][3]),P.area(other.poses[t][3])) for t in common]
                if np.median(ious)>.83:
                    duplicate=True
                    break
            if not duplicate:
                found.append(s)
        if jobs:report('Planos independentes|Independent planes',len(jobs),len(jobs))
        ready=network(found,set(d["areas"])|set(out))
        skipped+=len(found)-len(ready)
        lookup={s.id:s for s in ready}
        for panel in ready:
            result=as_area(panel,lookup,cal)
            owner_area=d["areas"].get(panel.mark.origin) or {}
            blockers=(owner_area.get("geometria") or {}).get("oclusores_2d")
            if isinstance(blockers,list) and len(blockers)==n:
                result["planar"]["oclusores_2d"]=[v if t in panel.poses else None for t,v in enumerate(blockers)]
            out[panel.id]=result
    return out,skipped


def read(d,video):
    n=int(d["quadros"]);w,h=map(int,d["tamanho"])
    if not 3<=n<=MAX_ROWS or min(w,h)<4:
        raise ValueError("trecho inválido")
    factor=min(1.,960./max(w,h),np.sqrt(TEMP_LIMIT/(n*w*h)))
    size=(round(w*factor),round(h*factor))
    if min(size)<86 or max(size)<190:
        raise ValueError("orçamento de imagem")
    cap=cv2.VideoCapture(str(video))
    gray=[]
    try:
        if not cap.isOpened() or not seek(cap,int(d.get("primeiro_quadro") or 0),video):
            raise OSError("vídeo")
        for i in range(n):
            ok,image=cap.read()
            if not ok or abs(image.shape[1]/image.shape[0]-w/h)>.012:
                raise ValueError("quadro ou proporção")
            if image.shape[1::-1]!=size:
                image=cv2.resize(image,size,interpolation=cv2.INTER_AREA)
            gray.append(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY))
    finally:
        cap.release()
    return gray


def attach(d,video,cache=None):
    options=d.get("opcoes") or {}
    if (not video or not options.get("apoios",True) or options.get("recuperacao")=="off" or
            not d.get('areas') or d.get("rastreamento_planar") or
            any(isinstance(a,dict) and a.get("planar") for a in d["areas"].values())):
        return
    if not options.get("automatico") and not any(isinstance(a,dict) and a.get("tipo")=="superficie"
            and a.get("marca") for a in d["areas"].values()):
        return
    try:
        gray=read(d,video)
        fresh,skipped=process(d,gray,cache)
        if not fresh:
            return
        d["areas"].update(fresh)
        d["rastreamento_planar"]=dict(planos=len(fresh),subplanos=sum(a["planar"]["pai"] is not None
            for a in fresh.values()),descartados=skipped,metodo="planos_validados_3d")
    except SAFE as exc:
        d.setdefault("avisos",[]).append("Planos adicionais indisponíveis · "+type(exc).__name__)
