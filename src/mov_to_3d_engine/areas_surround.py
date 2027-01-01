"""A second, strictly orbital layer for dynamic occlusion in the Mac viewer.

A sample belongs to one material triangle for one shot. Only the nearest,
identified surface may supply colour. No unseen colour or predicted position
ever enters camera, depth, optical flow, mesh, association, scores or training.
Appended TA4D0002 records stay outside every original (fixed, moving) range.
Older readers ignore the suffix entirely, including in their frontal view.
"""
from collections import defaultdict
import numpy as np
import cv2

from areas_place import _scene_scale
from areas_layers import BODY, UNKNOWN

REUSED, INFERRED, PREDICTED = -2, -3, -4
LIMIT = 384000
PER_FRAME = 2800
MAX_TARGETS = 24
MAX_VIEWS = 36
OBSERVED = {"medida","textura","marcada","recuperada","detectada"}
FAIL = (KeyError, TypeError, ValueError, IndexError, OverflowError,
        ZeroDivisionError, FloatingPointError, np.linalg.LinAlgError, cv2.error)


def triangles(faces, n):
    if not 3 <= n <= 32000 or not 1 <= len(faces) <= 50000:
        raise ValueError("mesh bounds")
    if isinstance(faces,np.ndarray) and faces.ndim==2 and faces.shape[1]==3:
        t=faces
    else:
        if any(not 3<=len(f)<=32 for f in faces):
            raise ValueError("face size")
        t=np.asarray([(f[0],i,j) for f in faces for i,j in zip(f[1:-1],f[2:])])
    if len(t)>80000 or t.dtype.kind not in "iu" or t.min()<0 or t.max()>=n:
        raise ValueError("indices")
    return t.astype(np.int32,copy=False)


def surface_samples(V, faces, count):
    """Stratified rest-area sampling. The same barycentric address at every frame."""
    tri=triangles(faces,len(V))
    A,B,C=V[tri].transpose(1,0,2)
    area=np.linalg.norm(np.cross(B-A,C-A),axis=1)*.5
    total=float(area.sum())
    if not 1e-10<total<1e10:
        raise ValueError("degenerate surface")
    i=np.arange(count)+.5
    take=np.searchsorted(np.cumsum(area),total*i/count)
    x=np.sqrt((i*.7548776662466927)%1)
    y=(i*.5698402909980532)%1
    w=np.column_stack([1-x,x*(1-y),x*y])
    return tri,tri[take],w,np.sqrt(total/count)


def winding(v,tri):
    """A closed oriented skin can veto the unseen side even on very thin sheets."""
    edge=tri[:,[0,1,1,2,2,0]].reshape(-1,2)
    if len(edge)%2:
        return 0
    key=edge[:,0].astype(np.int64)*len(v)+edge[:,1]
    reverse=edge[:,1].astype(np.int64)*len(v)+edge[:,0]
    if not np.array_equal(np.sort(key),np.sort(reverse)):
        return 0
    a,b,c=(v-v.mean(0))[tri].transpose(1,0,2)
    return np.sign(np.einsum("ij,ij->",a,np.cross(b,c)))


def coordinates(v, tr, bary):
    a,b,c=v[tr].transpose(1,0,2)
    p=a*bary[:,:1]+b*bary[:,1:2]+c*bary[:,2:]
    n=np.cross(b-a,c-a)
    length=np.linalg.norm(n,axis=1)
    return p,n/np.maximum(length[:,None],1e-13),length>1e-13


def image_support(p, normals, ok, cam, t, mask, expected, pred_vertices):
    """Nearest-depth test with a small footprint. Competing objects never vote."""
    h,w=mask.shape
    uv=p[:,:2]*cam.f[t]/p[:,2:]+cam.c
    if not np.isfinite(uv).all() or np.max(np.abs(uv))>1e7:
        raise ValueError("projection")
    x,y=np.rint(uv).astype(np.int32).T
    inside=(x>=0)&(x<w)&(y>=0)&(y<h)&ok
    depth=np.full((h,w),np.inf,np.float32)
    np.minimum.at(depth,(y[inside],x[inside]),p[inside,2])
    footprint=np.isfinite(depth)
    pixel=float(np.median(p[:,2])/cam.f[t])
    radius=int(np.clip(round(.80*expected/pixel),1,6))
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,)*2)
    cover=cv2.dilate(footprint.astype(np.uint8),kernel)!=0
    shared=(mask&cover).sum()
    # Trimmed coverage tolerates authentic occlusions, not a floating or unrelated guide.
    if shared<15 or shared<.25*cover.sum() or shared<.25*mask.sum():
        return None
    nearest=cv2.erode(depth,kernel)
    interior=cv2.erode(mask.astype(np.uint8),np.ones((3,3),np.uint8))!=0
    x=x.clip(0,w-1); y=y.clip(0,h-1)
    far=p[:,2]-nearest[y,x]
    obliquity=np.abs(np.einsum("ij,ij->i",normals,p))/np.maximum(np.linalg.norm(p,axis=1),1e-9)
    seen=(inside & interior[y,x] & ~pred_vertices & (far<max(.35*expected,.72*pixel)) & (obliquity>.28))
    if seen.sum()<max(6,len(p)*.012):
        return None
    # For occluded back samples require separation from the visible skin.
    hidden=(inside & (far>max(.42*expected,.80*pixel))) | (ok & ~inside) | pred_vertices
    return x,y,seen,hidden,shared/max(1,(mask|cover).sum())


def _preview(a,i):
    values=a.get("escala_previa") or ()
    return values[i] if i<len(values) and .25<values[i]<4 else 1.


def _poses(d,a,b,lo,hi,mesh,contour_only=False):
    """Return the viewer's physical camera coordinates. Never substitute a box."""
    world=d["mundo"];cam=b["cam"]
    g=a.get("geometria") or {}
    partial=a.get("malha_parcial") or ()
    first=int(a.get("inicio") or 0)
    shot=world["tomada"][lo]
    hidden={entry["quadro"]:entry for entry in (g.get("continuidade") or ()) if
            entry.get("fonte") in ("retorno_verificado","saida_prevista") and
            .15<=entry.get("suporte",0)<=1}
    forbid=set(g.get("sem_suporte") or ())|set(g.get("quadros_interpolados") or ())
    if not contour_only:
        forbid.update((a.get("validacao") or {}).get("previsoes") or ())
    forbid.update((a.get("mhr") or {}).get("quadros_interpolados") or ())
    anchor=next((r for r in g.get("fixos",[]) if r.get("tomada")==shot),None)
    lock=next((r for r in a.get("fixo",[]) if r.get("tomada")==shot and r.get("estado")=="fixo"),None)
    states=a.get("estado") or ()
    V=np.asarray(g.get("vertices",[]),float)
    if g and (V.ndim!=2 or V.shape[1]!=3 or len(V)>8192):
        return
    for i in range(lo,hi):
        j,t=i-first,i-lo
        if not 0<=j<len(states) or world["tomada"][i]!=shot:
            continue
        if d["areas"]["Camera"]["estado"][i] not in ("medida","marcada"):
            continue
        predicted=hidden.get(i) if states[j]=="ausente" else None
        if contour_only:
            # A projected guide can fit a real, independent silhouette even if
            # the raw rigid solve did not obtain an absolute orientation.
            # It may supply diffuse relief only, never an observation or identity.
            if predicted or i in forbid or states[j]!="estimada":
                continue
        elif not predicted and (i in forbid or states[j] not in OBSERVED):
            continue
        k=_scene_scale(a,np.array([j]),shot)
        if k is None:
            continue
        zoom=world["focal_px"][i]/d["focal_px"]
        if not .01<zoom<100:
            continue
        missing=()
        if mesh:
            if i not in mesh or predicted:
                continue
            v,f=mesh[i]
            v=np.asarray(v,float)
        elif g:
            f=g["faces"]
            if lock and anchor and i<(lock.get("movel_desde") or hi):
                if len(anchor["vertices"])!=len(V) or predicted:
                    continue
                v=cam.to_camera(np.asarray(anchor["vertices"],float),t)
            else:
                if predicted:
                    r,x=predicted["R"],predicted["t"]
                else:
                    r=(g.get("R") or a["R"])[j]
                    x=(g.get("t") or a["t"])[j]
                if np.shape(r)!=(3,3) or np.shape(x)!=(3,):
                    continue
                v=(V@np.asarray(r,float).T+np.asarray(x,float))*k[0]
                if predicted or ("sem_suporte" not in g and i not in (g.get("plano_estimado") or ())):
                    v[:,2]*=zoom
                    v*=1 if predicted else _preview(a,j)
        elif i<len(partial) and partial[i] and not predicted:
            part=partial[i]
            if len(part["vertices"])>8192:
                continue
            v=np.asarray(part["vertices"],float)*k[0]*_preview(a,i)
            v[:,2]*=zoom
            f=part["faces"]
            missing=part.get("vertices_previstos") or ()
        else:
            continue
        if v.ndim!=2 or v.shape[1]!=3 or not len(v) or not np.isfinite(v).all() or v[:,2].min()<=.001:
            continue
        yield t,v,f,missing,float(predicted["suporte"]) if predicted else 0.


def _frame(p,n,scale,colour,code,alpha,t,cam):
    """Thin, tangent-aligned Gaussians. Their lifetime is exactly one source frame."""
    normal=n@cam.R[t].T
    axis=np.zeros_like(normal)
    axis[np.arange(len(n)),np.abs(normal).argmin(axis=1)]=1
    tangent=np.cross(normal,axis)
    tangent/=np.maximum(np.linalg.norm(tangent,axis=1,keepdims=True),1e-9)
    R=np.stack([tangent,np.cross(normal,tangent),normal],axis=2)
    k=len(p)
    return dict(xyz=p@cam.R[t].T+cam.C[t],R=R,scale=np.tile([scale,scale,.20*scale],(k,1)),
                color=colour,opacity=alpha,label=code,pixel=np.full(k,scale*.22),v=np.zeros_like(p),
                born=np.full(k,t),life=np.full(k,.13))


def _mask(b,masks,t,label):
    if b.get("visibility") is not None:
        return b["visibility"][t]==label
    if masks is not None:
        own=masks[t]==label
        if label!=BODY and b.get("person_mask") is not None:
            own&=b["person_mask"][t]==0
        return own
    if label==BODY and b.get("person_mask") is not None:
        return b["person_mask"][t]!=0
    return None


def _phases(a,lo,hi,measured,contour_only):
    """Which consecutive poses have a common material coordinate system?

    The solver may re-initialize its tangent basis on recovery. A convincing
    silhouette says nothing about which longitude is facing the camera. Even
    on one shot the same triangle number can then refer to a different patch.
    """
    g=a.get("geometria") or {}
    axial=g.get("giro_axial")
    method=g.get("metodo")
    times=np.asarray([i[0] for i in measured],int)
    if contour_only or axial=="indeterminado":
        return {}
    if not (axial or method=="esfera_cone_tangente" or "encaixe_contorno" in g or
            "giro_por_textura" in g or "giro_superficie" in g or "giros_verificados" in g):
        # Unmodified, persistent model (e.g. fixed world geometry or MHR).
        return dict.fromkeys(times,0)
    between=np.zeros(hi-lo,bool)
    regions=g.get("giro_por_textura") or g.get("giros_verificados") or ()
    if regions:
        for record in regions:
            first,last=int(record["inicio"]),int(record["fim"])
            if first>=last or first<0:
                continue
            if "angulo_relativo_rad" in record and len(record["angulo_relativo_rad"])!=last-first+1:
                continue
            l=max(1,first-lo+1)
            r=min(hi-lo,last-lo+1)
            if r>l:
                between[l:r]=True
        for i in (g.get("giro_transportado") or ()):
            # Neither edge incident on a transported (unmeasured) frame.
            if lo<=i<hi:
                between[i-lo:i-lo+2]=False
    elif axial=="fluxo_relativo" or method=="esfera_cone_tangente" or "giro_superficie" in g:
        start=int(a.get("inicio") or 0)
        for key in ("giro_superficie","suporte_giro"):
            series=g.get(key) or ()
            for t in times:
                j=t+lo-start
                if 0<=j<len(series) and series[j] is not None:
                    between[t]=True
    elif axial:
        return {}
    else:
        between[:]=True
    # Only a continuous chain of observed adjacent pairs certifies phase.
    boundary=(np.diff(times)!=1)|~between[times[1:]]
    return {int(t):int(run[0]) for run in np.split(times,np.flatnonzero(boundary)+1)
            if len(run)>=2 for t in run}


def _target(d,a,b,lo,hi,mesh,masks,label,limit,*,contour_only=False):
    cam=b["cam"]
    rows=list(_poses(d,a,b,lo,hi,mesh,contour_only))
    measured=[r for r in rows if not r[-1]]
    if len(measured)<3:
        return None
    # A single bad sample, including the middle frame, cannot choose the atlas.
    by_topology=defaultdict(list)
    for j in np.linspace(0,len(measured)-1,min(len(measured),9),dtype=int):
        _,vertices,faces,_,_=measured[j]
        try:
            topology=triangles(faces,len(vertices))
        except FAIL:
            continue
        by_topology[(len(vertices),topology.tobytes())].append(j)
    group=max(by_topology.values(),key=len,default=[])
    if len(group)<3 or len(group)*2<=min(len(measured),9):
        return None
    _,v,f,_,_=measured[group[len(group)//2]]
    count=int(np.clip(limit*2,192,2600))
    tri,tr,bary,spacing=surface_samples(v,f,count)
    orientation=winding(v,tri)
    # Missing topology is not a correspondence. Unordered per-frame point clouds stay out.
    n=len(v)
    ref=np.linalg.norm(np.ptp(v,axis=0))
    def sample(row):
        t,vert,faces,gaps,pred=row
        if len(vert)!=n or (faces is not f and not np.array_equal(tri,triangles(faces,n))):
            return None
        extent=np.linalg.norm(np.ptp(vert,axis=0))
        if not .34*ref<extent<2.9*ref:
            return None
        p,normals,ok=coordinates(vert,tr,bary)
        if pred:
            return p,normals,ok,None
        mask=_mask(b,masks,t,label)
        if mask is None or mask.sum()<16:
            return None
        missing=np.isin(tr,gaps).any(1) if len(gaps) else np.zeros(count,bool)
        sup=image_support(p,normals,ok,cam,t,mask,spacing*extent/ref,missing)
        if sup is None or (contour_only and sup[4]<.50):
            return None
        if orientation:
            x,y,seen,hidden,q=sup
            back=orientation*np.einsum("ij,ij->i",normals,p)>0
            sup=x,y,seen&~back,hidden|back,q
        return p,normals,ok,sup

    phases=_phases(a,lo,hi,measured,contour_only)
    deposits={}
    ratios,quality,tonal=[],[],[]
    covered=np.zeros(count,np.int32)
    zkeys=b.get("z_keys")
    for j in np.linspace(0,len(measured)-1,min(len(measured),MAX_VIEWS),dtype=int):
        row=measured[j];t=row[0];view=sample(row)
        if view is None:
            continue
        p,normals,ok,(x,y,seen,_,q)=view
        # Visible colour from one track only. No averaging across shots or hidden samples.
        colour=np.asarray(b["frames"][t][y[seen],x[seen]],float)/255
        if not np.isfinite(colour).all():
            continue
        if len(colour)<6:
            continue
        covered[seen]+=1
        quality.append(q)
        tonal.append((t,np.median(colour,axis=0)))
        if t in phases:
            key=phases[t]
            if key not in deposits:
                deposits[key]=(np.zeros((count,3),np.float64),np.zeros(count,np.int32))
            texture,votes=deposits[key]
            texture[seen]+=colour
            votes[seen]+=1
        if zkeys is not None and len(zkeys):
            m=int(np.argmin(np.abs(zkeys-t)))
            if abs(int(zkeys[m])-t)<=2:
                z=b["z_maps"][m][y[seen],x[seen]]/p[seen,2]
                z=z[np.isfinite(z)&(z>0)]
                if len(z)>=6:
                    ratios.append((t,float(np.median(z))))
    if len(quality)<3 or np.median(quality)<.33 or np.count_nonzero(covered>=2)<max(8,count*.03):
        return None
    atlases={}
    observed=np.zeros(count,bool)
    for key,(texture,votes) in deposits.items():
        known=votes>=2
        if np.count_nonzero(known)<max(8,count*.03):
            continue
        texture[known]/=votes[known,None]
        texture[~known]=np.median(texture[known],axis=0)
        atlases[key]=(texture,known)
        observed|=known
    # Very short fragments may have just one sample. Get a conservative
    # diffuse colour from the current mask instead of painting the old atlas.
    unknown=np.zeros(count,bool)
    # Scale the mesh along each camera ray without distorting its silhouette.
    # Multiple depth samples can adjust *display* only. Never feed them back.
    if len(ratios)>=3:
        z=np.asarray(ratios)
        mid=np.median(z[:,1])
        if not .20<=mid<=5 or np.median(np.abs(np.log(z[:,1]/mid)))>.33:
            return None
        smoothed=[np.median(z[max(0,j-2):j+3,1]) for j in range(len(z))]
        gain=np.interp(np.arange(hi-lo),z[:,0],smoothed)
    else:
        gain=np.ones(hi-lo)
    parts=[]
    report=defaultdict(int)
    for row in rows:
        t,vert,_,_,pred=row
        view=sample(row)
        if view is None:
            continue
        p,normals,ok,support=view
        select=ok if pred else ok&support[3]&~support[2]
        if contour_only:
            # Do not extrude through an occluder, hole or the edge of frame.
            q=p[:,:2]*cam.f[t]/p[:,2:]+cam.c
            inside=np.all((q>=1)&(q<[cam.w-1,cam.h-1]),axis=1)
            select &= inside & _mask(b,masks,t,label)[support[1],support[0]]
        ks=np.flatnonzero(select)
        if len(ks)>limit:
            # Deterministic subset in material coordinates, without changing silhouettes.
            rank=((ks.astype(np.int64)+1)*2654435761)%4294967296
            ks=ks[np.argpartition(rank,limit)[:limit]]
        if not len(ks):
            continue
        atlas=atlases.get(phases.get(t))
        if atlas is not None and not pred:
            texture,known=atlas
            colors=texture[ks]
        else:
            known=unknown
            if not pred:
                x,y,seen=support[:3]
                if seen.sum()<6:
                    continue
                tone=np.median(b["frames"][t][y[seen],x[seen]],axis=0)/255.
            else:
                # For a preview of an occlusion use only a neutral material
                # from an observed frame. It never votes in a later atlas.
                tone=min(tonal,key=lambda pair:abs(pair[0]-t))[1]
            if not np.isfinite(tone).all():
                continue
            colors=np.broadcast_to(tone,(len(ks),3))
        code=np.where(known[ks],REUSED,INFERRED)
        if pred:
            code[:]=PREDICTED
            report["previsoes"]+=len(ks)
        else:
            report["outras_vistas"]+=int(known[ks].sum())
            report["material_estimado"]+=int((~known[ks]).sum())
        alpha=(np.where(known[ks],.76,.52) if not pred else np.full(len(ks),.36*pred+.08))
        if contour_only:
            alpha*=.68
        sigma=spacing*gain[t]*np.linalg.norm(np.ptp(vert,axis=0))/ref
        parts.append(_frame(p[ks]*gain[t],normals[ks],sigma,colors,code,alpha,t,cam))
    if not parts:
        return None
    if contour_only:
        report['estimadas_contorno']=len(parts)
    return parts,dict(report,quadros=len(parts),vistas=len(quality),amostras=count,
                      observadas=int(observed.sum()),trechos_de_textura=len(atlases),sobreposicao=round(float(np.median(quality)),4))


def _skin(d,a,b,lo,hi,masks,label,limit):
    """An optional back relief for a deforming foreground, with no claimed anatomy.

    Each sample is behind a visible, bidirectionally tracked patch. Fit the
    range only from depth keys of this instance, in the same run. Do not connect
    fragments through gaps, paint a logo or transfer pixels from an occluder.
    """
    cam=b["cam"]
    depth=b.get("z_maps")
    if depth is None or (b.get("visibility") is None and masks is None) or b.get("z_keys") is None:
        return None
    keys=np.asarray(b["z_keys"],int)
    if keys.ndim!=1 or len(keys)!=len(depth) or len(keys)<2:
        return None
    index={int(k):j for j,k in enumerate(keys)}
    states=a["estado"]
    live=a["visivel"]
    world=a["mundo"]["pontos_vivos"]
    if hi>len(states) or hi>len(world) or hi>len(live) or a.get("inicio"):
        return None
    camera=d["areas"]["Camera"]["estado"]
    layers={}
    observed={}
    banned=set((a.get("validacao") or {}).get("previsoes") or ())
    for i in range(lo,hi):
        if i in banned or states[i] not in OBSERVED or camera[i] not in ("medida","marcada"):
            continue
        t=i-lo
        pts=np.asarray(world[i],float)
        active=np.asarray(live[i],bool)
        if (active.ndim!=1 or not 8<=len(active)<=1024 or pts.shape!=(len(active),3)
                or active.sum()<8 or not np.isfinite(pts[active]).all()):
            continue
        sk=_mask(b,masks,t,label)
        if sk is None or sk.shape!=(cam.h,cam.w):
            continue
        y,x=np.nonzero(sk)
        if len(y)<76 or len(y)>.70*cam.w*cam.h:
            continue
        u,v=max(0,int(x.min())-2),max(0,int(y.min())-2)
        x1,y1=int(x.max())+3,int(y.max())+3
        crop=sk[v:y1,u:x1].astype(np.uint8)
        if not np.any(crop==0):
            continue
        inside=cv2.distanceTransform(crop,cv2.DIST_L2,5)
        if not 3.5<=inside.max()<=max(cam.w,cam.h)*.42:
            continue
        uv,z=cam.project(pts[active],t)
        on=np.isfinite(z)&np.isfinite(uv).all(1)&(uv>=[u,v]).all(1)
        on&=(uv<[u+crop.shape[1]-.51,v+crop.shape[0]-.51]).all(1)
        ids=np.flatnonzero(on)
        if not len(ids):
            continue
        X,Y=np.rint(uv[ids]).astype(int).T
        r=inside[Y-v,X-u]
        good=r>=1.6
        ids=ids[good]
        if len(ids)<max(7,.52*len(z)):
            continue
        anchor=np.median(z[ids])
        if anchor<=.001 or np.median(abs(np.log(z[ids]/anchor)))>.10:
            continue
        keep=np.abs(np.log(z[ids]/anchor))<.19
        ids=ids[keep]
        if len(ids)<7:
            continue
        X,Y=X[good][keep],Y[good][keep]
        if cv2.contourArea(cv2.convexHull(uv[ids].astype(np.float32)))<.11*len(y):
            continue
        distance=inside[Y-v,X-u]
        col=np.median(b["frames"][t][Y,X],axis=0)/255.
        if not np.isfinite(col).all():
            continue
        if t in index:
            field=np.asarray(depth[index[t]])
            if field.shape!=sk.shape:
                return None
            readings=field[Y,X]
            valid=(readings>.001)&np.isfinite(readings)
            if valid.sum()>=7:
                ratio=readings[valid]/z[ids][valid]
                k=float(np.median(ratio))
                if .33<=k<=3. and np.median(abs(np.log(ratio/k)))<.112:
                    observed[t]=k
        # Sample a fixed subset of persistent point IDs. Nothing is extrapolated
        # beyond this silhouette, including through holes.
        j=np.flatnonzero(active)[ids]
        take=np.argsort((j.astype(np.int64)*2654435761)%4294967296)[:limit]
        g=cv2.GaussianBlur(inside,(5,5),1.)
        dy,dx=np.gradient(g)
        normal=np.c_[-dx[Y-v,X-u],-dy[Y-v,X-u],np.ones(len(Y))]
        normal/=np.linalg.norm(normal,axis=1,keepdims=True)
        layers[t]=(uv[ids[take]],z[ids[take]],col,normal[take],distance[take],len(y))
    if len(observed)<2:
        return None
    parts=[]
    spans=np.array(sorted(layers))
    for times in np.split(spans,np.where(np.diff(spans)!=1)[0]+1):
        ok=[int(t) for t in times if t in observed]
        if len(ok)<2:
            continue
        for t in map(int,times):
            start=int(np.searchsorted(ok,t))
            if t in observed:
                factor=observed[t]
                near=ok[max(0,start-1):start+2]
            elif start==0 or start==len(ok) or ok[start]-ok[start-1]>7:
                continue
            else:
                near=ok[start-1:start+1]
                factor=np.interp(t,near,[observed[k] for k in near])
            values=[observed[k] for k in near]
            if max(values)>1.22*min(values) or not .5<=cam.f[t]<=1.e7:
                continue
            uv,z,col,n,r,area=layers[t]
            z=z*factor
            # Maximal distance is limited by both local silhouette and range.
            back=z*(1+np.minimum(.085,1.30*r/cam.f[t]))
            q=np.column_stack(((uv-cam.c)/cam.f[t],np.ones(len(uv))))*back[:,None]
            sigma=float(np.clip(.52*np.sqrt(area/len(q)),.8,min(6.,.55*np.median(r)))*np.median(z)/cam.f[t])
            parts.append(_frame(q,n,sigma,np.tile(col,(len(q),1)),np.full(len(q),INFERRED),
                                np.full(len(q),.32),t,cam))
    if len(parts)<3:
        return None
    count=sum(len(p["born"]) for p in parts)
    return parts,dict(quadros=len(parts),vistas=len(observed),amostras=count,
                      outras_vistas=0,observadas=0,material_estimado=count,
                      relevo_deformavel=True,espessura="estimada_por_silhueta")


def _shape_only(a):
    g=a.get("geometria") or {}
    meta=g.get("encaixe_contorno") or {}
    return (isinstance(meta,dict) and a.get("classificacao_conjunta") and g.get("estimada")
            and "sem_suporte" in g and meta.get("referencia")=="mascara"
            and meta.get("ajuste")=="contorno_projetado"
            and .85<=meta.get("iou_mediana_depois",0)<=1
            and not (a.get("travada") or a.get("manual") or g.get("fixos")
                     or a.get("contato") or a.get("fator_apoio") or a.get("escala_previa"))
            and a.get("tipo")=="objeto" and a.get("movimento")=="rigido")


def complete(d,b,lo,hi,masks,names,mesh,remaining=LIMIT):
    """A bounded, optional orbital suffix. Short renders and diagnostics are unchanged."""
    opt=d.get("opcoes") or {}
    if (not opt.get("automatico") or opt.get("recuperacao")=="off" or
            not opt.get("apoios",True) or hi-lo<3 or hi-lo>4096 or
            not 0<=lo<hi<=d["quadros"] or remaining<24*(hi-lo)):
        return None,{}
    shots=d["mundo"]["tomada"][lo:hi]
    if len(shots)!=hi-lo or len(set(shots))!=1 or any(lo<cut<hi for cut in d.get("cortes",())):
        return None,{}
    people=[k for k,a in d["areas"].items() if a.get("tipo")=="corpo"]
    candidates=[]
    flexible=[]
    for key,a in sorted(d["areas"].items()):
        if a.get("tipo") not in ("objeto","animal","corpo") or a.get("travada"):
            continue
        body=bool(a.get("tipo")=="corpo" and mesh and len(people)==1)
        label=names.get(key,BODY if body else UNKNOWN)
        if label in (0,UNKNOWN) or (label==BODY and a.get("tipo")!="corpo"):
            continue
        if not (body or a.get("geometria") or a.get("malha_parcial")):
            meta=a.get("cobertura_organica") or {}
            if (opt.get("deformaveis",True) and isinstance(meta,dict)
                    and meta.get("origem")=="fluxo_ida_volta_e_textura"
                    and a.get("movimento")=="organico" and not a.get("manual")):
                flexible.append((key,a,label))
            continue
        candidates.append((key,a,label,mesh if body else {}))
    if not candidates and not flexible:
        return None,{}
    keep=candidates[:MAX_TARGETS]
    limit=min(PER_FRAME,remaining//(hi-lo))//max(1,len(keep))
    if limit<24:
        return None,{}
    parts=[];coverage={};declined={}
    for key,a,label,body in keep:
        try:
            item=_target(d,a,b,lo,hi,body,masks,label,limit)
        except FAIL as exc:
            declined[key]=type(exc).__name__
            continue
        try:
            if not body and _shape_only(a):
                rough=_target(d,a,b,lo,hi,{},masks,label,limit,contour_only=True)
                if rough and item:
                    # Time ranges are disjoint. Do not replace any measured layer.
                    item[0].extend(rough[0])
                    for field in ("quadros","estimadas_contorno","material_estimado"):
                        item[1][field]=item[1].get(field,0)+rough[1][field]
                elif rough:
                    item=rough
        except FAIL as exc:
            if not item:
                declined[key]=type(exc).__name__
                continue
        if item is None:
            declined[key]="apoio_insuficiente"
            continue
        more,coverage[key]=item
        parts.extend(more)
    # Reserve existing material samples first, including their per-frame indices.
    flex=flexible[:MAX_TARGETS-len(keep)]
    if flex:
        load=np.zeros(hi-lo,int)
        for p in parts:
            load[int(p['born'][0])]+=len(p['born'])
        budget=min(144,(remaining-int(load.sum()))//((hi-lo)*len(flex)),
                   (PER_FRAME-int(load.max()))//len(flex))
        for key,a,label in flex:
            if budget<8:
                declined[key]="limite_de_amostras"
                continue
            try:
                item=_skin(d,a,b,lo,hi,masks,label,budget)
            except FAIL as exc:
                declined[key]=type(exc).__name__
                continue
            if item is None:
                declined[key]="apoio_insuficiente"
                continue
            more,coverage[key]=item
            parts.extend(more)
    report=dict(alvos=coverage,sem_apoio=declined,
                fora_do_limite=len(candidates)+len(flexible)-len(keep)-len(flex))
    if not parts:
        return None,report
    btimes=np.concatenate([x["born"] for x in parts])
    order=np.argsort(btimes,kind="stable")
    if len(order)>remaining:
        raise ValueError("orbital budget")
    out={k:np.concatenate([x[k] for x in parts])[order] for k in parts[0]}
    if not all(np.isfinite(x).all() for x in out.values()):
        raise ValueError("orbital geometry")
    return out,dict(report,gaussianas=len(order))
