"""Bounded rigid corrections from observed segments. Never overwrite raw tracks."""
import cv2
import numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter1d
from areas_clip import seek
from areas_progress import report


def segments(gray, mask, detector):
    x,y,w,h=cv2.boundingRect(mask)
    if min(w,h)<24:return None
    x0,y0=max(0,x-5),max(0,y-5)
    roi=gray[y0:y+h+5,x0:x+w+5]
    lines=detector.detect(roi)[0]
    if lines is None:return None
    p=lines.reshape(-1,2,2)+np.array([x0,y0])
    samples=np.rint(p[:,0,None]+np.linspace(.1,.9,7)[None,:,None]*(p[:,1]-p[:,0])[:,None]).astype(int)
    margin=cv2.dilate(mask,np.ones((7,7),np.uint8))
    ok=margin[samples[:,:,1],samples[:,:,0]].sum(1)>=6
    lengths=np.linalg.norm(p[:,1]-p[:,0],axis=1)
    return p[ok & (lengths>max(14,.09*max(w,h)))]


def propose(v,r,t,f,c,panels,lines):
    if lines is None or len(lines)<2 or f<=0:return
    local=v@r.T
    def project(d):
        q=local@cv2.Rodrigues(d[:3])[0].T+t+d[3:]*t[2]/f
        if q[:,2].min()<1e-5:raise ValueError('behind camera')
        return c+f*q[:,:2]/q[:,2:]
    zero=np.zeros(6)
    uv=project(zero)
    a,b=lines[:,0],lines[:,1]
    length=np.linalg.norm(b-a,axis=1)
    tang=(b-a)/length[:,None]
    normals=tang[:,::-1]*[1,-1]
    matches=[]
    for panel in panels:
        for j,i in enumerate(panel):
            k=panel[j-1]
            edge=uv[k]-uv[i]
            span=np.linalg.norm(edge)
            if span<12:continue
            unit=edge/span
            dist=np.abs(((a+b)/2-uv[i])@ (unit[::-1]*[1,-1]))
            angle=np.abs(normals@unit)
            along=((a+b)/2-uv[i])@unit
            valid=(angle<.17)&(dist<min(32,.11*span))&(along>0)&(along<span)&(length>.18*span)
            if valid.any():
                m=int(np.argmin(np.where(valid,dist+angle*span*.4-length*.04,np.inf)))
                matches.append((i,k,m))
    if len(matches)<2:return
    i,k,m=np.array(matches).T
    n=normals[m]
    if np.linalg.svd(n,compute_uv=False)[-1]<.45:return
    def edge_error(p):
        return ((p[np.stack([i,k],1)]-a[m,None])*n[:,None]).sum(2).ravel()
    def residual(d):return edge_error(project(d))
    residual.on_pixels=edge_error
    base=residual(zero)
    scale=np.array([.045,.045,.025,6,6,9])
    J=np.stack([(residual(step*1e-4)-base)*1e4 for step in np.diag(scale)],1)
    delta=-np.linalg.solve(J.T@J+36*np.eye(6),J.T@base)
    return scale*np.clip(delta,-1,1),residual,project,len(set(m))


def overlap(mask,uv,panels):
    flat=np.zeros_like(mask)
    for panel in panels:cv2.fillConvexPoly(flat,np.rint(uv[panel]).astype(np.int32),1)
    return cv2.countNonZero(flat & mask)/max(1,cv2.countNonZero(flat | mask))


def refine(data,cache,video):
    if not video or not cache or 'mundo' not in data:return
    from areas_card import PHONES
    world=data['mundo']
    jobs=[]
    count=data['quadros']
    for area in data['areas'].values():
        g=area.get('geometria') or {}
        q=area.get('recorte')
        if not q or len(g.get('R',[]))!=count or any(x.get('estado')=='fixo' for x in area.get('fixo',[])):continue
        v=np.asarray(g.get('vertices',[]),float)
        if g.get('metodo')=='paineis' and len(v)==16:
            panels=[[0,1,2,3],[8,9,10,11]]
        elif area.get('nome') in PHONES and len(v)>=4:
            box=cv2.boxPoints(cv2.minAreaRect(v[:,:2].astype('f')))
            v=np.c_[box,np.full(4,np.median(v[:,2]))]
            panels=[[0,1,2,3]]
        else:continue
        path=Path(cache)/Path(q['arquivo']).name
        if not path.is_file():continue
        with np.load(path,allow_pickle=False) as z:bits=z[q['parte']]
        if len(bits)!=count:continue
        skip=set(g.get('sem_suporte',[])+g.get('quadros_interpolados',[]))
        jobs.append((g,q,v,panels,bits,skip,{},area))
    if not jobs:return
    cap=cv2.VideoCapture(str(video))
    detector=cv2.createLineSegmentDetector()
    try:
        first=int(data['primeiro_quadro'])
        if not seek(cap,first,video):return
        for j in range(count):
            ok,img=cap.read()
            if not ok:return
            if j%15==0 or j==count-1:report('Linhas e perspectiva|Lines and perspective',j+1,count)
            for g,q,v,panels,bits,skip,rows,area in jobs:
                if j in skip or (area.get('estado') and area['estado'][j] in ('incerta','ausente')):continue
                w,h=q['lados']
                if abs(img.shape[1]/img.shape[0]-w/h)>.01:continue
                mask=np.unpackbits(bits[j],count=w*h).reshape(h,w)
                gray=cv2.cvtColor(cv2.resize(img,(w,h)),cv2.COLOR_BGR2GRAY)
                lines=segments(gray,mask,detector)
                s=w/data['tamanho'][0]
                f=world['focal_px'][j]*s
                r,t=np.array(g['R'][j]),np.array(g['t'][j])
                if t[2]<=0 or not np.isfinite(t).all() or not np.isfinite(r).all():continue
                try:prop=propose(v,r,t,f,np.array(world['centro_px'])*s,panels,lines)
                except (ValueError,np.linalg.LinAlgError):continue
                if prop:rows[j]=(prop,s,f)
    finally:cap.release()
    for g,q,v,panels,bits,skip,rows,area in jobs:
        ids=np.array(sorted(rows),int)
        if not len(ids) and not len(bits):continue
        shots=np.asarray(world['tomada'])[ids]
        accepted=[]
        camera_points=v@np.asarray(g['R']).transpose(0,2,1)+np.asarray(g['t'])[:,None]
        screen=camera_points[:,:,:2]/np.maximum(camera_points[:,:,2:],1e-6)*np.asarray(world['focal_px'])[:,None,None]
        shot_ids=np.asarray(world['tomada'])
        for group in np.split(ids,np.where((np.diff(ids)!=1)|(np.diff(shots)!=0))[0]+1):
            if len(group)<3:continue
            smooth=gaussian_filter1d(np.array([rows[j][0][0] for j in group]),1.4,axis=0)
            for ix,j in enumerate(group):
                (_,err,project,num),s,f=rows[j]
                d=smooth[ix]*min(1,(ix+1)/3,(len(group)-ix)/3)
                zero=np.zeros(6)
                w,h=q['lados']
                mask=np.unpackbits(bits[j],count=w*h).reshape(h,w)
                if j<2 or j+2>=count or len(set(shot_ids[j-2:j+3]))!=1 or any(k in skip for k in range(j-2,j+3)):continue
                block=screen[j-2:j+3].copy()
                before=np.mean(abs(err(zero)))/s
                old=overlap(mask,project(zero),panels)
                if old<.25:continue
                # Damped rigid step toward adjacent projections, with per-axis bounds.
                scale=np.array([.045,.045,.025,6,6,9])
                base=project(zero)
                J=np.stack([((project(step*1e-4)-base)*1e4).ravel() for step in np.diag(scale)],1)
                goal=((block[1]+block[3])*.5-block[2])*s
                prior=scale*np.clip(np.linalg.solve(J.T@J+16*np.eye(6),J.T@goal.ravel()),-1,1)
                for trial in (.65*prior+.35*d,.85*prior+.15*d,d,.25*d):
                    after=np.mean(abs(err(trial)))/s
                    if after>=before:continue
                    candidate=project(trial)/s-np.array(world['centro_px'])
                    if not steadier(block,candidate):continue
                    new=overlap(mask,project(trial),panels)
                    if new>old:
                        d=trial
                        break
                else:continue
                screen[j]=candidate
                t=np.array(g['t'][j])
                g['R'][j]=(cv2.Rodrigues(d[:3])[0]@g['R'][j]).tolist()
                g['t'][j]=(t+d[3:]*t[2]/f).tolist()
                accepted.append([int(j),num,float(before),float(after),old,new])
        omitted=skip | {i for i,x in enumerate(area.get('estado',[])) if x in ('ausente','incerta')}
        multi=window_fit(g,v,panels,world,screen,bits,q['lados'],data['tamanho'],omitted,rows)
        g['perspectiva']=dict(janela=multi,estimada=True,candidatos=len(ids),campos=['quadro','linhas','antes_px','depois_px','iou_antes','iou_depois'],ajustes=accepted)


def background_lines(data,cache,frames,lines):
    """Only confirmed stationary targets may contribute to the scene horizon."""
    if not cache:return lines
    keep=[np.ones(len(row),bool) for row in lines]
    for area in data['areas'].values():
        q=area.get('recorte')
        if not isinstance(q,dict):continue
        path=Path(cache)/Path(q['arquivo']).name
        if not path.is_file():continue
        fixed={x['tomada']:x.get('movel_desde') for x in area.get('fixo',[]) if x.get('estado')=='fixo'}
        w,h=q['lados']
        try:
            with np.load(path,allow_pickle=False) as z:bits=z[q['parte']]
            for j,(frame,row) in enumerate(zip(frames,lines)):
                i=int(frame)-int(data['primeiro_quadro'])
                if i<0 or i>=len(bits) or not len(row):continue
                shot=data['mundo']['tomada'][i]
                if shot in fixed and (fixed[shot] is None or i<fixed[shot]):continue
                m=np.unpackbits(bits[i],count=w*h).reshape(h,w)
                p=row[:,:2,None]+(row[:,2:]-row[:,:2])[:,:,None]*np.linspace(.1,.9,7)
                xy=(p*np.array([w,h])[None,:,None]/np.asarray(data['tamanho'])[None,:,None]).astype(int)
                keep[j]&=m[xy[:,1].clip(0,h-1),xy[:,0].clip(0,w-1)].sum(1)<3
        except (OSError,ValueError,KeyError,IndexError):continue
    return [row[k] for row,k in zip(lines,keep)]


def steadier(block,candidate):
    def jumps(x):
        return np.linalg.norm(np.diff(x,2,axis=0),axis=2).mean(axis=1)
    before=jumps(block)
    trial=block.copy()
    trial[2]=candidate
    after=jumps(trial)
    return after.sum()<=before.sum() and after.max()<=before.max()


def window_fit(g,v,panels,world,screen,bits,size,full,skip,rows):
    # Minimize changes of projected velocity over five frames. Only commit
    # rigid moves supported by the current silhouette and any matched lines.
    w,h=size
    scale=np.array(size)/np.array(full)
    center=np.asarray(world['centro_px'])
    shot=np.asarray(world['tomada'])
    changes=[]
    observed=np.flatnonzero(np.any(bits,axis=1))
    valid=set(observed)-skip
    valid={i for i in valid if np.isfinite(screen[i]).all() and g['t'][i][2]>0}
    for j in range(2,len(screen)-2):
        if not all(i in valid for i in range(j-2,j+3)) or np.any(shot[j-2:j+3]!=shot[j]):continue
        block=screen[j-2:j+3]
        goal=(4*(block[1]+block[3])-block[0]-block[4])/6
        displacement=goal-block[2]
        extent=np.linalg.norm(np.ptp(block[2],axis=0))
        if extent<30 or np.linalg.norm(displacement,axis=1).mean()<.4:continue
        f=world['focal_px'][j]
        r=np.asarray(g['R'][j])
        t=np.asarray(g['t'][j])
        xyz=v@r.T+t
        if xyz[:,2].min()<=1e-5 or f<=0:continue
        mask=np.unpackbits(bits[j],count=w*h).reshape(h,w)
        base=(block[2]+center)*scale
        old=overlap(mask,base,panels)
        if old<.32:continue
        # Solve in camera coordinates, rotating about the object centre.
        pivot=xyz.mean(0)
        local=xyz-pivot
        def project(d):
            q=local@cv2.Rodrigues(d[:3])[0].T+pivot+d[3:]*pivot[2]/f
            if q[:,2].min()<=1e-5:return None
            return f*q[:,:2]/q[:,2:]
        bounds=np.array([.065,.065,.04,.024*extent,.024*extent,.04*f])
        basis=[project(d*1e-5) for d in np.diag(bounds)]
        if any(x is None for x in basis):continue
        J=np.stack([((x-block[2])*1e5).ravel() for x in basis],1)
        step=bounds*np.clip(np.linalg.solve(J.T@J+np.eye(6)*(.01*extent)**2,J.T@displacement.ravel()),-1,1)
        check=rows[j][0][1].on_pixels if j in rows else None
        for amount in (.85,.45,.2):
            d=amount*step
            uv=project(d)
            if uv is None or not steadier(block,uv):continue
            pixels=(uv+center)*scale
            if check and np.mean(abs(check(pixels)))>np.mean(abs(check(base))):continue
            new=overlap(mask,pixels,panels)
            if new<=old:continue
            rot=cv2.Rodrigues(d[:3])[0]
            g['R'][j]=(rot@r).tolist()
            g['t'][j]=(rot@(t-pivot)+pivot+d[3:]*pivot[2]/f).tolist()
            screen[j]=uv
            changes.append(dict(quadro=j,antes=old,depois=new,linhas=j in rows))
            break
    return changes
