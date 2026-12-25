"""Pessoas por trajetória curta. Não presume identidade depois de uma lacuna longa."""
import cv2
import numpy as np


def _center_scale(item):
    p = item[0][:,:2]
    if len(p) == 33:
        # Corpo fora do quadro: tornozelos inferidos podem estar a vários metros.
        shoulders = np.linalg.norm(p[11]-p[12])
        return p[0].copy(), max(8., shoulders, np.linalg.norm(p[7]-p[8])*1.8)
    return np.median(p, axis=0), max(4., np.ptp(p, axis=0).max())


def associate(rows, limit):
    tracks = []
    for frame, detections in enumerate(rows):
        candidates = []
        for j, row in enumerate(detections):
            center, size = _center_scale(row)
            for i, tr in enumerate(tracks):
                last, item = tr[-1]
                dt = frame - last
                if dt > 6:
                    continue
                pred, scale = _center_scale(item)
                if len(tr) > 1:
                    prev, before = tr[-2]
                    pred += (pred - _center_scale(before)[0]) * dt / (last-prev)
                distance = np.linalg.norm(center-pred)/scale
                if len(row[0]) == 33:
                    if np.linalg.norm(center-pred) > .36*min(size,scale):
                        continue
                    cost = distance + .25*abs(np.log(size/scale))
                else:
                    cost = distance + abs(np.log(size/scale))
                if cost < .55:
                    candidates.append((cost, i, j))
        used, assigned = set(), set()
        for cost, i, j in sorted(candidates):
            if i in used or j in assigned:
                continue
            if any(k != i and l == j and abs(c-cost) < .06 for c,k,l in candidates):
                continue
            tracks[i].append((frame, detections[j]))
            used.add(i)
            assigned.add(j)
        tracks.extend([(frame, row)] for j,row in enumerate(detections) if j not in assigned)
    return [t for t in sorted(tracks, key=len, reverse=True) if len(t)>=3][:limit]


def detect(frames, limit, models, kind):
    import mediapipe as mp
    V = mp.tasks.vision
    face = kind == "face"
    name = "face_landmarker" if face else "pose_landmarker_heavy"
    base = mp.tasks.BaseOptions(model_asset_path=str(models / (name + ".task")))
    if face:
        cfg = V.FaceLandmarkerOptions(base_options=base, num_faces=limit, min_face_detection_confidence=.4)
        model = V.FaceLandmarker
    else:
        cfg = V.PoseLandmarkerOptions(base_options=base, num_poses=limit)
        model = V.PoseLandmarker
    rows = []
    h,w = frames[0].shape[:2]
    with model.create_from_options(cfg) as det:
        for f in frames:
            img = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
            r = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=img))
            if face:
                found=[(np.array([[p.x*w,p.y*h,p.z*w] for p in lm[:468]]),) for lm in r.face_landmarks]
                if h>w*1.35 and len(found)<limit:
                    for x,y,side,flip in portrait_windows(w,h):
                        if len(found)>=limit or (flip and found):
                            break
                        crop=img[y:y+side,x:x+side]
                        if flip:
                            crop=crop[::-1,::-1]
                        sub=det.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=np.ascontiguousarray(crop)))
                        for lm in sub.face_landmarks:
                            item=restore_face(np.array([[p.x,p.y,p.z] for p in lm[:468]]),x,y,side,flip)
                            center,size=_center_scale(item)
                            if len(found)<limit and all(np.linalg.norm(center-c)>.55*max(size,radius)
                                                       for c,radius in map(_center_scale,found)):
                                found.append(item)
                rows.append(found)
            else:
                rows.append([(np.array([[p.x*w,p.y*h] for p in lm]),
                              np.array([[p.x,p.y,p.z] for p in wl]),
                              np.array([min(p.visibility,p.presence) for p in lm]))
                             for lm,wl in zip(r.pose_landmarks,r.pose_world_landmarks)])
    n = len(rows)
    shapes = [(468,3)] if face else [(33,2),(33,3),(33,)]
    result = [np.full((limit,n,*shape), 0 if len(shape)==1 else np.nan, np.float32) for shape in shapes]
    for i,t in enumerate(associate(rows, limit)):
        for j,item in t:
            for target,p in zip(result,item):
                target[i,j] = p
    return result


def mask_people(seg, faces, bodies, scores):
    for label, tracks in ((3,bodies),(1,faces)):
        for i,track in enumerate(tracks):
            for j,p in enumerate(track):
                if not np.isfinite(p[0,0]):
                    continue
                xy = p[:,:2] if label == 1 else p[scores[i,j]>.55,:2]
                if len(xy) >= 3:
                    hull = cv2.convexHull(xy.astype(np.float32)).astype(np.int32)
                    cv2.fillConvexPoly(seg[j], hull, label)


def joint_links(areas, data, cuts):
    """Propostas locais. Escala na origem óptica preserva a projeção dos pontos."""
    bodies = {k:v for k,v in areas.items() if v["tipo"] == "corpo"}
    if not bodies:
        return []
    invalid = np.zeros(int(data["n"]),bool)
    for flag in ("black","white","repeated"):
        if flag in data:
            invalid |= data[flag]
    rows = {}
    for key, part in areas.items():
        if part["tipo"] == "rosto":
            index = int(key.split("_")[1]) if "_" in key else 1
            raw = data["face"] if index == 1 else data["faces_extra"][index-2]
            xy = raw[:,1,:2]
            z = part["R"][:,2] @ part["vertices"][1] + part["t"][:,2]
            joints = (0,)
        elif part["tipo"] == "mao":
            xy, z = part["pontos2d"][:,0], part["pontos3d"][:,0,2]
            joints = (15,16)
        else:
            continue
        for name, body in bodies.items():
            start = part.get("inicio",0)
            sl = slice(start,start+len(xy))
            p = body["pontos2d"][sl]
            width = np.maximum(np.linalg.norm(p[:,11]-p[:,12],axis=1),
                               1.8*np.linalg.norm(p[:,7]-p[:,8],axis=1))
            valid = np.isin(part["estado"],["medida","detectada"]) & (np.array(body["estado"][sl])=="medida")
            for j in joints:
                error = np.linalg.norm(xy-p[:,j],axis=1)/np.maximum(width,1)
                depth = body["pontos3d"][sl,j,2]
                good = valid & ~invalid[sl] & (width>=12) & (error<.23) & (body["visivel"][sl,j]>0) & (depth>0) & (z>0)
                for i in np.flatnonzero(good):
                    rows.setdefault(int(i)+start,[]).append((float(error[i]),key,name,j,float(depth[i]/z[i])))
    groups = {}
    for f, options in sorted(rows.items()):
        for e,k,b,j,r in options:
            if any((u==k or (v,w)==(b,j)) and (u,v,w)!=(k,b,j) and d<=e+.07
                   for d,u,v,w,_ in options):
                continue
            groups.setdefault((k,b,j,int(np.searchsorted(cuts,f,side="right"))),[]).append((f,r))
    result = []
    for (k,b,j,_), samples in groups.items():
        for run in np.split(np.array(samples),np.flatnonzero(np.diff([f for f,r in samples])>1)+1):
            if len(run)<9:
                continue
            # Reserva um quadro em três para conferir o ajuste fora da estimação.
            fit = np.arange(len(run))%3 != 2
            ratio = run[:,1]
            scale = float(np.median(ratio[fit]))
            test = ratio[~fit]
            before, after = [float(np.median(abs(s/test-1))) for s in (1.,scale)]
            if not (.5<scale<2 and np.max(abs(ratio[fit]/scale-1))<.25):
                continue
            result.append(dict(parte=k,corpo=b,articulacao=j,quadros=[int(run[0,0]),int(run[-1,0])],
                               apoio=len(run),escala=scale if after < before else 1.,
                               erro_relativo_teste=[before, after],estado="candidato"))
    return result


def portrait_windows(w,h):
    # Proporções do quadro são preservadas. A janela invertida só é
    # testada quando as duas posições em pé não explicam nenhum rosto.
    yield 0,0,w,False
    yield 0,(h-w)//2,w,False
    yield 0,(h-w)//2,w,True


def restore_face(xyz,x,y,side,flip):
    p=xyz*side
    if flip:
        p[:,:2]=side-p[:,:2]
    p[:,:2]+=[x,y]
    return (p,)
