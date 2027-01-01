"""Seleção sobre um resultado de Áreas. IDs são locais a uma solução."""
import numpy as np

BODY = dict(ombro=11, cotovelo=13, punho=15, quadril=23, joelho=25, tornozelo=27)
HAND = dict(punho=0, polegar=4, indicador=8, medio=12, anelar=16, minimo=20)
SIDES = {"esquerda":0, "direita":1}
VALID = {"medida","marcada","textura","detectada","recuperada"}


def _sample(key, a, f, spec, result, box_index=None):
    i = f - a.get("inicio", 0)
    if not 0 <= i < len(a["estado"]):
        return
    kind = a["tipo"]
    side, joint = spec.get("lado"), spec.get("articulacao")
    if kind == "objeto":
        boxes = a["caixas"]
        if box_index is not None:
            # Sparse, absolute frame numbers. Preserve first match on duplicates.
            if key not in box_index:
                by_frame = {}
                for box in boxes:
                    by_frame.setdefault(box[0], (box,))
                box_index[key] = by_frame
            boxes = box_index[key].get(f, ())
        for frame, x, y, u, v in boxes:
            if frame == f:
                world = a.get("mundo",{})
                xyz = None
                if "centro" in world:
                    xyz = np.asarray(world["centro"][i],float)
                elif "origem" in world and a["estado"][i] in VALID:
                    xyz = np.asarray(world["origem"][i], float)
                elif "pontos_vivos" in world:
                    visible = np.asarray(a["visivel"][i],bool)
                    if visible.any():
                        xyz = np.median(np.asarray(world["pontos_vivos"][i],float)[visible],axis=0)
                for pose in a.get("fixo",[]):
                    if pose["estado"]=="fixo" and pose["tomada"]==result["mundo"]["tomada"][f] and f<pose.get("movel_desde",f+1):
                        xyz=np.mean(pose["vertices"],axis=0)
                if xyz is not None and not np.isfinite(xyz).all():
                    xyz = None
                return np.array([[x,y],[u,v]]), xyz, "detectada"
    if a["estado"][i] not in VALID:
        return
    if kind == "mao" and side:
        links = [l for l in result.get("vinculos",[]) if l["parte"] == key
                 and l["quadros"][0] <= f <= l["quadros"][1]]
        if len(links)!=1 or links[0]["articulacao"] != 15+SIDES[side]:
            return
    if "pontos2d" in a:
        xy = np.asarray(a["pontos2d"][i],float).reshape(-1,2)
        j = None
        if joint is not None:
            if isinstance(joint,int):
                j = joint
            elif kind=="corpo":
                j = 0 if joint=="nariz" else BODY[joint]+SIDES[side]
            else:
                j = HAND[joint]
        visible = np.isfinite(xy).all(1)
        if kind=="corpo":
            visible &= np.asarray(a["visivel"][i],bool)
        if j is not None:
            if not 0 <= j < len(xy) or not visible[j]:
                return
            xy = xy[[j]]
            xyz = np.asarray(a["mundo"]["pontos3d"][i][j],float)
        else:
            xy = xy[visible]
            if not len(xy):
                return
            xyz = np.asarray(a["mundo"]["pontos3d"][i],float)
            if xyz.ndim==2:
                xyz = np.median(xyz[visible],axis=0)
    else:
        w = a["mundo"]
        if "R" in a:
            verts = a["vertices"] if "vertices" in a else a["pontos"]
            p = np.asarray(verts,float) @ np.asarray(a["R"][i]).T + a["t"][i]
            xyz = np.asarray(w["origem"][i])
        elif "pontos_vivos" in a:
            mask = np.asarray(a["visivel"][i],bool)
            p = np.asarray(a["pontos_vivos"][i],float)[mask]
            if not len(p):
                return
            xyz = np.median(np.asarray(w["pontos_vivos"][i],float)[mask],axis=0)
        else:
            return
        p = p[np.isfinite(p).all(1) & (p[:,2]>0)]
        if not len(p):
            return
        xy = p[:,:2]/p[:,2:] * result["focal_px"] + np.asarray(result["tamanho"])/2
    if not np.isfinite(xyz).all():
        return
    for row in a.get("fixo",[]):
        if row["estado"]=="fixo" and row["tomada"]==result["mundo"]["tomada"][f] and f<row.get("movel_desde",f+1):
            xyz=np.mean(row["vertices"],axis=0)
    return xy, xyz, a["estado"][i]


def select_targets(result, requests, tracks=None, classes=None):
    """Mantém as áreas originais. Não une IDs distintos nem atravessa cortes."""
    areas, n = result["areas"], result["quadros"]
    shots = result["mundo"]["tomada"]
    size = np.asarray(result["tamanho"])
    box_index = {}
    out = []
    for s in requests:
        if not isinstance(s,dict) or set(s)-{"id","tipo","quadro","clique","lado","articulacao","plano","interage_com"}:
            raise ValueError("Campos inválidos em --alvo")
        f = s.get("quadro",0)
        side, joint = s.get("lado"), s.get("articulacao")
        if type(f)!=int or not 0<=f<n or (side is not None and side not in SIDES):
            raise ValueError("Quadro ou lado inválido")
        click = np.asarray(s["clique"],float) if "clique" in s else None
        if click is not None and (click.shape!=(2,) or not ((click>=0)&(click<size)).all()):
            raise ValueError("Clique fora do vídeo")
        if not any(k in s for k in ("id","clique","tipo")):
            raise ValueError("Indique id, clique ou tipo")
        if joint is not None and not (type(joint)==int and 0<=joint<33 or
                                      isinstance(joint,str) and joint in {*BODY,*HAND,"nariz"}):
            raise ValueError("Articulação inválida")
        candidates = []
        for key,a in areas.items():
            kind = a["tipo"]
            if kind in ("camera","cenario") or s.get("id",key)!=key or s.get("tipo",kind)!=kind:
                continue
            if (side or joint is not None) and kind not in ("corpo","mao"):
                continue
            if kind=="corpo":
                if not s.get("tipo") and not s.get("id") and side and joint is None:
                    continue
                if side and (joint is None or joint=="nariz" or
                             isinstance(joint,int) and (joint<11 or (joint-11)%2!=SIDES[side])):
                    raise ValueError("Indique uma articulação corporal compatível com o lado")
                if isinstance(joint,str) and joint!="nariz" and (joint not in BODY or not side):
                    continue
            if kind=="mao" and isinstance(joint,str) and joint not in HAND:
                continue
            if side and kind=="mao" and click is None:
                interval = [f] if "quadro" in s else range(n)
                if not any(_sample(key,a,k,s,result,box_index) is not None for k in interval):
                    continue
            if click is not None:
                sample = _sample(key,a,f,s,result,box_index)
                if sample is None:
                    continue
                xy = sample[0]
                margin = max(6.,min(size)*.02) if len(xy)==1 else 2.
                if not ((xy.min(0)-margin<=click)&(click<=xy.max(0)+margin)).all():
                    continue
            candidates.append(key)
        entry = dict(pedido=s,candidatos=candidates,estado="ambiguo" if len(candidates)>1 else "ausente")
        out.append(entry)
        if len(candidates)!=1:
            continue
        key = candidates[0]
        a = areas[key]
        samples = [_sample(key,a,t,s,result,box_index) for t in range(n)]
        verified_manual = (a["tipo"] in ("ponto","superficie") and
                           a.get("recuperacao", {}).get("metodo") == "textura_marcada")
        if click is None and "quadro" not in s:
            first = next((t for t in range(n) if samples[t] is not None),None)
            if first is None:
                continue
            f = first
        samples = [v if shots[t]==shots[f] else None for t,v in enumerate(samples)]
        if samples[f] is None:
            continue
        plane = None
        if "plano" in s:
            plane = next((p for p in result["mundo"]["planos_origem"] if p["tomada"]==shots[f] and p["area"]==s["plano"]),None)
            if plane is None:
                raise ValueError("Plano de referência indisponível nesta tomada")
        states = ["ausente"]*n
        centers, world = [None]*n, [None]*n
        for direction in (1,-1):
            last = f
            uncertain = False
            for t in range(f,n if direction==1 else -1,direction):
                if samples[t] is None:
                    continue
                xy, xyz, state = samples[t]
                center = (xy.min(0)+xy.max(0))/2
                if not ((center>=0)&(center<size)).all():
                    continue
                if not verified_manual and (abs(t-last)>1 or uncertain):
                    uncertain = True
                    if tracks is not None:
                        def support(k):
                            full = _sample(key,a,k,{},result,box_index)
                            pts = samples[k][0] if full is None else full[0]
                            q = tracks[:,k]
                            keep = ((q>=pts.min(0)-5)&(q<=pts.max(0)+5)).all(1)
                            if classes is not None and a["tipo"] in ("corpo","rosto","mao"):
                                keep &= np.isin(classes, [1,2,3])
                            for rival,other in areas.items():
                                if rival==key or other["tipo"]!=a["tipo"]:
                                    continue
                                alt = _sample(rival,other,k,{},result,box_index)
                                if alt is not None:
                                    lo,hi = alt[0].min(0),alt[0].max(0)
                                    keep &= ~((q>=lo)&(q<=hi)).all(1)
                            return keep
                        left,right = support(last),support(t)
                        count = (left & right).sum()
                        if count>=6 and count>=.65*max(left.sum(),right.sum()):
                            uncertain = False
                            state = "recuperada"
                if uncertain:
                    states[t] = "incerta"
                    continue
                last = t
                centers[t],world[t],states[t] = center,xyz,state
        if plane is not None:
            v = np.asarray(plane["vertices"],float)
            basis = np.stack([v[1]-v[0],v[3]-v[0]],axis=1)
            if np.linalg.matrix_rank(basis)!=2:
                raise ValueError("Plano degenerado")
            inv = np.linalg.pinv(basis)
            entry["uv_plano"] = [inv@(x-v[0]) if x is not None else None for x in world]
        entry.update(id=key,estado=states[f],estados=states,pixels=centers,xyz=world,plano=plane)
    for i,e in enumerate(out):
        if "interage_com" not in e["pedido"]:
            continue
        j = e["pedido"]["interage_com"]
        if type(j)!=int or not 0<=j<len(out) or i==j:
            raise ValueError("Índice de interação inválido")
        other = out[j]
        if "pixels" in e and "pixels" in other:
            e["distancia_px"] = [float(np.linalg.norm(x-y)) if x is not None and y is not None else None
                                  for x,y in zip(e["pixels"],other["pixels"])]
    return out
