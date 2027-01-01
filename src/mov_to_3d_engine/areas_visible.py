"""Os recortes da leitura viajam com o resultado. A geometria segue livre em órbita.

Só uma medição de outro alvo pode cobrir uma guia. O contorno externo do
próprio objeto não basta para declarar uma oclusão ou esconder um erro de pose.
"""
import cv2
import numpy as np

import areas_layers as layers

from areas_layers import LIMIT, MAX_RAW, MAX_COORD, encode


def _reading(a,t):
    j=t-int(a.get("inicio") or 0)
    states=a.get("estado") or ()
    return states[j] if 0<=j<len(states) else None


def _polygon(mask, visible):
    """Manter todas as ilhas e furos da cobertura. Testar a máscara vetorizada antes de usá-la."""
    h,w=mask.shape
    paths,_=cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    if len(paths)>60:
        return None
    points=[]
    for contour in paths:
        if len(contour)<3 or cv2.contourArea(contour)<3:
            continue
        c=cv2.approxPolyDP(contour,.6,True).reshape(-1,2)
        if len(c)>=3:
            points.append(((c+.5)/[w,h]).round(6).tolist())
    v=layers.clip_map(points,(w,h))
    if v is None or (v & visible).any() or (v & (mask==0)).sum()>.025*v.sum():
        return None
    return points


def block(visible,rivals,*,extended=False):
    """Deixa margem de um pixel em torno do alvo. Exige uma borda vizinha, nunca um sumiço."""
    if not visible.any() or not rivals.any():
        return None
    h,w=visible.shape
    core=visible.astype(np.uint8)
    x,y,a,b=cv2.boundingRect(core)
    if min(a,b)<5 or int(core.sum())<24:
        return None
    margin=max(w,h) if extended else max(2,round(.15*max(a,b)))
    y0,y1=max(0,y-margin),min(h,y+b+margin)
    x0,x1=max(0,x-margin),min(w,x+a+margin)
    kernel=np.ones((3,3),np.uint8)
    local=core[y0:y1,x0:x1]
    other=rivals[y0:y1,x0:x1]
    off=other & ~cv2.dilate(local,kernel).astype(bool)
    rim=cv2.dilate(local,kernel,iterations=3).astype(bool)
    if np.count_nonzero(off & rim)<max(5,.16*min(a,b)):
        return None
    # Descartar ilhas sem contato com o recorte. O alvo e o rival nunca se apagam mutuamente.
    count,labels,stats,_=cv2.connectedComponentsWithStats(off.astype(np.uint8))
    if count>1000:
        return None
    linked=np.bincount(labels[rim],minlength=count)>=3
    linked[0]=False
    linked &= stats[:,cv2.CC_STAT_AREA]>=8
    if not linked.any():
        return None
    mask=np.zeros((h,w),np.uint8)
    mask[y0:y1,x0:x1]=linked[labels]
    return _polygon(mask,visible)


def preserve(d,cache):
    """Grava só evidência adicional. Não altera pontos, pose, estado, malha ou referência de cache."""
    from areas_gaussians import WIDTH
    opt=d.get("opcoes") or {}
    if (not cache or not opt.get("automatico") or not opt.get("apoios",True)
            or opt.get("recuperacao")=="off" or not d.get("tamanho")):
        return {}
    n=d["quadros"]
    if n<1:
        return {}
    size=layers.work_size(*d["tamanho"],WIDTH)
    budget=LIMIT
    paths={}
    staged=[]
    active={}
    note=dict(incorporadas=0,quadros_oclusao={},limite=0)
    allocated=0
    for name,a in sorted(d["areas"].items()):
        if not isinstance(a,dict) or not a.get("recorte") or a.get("manual") or a.get("travada"):
            continue
        saved=layers.packed(a,cache,n)
        if saved is None:
            continue
        bits,w,h=saved
        if "mascara_incorporada" not in a:
            blob=encode(bits,a["recorte"],budget)
            if blob is not None:
                staged.append((a,"mascara_incorporada",blob))
                budget-=len(blob["dados"])
                note["incorporadas"]+=1
            else:
                note["limite"]+=1
        # Só guardar as bitmaps de trabalho empacotadas e só até o limite do estudo.
        target_bytes=n*((size[0]*size[1]+7)//8)
        if allocated+target_bytes>MAX_RAW:
            note["limite"]+=1
            continue
        compact=np.zeros((n,(size[0]*size[1]+7)//8),np.uint8)
        for t in range(n):
            if _reading(a,t) in ("medida","detectada","estimada") and bits[t].any():
                compact[t]=np.packbits(layers.scale_mask(bits[t],w,h,size))
        active[name]=(a,compact)
        allocated+=compact.nbytes
        guide=a.get("geometria")
        if (a.get("tipo")=="objeto" and isinstance(guide,dict) and guide.get("vertices")
                and not any(k in guide for k in ("recorte_q6","base_visivel","oclusores_2d"))):
            paths[name]=[None]*n
    available=MAX_COORD
    if len(active)>1 and paths:
        for t in range(n):
            if available<=0:
                break
            rows={k:layers.bitmap(c[t],*size).astype(bool) for k,(a,c) in active.items() if c[t].any()}
            if len(rows)<2:
                continue
            measured=np.zeros(size[::-1],np.uint16)
            for k,row in rows.items():
                if _reading(active[k][0],t) in ("medida","detectada"):
                    measured+=row
            for k in sorted(paths.keys()&rows.keys()):
                a=active[k][0]
                if t in (a["geometria"].get("sem_suporte") or ()):
                    continue
                points=block(rows[k],(measured>0)&~rows[k])
                if points and a.get("forma_rigida")=="haste" and a.get("eixo_estimado"):
                    # Keep the contact test local but cover the connected hand over the
                    # entire hidden shaft. Do not extend through unrelated objects.
                    hands=[row for name,row in rows.items() if name!=k and
                           active[name][0].get("nome")=="hand" and
                           _reading(active[name][0],t) in ("medida","detectada")]
                    if hands:
                        hand=np.logical_or.reduce(hands)&~rows[k]
                        full=block(rows[k],hand,extended=True)
                        if full and sum(map(len,full))<=min(available,512):
                            before=layers.clip_map(points,size)
                            after=layers.clip_map(full,size)
                            if before is not None and after is not None and (before & ~after).sum()<=.03*before.sum():
                                points=full
                if points:
                    cost=sum(map(len,points))
                    if cost>available:
                        note["limite"]+=1
                        available=0
                        break
                    paths[k][t]=points
                    available-=cost
        for name,seq in paths.items():
            cnt=sum(v is not None for v in seq)
            if cnt:
                staged.append((active[name][0]["geometria"],"oclusores_2d",seq))
                note["quadros_oclusao"][name]=cnt
    for obj,key,value in staged:
        obj[key]=value
    return note
