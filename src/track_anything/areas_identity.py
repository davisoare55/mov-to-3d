"""Associação conservadora de máscaras esparsas, sem outra leitura do vídeo."""
from itertools import groupby

import cv2
import numpy as np


def signature(image, mask):
    """Amostra alinhada à caixa da máscara. Não confia numa mancha sem textura."""
    if image is None:
        return None
    h, w = image.shape[:2]
    m = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    x, y, a, b = cv2.boundingRect(m)
    if min(a, b) < 8:
        return None
    cut = np.s_[y:y+b, x:x+a]
    m = m[cut].astype(np.float32)
    weight = cv2.resize(m, (10, 10), interpolation=cv2.INTER_AREA)
    valid = weight > .65
    if valid.sum() < 22:
        return None
    color = cv2.resize(image[cut] * m[..., None], (10, 10), interpolation=cv2.INTER_AREA)
    color /= np.maximum(weight[..., None], .01)
    return valid, color, a / b


def similarity(a, b):
    if a is None or b is None:
        return None
    ma, ca, ra = a
    mb, cb, rb = b
    common = ma & mb
    if common.sum() < 20 or common.sum() < .65 * (ma | mb).sum() or abs(np.log(ra / rb)) > .45:
        return 0.
    x, y = ca[common], cb[common]
    # Diferença cromática e espacial. Uma variação uniforme de exposição pesa menos.
    diff = x.mean(0) - y.mean(0)
    if abs(diff.mean()) > 65:
        return 0.
    hue = np.sqrt(np.mean((diff - diff.mean()) ** 2))
    if hue > 30:
        return 0.
    u, v = x - x.mean(0), y - y.mean(0)
    su, sv = np.sqrt((u*u).mean()), np.sqrt((v*v).mean())
    if min(su, sv) < 10:
        return None
    return float(np.clip((u*v).mean() / (su*sv), 0, 1) * (1 - hue / 120))


def score(group, item):
    prev = group[-1]
    both = prev["seen"] & item["seen"]
    union = np.count_nonzero(both & (prev["inside"] | item["inside"]))
    if union >= 5:
        shared = np.count_nonzero(prev["inside"] & item["inside"])
        fraction = shared / union
        # Pontos compartilhados têm prioridade. Não troque um rastro contraditório por cor.
        return (1.1 + fraction, "pontos") if shared >= 3 and fraction > .25 else (0., "")
    # Galeria pequena de vistas confirmadas. Nunca propagar uma associação só visual
    # como nova referência, pois pequenos desvios se acumulariam.
    refs = [a for a in group if a["associacao"] != "aparencia"]
    sims = [similarity(a["sig"], item["sig"]) for a in [refs[0], *refs[1:][-2:]]]
    sim = max((v for v in sims if v is not None), default=None)
    if sim is not None and sim >= .86:
        return .9 + .4 * (sim - .86), "aparencia"
    if prev["idx"] + 1 != item["idx"] or (sim is not None and sim < .5):
        return 0., ""
    # Só quadros-chave vizinhos, pois outro objeto pode ter ocupado o lugar.
    a, b = prev["mask"], item["mask"]
    overlap = np.count_nonzero(a & b) / max(np.count_nonzero(a | b), 1)
    return (.65 * overlap, "sobreposicao") if overlap >= .45 else (0., "")


def associate(items, shots):
    """Melhor par recíproco, com margem de segurança dos dois lados."""
    groups = []
    def key(a):
        return int(shots[a["f"]]), a["nome"], a["f"]
    for (shot, name, _), batch in groupby(sorted(items, key=key), key):
        new = list(batch)
        known = [g for g in groups if g[-1]["nome"] == name and shots[g[-1]["f"]] == shot]
        matrix = np.zeros((len(known), len(new)))
        methods = {}
        for i, g in enumerate(known):
            for j, it in enumerate(new):
                matrix[i, j], methods[i, j] = score(g, it)
        for j, it in enumerate(new):
            it["associacao"] = "nova"
            if known and matrix[:, j].max() > 0:
                i = int(matrix[:, j].argmax())
                s = matrix[i, j]
                # Em multidão sem textura, os vizinhos podem ter trocado de lugar.
                if methods[i, j] == "sobreposicao" and (len(known) > 1 or len(new) > 1):
                    it["associacao"] = "ambigua"
                    groups.append([it])
                    continue
                # Nenhuma outra detecção nem identidade pode disputar a associação.
                if (np.count_nonzero(matrix[i] >= s - .045) == 1 and
                        np.count_nonzero(matrix[:, j] >= s - .045) == 1):
                    it["associacao"] = methods[i, j]
                    known[i].append(it)
                    continue
                it["associacao"] = "ambigua"
            groups.append([it])
    for g in groups:
        for item in g:
            del item["sig"], item["idx"]
    return groups


def dense_returns(first, last, masks_a, masks_b, forward, backward, cuts=()):
    """Candidatos recíprocos por fluxo denso entre dois quadros da mesma tomada.

    Cada fluxo contém dx, dy em pixels e confiança em [0,1]. Não extrapola
    a posição durante a lacuna. Máscaras e fluxos usam a mesma resolução.
    """
    if first>=last or any(first<c<=last for c in cuts) or not len(masks_a) or not len(masks_b):
        return []
    if forward.shape!=backward.shape or forward.ndim!=3 or forward.shape[-1]!=3:
        raise ValueError("Fluxos incompatíveis")
    h,w=forward.shape[:2]
    if any(m.shape!=(h,w) for ms in (masks_a,masks_b) for m in ms):
        raise ValueError("Máscaras incompatíveis com fluxo")

    def votes(a,b,flow,reverse):
        matrix=np.zeros((len(a),len(b)))
        for i,m in enumerate(a):
            y,x=np.nonzero(cv2.erode(m.astype(np.uint8),np.ones((3,3),np.uint8)))
            if len(x)<32:
                continue
            sample=np.linspace(0,len(x)-1,min(len(x),128),dtype=int)
            x,y=x[sample],y[sample]
            f=flow[y,x]
            uv=np.column_stack((x,y))+f[:,:2]
            good=(f[:,2]>.1)&(f[:,2]<=1)&(uv>=0).all(1)&(uv<=[w-1,h-1]).all(1)
            xx,yy=np.rint(uv[good]).astype(int).T
            r=reverse[yy,xx]
            ok=(r[:,2]>.1)&(r[:,2]<=1)&(np.linalg.norm(r[:,:2]+f[good,:2],axis=1)<max(3.,min(h,w)*6/256))
            for j,target in enumerate(b):
                matrix[i,j]=np.count_nonzero(target[yy[ok],xx[ok]])/len(x)
        return matrix

    agreement=np.minimum(votes(masks_a,masks_b,forward,backward),
                         votes(masks_b,masks_a,backward,forward).T)
    result=[]
    for i,j in zip(*np.where(agreement>=.55)):
        s=agreement[i,j]
        if (agreement[i]>=s-.15).sum()==1 and (agreement[:,j]>=s-.15).sum()==1:
            result.append(dict(origem=int(i),destino=int(j),apoio=float(s),estado="candidato"))
    return result
