"""Diagnósticos independentes. Não alteram a câmera ou o referencial exportado."""
import numpy as np


def similarity(source, target):
    """Correspondências 3D explícitas, origem → destino. Recusa planos e reflexões."""
    x, y = (np.asarray(a,float) for a in (source,target))
    if x.shape != y.shape or x.ndim != 2 or x.shape[1]!=3:
        raise ValueError("Pares XYZ esperados")
    good = np.isfinite(x+y).all(1)
    x,y = x[good],y[good]
    if len(x)<24:
        return None
    keep = np.arange(len(x))%4 != 3
    test = ~keep
    for _ in range(4):
        if keep.sum()<15:
            return None
        a,b = x[keep].mean(0),y[keep].mean(0)
        u,v = x[keep]-a,y[keep]-b
        left,s,right = np.linalg.svd(u.T@v)
        R = left@right
        if s[-1]<=.001*s[0] or np.linalg.det(R)<0:
            return None
        k = s.sum()/np.sum(u*u)
        t = b-k*a@R
        radius = np.median(np.linalg.norm(v,axis=1))
        if radius<=0:
            return None
        err = np.linalg.norm(k*x@R+t-y,axis=1)/radius
        keep = ~test & (err<=max(.02,3*np.median(err[keep])))
    if np.percentile(err[test],90)>.05 or keep.sum()<.6*len(x):
        return None
    return dict(R=R.T,t=t,escala=float(k),erro_relativo=float(np.median(err[test])))


def optical_residuals(pred, observed, center, focal, hold):
    """Teste de resíduos em pixels. Componentes correlacionados não identificam a lente."""
    xy = (pred-center)/focal
    residual = observed-pred
    ok = np.isfinite(residual).all(-1)
    fit = ok & ~hold
    if fit.sum()<32 or (ok & hold).sum()<5:
        return {}
    y = xy[:,1]
    radial = xy*np.sum(xy**2,axis=1)[:,None]
    shear = np.column_stack((y,np.zeros_like(y)))
    result = {}
    for name,feature in zip(("zoom","radial","varredura"),(xy,radial,shear)):
        den = np.sum(feature*feature,axis=1)
        chosen = fit & (den>1e-6)
        if chosen.sum()<25:
            continue
        coef = np.median(np.sum(feature[chosen]*residual[chosen],axis=1)/den[chosen])
        if abs(coef)>.15*focal:
            continue
        result[name] = (float(coef/focal), np.linalg.norm(residual[ok & hold]-coef*feature[ok & hold],axis=1))
    return result


def join_maps(source, target, fit_pairs, check_pairs):
    """Une nuvens no sistema do destino só quando outro par de vistas confirma."""
    link = similarity(*fit_pairs)
    if link is None:
        return None
    def apply(x):
        return link["escala"]*x@link["R"].T+link["t"]
    c,e = (np.asarray(a,float) for a in check_pairs)
    if c.shape != e.shape or c.ndim!=2 or c.shape[1]!=3:
        raise ValueError("Validação deve conter pares XYZ")
    finite = np.isfinite(c+e).all(1)
    c,e = c[finite],e[finite]
    if len(c)<24:
        return None
    radius = np.median(np.linalg.norm(e-np.median(e,axis=0),axis=1))
    before,after = [np.percentile(np.linalg.norm(p-e,axis=1),[50,90]) for p in (c,apply(c))]
    if radius<=0 or after[1]>.08*radius or not np.all(after < .9*before):
        return None
    maps = []
    for m in (source,target):
        xyz = np.asarray(m,float)
        if xyz.ndim!=2 or xyz.shape[1]!=3:
            raise ValueError("Mapa deve conter XYZ")
        maps.append(xyz[np.isfinite(xyz).all(1)])
    if not all(map(len,maps)):
        return None
    return dict(transformacao=link, pontos=np.vstack([apply(maps[0]),maps[1]]),
                antes=before,depois=after,validacao=len(c))
