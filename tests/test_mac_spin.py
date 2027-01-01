"""Solve spin from texture only. This renderer uses no label or appearance from a real clip."""
import numpy as np
import pytest
import cv2
from scipy.spatial.transform import Rotation
import areas_reproject as proxy


def spin(k):
    return Rotation.from_euler('y',k if np.ndim(k)==0 else k[:,None],degrees=True).as_matrix()


def raw_fixture(kind,n=32):
    v,f=proxy.surface(kind)
    r=Rotation.from_euler('zx',np.array([[.04+.001*i,(.91 if kind=='torus' else .13)+.05*np.sin(i/15)] for i in range(n)])).as_matrix()
    t=np.column_stack([np.linspace(-.06,.1,n),.05*np.cos(np.arange(n)*.13),np.linspace(3.45,3.1,n)])
    foc=np.linspace(343,376,n)
    mask=np.stack([proxy.silhouette(proxy.project(v,r[i],t[i],foc[i],[101.,102.]),f,(204,202),kind=='torus') for i in range(n)])
    geom=dict(metodo={'torus':'toro','egg':'ovo','cone':'cone'}[kind],giro_axial='indeterminado',vertices=v.tolist(),faces=f,R=r.tolist(),t=t.tolist())
    a=dict(tipo='objeto',nome='alvo',movimento='rigido',estado=['medida']*n,geometria=geom,
        recorte=dict(arquivo='masks.npz',lados=[202,204],parte='m'))
    d=dict(quadros=n,tamanho=[202,204],primeiro_quadro=0,mundo=dict(focal_px=foc.tolist(),centro_px=[101.,102.],tomada=[0]*n),opcoes=dict(automatico=True,apoios=True,recuperacao='auto'))
    return v,f,r,t,foc,mask,a,d


def render(v,faces,r,t,f,mask,amount,texture=True,bright=1.):
    # Color is fixed on the material, lighting and contrast vary by frame.
    q=proxy.project(v,r@spin(amount),t,f,[101.,102.])
    pts=v@(r@spin(amount)).T+t
    image=np.full(mask.shape,40,np.uint8)
    rng=np.random.default_rng(179)
    tint=rng.integers(20,211,len(faces))
    for j in np.argsort([pts[face,2].mean() for face in faces])[::-1]:
        color=int(np.clip((tint[j] if texture else 108)*bright,0,255))
        cv2.fillConvexPoly(image,np.rint(q[faces[j]]).astype('i'),color)
    image=cv2.GaussianBlur(image,(5,5),.83)
    return image


@pytest.mark.parametrize('kind',['torus','cone','egg'])
@pytest.mark.parametrize('amount',[2.6,-3.3])
def test_relative_phase_with_zoom_and_exposure(kind,amount):
    import areas_twist as tt
    v,f,r,t,foc,m,a,d=raw_fixture(kind)
    atlas=tt.atlas(v,kind)
    obs=[]
    for i in range(len(r)):
        frame=render(v,f,r[i],t[i],foc[i],m[i],amount*i,bright=1+.16*np.sin(i*.4))
        obs.append(tt.sample(atlas,frame,m[i],r[i],t[i],foc[i],np.array([101.,102.])))
    out=tt.fit(obs)
    assert out is not None
    turns,report=out
    assert np.quantile(abs(np.degrees(turns)-np.arange(len(r))*amount),.95)<4.5
    assert report["controle"]>=4


@pytest.mark.parametrize('kind',['torus','cone','egg'])
@pytest.mark.parametrize('amount',[0.,3.])
def test_unobservable_or_still_keeps_previous_spin(kind,amount):
    import areas_twist as tt
    v,f,r,t,foc,m,a,d=raw_fixture(kind,14)
    atlas=tt.atlas(v,kind)
    obs=[]
    for i in range(len(r)):
        frame=render(v,f,r[i],t[i],foc[i],m[i],amount*i,texture=bool(amount==0),bright=1+.2*np.sin(i*.5))
        obs.append(tt.sample(atlas,frame,m[i],r[i],t[i],foc[i],np.array([101.,102.])))
    assert tt.fit(obs) is None


def exercise(tmp_path,monkeypatch,kind='cone',scenario='ok'):
    import areas_twist as tt
    from copy import deepcopy
    v,f,r,t,foc,m,a,d=raw_fixture(kind,30)
    movie=[]
    if scenario=='cut':
        d['mundo']['tomada'][15:]=[1]*15
    if scenario=='gap':
        a['estado'][14]='ausente'
        m[14]=0
    if scenario=='support':a['geometria']['apoio_mao']=True
    if scenario=='manual':a['manual']=True
    if scenario=='off':d['opcoes']['recuperacao']='off'
    if scenario=='still':a['fixo']=[dict(estado='fixo')]
    if scenario=='label':a['geometria']['giro_axial']='fluxo_relativo'
    if scenario=='noauto':d['opcoes']['automatico']=False
    if scenario=='lock':a['travada']=True
    if scenario=='malformed':a['geometria']['R']=r[1:].tolist()
    outline=scenario in ("outline","transport","outline_gap","no_proof","outline_bad","outline_off")
    if outline:
        a["estado"]=["estimada"]*len(r)
        if scenario!="no_proof":
            a["geometria"].update(encaixe_contorno={"referencia":"mascara"},sem_suporte=[],
                                    quadros_interpolados=[])
        if scenario=="outline_off":
            a["geometria"]["sem_suporte"]=list(range(len(r)))
        if scenario=="outline_gap":
            a["geometria"]["sem_suporte"]=[14]
        if scenario=="transport":
            a["geometria"]["quadros_interpolados"]=[15]
        if scenario=="outline_bad":
            a["geometria"]["R"]=(np.ones_like(r)*1.e280).tolist()
    changed=2.7
    if outline or scenario in ('ok','cut','gap','end','blank','weak','strong_contour'):
        for i in range(len(r)):
            # Rasterize the actual observed contour. A perfect unrotated
            # silhouette is a separate test of the contour veto.
            if scenario!='strong_contour' and a['estado'][i]!='ausente':
                uv=proxy.project(v,r[i]@spin(changed*i),t[i],foc[i],[101.,102.])
                m[i]=proxy.silhouette(uv,f,m[i].shape,kind=='torus')
            x=render(v,f,r[i],t[i],foc[i],m[i],i*changed,texture=scenario!='blank')
            movie.append(cv2.cvtColor(x,cv2.COLOR_GRAY2BGR))
    if scenario in ('end','weak'):movie=movie[:-1]
    if scenario=='weak':movie.append(np.zeros_like(movie[0]))
    if scenario!='missing':np.savez(tmp_path/'masks.npz',m=np.packbits(m.reshape(len(m),-1),axis=1))
    class Reader:
        def __init__(self,file):
            self.data=iter(movie)
        def get(self,flag):return 0
        def read(self):
            frame=next(self.data,None)
            return frame is not None,frame
        def release(self):pass
    monkeypatch.setattr(cv2,'VideoCapture',Reader)
    old=deepcopy(a)
    tt.refine(a,d,tmp_path,'unittest.mov')
    if scenario not in ('ok','cut','gap','outline','transport','outline_gap'):
        assert old==a
        return
    g=a['geometria']
    assert g['giro_axial']=='textura_relativa' and g['base_sem_giro']==old['geometria']['R']
    assert g['t']==old['geometria']['t'] and a['estado']==old['estado']
    assert len(g['giro_por_textura'])==(2 if scenario in ('gap','cut','transport','outline_gap') else 1)
    if outline:
        assert g["referencia_axial"]=="relativa_por_trecho"
    if scenario=="transport":
        assert g["giro_transportado"]==[15]
        np.testing.assert_allclose(np.array(g['R'])[14:17].transpose(0,2,1)@r[14:17],
                                   np.repeat([np.array(g["R"])[14].T@r[14]],3,axis=0),atol=1e-6)
    if scenario=="outline_gap":
        np.testing.assert_allclose(g["R"][14:16],r[14:16])
    for rec in g['giro_por_textura']:
        k=rec['inicio']
        if scenario!="transport" or k==0:
            assert np.allclose(r[k],g['R'][k])
        assert rec['depois_graus']<rec['antes_graus']
        x=np.arange(k,rec['fim']+1)
        expected=r[x]@(r[k].T@g['R'][k])@spin((x-k)*changed)
        assert np.percentile(np.degrees(Rotation.from_matrix(expected@np.array(g['R'])[x].transpose(0,2,1)).magnitude()),95)<4.5
    if scenario=='gap':assert g['R'][14]==old['geometria']['R'][14]
    frozen=deepcopy(a);tt.refine(a,d,tmp_path,'unittest.mov');assert a==frozen


@pytest.mark.parametrize('kind',['torus','cone','egg'])
@pytest.mark.parametrize('scenario',['ok','cut','gap'])
def test_apply_and_reset(tmp_path,monkeypatch,kind,scenario):
    exercise(tmp_path,monkeypatch,kind,scenario)


@pytest.mark.parametrize('issue',['noauto','manual','label','support','off','still','end','missing','weak','blank','lock','malformed','strong_contour'])
def test_abstain_when_unverified(tmp_path,monkeypatch,issue):
    exercise(tmp_path,monkeypatch,scenario=issue)

@pytest.mark.parametrize("kind",["torus","cone","egg"])
@pytest.mark.parametrize("scenario",["outline","transport","outline_gap","no_proof","outline_bad","outline_off"])
def test_independent_image_support(tmp_path,monkeypatch,kind,scenario):
    exercise(tmp_path,monkeypatch,kind,scenario)


def test_no_isolated_reverse_impulse():
    from areas_twist import supported_edges
    v,excluded=supported_edges(np.cumsum([0.,-.05,.04,.04,.04,.05,.04,.04,.035,.04,.15]))
    assert excluded==[0,10] and v[0]==v[1]==0. and v[-1]==v[-2]
    v,excluded=supported_edges(np.linspace(.2,1.,14))
    assert not excluded
    np.testing.assert_allclose(v,np.linspace(0.,.8,14))
