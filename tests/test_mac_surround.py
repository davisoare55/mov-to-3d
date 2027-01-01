"""A measured front, hidden back, reused side and crossing in independent cameras."""
import json
import numpy as np
import cv2
import pytest
from scipy.spatial.transform import Rotation

import areas_surround as S
from areas_gaussians import Camera
from areas_splats import pack


def cube(turn=False,n=9,thin=1.):
    v=np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
                [-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]],float)
    v[:,2]*=thin
    f=[[3,2,1,0],[4,5,6,7],[0,1,5,4],[2,3,7,6],[1,2,6,5],[3,0,4,7]]
    angles=np.linspace(0,155,n) if turn else np.zeros(n)
    r=Rotation.from_euler("y",angles[:,None],degrees=True).as_matrix()
    g=dict(vertices=v.tolist(),faces=f,R=r.tolist(),t=[[0,0,6]]*n,sem_suporte=[])
    a=dict(tipo="objeto",estado=["medida"]*n,geometria=g,inicio=0,movimento="rigido")
    d=dict(focal_px=140.,tamanho=[144,128],quadros=n,areas={"Camera":{"estado":["medida"]*n},"A":a},
           mundo=dict(rotacao_camera=[np.eye(3).tolist()]*n,origem_camera=[[0,0,0]]*n,focal_px=[140.]*n,tomada=[0]*n),
           opcoes=dict(automatico=True,apoios=True,recuperacao="auto"))
    cam=Camera(d,144,128)
    masks=np.zeros((n,128,144),np.uint8)
    frames=np.zeros((n,128,144,3),np.uint8)
    for i in range(n):
        pts=v@r[i].T+[0,0,6]
        uv=pts[:,:2]/pts[:,2:]*140+cam.c
        cv2.fillConvexPoly(masks[i],cv2.convexHull(np.rint(uv).astype(np.int32)),2)
        frames[i,masks[i]==2]=[20,120,230]
        frames[i,masks[i]==0]=[255,0,255]
    b=dict(cam=cam,frames=frames)
    return d,b,0,n,masks,dict(A=2),{}


def test_not_a_measurement_not_a_logo_even_when_only_front_visible():
    for thin in (1.,.005):
        args=cube(thin=thin)
        before=json.dumps(args[0])
        rows,r=S.complete(*args)
        assert r["gaussianas"]>0 and set(rows["label"])=={S.INFERRED}
        assert r["alvos"]["A"]["outras_vistas"]==0
        assert np.allclose(rows["color"],np.array([20,120,230])/255)
        assert not np.diff(rows["born"]).min()<0
        assert json.dumps(args[0])==before and np.isfinite(rows["xyz"]).all()
        assert len(pack(rows))==76*r["gaussianas"]


def test_another_view_really_required_and_not_contaminated_by_others():
    args=cube(True)
    args[4][:,56:70,:]=255
    args[1]["frames"][:,56:70]=[255,0,255]
    rows,r=S.complete(*args)
    assert r['alvos']['A']['outras_vistas']>50
    assert np.allclose(rows["color"],np.array([20,120,230])/255)
    assert not np.any(rows["label"]==S.PREDICTED)
    again,_=S.complete(*args)
    assert pack(again)==pack(rows)


def test_absence_requires_supported_forecast_never_used_as_colour():
    args=cube(True)
    d,b,_,_,m,_,_=args
    a=d["areas"]["A"]
    a["estado"][4:6]=["ausente","ausente"]
    b['frames'][4:6]=[233,7,1]
    m[4:6]=0
    a["geometria"]["continuidade"]=[dict(quadro=5,R=np.eye(3).tolist(),t=[0,0,6],
                                        suporte=.6,fonte="retorno_verificado")]
    rows,r=S.complete(*args)
    assert not (rows['born']==4).any()
    assert set(rows['label'][rows["born"]==5])=={S.PREDICTED}
    assert np.allclose(rows["color"],np.array([20,120,230])/255)
    assert r["alvos"]["A"]["previsoes"]>0


def test_mask_shape_and_unchanged_identity_when_walking_with_camera():
    args=cube()
    args[1]["cam"].C[:,0]=np.arange(9)*.1
    rows,r=S.complete(*args)
    assert np.allclose(rows['xyz'][rows['born']==8].mean(0)-rows['xyz'][rows['born']==0].mean(0),[.8,0,0])
    args[4][:]=255
    assert S.complete(*args)[0] is None


@pytest.mark.parametrize('bad',['shot','cut','mask','coords','face','tiny','indices','camera','noauto','noshare','lost','noangles','off','nan'])
def test_safe_decline(bad):
    args=cube()
    d,b,_,_,m,_,_=args
    a=d["areas"]["A"];g=a["geometria"]
    if bad=="shot":d["mundo"]["tomada"][-1]=1
    if bad=="cut":d["cortes"]=[2]
    if bad=="mask":m[:]=0
    if bad=="coords":g["vertices"][0]=[]
    if bad=="face":g["faces"][0]=[0,-1,2]
    if bad=="indices":g["faces"]=[[0,1,2**25]]
    if bad=="tiny":g["t"]=[[0,0,400]]*9
    if bad=="camera":d['areas']['Camera']['estado']=["ausente"]*9
    if bad=="noauto":d["opcoes"]["automatico"]=False
    if bad=="noshare":d["opcoes"]["apoios"]=False
    if bad=="lost":a["estado"]=["ausente"]*9
    if bad=="noangles":g["R"]=None
    if bad=="off":d["opcoes"]["recuperacao"]="off"
    if bad=="nan":g["vertices"][0][0]=np.nan
    assert S.complete(*args)[0] is None


def test_partial_surface_reindex_budget_and_body():
    d,b,lo,hi,m,names,mesh=cube(True)
    a=d["areas"]["A"]
    g=a.pop("geometria")
    a["malha_parcial"]=[dict(vertices=(np.asarray(g["vertices"])@np.array(mat).T+[0,0,6]).tolist(),faces=g["faces"]) for mat in g["R"]]
    a["malha_parcial"][4]["faces"]=g["faces"][::-1]
    args=d,b,lo,hi,m,names,mesh
    rows,_=S.complete(*args,remaining=450)
    assert len(rows["born"])<=450 and 4 not in rows["born"]
    assert S.complete(*args,remaining=10)[0] is None
    a["tipo"]="corpo";names["A"]=1;m[m==2]=1
    for t,partial in enumerate(a.pop("malha_parcial")):
        mesh[t]=np.array(partial["vertices"]),np.array(g["faces"])
    rows,_=S.complete(*args)
    assert len(rows['xyz'])>0
    a["mhr"]=dict(quadros_interpolados=[4])
    assert 4 not in S.complete(*args)[0]["born"]


def observed_boundary():
    args=cube(True,21)
    a=args[0]['areas']['A']
    a["classificacao_conjunta"]=True
    a["estado"]=["estimada"]*21
    a["validacao"]={"previsoes":list(range(21))}
    a["geometria"].update(estimada=True,encaixe_contorno=dict(ajuste="contorno_projetado",
        referencia="mascara",iou_mediana_depois=.95))
    return args


def test_separate_contour_estimations_from_reused_and_blocked_pixels():
    args=observed_boundary()
    a=args[0]["areas"]["A"]; g=a["geometria"]
    g['sem_suporte']=[5,6];g['quadros_interpolados']=[7,8]
    args[4][9:11]=255
    rows,r=S.complete(*args)
    assert rows is not None and set(rows['label'])=={S.INFERRED}
    assert not set(range(5,11))&set(rows["born"])
    assert r["alvos"]["A"]["outras_vistas"]==0 and r["alvos"]["A"]["estimadas_contorno"]>=5
    for t in np.unique(rows['born']):
        x,y=np.rint(args[1]['cam'].project(rows['xyz'][rows['born']==t],t)[0]).astype(int).T
        assert (args[4][t,y,x]==2).all()
    assert all(x=='estimada' for x in a["estado"])


@pytest.mark.parametrize("field",["manual","travada","sem_indicio","medida_fraca","sem_recorte","fora","marcada"])
def test_reject_unreliable_fitted_outlines(field):
    args=observed_boundary()
    a=args[0]["areas"]["A"]; g=a["geometria"]
    if field in ('manual','travada'):a[field]=True
    if field=="sem_indicio":a.pop('classificacao_conjunta')
    if field=="medida_fraca":g["encaixe_contorno"]["iou_mediana_depois"]=.77
    if field=="sem_recorte":args[4][:]=0
    if field=="fora":a["estado"]=['ausente']*21
    if field=="marcada":g.pop("sem_suporte")
    assert S.complete(*args)[0] is None


def moving_skin(n=19):
    d,b,lo,hi,m,names,mesh=cube(n=n)
    a=d["areas"]["A"]
    a.pop('geometria')
    cam=b["cam"]
    grid=np.mgrid[46:84:6,54:92:6][::-1].reshape(2,-1).T
    xyz=[cam.lift(grid,np.full(len(grid),5.),t).tolist() for t in range(n)]
    a.update(movimento="organico",mundo=dict(pontos_vivos=xyz),
             visivel=[[1]*len(grid) for i in range(n)],
             cobertura_organica=dict(origem="fluxo_ida_volta_e_textura"))
    b.update(visibility=m.copy(),z_keys=np.arange(0,n,3),z_maps=np.full(((n+2)//3,128,144),5.))
    return d,b,lo,hi,m,names,mesh


def test_back_relief_stays_on_the_deforming_instance_without_confirming_any_colour():
    args=moving_skin()
    d,b,_,n,_,_,_=args
    visibility=b['visibility']
    visibility[:,62:70,:]=255
    b['frames'][:,62:70,:]=[251,3,177]
    before=json.dumps(d)
    rows,r=S.complete(*args,remaining=n*31)
    assert rows is not None and r["alvos"]["A"]["relevo_deformavel"]
    assert set(rows['label'])=={S.INFERRED} and rows['opacity'].max()<=.4
    assert np.allclose(rows["color"],np.array([20,120,230])/255)
    assert len(rows["born"])<=n*31 and len(rows["born"])>=n*10
    assert np.all((5.<rows["xyz"][:,2])&(rows["xyz"][:,2]<=5.*1.085))
    for t in np.unique(rows['born']):
        x,y=np.rint(b['cam'].project(rows['xyz'][rows['born']==t],t)[0]).astype(int).T
        assert (visibility[t,y,x]==2).all()
    assert json.dumps(d)==before and S.complete(*args,remaining=2)[0] is None
    assert len(pack(rows))==len(rows["born"])*76


def test_depth_never_crosses_a_gap_or_uses_a_rival_when_one_mask():
    args=moving_skin()
    d,b,_,n,m,_,_=args
    b['visibility']=None
    person=np.zeros_like(m)
    person[5:9]=1
    b["person_mask"]=person
    d['areas']['A']['estado'][12]="ausente"
    d['areas']['A']['estado'][13]="estimada"
    rows,_=S.complete(*args)
    assert rows is not None
    # Range needs two valid anchors in this particular continuous run.
    assert set(rows['born'])==set([0,1,2,3,15,16,17,18])


@pytest.mark.parametrize("bad",["prior","nochannel","nodepth","onekey","nan","zjump","crowd",
                                "small","repeated","camera","invalid","disabled","manual","locked"])
def test_never_fill_unknown_or_untrusted_skin(bad):
    args=moving_skin()
    d,b,_,n,m,_,_=args
    a=d['areas']['A']
    if bad=="prior":a.pop("cobertura_organica")
    if bad=="nochannel":b.pop("visibility");m[:]=0
    if bad=="nodepth":b.pop('z_maps')
    if bad=="onekey":b.update(z_keys=b['z_keys'][:1],z_maps=b['z_maps'][:1])
    if bad=="nan":b["z_maps"][:]=np.nan
    if bad=="zjump":b["z_maps"][1::2]=10.
    if bad=="crowd":b['visibility'][:]=255
    if bad=="small":a['visivel']=[[1]*3 for i in range(n)]
    if bad=="repeated":a["validacao"]=dict(previsoes=list(range(n)))
    if bad=="camera":d['areas']['Camera']['estado']=["ausente"]*n
    if bad=="invalid":a['mundo']['pontos_vivos']=[[]]*n
    if bad=="disabled":d['opcoes']['deformaveis']=False
    if bad=="manual":a['manual']=True
    if bad=="locked":a['travada']=True
    assert S.complete(*args)[0] is None



@pytest.mark.parametrize("mode",["gap","surface","flow","turn","carried","unsupported"])
def test_recovered_longitude_cannot_borrow_a_previous_texture(mode):
    args=cube(True,n=18)
    d,b,_,_,m,_,_=args
    a=d["areas"]["A"];g=a["geometria"]
    # Two turns have the same topology. Their longitudes are independent.
    g["encaixe_contorno"]={"origem":"silhueta"}
    if mode=="gap":
        a["estado"][8]="ausente"
    if mode in ("surface","flow"):
        track=[None]+[[.4,.08,32]]*8+[None]+[[.4,.07,39]]*8
        g["giro_axial"]="fluxo_relativo"
        g["giro_superficie" if mode=="surface" else "suporte_giro"]=track
    if mode in ("turn","carried"):
        g["giro_axial"]="textura_relativa"
        g["giro_por_textura"]=[dict(inicio=0,fim=8),dict(inicio=9,fim=17)]
        if mode=="carried":
            g["giro_por_textura"]=[dict(inicio=0,fim=17)]
            g["giro_transportado"]=[8]
    if mode=="unsupported":g["sem_suporte"]=[8]
    b['frames'][9:][m[9:]==2]=[242,32,15]
    rows,r=S.complete(*args)
    assert r["alvos"]["A"]["trechos_de_textura"]==2
    assert len(rows["born"])>100 and (rows["born"]>=9).any() and (rows["born"]<9).any()
    for sel,col in ((rows["born"]<9,[20,120,230]),(rows["born"]>=9,[242,32,15])):
        assert np.allclose(rows["color"][sel],np.array(col)/255)
    if mode=="carried":assert set(rows["label"][rows["born"]==8])=={S.INFERRED}


@pytest.mark.parametrize("mode",["unmeasured","lost","axial","corrupt"])
def test_unmeasured_or_inconsistent_rotation_never_claims_another_view(mode):
    args=cube(True)
    g=args[0]["areas"]["A"]["geometria"]
    if mode=="unmeasured":g.update(metodo="esfera_cone_tangente")
    if mode=="lost":g.update(giro_axial="fluxo_relativo",giro_superficie=[None]*9)
    if mode=="axial":g.update(giro_axial="indeterminado")
    if mode=="corrupt":g.update(giro_por_textura=[dict(inicio=0,fim=8,angulo_relativo_rad=[1])])
    rows,r=S.complete(*args)
    assert r["alvos"]["A"]["trechos_de_textura"]==0
    assert set(rows["label"])=={S.INFERRED}


def test_global_frames_and_recovered_ranges():
    a=dict(inicio=44,geometria=dict(metodo="esfera_cone_tangente",
                                   giro_superficie=[None,[1],[1],[1],None,[1],[1]]))
    assert S._phases(a,45,51,[(i,) for i in range(6)],False)=={0:0,1:0,2:0,3:3,4:3,5:3}
