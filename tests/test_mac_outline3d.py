"""Independent perspective fixtures. No reference project, model or GPU required."""
from copy import deepcopy
import json
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
import areas_outline3d as O
from areas_place import place, physical_rigid_pose


def sample(cache, kind="cone", n=19, tilt=None):
    w,h=352,238
    angles=np.linspace(-.5,.7,n)
    f=np.linspace(355.,463.,n)
    origin=np.array([w,h])/2.
    prior,face=O.model(kind,{"torus":.30,"egg":.69,"cone":.88,"box":1.,"cylinder":.69,"convex object":.82}[kind])
    if tilt is None:
        tilt = 1.1 if kind == "torus" else 0.
    rots=Rotation.from_rotvec(np.column_stack([angles*.5+tilt, .4*angles,.33*angles])).as_matrix()
    shape=[]
    correct=[]
    for i,r in enumerate(rots):
        t=np.array([.4*np.sin(angles[i]*2.),-.3*angles[i],4.+.17*angles[i]])
        uv=O.proxy.project(prior,r,t,f[i],origin)
        m=O.proxy.silhouette(uv,face,(h,w),kind=='torus')
        shape.append(np.packbits(m.ravel()))
        correct.append(t)
    np.savez(cache/"obj.npz",m0=np.asarray(shape))
    data=dict(focal_px=358.,fps=30,quadros=n,tamanho=[w,h],opcoes=dict(automatico=True,solidos=True),
              mundo=dict(focal_px=f.tolist(),centro_px=origin.tolist(),tomada=[0]*n,
                         rotacao_camera=[np.eye(3).tolist()]*n,origem_camera=[[0,0,0]]*n))
    a=dict(tipo="objeto",nome=kind,classificacao_conjunta=True,movimento="rigido",
           estado=["medida"]*n,recorte=dict(arquivo="obj.npz",parte="m0",lados=[w,h]),
           medidas_profundidade=[[i,float(correct[i][2]),0.] for i in range(0,n,3)],
           geometria=dict(vertices=prior.tolist(),faces=face,estimada=True,metodo="caixa_estimada"),
           distancia_camera=dict(valor=[4.]*n),R=[np.eye(3).tolist()]*n,t=[[1.,1.,4.]]*n)
    data["areas"]=dict(A=a,Camera=dict(tipo="camera",estado=["medida"]*n))
    return data,a,np.array(correct),f


@pytest.mark.parametrize("kind",list(O.KINDS))
def test_shared_guide_separate_from_observation(tmp_path,kind):
    data,a,_,f=sample(tmp_path,kind)
    before=json.loads(json.dumps(a))
    assert "A" in O.apply(data,tmp_path)
    g=a["geometria"]
    stats=g["encaixe_contorno"]
    assert {k:v for k,v in before.items() if k!="geometria"}=={k:v for k,v in a.items() if k!="geometria"}
    assert stats["iou_mediana_depois"]>.86 and stats["iou_mediana_antes"]<.50
    assert stats["simetria"]=="indeterminada"
    assert g["estimada"]
    np.testing.assert_allclose(np.linalg.det(g["R"]),1.,atol=1.e-5)
    assert O.apply(data,tmp_path)=={}
    json.dumps(data,allow_nan=False)
    out=place(data)["areas"]["A"]
    rotation,t=physical_rigid_pose(out,f/data["focal_px"])
    np.testing.assert_allclose(t,g["t"],atol=1.e-7)
    np.testing.assert_allclose(rotation,g["R"],atol=1.e-6)


@pytest.mark.parametrize("key,value",[
    ("manual",True),("travada",True),("movimento","organico"),("fator_apoio",[1.]*19),
    ("fixo",[{"estado":"fixo"}]),("classificacao_conjunta",False),("ancoras_locais",[1]),
    ("contato",1),("nome","dog"),("escala_previa",[1.]*19),("inicio",3)])
def test_preserve_other_methods(tmp_path,key,value):
    d,a,_,_=sample(tmp_path)
    a[key]=value
    prior=deepcopy(a)
    assert not O.apply(d,tmp_path)
    assert a==prior


@pytest.mark.parametrize("key,value",[("fixos",[]),("giro_por_textura",[]),("apoio_mao",[]),
                                      ("R",[]),("t",[]),("apoio",{}),("recorte_q6",[])])
def test_preserve_other_guides(tmp_path,key,value):
    d,a,_,_=sample(tmp_path)
    a["geometria"][key]=value
    prior=deepcopy(a)
    assert not O.apply(d,tmp_path)
    assert a==prior


def test_absence_is_not_a_scale_or_rotation(tmp_path):
    d,a,_,f=sample(tmp_path,n=40)
    a["estado"][10:14]=["ausente"]*4
    a["estado"][28:34]=["ausente"]*6
    assert O.apply(d,tmp_path)
    g=a["geometria"]
    absent=set(range(10,14))|set(range(28,34))
    assert absent <= set(g["sem_suporte"])
    assert not absent.intersection(g["quadros_interpolados"])
    assert not O.apply(d,tmp_path)
    q=place(d)["areas"]["A"]
    assert all(q["estado"][i]=="ausente" for i in absent)


def test_mask_is_enough_for_estimation_only_if_multiple_detections(tmp_path):
    d,a,_,_=sample(tmp_path,"torus")
    a["estado"]=["estimada"]*19
    a["conferencia"]=[[3,.9],[10,.8]]
    assert not O.apply(d,tmp_path)
    a["conferencia"].append([11,.86])
    assert O.apply(d,tmp_path)
    assert a["estado"]==["estimada"]*19
    assert a["geometria"]["giro_axial"]=="indeterminado"


def test_unsupported_hypothesis_not_exported_or_double_zoomed(tmp_path):
    d,a,_,f=sample(tmp_path,n=28)
    assert O.apply(d,tmp_path)
    g=a["geometria"]
    g["sem_suporte"]=[0,11,12]
    a["estado"][11]="ausente"
    g["continuidade"]=[dict(quadro=11,R=np.eye(3).tolist(),t=[0,0,3.*d["focal_px"]/f[11]])]
    saved=deepcopy(d)
    p=place(d)["areas"]["A"]
    assert d==saved
    assert [p["estado"][i] for i in (0,11,12)]==["ausente","estimada","ausente"]
    r,t=physical_rigid_pose(p,f/d["focal_px"])
    np.testing.assert_allclose(t[11],[0,0,3.])
    assert place(d,retain_offscreen=False)["areas"]["A"]["estado"][11]=="ausente"


@pytest.mark.parametrize("what",["cache","timing","cuts","no_camera","locked","off","nan","mismatch","unreliable","timeout"])
def test_decline_without_partial_update(tmp_path,what,monkeypatch):
    d,a,_,_=sample(tmp_path)
    if what=="cache":a["recorte"]["arquivo"]="missing.npz"
    if what=="cuts":d["cortes"]=[8]
    if what=="no_camera":del d["areas"]["Camera"]
    if what=="locked":d["areas"]["Camera"]["manual"]=True
    if what=="off":d["opcoes"]["recuperacao"]="off"
    if what=="timing":d["quadros"]=601
    if what=="nan":d["mundo"]["focal_px"][4]=float("nan")
    if what=="mismatch":d["mundo"]["rotacao_camera"]=[]
    if what=="unreliable":a["estado"]=["ausente"]*19
    if what=="timeout":
        def stopped(*args):
            raise TimeoutError()
        monkeypatch.setattr(O,"packed",stopped)
    before=deepcopy(a)
    assert not O.apply(d,tmp_path)
    assert before==a


def test_edge_on_ring_does_not_certify_unobserved_hole(tmp_path):
    d,a,_,_=sample(tmp_path,"torus",tilt=0.)
    prior=deepcopy(a)
    assert not O.apply(d,tmp_path) and a==prior


def test_empty_and_partial_distributions():
    assert O.describe(np.zeros((70,80),np.uint8)) is None
    assert O.profile("box",[]) is None
    assert O.unit_scale({}, {}, {}, 1.) is None
    assert O.bounds_iou(np.array([[np.nan,1]]),[],np.zeros((2,4),np.uint8))==(0,0)
    with pytest.raises(ValueError):O.model("anything",1.)


def test_depth_calibrated_from_static_scene_only(tmp_path):
    d,a,_,_=sample(tmp_path,n=21)
    d["areas"]["Cenario"]=dict(pontos=[[x*.5,y*.3,6.] for x in range(-3,4) for y in range(-3,4)])
    class Sensor:
        zoom=None
        f=np.array([3,5,14,16])
        def raw(self,j,u):
            return np.ones(len(u))*([1.,2.,3.,4.][j] if len(u)==49 else [2.,4.,6.,8.][j])
    sensor=Sensor()
    m=np.zeros((21,119,176),np.uint8)
    m[:,38:78,54:115]=1
    m[5]=0
    rows=dict(A=dict(m=m))
    checks=O.depth_keys(d,sensor,rows)["A"]
    assert [k[0] for k in checks]==[3,14,16]
    np.testing.assert_allclose(np.array(checks)[:,1],12.)
    sensor.zoom=np.ones(21)
    assert not O.depth_keys(d,sensor,rows)


def trajectories(k, n=216):
    i=np.arange(n)
    cam=np.column_stack([.44*np.sin(i*.091)+.06*np.cos(i*.57),
                         .08*np.cos(i*.36),.09*np.sin(i*.42)])
    point=np.column_stack([.8-i*.011,.5-np.square(i*.004),4.5+i*.005])
    return cam,(point-cam)/k,np.arange(n),1000.+70*np.sin(.1*i)


@pytest.mark.parametrize("factor",[.77,.84,1.13,1.27])
def test_observable_scale_is_partial_and_does_not_move_projection(factor):
    C,D,ids,f=trajectories(factor)
    src=D.copy()
    result=O.motion_scale(C,D,ids,f,30)
    assert result and len(result["bandas"])>=2
    for row in result["bandas"]:
        assert min(row["amostras"])>=16 and row["residual_relativo"]<.976
    k=result["fator"]
    assert 0<abs(np.log(k))<abs(np.log(factor))
    assert abs(k/factor-1)<abs(1/factor-1)
    after=D*k
    np.testing.assert_allclose(after[:,:2]/after[:,2:],D[:,:2]/D[:,2:])
    np.testing.assert_array_equal(D,src)


@pytest.mark.parametrize("reason",["camera_static","no_error","only_pan","small","gap","short",
                                   "camera_mount","bad_lens","bad_ray","ambiguous","opposite","same_motion"])
def test_do_not_force_indeterminate_parallax(reason):
    C,D,ids,f=trajectories(1.22)
    if reason=="camera_static":C*=0
    if reason=="no_error":C,D,ids,f=trajectories(1.)
    if reason=="only_pan": C[:,1:]=0
    if reason=="small":f[:]=7
    if reason=="gap":ids=ids[(ids%9)!=0]
    if reason=="short":ids=ids[:55]
    if reason=="camera_mount":D[:]=[0,0,5]
    if reason=="bad_lens":f[32]=np.nan
    if reason=="bad_ray":D[9]=0
    if reason=="ambiguous":D[len(D)//2:]*=1.47
    if reason=="opposite":D*= -1
    if reason=="same_motion":D+=C/1.22
    assert O.motion_scale(C,D,ids,f,30) is None



@pytest.mark.parametrize("factor",[.814,1.17,1.265])
def test_calibrated_pulse_uses_two_directions_and_disjoint_support(factor):
    C,D,ids,f=trajectories(factor)
    ids=ids[(ids<94)|(ids>107)]
    D[94:108]=np.nan
    prior=D.copy()
    q=O.motion_scale(C,D,ids,f,30,calibrated=True)
    assert q["origem"]=="paralaxe_com_camera_conferida"
    assert abs(q["fator"]/factor-1)<.018 and len(q["bandas"])>=2
    assert all(min(b["amostras"])>=16 for b in q["bandas"])
    np.testing.assert_array_equal(D,prior)


@pytest.mark.parametrize("reason",["pan","gap","outlier","lens","mounted","false","tiny","weak","moving","constant"])
def test_two_disjoint_windows_are_not_a_license_to_force_scale(reason):
    C,D,ids,f=trajectories(1.14)
    if reason=="pan":C[:,1:]=0
    if reason=="gap":ids=ids[ids%8>0]
    if reason=="outlier":D[len(D)//2:]*=1.42
    if reason=="lens":f[32]=np.nan
    if reason=="mounted":D[:]=[0,0,4.]
    if reason=="false":D*=-1.
    if reason=="tiny":f[:]=6.
    if reason=="weak":C*=1.e-8
    if reason=="moving":D+=C/1.14
    if reason=="constant":C,D,ids,f=trajectories(1.)
    assert O.motion_scale(C,D,ids,f,30,calibrated=True) is None


def test_reference_tags_still_require_good_natural_holdout():
    tag=dict(fonte="cantos_e_fundo",marcadores=9,controle=90,amostras=300,
             erro_px=[.8,.4],p90_px=[1.9,1.1],fundo_px=[.7,.6])
    assert O.checked_marker_camera({"marcadores_cenario":tag})
    for change in (dict(marcadores=2),dict(amostras=0),dict(erro_px=[.3,.6]),dict(p90_px=[2.,np.nan]),
                   dict(fundo_px=[.5,.71]),dict(fonte='obtida'),dict(p90_px=[]),dict(controle='x')):
        assert not O.checked_marker_camera(dict(marcadores_cenario={**tag,**change}))
    for data in [None, {}, [], {'fonte': 'cantos_e_fundo'}, 'texto']:
        assert not O.checked_marker_camera(dict(marcadores_cenario=data))



@pytest.mark.parametrize("factor",[.84,1.15,1.24])
def test_fragmented_camera_motion_requires_global_and_two_nonoverlapping_blocks(factor):
    C,D,ids,f=trajectories(factor,300)
    # A separate occlusion alters only one interval. Samples in it are invalid.
    ids=ids[(ids<=135)|(ids>165)]
    D[136:166]=np.nan
    q=O.intermittent_scale(C,D,ids,f,30.)
    assert q and q["origem"]=="paralaxe_em_blocos_independentes"
    assert 0<abs(np.log(q["fator"]/factor))<.024
    assert len(q["bandas"])>=3
    for b in q["bandas"]:
        assert b["inicio_do_ultimo_bloco"]-b["fim_do_primeiro_bloco"]>2*b["raio"]
        assert b["correlacao"]>=.97 and len(b["amostras"])>=3


@pytest.mark.parametrize("problem",["opposite","time","short","mounted","ambiguous","unchanged","collapsed","quiet","pan","uncalibrated","split"])
def test_weak_blocks_cannot_replace_a_validated_guide(problem):
    C,D,ids,f=trajectories(1.18,300)
    if problem=="opposite":D*=-1
    if problem=="time":ids=ids[::2]
    if problem=="short":ids=ids[:62]
    if problem=="mounted":D[:]=[0,0,4]
    if problem=="ambiguous":D[125:]*=1.42
    if problem=="unchanged":C,D,ids,f=trajectories(1.,300)
    if problem=="collapsed":C*=0.
    if problem=="quiet":C*=1e-6
    if problem=="pan":C[:,1:]=0
    if problem=="uncalibrated":D+=C/1.18
    if problem=="split":D[144:]*=.77
    assert O.intermittent_scale(C,D,ids,f,30.) is None



def test_rigid_world_axis_projection_is_an_so3_banded_solve():
    n=26
    r=Rotation.from_rotvec(np.column_stack((np.arange(n)*.063,.12*np.cos(np.arange(n)),np.zeros(n)))).as_matrix()
    C=np.diff(np.eye(n),n=2,axis=0)
    u,_,v=np.linalg.svd(np.linalg.solve(np.eye(n)+27*C.T@C,r.reshape(n,-1)).reshape(n,3,3))
    result=O.regularized_axes(r,27.)
    assert np.allclose(result,u@v) and np.allclose(np.linalg.det(result),1)
    assert np.linalg.norm(np.diff(result,2,axis=0))<np.linalg.norm(np.diff(r,2,axis=0))
    r[10:14]=r[10:14]@np.diag([-1,-1,1])
    with pytest.raises(ValueError):
        O.regularized_axes(r,27.)


@pytest.mark.parametrize("bad",["","noisy","missing","p90","frames","short","scale","nonfinite","static","only_early","few_ranges"])
def test_dual_shape_comparison_cannot_be_won_from_one_segment(bad):
    n=216
    t=np.arange(n,dtype=float)
    depth=6.+.08*np.sin(t*.52)+.13*np.sin(.03*t)
    x=np.c_[t*0,t*0,depth]
    a=dict(t=x.tolist(),sem_suporte=[],quadros_interpolados=[],
           encaixe_contorno=dict(iou_mediana_depois=.908,quadros=n,amostras=6,perfil=.7))
    b=deepcopy(a)
    b["encaixe_contorno"].update(perfil=1/.7,paralaxe=dict(origem="paralaxe_com_camera_conferida"))
    y=x.copy()
    y[:,2]-=.072*np.sin(t*.52)
    if bad=="noisy":y[:,2]+=np.cos(t*1.9)*.13
    if bad=="missing":b["sem_suporte"]=list(range(25,65))
    if bad=="p90":b["encaixe_contorno"]["iou_mediana_depois"]=.89
    if bad=="frames":b["encaixe_contorno"]["quadros"]-=25
    if bad=="scale":b["encaixe_contorno"].pop("paralaxe")
    if bad=="nonfinite":y[34,0]=np.nan
    if bad=="only_early":y[102:]=x[102:]
    if bad=="static":a["t"]=y.tolist()
    if bad=="few_ranges":b["encaixe_contorno"]["amostras"]=2
    b["t"]=y.tolist()
    proof=O.check_hulls(a,b,30. if bad!="short" else 9.)
    if not bad:
        assert proof["quadros_comuns"]==n and len(proof["residuos_relativos"])==4
    else:
        assert proof is None


def test_flattened_rigid_body_preserves_winding_and_visible_vertices(tmp_path):
    w,h=320,220
    n=26
    v,faces=O.model("convex object",1.47)
    z=np.arange(n)
    B=Rotation.from_euler("xyz",np.column_stack([.36*np.sin(z*.1),.18*np.cos(z*.15),.04*z])).as_matrix()
    R=B.swapaxes(1,2)
    orig=[0.,0.,4.]
    f=315.+z*2
    c=np.array([w/2,h/2])
    guide=dict(R=R.tolist(),t=[orig]*n,vertices=v.tolist(),faces=faces,sem_suporte=[8,9,10],quadros_interpolados=[],
               encaixe_contorno={})
    masks=np.stack([np.packbits(O.proxy.silhouette(O.proxy.project(v,r,np.array(orig),lens,c),faces,(h,w),False)) for r,lens in zip(R,f)])
    first=deepcopy(guide)
    out=O.stable_hull(guide,B,masks,w,h,f,c,30.)
    assert out and first==guide and out["faces"]==faces and out["t"]==guide["t"]
    for i in set(range(n))-set(guide["sem_suporte"]):
        np.testing.assert_allclose(np.asarray(out["vertices"])@np.asarray(out["R"][i]).T,v@R[i].T,atol=1.e-8)
    assert np.allclose(np.linalg.det(out["R"]),1.)
    assert O.stable_hull(guide,B,masks*0,w,h,f,c,30.) is None



def test_second_lattice_refines_tangency_without_rescaling():
    kind='convex object'
    ratio=1.4
    low,_=O.model(kind,ratio)
    v,f=O.model(kind,ratio,dense=True)
    assert len(v)==114 and len(f)==2*len(v)-4
    np.testing.assert_allclose(np.ptp(v,axis=0),np.ptp(low,axis=0),atol=1.e-9)
    a,b,c=v[np.asarray(f)].transpose(1,0,2)
    assert ((a*np.cross(b-a,c-a)).sum(1)>0).all()
    assert O.dictionary(kind,ratio,dense=True) is not O.dictionary(kind,ratio)
    with pytest.raises(ValueError):O.model(kind,.72,dense=True)
    # Neither the old lattice nor ordinary primitives may change.
    np.testing.assert_array_equal(O.model(kind,ratio)[0],low)
    np.testing.assert_array_equal(O.model("box",1.,dense=True)[0],O.model("box",1.)[0])


@pytest.mark.parametrize("outcome",["coarse","dense","uncalibrated","known","rejected","unstable","error"])
def test_secondary_hull_needs_all_three_checks(tmp_path,monkeypatch,outcome):
    data,a,_,_=sample(tmp_path,"convex object",n=128)
    data["escala"]=data["mundo"]["escala"]="estimada"
    if outcome=="known":a['dimensoes']=[1.,1.,1.]
    calls=[]
    base=dict(encaixe_contorno=dict(escala='profundidade_do_recorte'),label="kept")
    def proposal(*args,dense=False):
        calls.append((args[-1],dense))
        if not args[-1]:return base
        if outcome=="error" and dense:raise ValueError()
        return dict(encaixe_contorno={},label='fine' if dense else 'prior')
    monkeypatch.setattr(O,"profile",lambda *args:.75)
    monkeypatch.setattr(O,"_shape_fit",proposal)
    monkeypatch.setattr(O,"checked_marker_camera",lambda *args:outcome!='uncalibrated')
    verified=[]
    def inspect(best,other,fps):
        assert best is base
        verified.append(other['label'])
        return dict(quadros_comuns=110) if (outcome=="coarse" or (other['label']=="fine" and outcome!="rejected")) else None
    monkeypatch.setattr(O,"check_hulls",inspect)
    monkeypatch.setattr(O,"stable_hull",lambda other,*args:None if outcome=="unstable" else other)
    result=O.propose(a,data,tmp_path)
    assert result["label"]==dict(coarse="prior",dense="fine").get(outcome,"kept")
    if outcome=='dense':
        assert verified==['prior','fine']
        assert result['encaixe_contorno']['comparacao_de_volume']['refinamento']=='tangencia_da_envoltoria'
    if outcome in ('known','uncalibrated'):assert calls==[(False,False)]
    if outcome=='coarse':assert calls==[(False,False),(True,False)]
    assert base==dict(encaixe_contorno=dict(escala='profundidade_do_recorte'),label="kept")
