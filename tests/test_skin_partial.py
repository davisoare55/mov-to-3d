from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"/"mov_to_3d_engine"))
from areas_skin import contact, attach, scale


def test_cylinder_preserves_image_and_outside_points():
    xyz = np.array([[0.,0.,1.],[.2,0.,1.],[.01,.5,1.],[.02,.02,1.]])
    before = xyz.copy()
    assert contact(xyz,np.eye(3),np.array([0.,0.,1.]),.1,.25)==2
    np.testing.assert_allclose(xyz[:,:2]/xyz[:,2:],before[:,:2]/before[:,2:])
    np.testing.assert_array_equal(xyz[1:3],before[1:3])
    np.testing.assert_allclose(np.linalg.norm(xyz[[0,3]][:,[0,2]]-[0,1],axis=1),.1)


def test_no_weights_or_invalid_header(tmp_path):
    data = {"areas":{}}
    file = tmp_path/"missing"
    attach(data,file)
    assert data=={"areas":{}}
    file.write_bytes(b"")
    attach(data,file)
    assert data["avisos"] and not data["areas"]


def test_scale_local_frame_and_shot():
    area = dict(inicio=3,escala_previa=[.5],ajuste_cenario=[dict(tomada=2,aplicado=True,fator=4)])
    assert scale(area,3,2)==2 and scale(area,2,1)==1


def test_forearm_only_extends_at_boundary():
    from areas_skin import extend_arm
    for sign in [-1,1]:
        for clipped in [True,False]:
            reach=np.linspace(0,1,101)
            xyz=np.column_stack([sign*reach*(.49 if clipped else .25),reach*0,reach*0+1])
            before=xyz.copy()
            sample={}
            extend_arm(sample,xyz,xyz[:,:2]*100+50,np.array([sign,0]),np.array([50.,50.]),100,.75*100,reach)
            np.testing.assert_array_equal(xyz[0],before[0])
            if clipped:
                assert xyz[-1,0]*sign>.5 and sample["vertices_previstos"]
            else:
                np.testing.assert_array_equal(xyz,before)


def test_foot_must_duplicate_both_hand_and_arm():
    from areas_skin import reject_duplicate_feet
    def area(name,x):
        return dict(nome=name,malha_parcial=[dict(vertices=[[v,0,1.] for v in x])])
    foot=area("foot",range(100))
    arm=area("arm",range(70))
    reject_duplicate_feet([foot,arm,area("hand",range(200,220))],1,np.zeros(2))
    assert foot["malha_parcial"][0]
    reject_duplicate_feet([foot,arm,area("hand",range(70,100))],1,np.zeros(2))
    assert foot["malha_parcial"]==[None] and foot["conflito_anatomico"]==[0]


def test_forearm_cut_and_missing_wrist():
    from areas_forearm import segments
    assert list(segments([]))==[]
    assert [len(s) for s in segments([(0,0),(1,0),(3,0),(4,1)])]==[2,1,1]


def test_measured_counts_completed_only(monkeypatch,capsys):
    from areas_progress import measured
    monkeypatch.setenv("TRACK_STUDIO_PROGRESS","1")
    it=measured(range(3),"Mãos|Hands")
    next(it)
    assert capsys.readouterr().out=="STUDIO_WORK=Mãos|Hands|0|3\n"
    next(it)
    it.close()
    assert capsys.readouterr().out=="STUDIO_WORK=Mãos|Hands|1|3\n"
    assert list(measured(range(2),"Pose|Pose"))==[0,1]
    assert capsys.readouterr().out.endswith("|2|2\n")


def test_identical_keyframes_reuse_without_mixing_indices(monkeypatch):
    from types import SimpleNamespace as Obj
    import areas_world
    calls=[]
    class Fake:
        model=Obj(vision_encoder=None,parameters=lambda:[])
        def predict(self,frame,name):
            calls.append(name)
            return Obj(detections=Obj(boxes=[[0,0,1,1]],scores=[.9]),masks=Obj(data=[frame[:,:,0]]))
    for key,value in {"mlx":Obj(),"mlx.core":Obj(eval=lambda x:None),"mlx.nn":Obj(quantize=lambda *a,**kw:None),"mlx_cv.models.sam3.sam31_predictor":Obj(SAM3Processor=Obj(from_pretrained=lambda *a,**kw:Fake()))}.items():
        monkeypatch.setitem(sys.modules,key,value)
    sys.modules["mlx"].core=sys.modules["mlx.core"]
    sys.modules["mlx"].nn=sys.modules["mlx.nn"]
    monkeypatch.setitem(sys.modules,"areas_cpu",Obj(active=lambda:False,dense=lambda m:m))
    frames=np.zeros((4,4,4,3),np.uint8)
    frames[1]=1
    out=areas_world.name_lens(frames,["hand"],"unused",.5,only=[0,1,3])
    assert len(calls)==2 and list(out["obj"][:,0])==[0,1,3]
    assert np.array_equal(out["obj_masks"][0],out["obj_masks"][2])
    assert not np.array_equal(out["obj_masks"][0],out["obj_masks"][1])


def test_forearm_world_length_during_crop_and_return():
    from areas_forearm import stabilize
    ring=np.array([[0.,1,0],[0,0,1],[0,-1,0],[0,0,-1]])
    parts={'_seam':(np.arange(4),[]),'hand':(ring,[]),'arm':(ring+[25,0,0],[])}
    joints=np.zeros((43,3));joints[40,0]=25
    rows=[]
    for i,x in enumerate([0,.08,.16,.32,.16,.08,0]):
        pixels=np.column_stack([np.linspace(50+x*100,min(99,75+x*100),30),np.full(30,50.)])
        rows.append((i,0,1.,ring*.01+[x,0,1],pixels))
    a={'malha_parcial':[{} for _ in rows]}
    stabilize({'tamanho':[100,100],'focal_px':100},a,rows,joints,parts)
    for m in a['malha_parcial']:
        assert np.isclose(np.linalg.norm(np.diff(m['osso_estimado'],axis=0)),.25)
    assert a['malha_parcial'][3]['vertices_previstos']
    assert not a['malha_parcial'][-1]['vertices_previstos']
