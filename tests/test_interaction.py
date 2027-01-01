import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/mov_to_3d_engine'))
import cv2 as cv
import numpy as np
from areas_interaction import axis,rod_pose,phases,mixed,planar_sections,proposals
from areas_solve import Lens
from areas_target import trails,without
from areas_place import bake_solids

def test_axis_and_gap():
    m=np.zeros((14,120,120),np.uint8)
    for i in [0,1,2,4,5,9,11,12]:
        cv.line(m[i],(25+i,30),(80+i,85),1,6)
    lens=Lens([120,120],100);lens.cuts=[11]
    out=rod_pose(dict(m=m,tem=m.any((1,2)),escala=1),lens,np.ones(14))
    assert out["estado"][3]=="estimada" and out["estado"][10]=="ausente"
    assert out["estado"][7]=="ausente" and np.allclose(np.linalg.det(out["R"]),1)
    area=dict(tipo='objeto',nome='tool',**out)
    area['pontos']=area['pontos'].tolist()
    bake_solids({'areas':{'Tool_1':area}})
    assert area["geometria"]["metodo"]=="haste_cilindrica"
    assert axis(np.ones((40,30),np.uint8)) is None

def test_pause_move_rest_with_camera():
    n=24
    bg=np.tile(np.mgrid[4:75:10,4:75:10].reshape(2,-1).T[:,None,:],(1,n,1)).astype(float)
    bg[:,:,0]+=np.arange(n)
    q=bg[:9].copy();q[:,:,0]+=np.clip(np.arange(n)-7,0,8)*7
    r=dict(tem=np.ones(n,bool),m=np.zeros((n,120,120),bool),trilhas=q,escala=1)
    phases([r],bg,np.zeros(len(bg)),[19],(120,120))
    assert mixed(r) and [r['fases'][j] for j in [4,11,17,19]]==['fixo','movel','fixo','incerto']
    phases([r],bg[:4],np.zeros(4),[],(120,120))
    assert set(r['fases'])=={'incerto'}

def test_wire_live_points():
    m=np.zeros((7,130,160),np.uint8)
    for i in range(7):
        for x in range(10,148):
            m[i,int(60+22*np.sin(x*.24))+i,x]=1
    obs,_=trails(m*210,m,1,filament=True)
    assert np.isfinite(obs[:,3,0]).sum()>10

def test_folds_and_edges():
    m=np.zeros((3,80,80),np.uint8);m[:,10:70,10:60]=1
    m[1,10:36,25:50]=0;m[2,:10,10:60]=1
    q=planar_sections(m,1,[])
    assert len(q[0])==4 and q[1:]==[None,None]

def test_weak_single_hit_and_manual():
    d=dict(obj=np.array([[0,0,.51],[1,0,.86]]),frames=np.arange(4),obj_masks=np.zeros((2,10)))
    assert [k for k,_ in proposals([('book',d),('tool',d)],set())]==['book']
    assert proposals([('tool',d)],{'tool'})
    d.update(obj=d['obj'][1:],obj_masks=d['obj_masks'][1:])
    assert not proposals([('book',d)],set())

def test_camera_margin():
    m=np.zeros((3,25,25),bool);m[:,6:15,6:15]=1
    row=dict(m=m,tem=np.ones(3,bool),escala=1,fases=['fixo','movel','fixo'])
    d=dict(tracks=np.full((15,3,2),5.),cls=np.zeros(15))
    out=without(d,[row],[])
    assert np.isfinite(out['tracks'][:,0]).all() and np.isnan(out['tracks'][:,1]).all()

def test_gaussian_prior_requires_corrob_and_rejects_missing_or_invented():
    from areas_interaction import filter_background,motion_grid
    n=3
    d=dict(tamanho=[100,100],areas={'Camera':{'estado':['medida','medida','estimada']}},
           mundo=dict(rotacao_camera=[np.eye(3)]*n,origem_camera=np.zeros((n,3)),focal_px=[100]*n))
    brief=dict(xyz=np.zeros((4,3))+[0,0,1],born=np.ones(4),life=np.ones(4),
               label=np.ones(4),opacity=np.ones(4),v=np.zeros((4,3))+[.1,0,0])
    grid=motion_grid(d,brief,0,n)
    assert grid[1,16,16,0]==4 and not grid[2].any()
    bg=np.tile(np.mgrid[4:75:10,4:75:10].reshape(2,-1).T[:,None,:],(1,n,1)).astype(float)
    bg[0,1]=[50,50];bg[1,:]=[51,51]
    data=dict(tracks=bg,cls=np.zeros(len(bg)),size=[100,100])
    filtered=filter_background(data,grid,[])
    assert np.isnan(filtered['tracks'][0,1]).all() and np.isfinite(filtered['tracks'][1,1]).all()
    assert np.isfinite(bg).all() and filter_background(data,grid,[1]) is data
    brief['label']*=-1
    assert not motion_grid(d,brief,0,n).any()
    assert filter_background(data,grid[:1],[]) is data

def test_no_joints_no_reference_hand(monkeypatch):
    import areas_skin
    from areas import partial_sheet
    m=np.zeros((70,70),np.uint8);m[3:50,4:60]=1
    sheet=partial_sheet(m,[70,70],70,1,np.array([35.,35.]))
    monkeypatch.setattr(areas_skin,'template',lambda p:(None,{}))
    d=dict(tamanho=[70,70],focal_px=70,areas={'Hand_1':dict(nome='hand',tipo='objeto',malha_parcial=[sheet])})
    areas_skin.attach(d,Path(__file__))
    assert sheet['origem']=='superficie_visivel' and not sheet.get('mhr')

def test_sparse_outliers_do_not_release_resting_object():
    stable=['fixo']*20
    assert not mixed(dict(fases=stable+['movel']*3+stable+['movel']*3))
    assert mixed(dict(fases=stable+['movel']*7+stable))

def test_pages_require_verified_book_and_distinct_leaves():
    m=np.zeros((2,40,60),np.uint8)
    m[0,5:35,5:30]=1
    m[1,5:35,30:55]=1
    def pack(m):
        return np.packbits(m.reshape(2,-1),axis=1)
    book=dict(shape=m.shape[1:],frames=[4,9],obj=np.array([[0,0,.56],[1,0,.88]]),
              obj_masks=pack(np.stack([m.max(0)]*2)))
    pages=dict(book,obj=np.array([[1,0,.55],[1,0,.53]]),obj_masks=pack(m))
    def found(p):
        return [k for k,_ in proposals([("page",p),("book",book)],set())]
    assert found(pages)==["book","page"]
    assert found(dict(pages,frames=[4,10]))==["book"]
    assert found(dict(pages,obj_masks=pack(m[[0,0]])))==["book"]
    assert proposals([("page",pages)],set())==[]

def test_hand_depth_invalid_joints():
    from areas_solve import hand_depth
    class Depth:
        n=2
        def along(self,p):
            return np.ones((21,2))*1.5
    hand=dict(inicio=0,pontos2d=np.zeros((2,21,2)),pontos3d=np.zeros((2,21,3)))
    with np.errstate(divide='raise',invalid='raise'):
        hand_depth([hand],Depth())
        assert 'fator' not in hand
        hand['pontos3d'][0,0,2]=1
        hand_depth([hand],Depth())
        assert hand['fator']==1.5

def test_short_wire_return_survives_point_limit():
    from areas_target import organic_track
    lens=Lens([120,120],100);lens.cuts=[]
    o=np.full((300,16,2),np.nan)
    o[:270,:10]=40
    o[270:,13:]=60
    a=organic_track(dict(nome="cable"),lens,o,np.ones((300,16)),np.ones(16),np.ones(16,bool))
    assert a["visivel"].shape==(16,256)
    assert not a["visivel"][10:13].any()
    assert (a["visivel"][13:].sum(axis=1)==30).all()

def test_turning_leaf_reuses_one_surface_until_split(tmp_path):
    from areas_interaction import separate_leaves
    def page():
        m=np.zeros((20,40,60),bool)
        m[:,5:35,5:30]=1
        return dict(m=m,tem=m.any((1,2)),nome="page",conferencia=[],recorte=dict(arquivo="source.npz",parte="m0"))
    a,b=page(),page()
    b['m'][14:]=np.roll(b['m'][14:],25,axis=2)
    assert len(separate_leaves([a,b],tmp_path,[]))==2
    assert b["tem"].sum()==6 and not b["tem"][:14].any()
    packed=np.load(tmp_path/b['recorte']['arquivo'])['m0']
    assert np.array_equal(np.unpackbits(packed,axis=1).reshape(b['m'].shape),b["m"])
    assert len(separate_leaves([a,page()],tmp_path,[]))==1

def test_tilted_rod_perspective_and_cut():
    from areas_place import _can
    lens=Lens([400,400],500)
    model=_can(.055,1.,np.zeros(3))
    angles=[0.]*10+list(np.linspace(0,1.32,17))+[1.32]*6
    masks=np.zeros((len(angles),400,400),np.uint8)
    for i,t in enumerate(angles):
        c,s=np.cos(t),np.sin(t)
        pts=lens.project(model@np.array([[1,0,0],[0,c,s],[0,-s,c]])+[.12,0,2])
        cv.fillConvexPoly(masks[i],cv.convexHull(np.rint(pts).astype('int32')),1)
    lens.cuts=[30]
    pose=rod_pose(dict(m=masks,tem=masks.any((1,2)),escala=1),lens,np.ones(len(masks))*2)
    assert pose['estado'][27]=='detectada' and pose['estado'][31]=='ausente'
    assert abs(pose['R'][27,2,1])>.8 and np.allclose(np.linalg.det(pose['R']),1)
    assert .65<pose['t'][27,2]/pose['t'][0,2]<1.5
    assert np.allclose(pose['R'][:8,2,1],0,atol=.02)
    masks[23]=0
    pose=rod_pose(dict(m=masks,tem=masks.any((1,2)),escala=1),lens,np.ones(len(masks))*2)
    assert pose['estado'][27]=='ausente'


def test_rigid_foreground_occlusion():
    from areas_interaction import protect_occlusion
    for horizontal in (True,False):
        masks=np.zeros((14,160,160),np.uint8)
        masks[:,20:140,60:100]=1
        front=np.zeros_like(masks)
        front[4:10,60:,:]=1
        masks &= 1-front
        if horizontal:masks,front=[x.transpose(0,2,1).copy() for x in (masks,front)]
        for cuts,cover,kind,ok in [([],front,'rigido',True),([7],front,'rigido',False),([],front*0,'rigido',False),([],front,'organico',False)]:
            lens=Lens([160,160],200);lens.cuts=cuts
            t=np.tile([0.,0.,1.],(14,1));t[4:10,2]=3
            area=dict(movimento=kind,R=np.tile(np.eye(3),(14,1,1)),t=t,centro=t.copy(),estado=['detectada']*14)
            protect_occlusion(area,dict(m=masks,escala=1),[cover],lens,30)
            assert np.allclose(t[4:10,2],1 if ok else 3)
            assert area.get('oclusao_parcial',[])==(list(range(4,10)) if ok else [])
            assert np.allclose(t[:4,2],1)


def test_deformable_reconnection():
    from areas_interaction import reconnect_flexible
    for cuts,ambiguous,expected in [([],False,True),([5],False,False),([],True,False)]:
        uv=np.zeros((10,6,2))
        uv[:,:,:]=[[10,10],[50,10],[30,50],[30,25],[30,25],[30,26]]
        uv[:,:,0]+=np.arange(10)[:,None]*2
        uv[:,2,1]+=np.arange(10)*.6
        vis=np.ones((10,6),int);vis[4:,3]=0;vis[:6,4:]=0
        if not ambiguous:vis[:,5]=0
        xyz=np.dstack([uv,np.ones_like(vis)])*vis[:,:,None]
        a=dict(estado=['detectada']*10,pontos_vivos=xyz.tolist(),visivel=vis.tolist(),mundo=dict(pontos_vivos=xyz.tolist()))
        reconnect_flexible(a,uv,cuts)
        assert bool(a.get('reconexoes_locais'))==expected
        if expected:
            assert np.array_equal(np.array(a['visivel'])[:,3],[1]*4+[0,0]+[1]*4)
            assert np.array_equal(np.array(a['pontos_vivos'])[:,2],xyz[:,2])
            assert a['mundo']['pontos_vivos']==a['pontos_vivos']


def test_rigid_pose_spikes_and_measured_motion():
    from areas_continuity import stabilize_rigid
    from scipy.spatial.transform import Rotation
    lens=Lens([400,400],500)
    for mode in ('spike','cut','gap','fast','smooth'):
        lens.cuts=[4] if mode=='cut' else []
        t=np.tile([0.,0.,2.],(9,1));t[:,0]=np.arange(9)*.03
        R=Rotation.from_euler('z',np.arange(9)[:,None]*.03).as_matrix()
        if mode!='smooth':t[4,0]+=.12
        if mode in ('spike','cut','gap'):
            t[4,2]=3.;R[4]=Rotation.from_euler('z',.52).as_matrix()
        states=['detectada']*9
        if mode=='gap':states[3]='ausente'
        a=dict(R=R.copy(),t=t.copy(),centro=t.copy(),estado=states,movimento='rigido')
        tracks=np.tile(lens.project(t),(6,1,1)) if mode=='fast' else None
        stabilize_rigid(a,dict(trilhas=tracks),lens)
        if mode=='spike':
            assert abs(a['t'][4,2]-2)<.1 and np.linalg.norm(a['R'][4]-R[3])<.1
        else:assert np.allclose(a['t'][4],t[4]) and np.allclose(a['R'][4],R[4])
        assert np.allclose(np.linalg.det(a['R']),1)


def test_visible_axis_corrects_slip_without_scaling():
    from areas_continuity import fit_visible_axis
    from areas_place import _can
    lens=Lens([400,400],500)
    masks=np.zeros((3,400,400),np.uint8)
    masks[:,75:326,188:213]=1
    masks[2,:76,188:213]=1
    t=np.tile([.028,0.,2.],(3,1))
    a=dict(forma_rigida='haste',pontos=_can(.05,1.,np.zeros(3)),R=np.tile(np.eye(3),(3,1,1)),t=t.copy(),centro=t.copy(),estado=['detectada','estimada','detectada'])
    fit_visible_axis(a,dict(m=masks,escala=1),lens)
    assert a['ajuste_lateral']==[0] and abs(a['t'][0,0])<.01
    assert np.allclose(a['t'][:,2],2.) and np.allclose(a['t'][1:],t[1:])


def test_axis_rejects_false_sideways_jump():
    from areas_continuity import fit_visible_axis
    from areas_place import _can
    lens=Lens([400,400],500)
    m=np.zeros((7,400,400),np.uint8)
    m[:,75:326,188:213]=1
    m[3]=np.roll(m[3],7,axis=1)
    t=np.tile([0.,0.,2.],(7,1))
    a=dict(forma_rigida='haste',pontos=_can(.05,1.,np.zeros(3)),R=np.tile(np.eye(3),(7,1,1)),t=t.copy(),centro=t.copy(),estado=['detectada']*7)
    fit_visible_axis(a,dict(m=m,escala=1),lens)
    assert np.array_equal(a['t'],t)
    a['t'][3,0]=-.018
    m[3]=m[2]
    fit_visible_axis(a,dict(m=m,escala=1),lens)
    assert -.018<a['t'][3,0]<0


def test_pose_memory_mask_and_boundaries():
    from areas_continuity import pose_memory
    import copy
    n=5
    I=np.tile(np.eye(3),(n,1,1)).tolist()
    t=np.tile([0.,0.,1.],(n,1));t[2,0]=.01
    data=dict(quadros=n,tamanho=[120,120],focal_px=150,cortes=[],areas={'Camera':{}},
              mundo=dict(rotacao_camera=I,origem_camera=np.zeros((n,3)).tolist()))
    a=dict(estado=['medida']*n,R=I,t=t.tolist(),centro=t.tolist(),
           mundo=dict(base=copy.deepcopy(I),centro=t.tolist(),origem=t.tolist()),
           geometria=dict(vertices=[[x,y,0] for x in [-.1,.1] for y in [-.2,.2]]))
    m=np.zeros((n,120,120),np.uint8);m[:,30:91,45:76]=1
    for mode in ['cut','fixed','manual','absent','empty','normal','world']:
        b=copy.deepcopy(a)
        if mode=='fixed':b['fixo']=[dict(estado='fixo')]
        if mode in ['manual','absent']:b['estado'][2]='marcada' if mode=='manual' else 'ausente'
        pose_memory(dict(data,cortes=[2] if mode=='cut' else []),b,m*int(mode!='empty'),world=mode=='world')
        if mode in ('normal','world'):
            assert b['memoria_pose']==[2] and 0<b['t'][2][0]<.005
            assert np.allclose(b['mundo']['origem'],b['t'])
            assert np.allclose(b['mundo']['centro'],b['centro'])
            old=copy.deepcopy(b)
            pose_memory(data,b,m)
            assert b==old
        else:assert b['t']==a['t']


def test_rotating_flexible_neighbours():
    from areas_interaction import reconnect_flexible
    seen=np.ones((7,6),bool);seen[2:,0]=False;seen[:5,5]=False
    uv=np.tile([[0.,0.],[30.,-15.],[30.,15.],[50.,-15.],[50.,15.],[0.,0.]],(7,1,1))
    uv[5:]=uv[5:]@np.array([[.8,.6],[-.6,.8]])+[12,5]
    def solve(blend,cuts):
        a=dict(estado=['medida']*7,visivel=seen.tolist(),pontos_vivos=np.dstack([uv,np.ones_like(seen)]).tolist())
        reconnect_flexible(a,uv,cuts,blend=blend)
        return a
    assert 'reconexoes_locais' not in solve(0,[])
    assert 'reconexoes_locais' not in solve(1,[3])
    a=solve(1,[])
    assert a['reconexoes_locais']==[[0,1,5]]
    assert not np.asarray(a['visivel'])[2:5,0].any()
