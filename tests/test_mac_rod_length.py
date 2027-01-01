"""Apparent length under partial hand occlusion. No reference to a specific clip."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/mov_to_3d_engine'))
from areas_continuity import stabilize_rods
from areas_place import _can

def scene():
    n=31
    v=_can(.035,1.,np.zeros(3)).tolist()
    r=np.tile(np.eye(3),(n,1,1)).tolist()
    t=[[0.,0.,3. if 12<=i<=17 else 2.] for i in range(n)]
    mask=[[[.4,.61],[.6,.61],[.6,.89],[.4,.89]]]
    a=dict(forma_rigida='haste',eixo_estimado=True,tipo='objeto',movimento='rigido',
           estado=['detectada']*n,origem_rotacao=['contorno']*n,R=r,t=t,centro=t,
           mundo=dict(origem=t,centro=t,base=r),
           geometria=dict(vertices=v,metodo='haste_cilindrica',oclusores_2d=[mask]*n))
    data=dict(quadros=n,fps=30,tamanho=[800,800],focal_px=800,cortes=[],
              mundo=dict(rotacao_camera=r,origem_camera=[[0,0,0]]*n,tomada=[0]*n),
              areas={'Camera':{},'Tool':a})
    return data,a

def test_rod_free_tip_and_scale():
    data,a=scene()
    stabilize_rods(data)
    assert a['t'][14][2]<2.35
    assert np.allclose(np.linalg.det(a['mundo']['base']),1.)
    assert a['mundo']['origem']==a['t']
    before=a['t'].copy()
    stabilize_rods(data)
    assert a['t']==before

def test_rod_cut_no_contact_and_manual():
    for mode in ('cut','free','manual','other','deform'):
        data,a=scene()
        if mode=='cut':data['cortes']=[12,18]
        if mode=='free':a['geometria']['oclusores_2d']=[None]*31
        if mode=='manual':a['origem_rotacao']=['manual']*31
        if mode=='other':a['forma_rigida']='cilindro'
        if mode=='deform':a['movimento']='flexivel'
        stabilize_rods(data)
        assert 'comprimento_estabilizado' not in a

def test_only_connected_occluder_extends():
    import areas_visible as av
    import areas_layers as layers
    visible=np.zeros((120,120),bool);visible[20:50,55:66]=1
    rival=np.zeros_like(visible);rival[50:100,35:86]=1;rival[10:18,5:12]=1
    normal=layers.clip_map(av.block(visible,rival),(120,120))
    extended=layers.clip_map(av.block(visible,rival,extended=True),(120,120))
    assert extended[80,60] and not normal[80,60]
    assert not extended[12,8] and not (extended&visible).any()
    assert av.block(visible,np.zeros_like(visible),extended=True) is None

def test_supported_rod_bridge(monkeypatch):
    from areas_continuity import recover_supported_rods
    import areas_visible
    def preserve(d,cache):
        g=d['areas']['Tool']['geometria']
        g['oclusores_2d']=[None]*31
        if cache=='mask':g['oclusores_2d'][14]=[[[.3,.4],[.4,.5],[.4,.3]]]
    monkeypatch.setattr(areas_visible,'preserve',preserve)
    for mode in ('ok','moving','cut','missing_mask','manual','off','jump','lost','nohand','angle','shot'):
        data,a=scene()
        data['areas']['Hand']=dict(nome='hand',estado=['medida']*31)
        a.update(comprimento_estabilizado=[13,15],fases_movimento=['fixo']*31,
                 caixas=[[j,100,100,120,130] for j in range(31)])
        a['estado'][14]='ausente';a['origem_rotacao'][14]='ligacao'
        a['t'][14]=[0,0,0]
        if mode=='moving':a['fases_movimento'][14]='movel'
        if mode=='cut':data['cortes']=[15]
        if mode=='manual':a['manual']=True
        if mode=='off':data['opcoes']={'recuperacao':'off'}
        if mode=='jump':a['caixas'][14][1]=20
        if mode=='lost':a['estado'][15]='ausente'
        if mode=='nohand':del data['areas']['Hand']
        if mode=='angle':a['R'][13]=np.diag([-1,-1,1]).tolist()
        if mode=='shot':data['mundo']['tomada'][15]=1
        recover_supported_rods(data,'empty' if mode=='missing_mask' else 'mask')
        if mode=='ok':
            assert a['estado'][14]=='estimada' and a['t'][14]==[0,0,3]
            assert a['ponte_apoio']==[14] and a['geometria']['oclusores_2d'][14]
        else:
            assert a['estado'][14]=='ausente' and a['t'][14]==[0,0,0]
