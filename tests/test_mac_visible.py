"""Conservação da leitura após salvar, reabrir e refazer os Gaussianos."""
from pathlib import Path
import base64
import copy
import json
import zlib
import numpy as np
import pytest
import areas_visible as V
import areas_layers as L


def example(tmp_path):
    n,h,w=6,216,384
    target=np.zeros((n,h,w),np.uint8)
    target[:,65:145,28:143]=1
    # Duas ilhas e um furo. O rival sobrepõe 5 px com a leitura.
    target[:,84:112,152:163]=1
    occ=np.zeros_like(target)
    occ[:,:148,138:199]=1
    occ[:,84:112,152:163]=0
    target[2]=0
    occ[5]=0
    doc=dict(areas={},tamanho=[w,h],quadros=n,opcoes=dict(recuperacao="auto",automatico=True))
    for name,seq in [('casco',target),('frente',occ)]:
        data=np.packbits(seq.reshape(n,-1),1)
        r=dict(arquivo='m-'+name+'.npz',parte='a',lados=[w,h])
        np.savez_compressed(tmp_path/r['arquivo'],a=data)
        doc['areas'][name]=dict(nome=name,tipo='objeto',estado=['medida']*n,recorte=r,
            geometria=dict(vertices=[[1,2,3]],metodo='casco'),pontos2d=[[.2,.3]]*n)
    return doc,target,occ


def test_roundtrip_visible_without_cache(tmp_path):
    d,t,r=example(tmp_path)
    control=copy.deepcopy(d)
    ids,ref=L.build(d,tmp_path,tuple(d['tamanho']))
    note=V.preserve(d,tmp_path)
    assert note['incorporadas']==2 and note['quadros_oclusao']['casco']==4
    offline=json.loads(json.dumps(d,allow_nan=False))
    out,names=L.build(offline,None,tuple(d['tamanho']))
    assert ref==names and np.array_equal(out,ids)
    p=d['areas']['casco']['geometria']['oclusores_2d']
    assert p[2] is None and p[5] is None
    for frame,paths in enumerate(p):
        if paths is None: continue
        ink=L.clip_map(paths,tuple(d['tamanho']))
        assert ink.any() and not (ink & t[frame]).any()
        assert (ink & r[frame]).mean()>.001
    # Repetir não precisa da mídia nem altera um resultado já salvo.
    V.preserve(offline,tmp_path/'ausente')
    assert offline==d
    for a in offline['areas'].values():
        a.pop('mascara_incorporada')
        a['geometria'].pop('oclusores_2d',None)
    assert offline==control


@pytest.mark.parametrize('opt',[dict(recuperacao='off'),dict(automatico=False),dict(apoios=False)])
def test_option_preserves_previous_result(tmp_path,opt):
    d,_,_=example(tmp_path);d['opcoes'].update(opt)
    previous=copy.deepcopy(d)
    assert V.preserve(d,tmp_path)=={} and d==previous


@pytest.mark.parametrize('key',['recorte_q6','base_visivel','oclusores_2d'])
def test_no_override_other_refinement(tmp_path,key):
    d,_,_=example(tmp_path)
    g=d['areas']['casco']['geometria']
    g[key]=[[] for _ in range(6)]
    initial=copy.deepcopy(g)
    V.preserve(d,tmp_path)
    assert g==initial


@pytest.mark.parametrize("state",['ausente','fora','perdida','estimada','prevista'])
def test_estimate_never_hides_real_reading(tmp_path,state):
    d,_,_=example(tmp_path);d['areas']['frente']['estado']=[state]*6
    V.preserve(d,tmp_path)
    assert 'oclusores_2d' not in d['areas']['casco']['geometria']


def test_absolute_and_relative_frames(tmp_path):
    d,_,_=example(tmp_path)
    a=d['areas']['casco']
    a.update(inicio=1,estado=['medida','ausente','medida','medida'])
    a['geometria']['sem_suporte']=[3]
    V.preserve(d,tmp_path)
    assert [i for i,v in enumerate(a['geometria']['oclusores_2d']) if v]==[1,4]


@pytest.mark.parametrize('field,value',[
    ('dados','!!!'),('dados',''),('dados',42),('sha256','0'*64),('origem',[]),
    ('formato','outro'),('dados',base64.b64encode(zlib.compress(b'q'*1000000)).decode()),
])
def test_reject_invalid_and_restore_local(tmp_path,field,value):
    d,_,_=example(tmp_path)
    V.preserve(d,tmp_path)
    a=d['areas']['casco']
    ref=L.packed(a,None,6)
    a['mascara_incorporada'][field]=value
    assert L.packed(a,None,6) is None
    np.testing.assert_array_equal(L.packed(a,tmp_path,6)[0],ref[0])


def test_missing_and_corrupt_cannot_replace_good(tmp_path):
    d,_,_=example(tmp_path)
    a=d['areas']['casco']
    assert L.encode(np.ones((7,44),'u1'),a['recorte'],budget=1) is None
    assert L.encode(np.ones((7,44),'f4'),a['recorte']) is None
    assert V.preserve(d,tmp_path/'other')['incorporadas']==0
    V.preserve(d,tmp_path)
    prev=L.packed(a,None,6)
    np.savez(tmp_path/a['recorte']['arquivo'],a=np.zeros_like(prev[0]))
    np.testing.assert_array_equal(L.packed(a,tmp_path,6)[0],prev[0])
    assert L.packed(a,None,5) is None
    a['recorte']['arquivo']='outra.npz'
    assert L.packed(a,None,6) is None


def test_manual_and_distant_readings(tmp_path):
    d,t,r=example(tmp_path)
    a=d['areas']['casco']; a['manual']=True
    before=copy.deepcopy(a)
    V.preserve(d,tmp_path)
    assert a==before
    assert V.block(t[0].astype(bool),np.roll(r[0],130,axis=1).astype(bool)) is None
    assert V.block(t[2].astype(bool),r[0].astype(bool)) is None


@pytest.mark.parametrize("error",[TimeoutError,InterruptedError,PermissionError])
def test_no_partial_write_on_failure(tmp_path,monkeypatch,error):
    d,_,_=example(tmp_path)
    old=copy.deepcopy(d)
    def broken(*args):raise error()
    with monkeypatch.context() as mp:
        mp.setattr(V,'block',broken)
        with pytest.raises(error):V.preserve(d,tmp_path)
    assert d==old
    assert V.preserve(d,tmp_path)['incorporadas']==2


def test_mac_display_respects_free_view_and_inspection():
    s=(Path(__file__).resolve().parents[1]/'app/Studio.swift').read_text()
    assert 'let oclusores_2d:[[M]?]?' in s
    part=s[s.index('if !orbit && s.selected.isEmpty && guide.recorte_q6 == nil,'):]
    assert 'guide.oclusores_2d,rows.indices.contains(f)' in part
    assert 'panelContext.clip(to:occluded,style:FillStyle(eoFill:true),options:.inverse)' in part
