"""A geração 4D precisa voltar a encontrar a malha mesmo depois de reabrir no Mac."""
import sys
from pathlib import Path
import hashlib
import json
import numpy as np
import pytest
import areas_splats
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
import mac_project


def take(folder):
    video=folder/'original.mov'
    video.write_bytes(b'video')
    source=folder/'Tracking-abc.json'
    mesh=source.with_suffix('.mhr.npz')
    vertices=np.arange(36,dtype='f').reshape(4,3,3)
    np.savez(mesh,linhas=np.arange(4).reshape(-1,1),malha=vertices,faces=[[0,1,2]])
    ref={'arquivo':mesh.name,'sha256':hashlib.sha256(mesh.read_bytes()).hexdigest(),'quadros':4}
    data={'formato':'mov-to-3d-areas/1','quadros':4,'areas':{'Corpo':{'mhr':ref}}}
    source.write_text(json.dumps(data))
    archive=folder/'projeto.mov3d'
    mac_project.save(archive,dict(document=dict(session=dict(video=str(video))),files={'result.json':str(source)}))
    out=folder/'leitura'
    mac_project.read(archive,out)
    decoded=out/'result.json'
    return source,decoded,json.loads(decoded.read_text())


def test_reopen_mesh_matches_before_save(tmp_path):
    file,saved,d=take(tmp_path)
    first=areas_splats.linked_mesh(file,d)
    second=areas_splats.linked_mesh(saved,d)
    assert len(first)==len(second)==4
    for t,(v,f) in first.items():
        np.testing.assert_array_equal(second[t][0],v)
        np.testing.assert_array_equal(second[t][1],f)


@pytest.mark.parametrize('mode',['missing','wrong_owner','other_document','bad_digest','symlink','not_member','wrong_type','bad_json','path','extra_extension','truncated','duplicate','out_of_range'])
def test_reopen_only_exact_owned_mesh(tmp_path,mode):
    src,p,d=take(tmp_path)
    meta=d['areas']['Corpo']['mhr']
    m=p.with_name(meta['arquivo'])
    manifest=p.with_name('project.json')
    doc=json.loads(manifest.read_text())
    if mode=='missing':manifest.rename(p.with_name('unlisted'))
    if mode=='wrong_owner':doc['session']['result']=None
    if mode=='other_document':p=p.with_name('copied.json')
    if mode=='bad_digest':meta['sha256']='a'*64
    if mode=='symlink':
        before=m.rename(m.with_suffix('.held'))
        m.symlink_to(before)
    if mode=='not_member':doc['members']=['result.json']
    if mode=='wrong_type':doc['system']='other'
    if mode=='path':meta['arquivo']='../'+m.name
    if mode=='extra_extension':meta['arquivo']=m.name+'.dat'
    if mode=='truncated':m.write_bytes(m.read_bytes()[:8])
    if mode in ('duplicate','out_of_range'):
        np.savez(m,linhas=[[0],[3],[2],[3 if mode=='duplicate' else 4]],malha=np.ones((4,3,3)),faces=[[0,1,2]])
        meta['sha256']=hashlib.sha256(m.read_bytes()).hexdigest()
    if mode!='missing':manifest.write_text('{' if mode=='bad_json' else json.dumps(doc))
    assert not areas_splats.linked_mesh(p,d)
