from test_mac_rod_length import scene
import areas_grip as grip
import numpy as np

def test_rod_hold_and_release():
    d,a=scene();w=d["mundo"];w["focal_px"]=[800]*31
    a['fases_movimento']=['fixo']*6+['movel']*18+['fixo']*7
    a['ajuste_cenario']=[dict(tomada=0,fator=.5,aplicado=True)]
    a['estado'][16]='ausente'
    c=grip._path(a,w,800)
    assert c['rod'] and c['hold'][12]>.5 and c['hold'][16]==0
    assert not np.any(c['hold'][:6]) and not np.any(c['hold'][24:])
    assert np.allclose(c['O'],np.asarray(a['t'])*.5)
    assert np.isclose(c['half'],.25)
    for k,v in [('manual',True),('movimento','flexivel'),('travada',True),('fases_movimento',['fixo']*31)]:
        assert grip._path(dict(a,**{k:v}),w,800) is None

def test_rod_fallback(monkeypatch):
    d,a=scene()
    def fail(stage,*args,**kwargs):
        stage['areas']['hand']['estado']=['ausente']
        raise ValueError()
    d['areas']['hand']=dict(nome='hand',estado=['medida'])
    monkeypatch.setattr(grip,'refine_hands',fail)
    grip.finish_rods(d,[{}])
    assert d['areas']['hand']['estado']==['medida'] and d['avisos']
