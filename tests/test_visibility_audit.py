from copy import deepcopy
import json

import numpy as np
import pytest

from areas import save, summary
from areas_quality import GROUPS, audit, classes, held_out, residuals
from mov_to_3d.engine import FORMAT, summarize


def observations():
    return dict(tipo="objeto", inicio=3, estado=["medida", "detectada", "ausente", "textura", "medida",
                                               "marcada", "estimada", "ausente", "incerta", "medida", "medida"],
                erro_px=[1., 23., 1e5, 34, 5., 100., 1e6, 300, 450, 9., 90.],
                recuperacao={"eventos":[{"retorno":6,"estado":"aceita"}, {"retorno":7,"estado":"sem_acordo"}]},
                geometria={"metodo":"cilindro","fixos":[{"quadros_fora":[5]}],"quadros_interpolados":[8]},
                reentradas_anatomia=[dict(retorno=13, estado="ambigua")])


def test_estimates_are_not_measurements_or_new_matches(tmp_path):
    a = observations()
    original = deepcopy(a)
    q = audit(a)
    assert q["total"] == sum(q[k] for k in GROUPS) == 11
    assert [q[k] for k in GROUPS] == [3, 1, 1, 1, 3, 1, 1]
    assert q["previsoes"] == [5, 8, 9]
    assert q["retornos"] == [6]
    assert q["reaparecimentos"] == [13]
    assert q["fora_da_tela"] == 1 and q["estimativas_com_referencia"] == 0
    assert q["residuos"]["medidos"] == dict(amostras=3, mediana_px=5, p90_px=9)
    assert q["residuos"]["retomados"]["mediana_px"] == 34
    assert q["residuos"]["deteccoes"]["mediana_px"] == 23
    assert q["residuos"]["reobservados"]["mediana_px"] == 90
    assert "estimados" not in q["residuos"]
    assert original == a
    path = tmp_path / "audit.json"
    payload = save(dict(formato=FORMAT, areas=dict(Objeto=a), mundo={}, tamanho=[1280,720],
                        fps=30, primeiro_quadro=100, quadros=14, avisos=[]), path)
    assert json.loads(path.read_bytes())["areas"]["Objeto"]["validacao"] == q
    result = summarize(path)["areas"]["Objeto"]
    assert result["measured"] == 3 and result["estimated"] == 3
    assert result["return_frames"] == result["unverified_reappearances"] == 1
    assert result["median_error_px"] == 5 and result["return_median_px"] == 34
    assert "5.00 px (n=3)" in summary(payload)[0]
    assert not path.with_name(path.name+".tmp").exists()


def test_bad_values_and_no_evidence_are_unscored():
    assert residuals([False, np.nan, float("inf"), None, "7", -2.]) == dict(amostras=0, mediana_px=None, p90_px=None)
    a = dict(estado=["medida","medida","medida","detectada","ausente"], origem_rotacao=["ligacao","esqueleto","textura","ligacao","ligacao"],
             apoio_cabeca=[1], erro_px=[30.,20.,3.,10.,200.], geometria={"apoio_mao":[dict(quadro=4)]})
    q = audit(a)
    assert list(classes(a)) == ["estimados","estimados","medidos","deteccoes","estimados"]
    assert q["residuos"]["medidos"]["mediana_px"] == 3
    assert q["apoio_mao"] == 1


def test_image_recovery_cannot_certify_a_3d_pose():
    q = audit(dict(tipo="superficie", estado=["medida","ausente","ausente"], estado_2d=["marcada","ausente","recuperada"],
                   recuperacao={"eventos":[dict(estado="aceita",retorno=2)]}))
    assert q["observacoes_2d"]["retomados"] == 1 and q["observacoes_2d"]["medidos"] == 1
    assert q["retomados"] == 0 and q["ausentes"] == 2


def test_hidden_benchmark_requires_reference_and_counts_abstentions():
    q = held_out([[700,700],[0,0],None,[9,9]], [[0,0],[3,4],[0,0],None], [1,2,1])
    assert q == dict(ocultados=2,sem_previsao=1,amostras=1,mediana_px=5.,p90_px=5.)
    for ref in (None, [np.nan,2.], [1.]):
        with pytest.raises(ValueError):
            held_out([[0,0]], [ref], [0])
    with pytest.raises(ValueError):
        held_out([[0,0]], [[0,0]], [-1])


def test_4d_comparison_uses_image_measurements_only():
    from areas_polish import audit as check
    data = dict(focal_px=1, mundo=dict(tomada=[0]*4, rotacao_camera=[np.eye(3)]*4,
                focal_px=[1]*4, origem_camera=[[0,0,0]]*4), areas=dict(A=dict(
                estado=["medida","estimada","detectada","recuperada"],centro=[[0,0,1]]+[[8,0,1]]*3)))
    brief=dict(born=np.arange(4),life=np.zeros(4),opacity=np.ones(4),label=np.ones(4),
               xyz=np.array([[0.,0.,1.]]*4),v=np.zeros((4,3)))
    assert check(data,dict(brief=brief),0,4)==dict(quadros=1,distancia_mediana=0.,divergencias=0)
    assert check(data,dict(brief=brief),1,4)==dict(quadros=0)
