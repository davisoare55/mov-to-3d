import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "mov_to_3d_engine"))
from areas_handstable import stabilize


def frame(offset=0, size=1, mode="articulada"):
    return dict(mhr=mode, vertices=[[offset-size, 0, 2], [offset+size, 0, 2]])


def run(seq, **kwargs):
    area = dict(nome="hand", malha_parcial=seq, pontos=[[1, 2]])
    stabilize(dict(areas={"Hand_1": area}, **kwargs))
    assert area["pontos"] == [[1, 2]]


def test_silhouette_and_spike():
    seq = [frame(), frame(3, .2, "silhueta"), frame()]
    run(seq)
    assert np.allclose(seq[1]["vertices"], frame(.6)["vertices"])
    assert seq[1]["mhr"] == "silhueta"


def test_boundaries():
    for kwargs in [dict(cortes=[2]), dict(mundo=dict(tomada=[0, 0, 1]))]:
        seq = [frame(), frame(4), frame()]
        run(seq, **kwargs)
        assert seq[1] == frame(4)
    for gap in [None, {}, dict(mhr="articulada", vertices=[[1]])]:
        seq = [frame(), frame(4), gap, frame()]
        run(seq)
        assert seq == [frame(), frame(4), gap, frame()]


def test_contact_and_motion():
    seq = [frame(i) for i in range(5)]
    run(seq)
    assert seq == [frame(i) for i in range(5)]
    seq[2] = dict(frame(8), contato_estimado=1)
    run(seq)
    assert seq[2]["vertices"] == frame(8)["vertices"]
