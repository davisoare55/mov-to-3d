import json
import numpy as np
import pytest

import areas
import areas_maps as maps
from areas_options import Options, focal_pixels, image_lens, labels


def test_named_with_automatic_and_custom_flexible_targets():
    names, manual, flexible = labels(["Celular", "cell phone", "Bola"], "auto", True, ("toalha",))
    assert names.count("cell phone") == 1 and {"can", "head", "person"} <= set(names)
    assert manual == {"ball", "cell phone", "towel"} and flexible == ("towel",)
    assert labels(["lata"])[0] == ["can"]
    assert "racket" in labels([], "sports")[0]
    assert "flag" in labels([], "organic")[0]
    with pytest.raises(ValueError):
        Options(deformable=False, flexible=("flag",))
    with pytest.raises(ValueError):
        Options(recovery="made-up")


def test_equivalent_focal_and_corrupt_predictions():
    assert focal_pixels([1080, 1920], mm=18) == focal_pixels([1920, 1080], mm=18) == 960
    assert focal_pixels([3840, 2160], px=1100) == 1100
    for kwargs in [dict(mm=1), dict(mm=np.inf), dict(px=np.nan), dict(px=50, mm=35)]:
        with pytest.raises(ValueError):
            focal_pixels([640, 360], **kwargs)
    K = np.array([np.diag([.75, 1., 1.])] * 5)
    K[0, 0, 0] = np.nan
    K[1, 1, 1] = 1e20
    assert image_lens({"depth_K": K}, (640, 480)) == 480
    K[2:, 0, 0] = 0
    assert image_lens({"depth_K": K}, (640, 480)) is None


class Depth:
    f = (0, 1)
    size = np.array([320, 240])
    def raw(self, i, uv):
        return 4 + .4 * np.cos((uv[:, 0] + 8 * i) / 30) + .3 * np.sin((uv[:, 1] - 10 * i) / 20)


def solved(offset, scale, seed=41):
    depth = Depth()
    rng = np.random.default_rng(seed)
    uv = rng.uniform([0, 0], depth.size, (350, 2))
    pts = np.column_stack(((uv - depth.size / 2) / 260, np.ones(len(uv)))) * depth.raw(0, uv)[:, None]
    scene = dict(pontos=pts * scale + offset, tomada_por_ponto=np.zeros(len(uv), int))
    camera = dict(estado=["medida", "medida"])
    data = dict(place_frames=[0, 1], place_gray=rng.integers(0, 256, (2, 240, 320), dtype=np.uint8),
                place_mask=np.full((2, 240, 320), 255, np.uint8))
    world = dict(tomada=[0, 0], origem_camera=np.tile(offset, (2, 1)), rotacao_camera=np.tile(np.eye(3), (2, 1, 1)),
                 focal_px=[260., 260.])
    result = dict(areas=dict(Camera=camera, Cenario=scene), mundo=world, avisos=[], formato="mov-to-3d-areas/1")
    return result, data, depth


def test_auto_maps_real_orb_references_and_static_mask(tmp_path):
    a, ad, da = solved([1., -.2, 0.], 1.3)
    b, bd, db = solved([0., 0., 0.], 1.)
    # The second camera sees a small brightness change.
    bd["place_gray"] = np.minimum(bd["place_gray"].astype(int) + 4, 255).astype(np.uint8)
    assert not maps.landmarks(b, bd, db, [{"m": np.ones_like(bd["place_gray"], bool)}])
    va = maps.landmarks(a, ad, da, [])
    vb = maps.landmarks(b, bd, db, [])
    assert len(va) == len(vb) == 2
    maps.combine(a, va)
    path = tmp_path / "one.json"
    areas.save(a, path)
    before = b["areas"]["Cenario"]["pontos"].copy()
    maps.combine(b, vb, maps.reference(path))
    link, = b["mundo"]["mapas_unidos"]
    assert link["externa"] and link["validacao"] >= 24
    assert link["transformacao"]["escala"] == pytest.approx(1 / 1.3, abs=.02)
    assert np.all(link["depois"] < .1 * link["antes"])
    points = b["areas"]["Cenario"]["pontos"]
    np.testing.assert_equal(points[:len(before)], before)
    assert len(points) == len(b["areas"]["Cenario"]["tomada_por_ponto"]) == len(before) + link["pontos"]
    assert not b["avisos"]


def test_cross_cut_and_separate_maps_when_unconfirmed(tmp_path):
    a, ad, da = solved([0., 1., -1.], 2.)
    b, bd, db = solved([0., 0., 0.], 1.)
    va, vb = maps.landmarks(a, ad, da, []), maps.landmarks(b, bd, db, [])
    assert not maps._register(va[:1], vb)
    assert not maps._register(va, [vb[0], dict(vb[1], digest=vb[0]["digest"])])
    changed = [vb[0], dict(vb[1], xyz=vb[1]["xyz"] * 3)]
    maps.combine(b, changed, va)
    assert b["avisos"] and "mapas_unidos" not in b["mundo"]
    assert len(b["areas"]["Cenario"]["pontos"]) == 350
    second = [dict(v, s=1, f=v["f"] + 3) for v in vb]
    maps.combine(b, [*va, *second])
    link, = b["mundo"]["mapas_unidos"]
    assert not link["externa"] and (link["origem"], link["destino"]) == (0, 1)
    for bad in [{}, {"mundo": {"referencias_3d": []}}, {"formato": "mov-to-3d-areas/1",
                "mundo": {"referencias_3d": [dict(maps.pack(va)[0], orb="broken"), maps.pack(va)[1]]}}]:
        path = tmp_path / "bad.json"
        path.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            maps.reference(path)



def test_recovered_screen_evidence_validates_rows_before_reuse(tmp_path):
    from areas_evidence import recover_part, persist
    p = tmp_path / "signals.npz"
    row = dict(trilhas=np.zeros((2, 5, 2), np.float32), plantio=np.array([0, 1]), medidas=np.zeros((5, 7)))
    sample = [1, .2, 100, .1, 40]
    for lines in ([], [sample]):
        persist(p, dict(row, linhas_tela=lines), print)
        assert recover_part(p, 5, None)["linhas_tela"] == lines
    for lines in ([sample[1:]], [sample, sample], [[-1, *sample[1:]]], [[5, *sample[1:]]],
                  [[1.5, *sample[1:]]], [[1, .2, np.nan, .1, 40]]):
        persist(p, dict(row, linhas_tela=lines), print)
        assert recover_part(p, 5, None) is None
