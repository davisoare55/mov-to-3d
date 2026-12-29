"""Map references fail closed before they can change the destination scene."""
import copy
import json

import numpy as np
import pytest

from areas_maps import combine, pack, reference
from areas_options import image_lens


def fixture():
    rng = np.random.default_rng(491)
    xyz = rng.normal(size=(2, 40, 3)) + np.array([[0, 0, 5], [2, 4, 6]])[:, None]
    binary = rng.integers(0, 256, (2, 40, 32), dtype=np.uint8)
    xy = rng.uniform(.02, .98, (2, 40, 2))
    return [dict(f=f, s=0, digest=f"{f:024x}", xyz=x, d=d, xy=p)
            for f, (x, d, p) in enumerate(zip(xyz, binary, xy))]


def scene():
    return {"formato": "mov-to-3d-areas/1", "quadros": 2, "mundo": {"tomada": [0, 0]}, "avisos": [],
            "areas": {"Cenario": {"pontos": [[4, 5, 6]], "tomada_por_ponto": [0]},
                      "Camera": {"estado": ["medida", "medida"], "t": [[0., 0., 0.], [1., 1., 1.]]},
                      "Objeto": {"estado": ["medida", "medida"]}}}


def save(tmp_path, views):
    out = scene()
    out["mundo"]["referencias_3d"] = pack(views)
    p = tmp_path / "map.json"
    p.write_text(json.dumps(out))
    return p


@pytest.mark.parametrize("broken", [
    {"quadro": 2}, {"quadro": 0}, {"tomada": 1}, {"imagem": "x" * 24}, {"orb": "$" * 48},
    {"pontos": [[True, .2, 1., 2., 3.]] * 40}, {"pontos": [[".5", .1, 1., 2., 3.]] * 40},
    {"pontos": [[np.nan] * 5] * 40}, {"pontos": [[9., 0., 0., 0., 0.]] * 40},
])
def test_malformed_reference_rejected(tmp_path, broken):
    p = save(tmp_path, fixture())
    data = json.loads(p.read_text())
    data["mundo"]["referencias_3d"][1].update(broken)
    p.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Referência sem duas vistas"):
        reference(p)


def test_reference_shot_timeline_needs_matching_length(tmp_path):
    p = save(tmp_path, fixture())
    data = json.loads(p.read_text())
    data["mundo"]["tomada"] += [0]
    p.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Referência sem duas vistas"):
        reference(p)


def test_two_disjoint_views_join_and_preserve_every_original_element(tmp_path):
    current = fixture()
    external = [dict(v, xyz=v["xyz"] * 1.5 + [2., 1., 3.]) for v in current]
    target = scene()
    original = copy.deepcopy(target)
    combine(target, current, reference(save(tmp_path, external)))
    link, = target["mundo"]["mapas_unidos"]
    assert link["validacao"] >= 24 and link["pontos"] >= 48
    assert link["transformacao"]["escala"] == pytest.approx(2 / 3)
    np.testing.assert_array_equal(target["areas"]["Cenario"]["pontos"][:1], original["areas"]["Cenario"]["pontos"])
    assert target["areas"]["Camera"] == original["areas"]["Camera"]
    assert target["areas"]["Objeto"] == original["areas"]["Objeto"]


@pytest.mark.parametrize("broken", ["scene", "geometry", "one_view", "reflection"])
def test_unconfirmed_map_never_appends_even_if_fit_pair_looks_valid(tmp_path, broken):
    current = fixture()
    external = [dict(v, xyz=v["xyz"] * 1.5 + [2., 1., 3.]) for v in current]
    if broken == "scene":
        rng = np.random.default_rng(27)
        external = [dict(v, d=rng.integers(0, 256, v["d"].shape, dtype=np.uint8)) for v in external]
    elif broken == "geometry":
        external[1] = dict(external[1], xyz=external[1]["xyz"] * 4)
    elif broken == "reflection":
        external = [dict(v, xyz=v["xyz"] * [-1., 1., 1.]) for v in external]
    target = scene()
    original = copy.deepcopy(target)
    bank = reference(save(tmp_path, external))
    combine(target, current[:1] if broken == "one_view" else current, bank)
    assert target["areas"] == original["areas"] and "mapas_unidos" not in target["mundo"]
    assert target["avisos"]


@pytest.mark.parametrize("payload", [{}, {"depth_K": "not numeric"}, {"depth_K": [[0], [1, 2]]}, {"depth_K": [[10 ** 1000]]}])
def test_corrupt_lens_prediction_is_ignored(payload):
    assert image_lens(payload, [640, 480]) is None



def test_short_shots_have_disjoint_views_with_bounded_additional_depth():
    from areas_sensor import depth_frames, key_frames
    from areas_maps import _view_order, VIEW_LIMIT
    cuts = [27, 38, 71, 126, 149, 175]
    current = depth_frames(206, cuts)
    assert set(key_frames(206, cuts, 8)).issubset(current)
    assert np.bincount(np.searchsorted(cuts, current, side="right")).min() >= 2
    assert depth_frames(200, []) == key_frames(200, [], 8)
    assert depth_frames(200, cuts, 32) == key_frames(200, cuts, 32)
    assert len(depth_frames(300, list(range(15, 300, 15)))) <= VIEW_LIMIT
    frames = np.arange(60)
    shots = np.repeat(np.arange(6), 10)
    order = _view_order(frames, shots, set(frames))
    assert set(order) == set(frames) and len(order) == len(frames)
    assert order[:12] == [k for j in range(6) for k in (j * 10, j * 10 + 9)]
    shots = np.repeat(np.arange(20), 3)
    order = _view_order(frames, shots, set(frames))[:VIEW_LIMIT]
    assert 0 in order and 59 in order and set(np.bincount(shots[order])) == {0, 2}


def test_reference_does_not_follow_links(tmp_path):
    original = save(tmp_path, fixture())
    link = tmp_path / "other.json"
    link.symlink_to(original)
    with pytest.raises(ValueError):
        reference(link)
