import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "src/mov_to_3d_engine"))
from areas_unite import unite

N, F = 20, 1000.


def scene():
    """Pessoa de 1,8 m a 6 m na malha; cada camada nasce em outra distância, sempre no mesmo raio."""
    rng = np.random.default_rng(3)
    skin = np.column_stack((rng.uniform(-.3, .3, 4000), rng.uniform(-.9, .9, 4000), rng.uniform(5.85, 6.15, 4000)))
    joints = np.array([[-.2, -.6, 6], [.2, -.6, 6], [-.15, 0, 6], [.15, 0, 6], [.25, .1, 6]], float)
    C = np.column_stack((np.linspace(0, 1, N), np.zeros((N, 2))))
    world = lambda P, k: C[:, None] + np.repeat(np.atleast_2d(P)[None], N, 0) * np.reshape(k, (-1, 1, 1))
    body = np.repeat(joints[:1], 33, 0)
    body[[11, 12, 23, 24]] = joints[:4]
    area = lambda tipo, **w: dict(tipo=tipo, estado=["medida"] * N, mundo=w)
    wobble = 1.5 + .1 * np.sin(np.arange(N))
    areas = {"Corpo": area("corpo", pontos3d=world(body, 1.3)), "Mao_1": area("mao", pontos3d=world(joints[4:] + rng.normal(0, .02, (21, 3)), wobble)),
             "Cell_phone_1": area("objeto", centro=world([.34, .1, 6], 1.1)[:, 0], base=np.repeat(np.eye(3)[None], N, 0)),
             "Can_1": area("objeto", centro=world([2.5, .5, 6], .7)[:, 0])}
    result = dict(areas=areas, tamanho=[1080, 1920], quadros=N, mundo=dict(origem_camera=C, rotacao_camera=np.repeat(np.eye(3)[None], N, 0),
                  focal_px=np.full(N, F), tomada=np.zeros(N, int)))
    rep = lambda a: np.repeat(np.asarray(a, np.float32)[None], N, 0)
    z = dict(linhas=np.column_stack((np.arange(N), np.zeros((N, 5)))).astype(np.float32), malha=rep(skin), juntas=rep(joints),
             origin=rep([[0, 0, 6]]), pose=np.ones((N, 3, 8), np.float32))
    return result, z


def pixels(result):
    C = result["mundo"]["origem_camera"]
    out = []
    for a in result["areas"].values():
        q = (a["mundo"].get("pontos3d") if "pontos3d" in a["mundo"] else a["mundo"]["centro"][:, None]) - C[:, None]
        out.append(q[..., :2] / q[..., 2:] * F)
    return out


def test_layers_share_one_distance():
    d, z = scene()
    before, can = pixels(d), d["areas"]["Can_1"]["mundo"]["centro"].copy()
    new = unite(d, z)
    assert np.allclose(new["escala"], 1.3, atol=.01) and new["malha"].dtype == np.float32
    assert np.allclose(new["pose"][:, :, 7], 1.3, atol=.01) and np.allclose(new["pose"][:, :, 3:7], 1)
    assert all(np.allclose(a, b, atol=1e-6) for a, b in zip(before, pixels(d)))         # a imagem não muda
    for name in ("Mao_1", "Cell_phone_1"):
        w = d["areas"][name]["mundo"]
        far = np.median(w["pontos3d"][:, :, 2], 1) if "pontos3d" in w else w["centro"][:, 2]
        assert np.abs(far / (1.3 * 6) - 1).max() < .04 and np.ptp(far) < .02
    assert np.array_equal(can, d["areas"]["Can_1"]["mundo"]["centro"]) and "fator_apoio" not in d["areas"]["Can_1"]
    assert np.allclose(z["malha"][0, :, 2].mean(), 6, atol=.02)                         # a malha de entrada fica intacta


def test_without_enough_body_nothing_moves():
    d, z = scene()
    d["areas"]["Corpo"]["estado"] = ["ausente"] * N
    assert unite(d, z) is z and "fator_apoio" not in d["areas"]["Mao_1"]


def test_walking_away_preserves_motion_and_does_not_cross_cuts():
    d, z = scene()
    d["mundo"]["tomada"][10:] = 1
    depth = np.r_[np.linspace(6, 9, 10), np.linspace(4, 5, 10)]
    for key in ("malha", "juntas"):
        z[key][:, :, 2] += depth[:, None] - 6
    for name, a in d["areas"].items():
        if name == "Corpo":
            a["mundo"]["pontos3d"][:, :, 2] = depth[:, None] * 1.3
    before = pixels(d)
    unite(d, z)
    track = d["areas"]["Corpo"]["mundo"]["pontos3d"][:, 11, 2]
    assert track[9] - track[0] > 3 and track[9] - track[10] > 5
    assert all(np.allclose(a, b) for a, b in zip(before, pixels(d)))


def test_estimated_hands_and_interpolated_bodies_never_calibrate_observations():
    reference, mesh = scene()
    result, altered = scene()
    missing = np.arange(4,16)
    for d in (reference, result):
        d["polimento"] = {"oclusoes": missing.tolist()}
        for key in ("Corpo", "Mao_1"):
            for frame in missing:
                d["areas"][key]["estado"][frame] = "estimada"
    for key in ("Corpo", "Mao_1"):
        p = result["areas"][key]["mundo"]["pontos3d"]
        c = result["mundo"]["origem_camera"][:,None]
        p[missing] = (p[missing]-c[missing])*5+c[missing]
    altered["malha"][missing]*=3
    altered["juntas"][missing]*=3
    expected = unite(reference, mesh)
    actual = unite(result, altered)
    np.testing.assert_allclose(actual["escala"],expected["escala"])
    # The phone has insufficient verified hand support and must stay independent.
    for d in (reference,result):
        assert "fator_apoio" not in d["areas"]["Cell_phone_1"]
    for key in ("Corpo", "Mao_1"):
        np.testing.assert_allclose(result["areas"][key]["fator_apoio"],reference["areas"][key]["fator_apoio"])


def test_loose_limb_already_in_the_body_leaves_only_when_it_repeats_it():
    from areas_unite import redundant
    n, p = 10, np.full((10, 33, 2), 5.)
    p[:, 15], p[:, 27] = (100, 100), (200, 300)
    box = lambda x, y: [[f, x - 10, y - 10, x + 10, y + 10] for f in range(n)]
    limb = lambda x, y: dict(tipo="objeto", caixas=box(x, y))
    areas = dict(Corpo=dict(tipo="corpo", inicio=0, mhr={}, pontos2d=p), Hand_1=limb(100, 100), Hand_2=limb(400, 100),
                 Foot_1=limb(212, 300), Cup_1=limb(100, 100), Hand_3=dict(tipo="objeto", caixas=[*box(400, 100)[:7], *box(100, 100)[7:]]))
    assert redundant(areas) == []    # sem malha o corpo não substitui a mão
    areas["Corpo"]["mhr"] = {"x": 1}
    assert redundant(areas) == ["Hand_1", "Foot_1"]
    assert redundant(areas, {"Hand_1"}) == ["Foot_1"]    # pedida pelo nome, fica


def test_toes_read_as_a_hand_leave_the_track(tmp_path):
    import numpy as np
    from areas_unite import off_feet
    mask = np.zeros((160, 90), bool)
    mask[100:150, 40:85] = True
    np.savez(tmp_path / "pe.npz", m0=np.stack([np.packbits(mask)] * 2))
    toes, hand = [[600.0, 1500.0]] * 21, [[200.0, 400.0]] * 21
    def track(*frames):
        return dict(tipo="mao", inicio=0, estado=["medida"] * len(frames), pontos2d=[list(f) for f in frames],
                    pontos3d=[[[1.0, 1.0, 1.0]] * 21 for _ in frames])
    data = dict(tamanho=[1080, 1920], areas=dict(
        Foot_1=dict(tipo="objeto", nome="foot", recorte=dict(arquivo="pe.npz", parte="m0", lados=[90, 160])),
        Mao_1=track(hand, hand), Mao_2=track(toes, toes), Mao_3=track(hand, toes)))
    assert off_feet(data, tmp_path) == ["Mao_2"]
    assert data["areas"]["Mao_1"]["estado"] == ["medida", "medida"]
    assert data["areas"]["Mao_3"]["estado"] == ["medida", "ausente"]
    assert data["areas"]["Mao_3"]["pontos3d"][1] == [[0.0, 0.0, 0.0]] * 21
