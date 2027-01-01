from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "mov_to_3d_engine"))
from areas_solve import anatomy_gaps, anatomy_state
from areas_target import follow_head


@pytest.mark.parametrize(("case", "expected"), [
    ("constant_velocity", "estimada"),
    ("cut", "corte"),
    ("fast_ambiguous_reentry", "ambigua"),
    ("different_shape_at_same_center", "ambigua"),
    ("missing_neighbor", "sem_evidencia"),
    ("long", "sem_evidencia"),
])
def test_bound_prediction_only_with_compatible_evidence(case, expected):
    known = np.ones(14, bool)
    sample = np.array([[-10, -10], [10, -10], [-10, 10], [10, 10]])
    points = sample[None, :, :] + np.arange(14)[:, None, None] * [[[1., .4]]]
    a, b = 6, 8
    cuts = [8] if case == "cut" else []
    if case == "fast_ambiguous_reentry":
        points[b:] += [60, 0]
    if case == "different_shape_at_same_center":
        points[b:] += [[0, 11], [0, 11], [0, -11], [0, -11]]
    if case == "missing_neighbor":
        points[b+1] = np.nan
    if case == "long":
        b += 2
    known[a:b] = False
    points[a:b] = np.nan

    allowed, stops, events = anatomy_gaps(points, known, cuts)

    assert events == [{"perda": a, "retorno": b, "estado": expected}]
    assert allowed[known].all()
    assert allowed[a:b].tolist() == [expected == "estimada"] * (b - a)
    assert set(stops) == (set() if expected == "estimada" else {a, b})
    result = anatomy_state(["medida"] * len(known), known, allowed)
    assert result[a:b] == ["estimada" if expected == "estimada" else "ausente"] * (b - a)
    assert result[a-1] == result[b] == "medida"


def test_open_ends_do_not_gain_landmark_evidence():
    known = np.array([False, True, True, True, False])
    supported, stops, events = anatomy_gaps(np.ones((5, 4, 2)), known, ())
    np.testing.assert_array_equal(known, supported)
    assert not stops and not events


def test_face_projection_from_head_is_an_estimate_only_when_head_is_supported():
    states = ["detectada", "ausente", "ausente", "ausente"]
    face_data = lambda: dict(estado=states.copy(), R=np.zeros((4,3,3)), t=np.zeros((4,3)), erro_px=[None]*4)
    head = dict(estado=["medida"]*4, R=np.tile(np.eye(3),(4,1,1)), t=np.ones((4,3)), erro_px=[1.]*4,
                caixas=[[1,0,0,1,1], [2,0,0,1,1]], origem_rotacao=["pontos","pontos","ligacao","pontos"])
    face = face_data()
    follow_head(face, [head], recovery="auto")
    assert face["estado"] == ["detectada", "estimada", "ausente", "ausente"]
    assert face["apoio_cabeca"] == [1]
    np.testing.assert_array_equal(face["t"][1], np.ones(3))
    assert not face["t"][[0,2,3]].any()
    off = face_data()
    follow_head(off, [head], recovery="off")
    assert off["estado"] == ["detectada"]*4


def test_segmented_head_without_mask_is_absent_even_between_valid_poses(monkeypatch):
    import areas_target as target
    from areas_solve import Lens

    n = 9
    masks = np.ones((n, 16, 16), bool)
    masks[4] = False
    tem = masks.any((1, 2))
    measured = target.shape_of(masks, 1.)
    row = dict(nome="head", tem=tem, medidas=measured, trilhas=np.empty((0,n,2)),
               plantio=np.empty(0,int), conferencia=[], recorte={})

    monkeypatch.setattr(target, "solve_head", lambda *args: {"estado": ["medida"]*n, "origem_rotacao": ["rosto"]*n})
    lens = Lens((16,16))
    assert target.solve_target(row, lens, None, [object()], recovery="off")["estado"][4] == "estimada"
    on = target.solve_target(row, lens, None, [object()], recovery="auto")
    assert on["estado"][3:6] == ["medida", "ausente", "medida"]


def test_dense_prepare_excludes_anatomical_targets(monkeypatch):
    import areas_again
    import areas_hand
    import areas_link
    import areas_round
    import areas_sensor
    import areas_target as target

    n = 10
    frames = [np.zeros((48, 64, 3), np.uint8) for _ in range(n)]
    m = np.zeros((n, 48, 64), bool)
    m[:, 8:39, 8:53] = True
    m[4:6] = False
    names = ["head", "face", "hand", "person", "box"]
    rows = [dict(nome=name, m=m.copy(), tem=m.any((1,2)), conferencia=[]) for name in names]
    monkeypatch.setattr(areas_sensor, "load_frames", lambda *args: (frames, 1., None, None))
    monkeypatch.setattr(target, "track", lambda *args, **kwargs: (rows, []))
    monkeypatch.setattr(areas_hand, "once", lambda *args: {})
    monkeypatch.setattr(areas_round, "sharp", lambda *args: [])
    monkeypatch.setattr(areas_link, "relink", lambda *args: None)
    def reconnect(grays, mask, tracks, scale, cuts, *, mode, rivals):
        return tracks, {"eventos": [], "lacunas": 0, "ligadas": 0, "modo": mode}
    monkeypatch.setattr(areas_again, "reconnect", reconnect)
    result, *_ = target.prepare("cached", 0, n, [], None, recovery="dense")
    assert [row["nome"] for row in result if "recuperacao" in row] == ["box"]


def test_hand_measurements_need_texture_and_valid_pose():
    from areas_solve import hand_evidence_state
    result = hand_evidence_state(["medida", "medida", "medida", "textura"], [True, True, True, False],
                                 [True, True, True, True], [True, True, False, False], [5, 2, 5, 5])
    assert result == ["medida", "detectada", "detectada", "estimada"]


def test_mhr_exports_interpolated_indices_separate_from_model_readings(tmp_path, monkeypatch):
    import areas_align
    import areas_body
    import areas_mesh
    import areas_polish
    import areas_unite

    joints = np.array([[1,1],[1,10],[10,1],[10,10],[5,5]])
    visible = np.ones((5,5), bool)
    visible[2] = False
    states = ["medida","medida","estimada","medida","medida"]
    body = dict(pontos2d=np.tile(joints,(5,1,1)), visivel=visible, estado=states)
    result = dict(areas=dict(Corpo=body), tamanho=(20,20), primeiro_quadro=0, polimento={},
                  mundo=dict(focal_px=[20]*5, tomada=[0]*5))

    def read_ground_truth(video, frame, rows, cache, **kwargs):
        assert [int(r[0]) for r in rows] == [0,1,3,4]
        shape = np.tile(np.array([[[0.,0,0],[0,2,0]]]),(4,1,1))
        pose = np.zeros((4,127,8))
        pose[:,:,6] = 1
        return dict(linhas=np.array(rows, float), pose=pose, malha=shape, juntas=shape, origin=shape[:, :1])

    monkeypatch.setattr(areas_mesh, "bodies", read_ground_truth)
    monkeypatch.setattr(areas_polish, "mesh", lambda z, shot: {})
    monkeypatch.setattr(areas_body, "polish", lambda z, *args, **kwargs: (z, {}))
    monkeypatch.setattr(areas_unite, "unite", lambda r, z, *args, **kwargs: z)
    monkeypatch.setattr(areas_align, "sole_reference", lambda *args: None)
    areas_mesh.capture_body(result, "fixture", tmp_path / "body.json", tmp_path)
    assert body["mhr"]["quadros_modelo"] == [0,1,3,4]
    assert body["mhr"]["quadros_interpolados"] == result["polimento"]["oclusoes"] == [2]
    assert body["mhr"]["estado"] == "estimada"


def test_foreground_hand_without_body():
    from areas import hand_only_pose
    vis = np.zeros((10,33),int)
    vis[:, :13] = 1
    p = np.zeros((10,33,2))
    p[:,12,0] = 100
    body = dict(visivel=vis,pontos2d=p,estado=["medida"]*10)
    hand = dict(tipo="mao",inicio=1,pontos2d=p[1:9,:21].copy(),estado=["detectada"]*8)
    areas = {"Mao_1":hand}
    assert hand_only_pose(body, areas)
    assert not hand_only_pose(body,{})
    hand["pontos2d"] += 400
    assert not hand_only_pose(body,areas)
    hand["pontos2d"] -= 400
    hand["estado"] = ["estimada"]*8
    assert not hand_only_pose(body,areas)
    hand["estado"] = ["medida"]*8
    vis[:,13:17] = 1
    vis[:,23:29] = 1
    assert not hand_only_pose(body,areas)


@pytest.mark.parametrize("part",["arm","hand","foot"])
def test_segmented_partial_perspective(part):
    from areas import partial_parts
    mask = np.zeros((100,60),bool)
    mask[20:90,10:40] = True
    mask[20:70,20:30] = False
    for f in (80,160):
        a = dict(centro=[[0,0,2]]*3,estado=["medida","ausente","estimada"])
        d = dict(areas={"part":a},tamanho=[120,200],focal_px=f)
        partial_parts(d,[("part",dict(nome=part,m=[mask]*3))])
        sheet,absent,predicted = a["malha_parcial"]
        assert absent is predicted is None
        p=np.array(sheet["vertices"])
        for zoom in (1.,1.5):
            xy=p[:,:2]*(f*zoom)/(p[:,2:]*zoom)+[60,100]
            x,y=(xy/2).astype(int).T
            assert mask[y,x].all()
        assert np.max(sheet["faces"]) < len(p)


def test_arm_uses_contact_without_duplicate_hand():
    from areas import partial_parts
    m=np.ones((60,30),bool)
    palm=m.copy()
    palm[20:]=False
    a={"arm":dict(centro=[[0,0,4]],estado=["medida"]),
       "hand":dict(centro=[[0,0,2]],estado=["medida"])}
    partial_parts(dict(areas=a,tamanho=[30,60],focal_px=60),
                  [(k,dict(nome=k,m=[v])) for k,v in [("arm",m),("hand",palm)]])
    v=np.asarray(a["arm"]["malha_parcial"][0]["vertices"])
    assert v[:,2].max()<=2 and np.min(v[:,1]/v[:,2]*60+30)>=20
    assert m.all()


def test_conflicting_limb_cannot_cross_a_cut():
    from areas_target import disambiguate_limbs
    def sample(k,i):
        return dict(nome=k,m=np.ones((8,4,4),bool),tem=np.ones(8,bool),conferencia=[(i,.9)])
    arm,foot=sample("arm",1),sample("foot",6)
    disambiguate_limbs([foot,arm],[3])
    assert foot["tem"].tolist()==[False]*3+[True]*5
    assert not foot["m"][:3].any() and arm["m"].all()


def test_limb_is_not_a_prop_or_camera_anchor():
    from areas_hand import held
    from areas_target import still
    parts=[dict(nome=x,m=np.ones((15,3,3),bool)) for x in ("arm","foot","hand")]
    assert np.isnan(held(parts[2],[(a,dict(movimento="rigido")) for a in parts])).all()
    camera=dict(R=np.tile(np.eye(3),(15,1,1)),t=np.zeros((15,3)),zoom=np.ones(15))
    assert still(parts,type("Lens",(),{"f":500}),camera).shape==(0,15,2)
