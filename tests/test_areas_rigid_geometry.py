from collections import Counter
import copy
import json

import cv2
import numpy as np

from areas_card import Edges, PHONES, path, visible_lines
from areas_place import bake_solids, fallback_solid, physical_rigid_pose, place
from areas_solve import Lens, rodrigues
from areas_target import organic_track, solve_target


def body(name, width, height):
    points, form = fallback_solid(name, width, height)
    return dict(tipo="objeto", nome=name, movimento="rigido", pontos=points.tolist(), forma_rigida=form)


def test_rigid_meshes_watertight_with_correct_outward_winding():
    can = body("can", .07, .12)
    phone = body("cell phone", .07, .145)
    generic = body("box", .2, .1)
    tool = dict(body("tool", .2, .1), forma_rigida=None, recorte={"arquivo": "/untrusted.json"},
                pontos=np.random.default_rng(12).normal(size=(90, 3)).tolist())
    pelvis = dict(generic, nome="left hand")
    areas = dict(can=can, phone=phone, box=generic, tool=tool, hand=pelvis)
    before = copy.deepcopy(areas)
    bake_solids(dict(areas=areas))
    assert "geometria" not in pelvis
    assert can["geometria"]["vertices"] == can["pontos"]
    assert tool["geometria"]["metodo"] == "envoltoria_3d_do_recorte"
    assert {k: {n: v for n, v in a.items() if n != "geometria"} for k, a in areas.items()} == before
    for a in (can, phone, generic, tool):
        g = a["geometria"]
        v = np.array(g["vertices"])
        assert g["estimada"] and np.isfinite(v).all()
        edges = Counter((i, j) for face in g["faces"] for i, j in zip(face, face[1:] + face[:1]))
        assert all(count == edges[j, i] == 1 for (i, j), count in edges.items())
        assert np.linalg.matrix_rank(v - v[0]) == 3
        for face in g["faces"]:
            p = v[face]
            assert np.cross(p, np.roll(p, -1, axis=0)).sum(0) @ (p.mean(0) - v.mean(0)) > 0
    json.dumps(areas, allow_nan=False)


def test_phone_partial_edge_improves_projection_across_zoom_and_retains_raw_pose():
    width, height = 160, 240
    scale, focal = .5, 200.
    center = np.array([width, height]) / 2
    zoom = np.array([1., 1.25, .9, .9, 1.])
    lens = Lens((width, height), focal)
    phone = body("cell phone", .355, .735)
    assert phone["nome"] in PHONES
    verts = np.asarray(phone["pontos"])
    rotation = rodrigues(np.tile([.03, -.08, .04], (len(zoom), 1)))
    rotation[:, 2] /= zoom[:, None]  # area JSON stores optical depth divided by zoom
    true_t = np.column_stack([-.435 / zoom, np.zeros(len(zoom)), 1. / zoom])
    base_t = true_t.copy()
    base_t[:, 0] -= .045 / zoom
    n = len(zoom)
    masks = np.zeros((n, int(height * scale), int(width * scale)), np.uint8)
    for i in (0, 1, 2, 4):
        px = lens.project(verts @ rotation[i].T + true_t[i])
        polygon = cv2.convexHull(np.rint((px + .5) * scale - .5).astype(np.int32))
        cv2.fillConvexPoly(masks[i], polygon, 1)
    lines = visible_lines(masks, scale, cuts=[2, 4])
    assert [f for f, _ in lines] == [0, 1, 2, 4]
    for _, evidence in lines:
        assert not any(nx < -.9 and abs(offset) < 5 for nx, _, offset, _ in evidence)
    phone.update(estado=["medida", "estimada", "medida", "ausente", "medida"], R=rotation.tolist(),
                 t=base_t.tolist(), _bordas_geometria=lines, fixo=[dict(tomada=2, estado="fixo", vertices=[])])
    data = dict(tamanho=[width, height], focal_px=focal, cortes=[2, 4], areas={"phone": phone},
                mundo=dict(tomada=[0, 0, 1, 1, 2], focal_px=(zoom * focal).tolist(), centro_px=center.tolist(),
                           origem_camera=np.zeros((n, 3)).tolist(), rotacao_camera=np.tile(np.eye(3), (n, 1, 1)).tolist()))
    bake_solids(data)
    g = phone["geometria"]
    assert g["metodo"] == "contorno_parcial" and g["quadros_ajustados"] == [0, 1, 2]
    evidence = np.array(g["erro_bordas_px"])
    assert (evidence[:, 1] < .55 * evidence[:, 0]).all()
    assert phone["t"] == base_t.tolist() and phone["R"] == rotation.tolist()
    assert phone["estado"][3] == "ausente" and "_bordas_geometria" not in phone
    assert g["t"][3:] == base_t[3:].tolist()
    assert g["R"][3:] == rotation[3:].tolist()
    placed = place(data)["areas"]["phone"]
    assert placed["t"] == g["t"]
    physical_r, physical_t = map(np.array, physical_rigid_pose(placed, zoom))
    physical = np.asarray(g["vertices"]) @ physical_r.transpose(0, 2, 1) + physical_t[:, None]
    local = np.asarray(g["vertices"]) @ np.asarray(g["R"]).transpose(0, 2, 1) + np.asarray(g["t"])[:, None]
    assert np.allclose(np.linalg.det(physical_r), 1)
    assert np.allclose(center + physical[:, :, :2] * (zoom * focal)[:, None, None] / physical[:, :, 2:], lens.project(local))
    json.dumps(data, allow_nan=False)


def test_partial_edges_exclude_hand_and_whole_frames():
    masks = np.zeros((3, 96, 80), np.uint8)
    masks[:, 14:78, :31] = 1
    masks[2] = np.roll(masks[2], 9, axis=1)  # complete
    hand = np.zeros((96, 80), np.uint8)
    hand[:, 27:35] = 1
    lines = dict(visible_lines(masks, 1., {0: hand}, cuts=[1]))
    assert not any(nx > .9 for nx, *_ in lines.get(0, []))
    assert any(nx > .9 for nx, *_ in lines[1])
    assert 2 not in lines


def test_card_pose_paths_and_hand_evidence_stop_at_cuts():
    n = 4
    rotations = np.tile(np.eye(3), (n, 2, 1, 1))
    translations = np.zeros((n, 2, 3))
    translations[:, 1, 0] = 1
    costs = np.array([[0., 1.], [0., 1.], [1., 0.], [1., 0.]])
    _, chosen = path(rotations, translations, costs, np.arange(n), np.tile(np.eye(3), (n, 1, 1)),
                     np.zeros((n, 3)), cuts=[2])
    assert chosen[:, 0].tolist() == [0., 0., 1., 1.]
    masks = np.zeros((2, 100, 80), np.uint8)
    masks[:, 15:80, 15:55] = 1
    hand = np.zeros_like(masks[0])
    hand[10:40, 10:61] = 1
    edges = Edges(masks, 1., None, Lens((80, 100)))
    before = edges.C.copy()
    edges.drop_hands({0: hand}, cuts=[1])
    assert not np.array_equal(edges.C[0], before[0])
    assert np.array_equal(edges.C[1], before[1])


def test_deformable_points_keep_real_pixels_and_mask_absence_in_separate_shots():
    lens = Lens((160, 240), 200.)
    lens.cuts = [4]
    pts = np.array([[[50. + np.sin(i / 3 + j), 72. + i * j] for i in range(8)] for j in range(5)])
    pts[1, 2] = np.nan
    tem = np.array([True, True, True, False, True, True, False, True])
    rel = np.full(pts.shape[:2], np.nan)
    rel[0, 1] = .7
    rel[3, 5] = 1.5
    distance = np.r_[np.full(4, .8), np.full(4, 1.25)]
    out = organic_track(dict(centro=np.zeros((8, 3))), lens, pts, rel, distance, tem, [0, 0, 0, 4, 4])
    visible = out["visivel"].astype(bool)
    assert out["movimento"] == "organico"
    assert out["estado"] == ["detectada"] * 3 + ["ausente"] + ["detectada"] * 2 + ["ausente", "detectada"]
    assert not visible[2, 1] and not visible[3].any()
    assert not visible[:4, 3:].any() and not visible[4:, :3].any()
    assert out["profundidade_lida"].sum() == 2
    assert np.allclose(lens.project(out["pontos_vivos"][visible]), pts.transpose(1, 0, 2)[visible])
    assert np.isfinite(out["pontos_vivos"]).all()


def test_defaults_and_manual_disablement_preserve_old_result():
    lens = Lens((160, 240), 200.)
    tem = np.array([True, False, True])
    bounds = np.array([[200, 60, 110, 50, 85, 70, 135]] * 3, float)
    obs = np.array([[[55, 100], [np.nan, np.nan], [60, 120]]], np.float32)
    row = dict(tem=tem, medidas=bounds, trilhas=obs, plantio=np.array([0]), conferencia=[], recorte={}, nome="cat")
    a = solve_target(row, lens, None)
    assert a["movimento"] == "organico" and a["estado"][1] == "ausente"
    assert solve_target(row, lens, None, deformable=False)["movimento"] == "posicao"
    for name in ("fabric", "cloth", "clothes", "shirt", "dress", "flag", "towel", "scarf", "hair", "curtain", "animal"):
        assert solve_target(dict(row, nome=name), lens, None)["movimento"] == "organico"
    custom = dict(row, nome="amostra 17")
    assert solve_target(custom, lens, None)["movimento"] == "posicao"
    assert solve_target(custom, lens, None, force_deformable=True)["movimento"] == "organico"
    assert solve_target(custom, lens, None, deformable=False, force_deformable=True)["movimento"] == "posicao"
    box = dict(row, nome="box")
    almost = solve_target(box, lens, None)
    assert almost["movimento"] == "rigido" and almost["origem_rotacao"] == ["ligacao"] * 3
    assert almost["estado"] == ["estimada", "ausente", "estimada"]
    assert solve_target(box, lens, None, solids=False)["movimento"] == "posicao"
    phone = dict(body("cell phone", .08, .16), _bordas_geometria=[[1, [[0, 1, 100, 30]]]],
                 recorte={"arquivo": "/untrusted.json"})
    bake_solids(dict(areas={"phone": phone}), enabled=False)
    assert "geometria" not in phone and "_bordas_geometria" not in phone


def test_a_single_edge_constrains_roll_without_inventing_scale_or_sliding_along_it():
    from areas_card import fit_visible_lines
    phone = body("cell phone", .35, .72)
    bake_solids(dict(areas=dict(phone=phone)))
    pts = np.array(phone["geometria"]["vertices"])
    center = np.array([360., 640.])
    t = np.array([.04, -.15, .95])
    rot = cv2.Rodrigues(np.array([0., 0., .09]))[0]
    pivot = pts.mean(axis=0)
    wanted = (pts - pivot) + rot @ pivot + t
    normal = np.array([1., 0.])
    offset = (center + 810 * wanted[:, :2] / wanted[:, 2:]).max(0)[0] + 12
    new_r, new_t, before, after = fit_visible_lines(pts, rot, t, 810, center, [[*normal, offset, 500.]])
    np.testing.assert_allclose((new_r @ pivot + new_t)[1:], (rot @ pivot + t)[1:], atol=1e-8)
    assert abs(new_r[0, 1]) < .01 and np.linalg.det(new_r) > .9999
    assert after < .1 and before > 1.
    assert fit_visible_lines(pts, rot, t, 810, center, [[1., 0., 1e6, 200.]]) is None
    assert fit_visible_lines(pts, rot, t, 810, center, [[1., 0., np.nan, 200.]]) is None
