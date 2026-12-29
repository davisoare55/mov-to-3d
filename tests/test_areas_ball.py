from collections import Counter

import cv2
import numpy as np

from areas_ball import fit_mask, solve_ball, sphere

cv2.setNumThreads(1)


class Lens:
    c = np.array([160., 100.])
    f = 350.

    def __init__(self, cuts=()):
        self.cuts = cuts

    def shots(self, n):
        return np.searchsorted(self.cuts, np.arange(n), side="right")


def ray_mask(center, radius, focal, lens, scale=1.):
    width, height = np.round(2 * lens.c * scale).astype(int)
    y, x = (np.indices((height, width)) + .5) / scale - .5
    u, v = (x - lens.c[0]) / focal, (y - lens.c[1]) / focal
    direction = np.dot(center, center)
    dot = u * center[0] + v * center[1] + center[2]
    return dot ** 2 > (u ** 2 + v ** 2 + 1) * (direction - radius ** 2)


def project(point, focal, lens):
    return focal * point[..., :2] / point[..., 2:] + lens.c


def track(masks, lens, zoom=None, depth=None, camera=None, name="basketball", scale=1.):
    row = {"m": masks, "escala": scale, "nome": name}
    if zoom is not None:
        row["zoom"] = zoom
    return solve_ball(row, lens, depth=depth, camera=camera)


def test_off_axis_perspective_with_zoom_keeps_one_radius_and_no_measured_rotation():
    lens = Lens()
    zoom = np.linspace(.70, 1.45, 12)
    actual = np.c_[np.linspace(.20, .36, len(zoom)), np.full(len(zoom), -.08), np.linspace(1.4, 1.7, len(zoom))]
    radius = .11
    masks = [ray_mask(c, radius, lens.f * z, lens, .7) for c, z in zip(actual, zoom)]
    result = track(masks, lens, zoom=zoom, scale=.7)
    assert set(result["estado"]) == {"detectada"}
    fit_radius = result["geometria"]["raio"]
    assert np.allclose(np.linalg.norm(result["pontos"], axis=1), fit_radius)
    assert np.allclose(result["t"], result["centro"])
    for expected, recovered, z in zip(actual, result["centro"], zoom):
        assert np.linalg.norm(project(expected, lens.f * z, lens) - project(recovered, lens.f * z, lens)) < 1
        # Position is identifiable in radii. Without depth, scale itself is arbitrary.
        assert np.linalg.norm(recovered / fit_radius - expected / radius) < .65
    assert set(result["origem_rotacao"]) == {"indeterminada"}
    assert result["geometria"]["escala"] == "escala_relativa"


def test_partial_silhouette_fits_and_clipped_border_is_not_observed_surface():
    lens = Lens()
    center = np.array([-.40, -.03, 1.2])
    mask = ray_mask(center, .17, lens.f, lens)
    expected = project(center, lens.f, lens)
    mask[int(expected[1] + 31):] = False
    fit, *_ = fit_mask(mask, lens.f, lens.c)
    assert np.linalg.norm(fit.center_px - expected) < 2.0
    assert abs(fit.center_in_radii[2] - center[2] / .17) < .4
    mask[int(expected[1] + 8):] = False
    assert fit_mask(mask, lens.f, lens.c) == []


def test_no_observation_inside_gaps_and_across_cut():
    lens = Lens(cuts=(11,))
    actual = np.c_[np.linspace(-.12, .12, 16), np.zeros(16), np.full(16, 1.2)]
    masks = [ray_mask(c, .12, lens.f, lens) for c in actual]
    for i in (2, 3, 6, 7, 8, 9, 10, 11):
        masks[i][:] = False
    result = track(masks, lens)
    assert result["estado"][2:4] == ["estimada"] * 2
    assert result["estado"][6:12] == ["ausente"] * 6
    assert result["erro_px"][2] is None and result["erro_px"][11] is None
    assert np.all(result["centro"][6:12] == 0)
    assert result["geometria"]["quadros_interpolados"] == [2, 3]


def test_distractor_component_never_replaces_existing_sphere():
    lens = Lens()
    actual = np.array([.08, .03, 1.4])
    truth = ray_mask(actual, .11, lens.f, lens).astype(np.uint8)
    noise = np.zeros_like(truth)
    cv2.ellipse(noise, (75, 61), (35, 11), 25, 0, 360, 1, -1)
    quiet = truth | noise
    fits = fit_mask(quiet, lens.f, lens.c)
    assert np.linalg.norm(fits[0].center_px - project(actual, lens.f, lens)) < 1
    jump = np.zeros_like(truth)
    cv2.circle(jump, (60, 55), 27, 1, -1)
    result = track([quiet, quiet, jump, quiet, quiet], lens)
    assert result["estado"] == ["detectada", "detectada", "estimada", "detectada", "detectada"]
    assert result["erro_px"][2] is None


def test_rugby_semantics_and_elongated_silhouette_never_become_spheres():
    lens = Lens()
    actual = np.array([.08, .03, 1.4])
    round_mask = ray_mask(actual, .11, lens.f, lens)
    assert track([round_mask] * 6, lens, name="rugby ball") is None
    assert track([round_mask] * 6, lens, name="football") is None
    rugby = np.zeros_like(round_mask, dtype=np.uint8)
    cv2.ellipse(rugby, (141, 108), (37, 17), -29, 0, 360, 1, -1)
    assert track([rugby] * 6, lens, name="ball") is None


def test_closed_sphere_has_shared_edges_and_outward_normals():
    vertices, faces = sphere(.23)
    edges = Counter(tuple(sorted((a, b))) for face in faces for a, b in zip(face, face[1:] + face[:1]))
    assert set(edges.values()) == {2}
    assert len(vertices) - len(edges) + len(faces) == 2
    assert np.allclose(np.linalg.norm(vertices, axis=1), .23)
    triangles = vertices[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    assert np.all(np.einsum("ij,ij->i", normals, triangles.mean(axis=1)) > 0)


def test_depth_sets_one_scene_radius_and_camera_rotation_only_expresses_neutral_axes():
    lens = Lens()
    center = np.array([.25, .03, 1.4])
    radius = .12
    axis = center / np.linalg.norm(center)
    masks = [ray_mask(center, radius, lens.f, lens)] * 7

    class Depth:
        f = [0, 2, 4, 6]
        scale = [1.] * 4

        def raw(self, j, uv):
            if j == 2:
                return np.full(len(uv), 8.)
            return np.full(len(uv), center[2] - radius * axis[2])

    camera_R = np.array([cv2.Rodrigues(np.array([0., k * .11, 0.]))[0] for k in range(len(masks))])
    result = track(masks, lens, depth=Depth(), camera={"R": camera_R})
    assert result["geometria"]["escala"] == "profundidade_estimada"
    assert abs(result["geometria"]["raio"] - radius) < .003
    assert np.allclose(result["R"], camera_R)
    assert np.allclose(camera_R.transpose(0, 2, 1) @ result["R"], np.eye(3))
    assert set(result["origem_rotacao"]) == {"indeterminada"}


def test_solver_keeps_sphere_pose_through_zoom_polish_fixed_world_and_export():
    from areas_firm import firm
    from areas_place import bake_solids, place
    from areas_polish import refine
    from areas_solve import Lens as ProductionLens
    from areas_static import _local, apply_fixed, classify
    from areas_target import shape_of, solve_target
    from areas_zoom import flat_rows, to_contract

    lens = ProductionLens((320, 200), 350.)
    n = 14
    zoom = np.linspace(.78, 1.31, n)
    lens.cuts = ()
    camera_R = np.broadcast_to(np.eye(3), (n, 3, 3)).copy()
    center = np.array([.19, .045, 1.36])
    masks = np.array([ray_mask(center, .11, lens.f * z, lens) for z in zoom])
    row = dict(nome="ball", tem=np.ones(n, bool), medidas=shape_of(masks, 1.),
               trilhas=np.zeros((0, n, 2)), plantio=np.zeros(0, int), conferencia=[], recorte={"arquivo": "mock.npz"},
               escala=1., m=masks)
    flat, = flat_rows([row], zoom, lens.c)
    ball = solve_target(flat, lens, None, camera={"R": camera_R})
    assert ball["forma_rigida"] == "esfera"
    assert firm(ball, lens, flat) is None
    contracted = to_contract(ball, zoom, lens.c)
    snapshot = contracted["t"].copy()
    out = {"Ball_1": contracted, "Camera": {"tipo": "camera", "zoom": zoom}}
    assert not refine(out, lens, None)
    assert np.array_equal(snapshot, contracted["t"])
    for i, z in enumerate(zoom):
        assert np.linalg.norm(lens.project(contracted["centro"][i]) - project(center, lens.f * z, lens)) < 1
    assert _local(contracted).shape == (n, 1, 3)  # only the center, never generated mesh vertices, supports a world lock

    world_xyz = ball["centro"].copy()
    contracted["mundo"] = {"centro": world_xyz.copy(), "origem": world_xyz.copy(), "base": camera_R.copy()}
    result = dict(areas=out, focal_px=lens.f, tamanho=[320, 200], mundo=dict(tomada=np.zeros(n, int),
                 focal_px=lens.f * zoom, origem_camera=np.zeros((n, 3)), rotacao_camera=camera_R))
    classify(result, {"Ball_1": "fixo"})
    assert len(contracted["fixo"][0]["vertices"]) == 1
    apply_fixed(result)
    assert np.allclose(contracted["mundo"]["centro"], contracted["mundo"]["origem"])
    assert np.allclose(contracted["mundo"]["centro"], contracted["mundo"]["centro"][0])

    from areas import clean

    result = bake_solids(clean(result))
    fixed = place(result)["areas"]["Ball_1"]
    assert fixed["geometria"]["metodo"] == "esfera_cone_tangente"
    xyz = np.asarray(fixed["t"])
    xyz[:, 2] *= zoom
    assert np.allclose(xyz, xyz[0])
