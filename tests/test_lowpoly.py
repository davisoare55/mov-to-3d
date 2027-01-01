import numpy as np
import pytest
from mov_to_3d import cli, lowpoly


def test_select_complete(tmp_path):
    m = np.zeros((3, 13, 13), np.uint8)
    m[0] = 1
    m[1, 1:10, 1:10] = 1
    np.savez(tmp_path / "obj.npz", m0=np.packbits(m.reshape(3, -1), axis=1))
    r = dict(lados=[13, 13], parte="m0", arquivo="obj.npz")
    i, mask = lowpoly.best(r, tmp_path, 3)
    assert i == 1 and np.array_equal(mask, m[1])
    assert lowpoly.crop(np.zeros((26, 26, 3), np.uint8), mask).shape == (512, 512, 3)
    with pytest.raises(ValueError):
        lowpoly.best(r, tmp_path, 2)
    with pytest.raises(ValueError):
        lowpoly.best(dict(r, arquivo="../obj.npz"), tmp_path, 3)


def test_no_overwrite_or_unverified_weights(tmp_path):
    bad = tmp_path / "bad.gguf"
    bad.write_bytes(b"x")
    with pytest.raises(ValueError, match="new mesh"):
        lowpoly.export_objects(None, {}, tmp_path, bad)
    with pytest.raises(ValueError, match="verified"):
        lowpoly.export_objects(None, {}, tmp_path / "new", bad)
    assert not (tmp_path / "new").exists()
    assert cli.parser().parse_args(["track", "a.mov", "b.json"]).lowpoly is None


def test_world_fit():
    from mov_to_3d.lowpoly_scene import fit, VIEW

    assert np.isclose(np.linalg.det(VIEW), 1)
    points = np.array([[x, y, z] for x in (-0.1, 0.1) for y in (-0.4, 0.4) for z in (-0.3, 0.3)])
    c = np.array([500, 400])
    box = np.array([450, 250, 600, 450])
    for depth in (1.0, 3.0):
        v = fit(points, VIEW, depth, box, 800, c)
        uv = v[:, :2] / v[:, 2:] * 800 + c
        assert np.allclose((uv.min(0) + uv.max(0)) / 2, [525, 350], atol=0.01)
        assert abs(np.ptp(uv, axis=0).max() - 200) < 0.01
        assert np.isclose(v[:, 2].mean(), depth)
    with pytest.raises(ValueError):
        fit(points, VIEW, -1, box, 800, c)


def test_clipped_edge():
    from mov_to_3d.lowpoly_scene import align_visible

    v = np.array([[-1.0, 0.0, 1.0], [0.7, 0.0, 2.0]])
    fixed = align_visible(v, np.array([0, 20, 12, 80]), (100, 100), 50, np.array([50, 50]))
    assert np.isclose(max(fixed[:, 0] / fixed[:, 2] * 50 + 50), 12)
    assert np.allclose(fixed[:, 2], [1, 2])


def test_motion_quaternions_and_clock():
    from mov_to_3d.lowpoly_motion import continuous, encode
    from scipy.spatial.transform import Rotation
    import json, struct

    r = Rotation.from_euler("y", np.arange(160, 400, 5)[:, None], degrees=True).as_matrix()
    q = continuous(r)
    assert np.allclose(Rotation.from_quat(q).as_matrix(), r)
    assert np.all((q[1:] * q[:-1]).sum(1) > 0)
    tree = dict(buffers=[dict(byteLength=0)], nodes=[dict(name="object")], bufferViews=[], accessors=[])
    raw = json.dumps(tree).encode()
    blob = struct.pack("<4sIII4s", b"glTF", 2, len(raw) + 28, len(raw), b"JSON") + raw + struct.pack("<I4s", 0, b"BIN\0")
    keys = {"object": dict(rotation=q, scale=np.ones((len(q), 3)))}
    data = encode(blob, np.arange(len(q)) / 30, keys, 38)
    assert len(data) == struct.unpack_from("<I", data, 8)[0]
    out = json.loads(data[20 : 20 + struct.unpack_from("<I", data, 12)[0]])
    assert out["animations"][0]["samplers"][1]["interpolation"] == "STEP"
    assert out["animations"][0]["extras"]["firstFrame"] == 38
    tree["cameras"] = [dict(perspective={})]
    raw = json.dumps(tree).encode()
    lens_blob = struct.pack("<4sIII4s", b"glTF", 2, len(raw) + 28, len(raw), b"JSON") + raw + struct.pack("<I4s", 0, b"BIN\0")
    for end in (1., 1.2):
        data = encode(lens_blob, np.arange(len(q))/12, keys, 0, np.linspace(1., end, len(q)))
        parsed = json.loads(data[20:20+struct.unpack_from("<I",data,12)[0]])
        assert ("KHR_animation_pointer" in parsed.get("extensionsUsed", [])) == (end != 1.)
    with pytest.raises(ValueError):
        encode(lens_blob, np.arange(len(q)), keys, 0, [0]*len(q))
    with pytest.raises(ValueError):
        encode(blob, [0, 0], keys, 0)
    with pytest.raises(ValueError):
        encode(blob, [0, 1], keys, 0)


def test_native_preview_camera_space(tmp_path):
    import json
    from types import SimpleNamespace
    from mov_to_3d.lowpoly_motion import native_preview

    q = np.array([[0.0, 0.0, 0.0, 1.0]])
    obj = dict(translation=np.array([[2.0, 1.0, -5.0]]), rotation=q, scale=np.ones((1, 3)))
    camera = dict(translation=np.array([[1.0, 0.0, -2.0]]), rotation=q)
    data = {"areas": {"Cup": {"estado": ["medida"], "pontos_vivos": []}}}
    mesh = SimpleNamespace(vertices=np.eye(3), faces=np.array([[0, 1, 2]]))
    native_preview(data, {None: camera, "Cup": obj}, {"Cup": mesh}, tmp_path)
    row = json.loads((tmp_path / "PreviewQ6.json").read_text())["areas"]["Cup"]
    assert row["geometria"]["t"] == [[1.0, -1.0, 3.0]]
    assert "pontos_vivos" not in row and "pontos_vivos" in data["areas"]["Cup"]
    with pytest.raises(FileExistsError):
        native_preview(data, {None: camera, "Cup": obj}, {"Cup": mesh}, tmp_path)


def test_recover_after_occlusion():
    from mov_to_3d.lowpoly_motion import reacquire
    vertices = np.array([[-1., -1., 0.], [1., 1., 0.]])
    r = np.tile(np.eye(3), (6, 1, 1))
    pos = np.tile([0., 0., -1.], (6, 1))
    boxes = [[i, 25, 25, 75, 75] for i in range(6)]
    world = dict(focal_px=[100]*6, centro_px=[50, 50])
    def run(show):
        return reacquire(vertices, r, pos, show, boxes, r, np.zeros_like(pos), world, [100, 100], 5)
    assert np.array_equal(run([True]*6), pos)
    fixed = run([True, False, True, True, True, True])
    assert np.allclose(fixed[2:5, 2], -4)
    assert np.array_equal(fixed[[0, 1, 5]], pos[[0, 1, 5]])
    boxes[3] = [3, 25, 25, 25, 25]
    assert np.array_equal(run([True, False, True, True, True, True])[3], pos[3])


def test_reacquire_rejects_unsupported_pose():
    from mov_to_3d.lowpoly_motion import reacquire
    v = np.array([[-1., -1., 0.], [1., 1., 0.], [1., -1., 0.], [-1., 1., 0.]])
    r = np.tile(np.eye(3), (5, 1, 1))
    p = np.tile([0., 0., -1.], (5, 1))
    w = dict(focal_px=[100]*5, centro_px=[50, 50])
    m = np.zeros((5, 100, 100), np.uint8)
    def run():
        return reacquire(v, r, p, [True, False, True, True, True], [[i, 25, 25, 75, 75] for i in range(5)],
                         r, np.zeros_like(p), w, [100, 100], 0, (np.packbits(m.reshape(5, -1), axis=1), (100, 100)))
    assert np.array_equal(run(), p)
    m[:] = 1
    assert np.array_equal(run(), p)
    m[:] = 0
    m[:, 25:75, 25:75] = 1
    assert np.allclose(run()[2:, 2], -4)


def test_visibility_curve():
    from mov_to_3d.lowpoly_motion import visibility_curve
    for fps in (24, 30, 60):
        curve = visibility_curve([True, False, False] + [True]*12, fps)
        assert curve[:3] == [1, 0, 0]
        assert 0 < curve[3] < curve[4] < 1
        assert curve[-1] == 1 and np.all(np.diff(curve[3:]) >= 0)


def test_hand_masks_and_gap(tmp_path):
    from mov_to_3d.lowpoly_motion import camera_masks
    import cv2
    area = dict(recorte=dict(lados=[40, 40], arquivo="a.npz", parte="m"))
    np.savez(tmp_path/"a.npz", m=np.full((2, 200), 255, np.uint8))
    hand = np.zeros((2, 20, 20), np.uint8)
    hand[:, 5:15, 5:15] = 1
    rows = camera_masks(area, tmp_path, [(np.packbits(hand.reshape(2, -1), axis=1), 20, 20)], [True, False])
    out = np.zeros((40, 40), np.uint8)
    cv2.fillPoly(out, [(np.array(poly)*40).astype(np.int32) for poly in rows[0]], 1)
    assert out[3, 3] and not out[10:30, 10:30].any() and not rows[1]
    with pytest.raises(FileNotFoundError):
        camera_masks(area, tmp_path/"missing", [], [True, True])


def test_object_space_fit():
    from mov_to_3d.lowpoly_motion import refine_shape
    v = np.array([[-2., -1., 0.], [2., -1., 0.], [2., 1., 0.], [-2., 1., 0.]])
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    mask = np.zeros((100, 100), np.uint8)
    mask[40:61, 34:67] = 1
    view = (np.eye(3), np.array([0., 0., 10.]), 100., 50., mask)
    fixed, report = refine_shape(v, faces, [view]*10)
    assert report["after"] > report["before"] and np.ptp(fixed[:, 0]) < 4
    assert np.allclose(fixed.mean(0), v.mean(0))
    assert not refine_shape(v, faces, [view]*3)[1]
    wide = np.zeros_like(mask)
    wide[40:61, 30:71] = 1
    assert not refine_shape(v, faces, [view, (*view[:-1], wide)]*5)[1]
    assert not refine_shape(v, faces, [view]*10, [(*view[:-1], wide)])[1]


def test_anatomy_is_not_a_prop(tmp_path):
    import json
    from mov_to_3d.lowpoly import anatomy
    from mov_to_3d.lowpoly_motion import native_preview
    for name in ("Hand_1", "Mão direita 2", "Left_Hand_1", "Person_1", "face", "Corpo"):
        assert anatomy(name, {})
    assert anatomy("Track_9", {"nome": "hand"})
    for name in ("handbag", "hand cream", "face mask", "clock hand", "goat", "dog"):
        assert not anatomy(name, {})
    real = {"tipo": "mao", "pontos3d": [[1, 2, 3]]}
    data = {"areas": {"Mao_1": real, "Hand_1": {"tipo": "objeto"}}}
    cam = {"rotation": [[0, 0, 0, 1]]}
    native_preview(data, {None: cam}, {"Hand_1": None}, tmp_path)
    assert json.loads((tmp_path / "PreviewQ6.json").read_text())["areas"] == {"Mao_1": real}
    assert "Hand_1" in data["areas"]


def test_hand_masks_survive_without_hand_geometry(tmp_path):
    import json
    from types import SimpleNamespace
    from mov_to_3d.lowpoly_motion import native_preview

    mask = np.ones((2, 32, 32), np.uint8)
    np.savez(tmp_path / "m.npz", bits=np.packbits(mask.reshape(2, -1), axis=1))
    rec = dict(arquivo="m.npz", parte="bits", lados=[32, 32])
    prop = dict(tipo="objeto", estado=["medida", "medida"], recorte=rec)
    hand = dict(prop, nome="hand", estado=["medida", "ausente"])
    data = dict(fps=30, areas={"Cup": prop, "id_9": hand, "Mao_2": {"tipo": "mao"}})
    pose = dict(translation=np.zeros((2, 3)), rotation=np.tile([0., 0., 0., 1.], (2, 1)), scale=np.ones((2, 3)))
    mesh = SimpleNamespace(vertices=np.eye(3), faces=np.array([[0, 1, 2]]))
    native_preview(data, {None: pose, "Cup": pose}, {"Cup": mesh}, tmp_path, tmp_path)
    areas = json.loads((tmp_path / "PreviewQ6.json").read_text())["areas"]
    assert set(areas) == {"Cup", "Mao_2"}
    hidden, visible = areas["Cup"]["geometria"]["recorte_q6"]
    assert not hidden and visible


def test_best_rejects_unusual_pose(tmp_path):
    from mov_to_3d.lowpoly import best
    masks = np.zeros((10, 40, 40), dtype=np.uint8)
    masks[:9, 10:25, 4:34] = 1
    masks[9, 2:37, 8:24] = 1
    np.savez(tmp_path / "pose.npz", a=np.packbits(masks.reshape(10, -1), axis=1))
    i, mask = best(dict(arquivo="pose.npz", parte="a", lados=[40, 40]), tmp_path, 10)
    assert i < 9 and np.array_equal(mask, masks[i])


def test_tracking_mesh_guardrails(monkeypatch):
    import trimesh
    from mov_to_3d.lowpoly_motion import tracking_mesh

    mesh = trimesh.creation.icosphere(subdivisions=4)
    views = [(np.eye(3), np.array([0, 0, 4]), 180, 80, np.zeros((160, 160)))]
    before = mesh.vertices.copy()
    proxy, stats = tracking_mesh(mesh, views)
    assert stats["faces"] <= 1024 and proxy.is_volume
    assert np.array_equal(before, mesh.vertices)
    assert tracking_mesh(mesh, [(*views[0][:1], np.zeros(3), *views[0][2:])])[0] is mesh
    assert tracking_mesh(mesh, [])[0] is mesh
    import sys
    monkeypatch.setitem(sys.modules, "manifold3d", None)
    assert tracking_mesh(mesh, views)[1]["reason"] == "ModuleNotFoundError"



def test_duplicate_and_empty(tmp_path):
    job = (None, {}, tmp_path / "one", tmp_path)
    assert lowpoly.export_batch([], None) == []
    with pytest.raises(ValueError):
        lowpoly.export_batch([job, job], None)
    assert cli.parser().parse_args(["lowpoly", "a", "b", "c", "--weights", "w", "--next", "d", "e", "f"]).more == [["d", "e", "f"]]


def test_cleanup(tmp_path, monkeypatch):
    model = pytest.importorskip("mov_to_3d._triposr")
    import hashlib

    w = tmp_path / "w"
    w.write_bytes(b"test")
    monkeypatch.setattr(lowpoly, "SHA", hashlib.sha256(b"test").hexdigest())

    def failure(*args):
        model.w["dummy"] = 1
        raise TimeoutError

    monkeypatch.setattr(lowpoly, "_export_video", failure)
    with pytest.raises(TimeoutError):
        lowpoly.export_batch([(None, {}, tmp_path / "one", tmp_path)], w)
    assert not model.w
