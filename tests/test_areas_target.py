import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "mov_to_3d_engine"))
import areas_solve as S  # noqa: E402
import areas_target as T  # noqa: E402


def test_looks_once_a_second_and_around_cuts():
    f = T.look_at(300, [100])
    assert f[0] == 0 and f[-1] == 299 and {99, 100} <= set(f) and max(np.diff(f)) <= 31


def test_short_gap_is_estimated_long_gap_is_absent():
    seen = np.ones(40, bool)
    seen[10:14] = seen[20:30] = seen[38:] = False
    e = T.bridge(["medida"] * 40, seen)
    assert e[10:14] == ["estimada"] * 4 and e[20:30] == ["ausente"] * 10 and e[38:] == ["ausente"] * 2


def test_real_turn_loosens_the_smoothing():
    n = 60
    a = np.zeros(n)
    a[30:36] = np.linspace(0, 60, 6)
    a[36:] = 60
    R = np.stack([cv2.Rodrigues(np.array([0, np.radians(v), 0]))[0] for v in a])
    t = np.tile([0., 0, 1], (n, 1))
    e = S.agility(R, t, np.ones(n, bool), 1000.)
    assert e[30:36].min() < .2 and e[:20].min() > .9 and e[48:].min() > .9


def test_rigid_target_follows_a_spinning_box():
    """Objeto com textura girando 90 graus: a pose sai em todos os quadros e bate com a real."""
    rng = np.random.default_rng(3)
    n, P = 60, 90
    lens = S.Lens([1080, 1920], 1500.)
    lens.cuts = []
    X = rng.uniform([-.04, -.07, -.004], [.04, .07, .004], (P, 3))
    R = np.stack([cv2.Rodrigues(np.array([.2 * np.sin(i / 9), np.radians(90 * i / n - 45), 0]))[0] for i in range(n)])
    t = np.c_[.05 * np.sin(np.arange(n) / 12), np.zeros(n), .6 + .1 * np.cos(np.arange(n) / 15)]
    O = np.stack([lens.project(X @ R[f].T + t[f]) for f in range(n)], 1) + rng.normal(0, .3, (P, n, 2))
    for j in range(P):                      # cada ponto vive só um pedaço, como no rastreio de verdade
        a = rng.integers(-20, n - 15)
        O[j, :max(a, 0)] = O[j, max(a + 35, 0):] = np.nan
    sizes = np.stack([[1e5, *lens.project(t[f][None])[0], 0, 0, 1, 1] for f in range(n)])
    out = T.solve_rigid(lens, O, None, np.ones(n, bool), sizes, np.full((P, n), np.nan), t[:, 2] * 1.0)
    assert out["rigido"] and out["teste"] < 1.5 and np.isfinite(out["R"]).all()
    turn = lambda M: np.array([np.degrees(np.linalg.norm(cv2.Rodrigues(M[f] @ M[30].T)[0])) for f in range(n)])
    assert np.median(np.abs(turn(out["R"]) - turn(R))) < 6


def found(*boxes):
    m = np.zeros((len(boxes), 40, 40), bool)
    for i, (a, b, c, d) in enumerate(boxes):
        m[i, a:b, c:d] = True
    return dict(shape=np.array([40, 40]), frames=np.array([0]), obj=np.array([[0, i, .9, 0, 0, 1, 1] for i in range(len(boxes))]),
                obj_masks=np.packbits(m.reshape(len(boxes), -1), 1))


def test_what_the_phone_screen_shows_is_not_the_target():
    screen = np.zeros((1, 40, 40), bool)
    screen[0, 5:25, 5:25] = True
    both = found((8, 20, 8, 20), (10, 38, 28, 38))
    assert T.outside(both, (40, 40), [screen])["obj"][:, 1].tolist() == [1]
    only = found((8, 20, 8, 20))
    assert len(T.outside(only, (40, 40), [screen])["obj"]) == 1         # só existe na tela: fica
    assert T.outside(both, (40, 40), []) is both


def test_partial_view_cannot_flip_alone():
    import areas_card as C
    from areas_solve import rodrigues
    W = rodrigues(np.column_stack((np.zeros(40), np.linspace(0, .2, 40), np.zeros(40))))
    bad, part = W.copy(), np.zeros(40, bool)
    part[18:21] = True
    bad[19] = rodrigues(np.array([[0, .5, 0]]))[0] @ W[19]
    fixed, _, _, odd = C.jumps(bad, np.zeros((40, 3)), bad.copy(), part, [])
    assert odd.nonzero()[0].tolist() == [19]
    assert np.degrees(np.arccos((np.trace(fixed[19] @ W[19].T) - 1) / 2)) < 3


def test_restore_entry_stops_at_cut():
    a=np.zeros((120,150),bool)
    a[20:90,30:80]=True
    fr=np.random.default_rng(5).integers(0,255,(120,150,3),dtype=np.uint8)
    for score,cuts,expected in [(.9,[],10),(.3,[],1),(.9,[4],4)]:
        masks={0:a,2:np.roll(a,60,axis=1)}
        T.restore_entry(None,[np.roll(fr,i,axis=1) for i in range(10)],masks,{0:score},cuts,lambda:None)
        if score<.8:
            assert 1 not in masks
        else:
            assert len(masks)==expected and T.D.iou(masks[2],np.roll(a,2,axis=1))>.95


def test_same_thing_tracked_twice_counts_once():
    n = 20
    hand, arm, other = (np.zeros((n, 60, 60), bool) for _ in range(3))
    hand[:, 10:20, 10:20] = True
    arm[:, 8:50, 8:22] = True
    other[:, 30:40, 40:50] = True
    row = lambda m, k, name="hand": dict(nome=name, m=m, tem=m.any((1, 2)), conferencia=np.zeros((k, 2)))
    mao, braco, outra, lata = row(hand, 3), row(arm, 0), row(other, 1), row(hand.copy(), 2, "can")
    got = T.distinct([braco, mao, outra, lata], log=lambda s: None)
    assert [any(r is g for g in got) for r in (mao, braco, outra, lata)] == [True, False, True, True]


def test_trails_keep_border_coordinates_and_reset_after_absence():
    gray = np.random.default_rng(8).integers(0, 256, (100, 140), dtype=np.uint8)
    masks = np.zeros((15, 100, 140), bool)
    masks[:7, :50, :60] = True
    masks[8:, 50:, 80:] = True
    points, seeds = T.trails([gray]*15, masks, 1)
    assert set(seeds) >= {0, 8}
    assert np.isnan(points[:, 7]).all()
    assert np.nanmax(points[:, :7, 0]) < 60
    assert np.nanmin(points[:, 8:, 0]) >= 80
    other, starts = T.trails([gray]*15, masks.astype(np.uint8), 1)
    np.testing.assert_array_equal(points, other)
    np.testing.assert_array_equal(seeds, starts)


def test_shape_of_restores_full_frame_coordinates():
    m = np.zeros((4, 83, 97), bool)
    m[1, 39:65, 48:55] = True
    m[1, 52:63, 45:49] = True
    m[2, -1, -1] = True
    m[3, :, :] = True
    for masks in (m, m[:, :, ::-1], m.astype(np.uint8)*255):
        actual = T.shape_of(masks, 2/3)
        assert np.isnan(actual[0]).all()
        for i in range(1, 4):
            y, x = np.nonzero(masks[i])
            expected = np.array([x.mean(), y.mean(), x.min(), y.min(), x.max()+1, y.max()+1])
            np.testing.assert_array_equal(actual[i, 1:], expected / (2/3))
            assert actual[i, 0] == len(x) / (2/3)**2


def test_band_depth_matches_dense_with_dropouts_and_outliers(monkeypatch):
    rng = np.random.default_rng(29)
    refs = rng.normal(1, .07, 150)
    refs[20:52] = np.nan
    refs[78] += 2
    grow = rng.normal(0, .02, 150)
    grow[60:90] = np.nan
    here = np.isfinite(refs)
    fast = T.distance(refs, grow, here)

    def fail(*args):
        raise np.linalg.LinAlgError()

    monkeypatch.setattr(T, "_band_distance", fail)
    dense = T.distance(refs, grow, here)
    np.testing.assert_allclose(fast, dense, rtol=0, atol=1e-8)
    assert T.distance(np.full_like(refs, np.nan), grow, here) is None


def test_shot_limits_stop_propagation_on_both_sides(monkeypatch):
    from types import SimpleNamespace
    import torch

    def state(*args):
        return {"cached_features": {}, "frames_tracked_per_obj": {}, "output_dict_per_obj": {}}

    class Model:
        device = SimpleNamespace(type="cpu")

        def add_new_mask(self, cache, f, *args):
            cache["output_dict_per_obj"][0] = {"non_cond_frame_outputs": {}}

        def propagate_in_video(self, cache, start_frame_idx, max_frame_num_to_track, reverse):
            step = -1 if reverse else 1
            for d in range(max_frame_num_to_track + 1):
                f = start_frame_idx + d * step
                assert 4 <= f < 10
                cache["output_dict_per_obj"][0]["non_cond_frame_outputs"][f] = {"object_score_logits": torch.tensor(10.)}
                yield f, None, torch.ones((1, 1, 8, 8))

    monkeypatch.setattr(T.D, "new_state", state)
    mask = np.zeros((90, 140), bool)
    mask[25:65, 20:80] = True
    monkeypatch.setattr(T.D.Window, "paste", lambda self, f, *args: mask)
    frames = [np.full((*mask.shape, 3), 55, np.uint8)] * 16
    for start in (4, 6, 9):
        masks, _, _ = T.pursue(Model(), frames, {}, (start, mask), cuts=[4, 10, 15])
        assert sorted(masks) == list(range(4, 10))
    assert T.shot_bounds(7, 20, [13, -2, 6, 7, 35]) == (7, 13)
    assert T.shot_bounds(0, 1, [0, 1]) == (0, 1)


def test_same_texture_after_a_cut_never_inherits_points_or_a_gap():
    gray = np.random.default_rng(2).integers(0, 256, (80, 100), dtype=np.uint8)
    masks = np.ones((21, *gray.shape), bool)
    tracks, seeds = T.trails([gray] * 21, masks, 1, cuts=[7, 14])
    assert set(seeds) >= {0, 7, 14}
    for track, frame in zip(tracks, seeds):
        assert np.all(np.flatnonzero(np.isfinite(track[:, 0])) // 7 == frame // 7)
    seen = np.ones(21, bool)
    seen[5:7] = seen[13:15] = seen[17:19] = False
    states = T.bridge(["medida"] * 21, seen, cuts=[7, 14])
    assert states[5:7] == states[13:15] == ["ausente"] * 2
    assert states[17:19] == ["estimada"] * 2


def test_track_reseeds_after_every_cut_including_short_scenes(tmp_path, monkeypatch):
    from types import SimpleNamespace
    detection = found(*[(5, 21, 3, 24)] * 4)
    detection["frames"] = np.array([1, 5, 11, 16])
    detection["obj"][:, 0] = np.arange(4)
    frames = list(np.random.default_rng(4).integers(20, 220, (18, 40, 40, 3), dtype=np.uint8))
    calls = []

    def pursue(model, images, candidates, seed, taken, cuts, *args, **kwargs):
        f, mask = seed
        a, b = T.shot_bounds(f, len(images), cuts)
        calls.append((a, b))
        return {i: mask for i in range(a, b)}, {f: 1.}, [f]

    monkeypatch.setattr(T, "pursue", pursue)
    monkeypatch.setattr(T.D, "predictor", lambda _: SimpleNamespace())
    for _ in range(2):
        rows, _ = T.track(frames, [("can", detection)], tmp_path, many=1, cuts=[10, 15])
        assert sorted(calls) == [(0, 10), (10, 15), (15, 18)]
        assert len(rows) == 3
        assert np.all(np.stack([r["tem"] for r in rows]).sum(0) == 1)


def test_foot_mask_that_jumps_to_the_other_foot_is_split_by_side(tmp_path):
    from areas_target import own_foot
    n, P = 24, np.zeros((24, 33, 2))
    P[:, [27, 29, 31]] = [30, 40]
    P[:, [28, 30, 32]] = [70, 40]
    both = {s: np.zeros((n, 60, 100), bool) for s in (30, 70)}
    for x, m in both.items():
        m[:, 38:46, x - 5:x + 5] = True
    row = lambda m: dict(nome="foot", m=m, tem=m.any((1, 2)), conferencia=np.array([[4, .9], [20, .8]]), recorte=dict(arquivo="a", parte="m0", lados=[100, 60]))
    good = [row(both[30]), row(both[70])]
    assert own_foot(good, P) is good                        # quem não troca fica como está
    jump = both[30].copy()
    jump[11:] = both[70][11:]
    jump[11] |= both[30][11]                                # no cruzamento pegou os dois
    a, b = own_foot([row(jump)], P, cache=tmp_path)
    assert a["tem"][:11].all() and not a["tem"][12:].any() and not (a["m"] & both[70]).any()
    assert b["tem"][12:].all() and not b["tem"][:11].any() and not (b["m"] & both[30]).any()
    assert a["conferencia"].tolist() == [[4, .9]] and b["conferencia"].tolist() == [[20, .8]]
    assert (tmp_path / a["recorte"]["arquivo"]).is_file()
    cut = own_foot([row(jump)], P, cuts=(11,), cache=tmp_path)
    assert len(cut) == 1                                    # troca num corte já é outro plano


def test_look_at_restarts_after_each_cut():
    cuts = [100, 200, 300, 400, 500]
    frames = T.look_at(600, cuts)
    assert len(frames) == 30
    for start in range(0, 600, 100):
        assert [i-start for i in frames if start <= i < start+100] == [0, 30, 60, 90, 99]
    assert T.look_at(0) == []
    assert T.look_at(1) == [0]
    assert T.look_at(5, [4, 4, 1, -1, 5, 2]) == [0, 1, 2, 3, 4]
    for n in [2, 30, 31, 45, 95, 300, 600]:
        original = np.unique(np.linspace(0, n-1, max(2, round((n-1)/30)+1)).round().astype(int))
        np.testing.assert_array_equal(T.look_at(n), original)
