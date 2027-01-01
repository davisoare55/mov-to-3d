"""Adversarial duplicates, nested species and unrelated objects in one scene."""
import cv2
import numpy as np
import pytest
import areas_visual_set as V


def fixture(objects, scores=None, frames=(7, 39, 71, 101), resolution=1):
    items, masks, images = [], [], []
    for f, actual in enumerate(frames):
        hsv = np.zeros((112, 240, 3), np.uint8)
        for k in objects:
            m = np.zeros(hsv.shape[:2], np.uint8)
            x = 27+45*k+int(f%2)
            if k == 1:
                cv2.fillConvexPoly(m, np.int32([[x, 28], [x+17, 68], [x-17, 68]]), 1)
            elif k == 2:
                cv2.circle(m, (x, 47), 20, 1)
                cv2.circle(m, (x, 47), 11, 0)
            else:
                cv2.circle(m, (x, 48), 18, 1)
            hsv[m > 0] = [(179+f+29*k) % 180, 190, 215]
            a = cv2.resize(m, None, fx=resolution, fy=resolution, interpolation=0)
            masks.append(np.packbits(a))
            items.append([f, 0, .85 if scores is None else scores[k], *cv2.boundingRect(m)])
        images.append(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))
    return dict(frames=np.array(frames), shape=np.array(a.shape), thumbs=np.stack(images),
                obj_masks=np.stack(masks), obj=np.array(items, float))


def test_two_animals_one_person_do_not_remove_other_animal():
    rows = fixture((0, 1, 2), [.8, .55, .83])
    person = fixture((1,))
    specific = fixture((0,), resolution=2)
    found = [("animal", rows), ("dog", specific)]
    actual = dict(V.animals(found, [("person", person)], set()))
    assert actual["dog"] is specific
    np.testing.assert_equal(actual["animal"]["obj_masks"], rows["obj_masks"][2::3])
    assert len(rows["obj_masks"]) == 12
    assert dict(V.animals(found, [("person", person)], {"animal"}))["animal"] is rows


@pytest.mark.parametrize("shot,frames", [([], (7, 55)), ([30], (7, 39)), ([], (99, 199)), ([], (7, 7))])
def test_one_match_or_different_times_and_cuts_are_insufficient(shot, frames):
    animal = fixture((0,))
    pair = [("animal", animal), ("dog", fixture((0,), frames=frames))]
    assert dict(V.animals(pair, (), set(), shot))["animal"] is animal


def test_genuine_overlapping_people_and_animals():
    a = fixture((1,))
    assert dict(V.animals([("animal", a)], [("person", a)], set()))["animal"] is a
    assert dict(V.animals([("animal", a)], [], set()))["animal"] is a


def test_agreement_keeps_distinct_objects_and_excludes_wall_patterns():
    a = fixture((0, 1, 2))
    extra = {"geometric shape": fixture((0, 1, 2, 3)), "floating object": a,
             "3d shape": a, "cone": fixture((1,)), "ring": fixture((2,))}
    found = [("ball", a)]
    result = V.review(found, [], set(), [], lambda names: extra.items())
    assert {k for k, _ in result} == {"ball", "cone", "torus"}
    assert len(result) == 3 and all(len(d["obj"]) == 4 for k, d in result)
    assert len(a["obj"]) == 12


@pytest.mark.parametrize("mode", ["manual", "none", "cuts", "single", "gray", "error", "timeout", "missing", "damaged"])
def test_no_destructive_fallback(mode):
    data = fixture((0,) if mode == "single" else (0, 1, 2))
    if mode == "gray":
        data["thumbs"][:] = 175
    if mode == "damaged":
        data["obj_masks"] = np.zeros((1, 10), np.uint8)
    original = [] if mode == "none" else [("ball", data)]

    def detect(names):
        if mode == "error":
            raise RuntimeError("offline")
        if mode == "timeout":
            raise TimeoutError()
        if mode == "missing":
            return []
        pytest.fail("unexpected query")
    result = V.review(original, [], {"ball"} if mode == "manual" else set(),
                      [80] if mode == "cuts" else [], detect)
    assert len(result) == len(original)
    if original:
        assert result[0][1] is data


def test_ambiguous_same_colour_objects_cannot_merge():
    a = [V.Hit(i, i//2, 25., 300., np.ones(7), {"3d shape", "floating object"}) for i in range(10)]
    assert V.groups(a) == []


def test_circular_hue_wrap():
    assert V.delta(179, 2) == 3
    assert V.colour(np.tile([[1, 190, 120], [179, 240, 210]], (19, 1)).astype("uint8")) == 0


@pytest.mark.parametrize("kind,q,feature", [
    ("convex object", "cube", [.74, .90, 1.46, 0, .99, 1.02, 8]),
    ("egg", "ball", [.74, .71, 1.43, 0, .98, 1.01, 8]),
    ("irregular object", "ball", [.82, .81, 1.56, 0, .90, .97, 8]),
    ("cylinder", "cylinder", [.68, .7, 1.72, 0, .97, 1.15, 6]),
    ("box", "cube", [.68, .87, 1.72, 0, .99, 1.16, 6])])
def test_consensus(kind, q, feature):
    assert V.category([V.Hit(i, i, 35., 800., np.array(feature), {q}) for i in range(4)]) == kind


def duplicate_frames():
    d = fixture((0,), frames=range(12))
    d["confirmed_instance"] = 0.
    m = np.stack([V.mask(d, i) for i in range(12)]).astype(bool)
    images = d["thumbs"].copy()
    images[:] = cv2.cvtColor(np.array([[[0, 230, 210]]], dtype=np.uint8), cv2.COLOR_HSV2BGR)[0, 0]
    images[:, :, 120:] = (255, 0, 0)
    a, b = m.copy(), m.copy()
    a[7:] = np.roll(a[7:], 120, axis=2)
    b[:5] = False
    group = [dict(nome="egg", m=v, tem=v.any((1, 2)), conferencia=np.empty((0, 2)),
                  recorte=dict(arquivo="orig.npz", parte="m0", lados=[240, 112])) for v in [a, b]]
    d = V.subset(d, [1, 2, 3, 4, 9, 11])
    return images, m, group, d


def test_shadow_track_returns_without_identity_theft(tmp_path):
    images, m, group, d = duplicate_frames()
    for _ in range(2):
        result = V.reconcile(images, group, [("egg", d)], tmp_path, [], print)
        assert len(result) == 1
        ref = tmp_path / result[0]["recorte"]["arquivo"]
        assert ref.name != "orig.npz"
        with np.load(ref, allow_pickle=False) as z:
            np.testing.assert_array_equal(np.unpackbits(z["m0"], axis=1).reshape(m.shape), m)
        np.testing.assert_array_equal(result[0]["m"], m)
    assert len(list(tmp_path.glob("*.npz"))) == 1
    assert not np.array_equal(group[0]["m"], m)


def test_rejected_rival_no_guessed_measurements(tmp_path):
    images, m, group, d = duplicate_frames()
    result = V.reconcile(images, group[:1], [("egg", d)], tmp_path, [], print)[0]
    assert result["tem"][:7].all() and not result["tem"][7:].any()
    # Sparse after-cut masks do not create a transfer.
    assert V.reconcile(images, group, [("egg", d)], tmp_path, [5], print) is group
    d = V.subset(d, [0, 1])
    assert V.reconcile_one(images, group, d) is None


def test_unwritable_cache_preserves_every_original(tmp_path):
    images, m, group, d = duplicate_frames()
    kept = V.reconcile(images, group, [("egg", d)], tmp_path/"absent", [], print)
    assert len(kept) == 2 and all(x is y for x, y in zip(kept, group))
