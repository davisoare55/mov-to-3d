import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'/'mov_to_3d_engine'))
import cv2
import numpy as np
import areas_masks as M
import areas_target as T


def test_view_bounds():
    rng=np.random.default_rng(3)
    for a in (rng.random((65,51))>.8,np.zeros((70,60),bool),np.eye(40,dtype=np.uint8)):
        for m in (a,a[::2,::-1],a.T):
            assert M.bounds(m)==cv2.boundingRect(m.astype(np.uint8))
    assert not T.on_face(np.zeros((8,9),bool), np.array([0,0]))


def test_distinct_single_frame_access():
    class Sequence:
        def __init__(self,m):self.m=m
        def __getitem__(self,i):
            assert np.ndim(i)==0
            return self.m[i]
    a=np.zeros((60,32,32),bool)
    a[:,4:20,4:20]=True
    b=np.roll(a,12,axis=2)
    for k in (0,29,30,31,60):
        x=b.copy()
        x[:k]=a[:k]
        def row(m):
            return dict(nome='can',m=Sequence(m),tem=np.ones(60,bool),conferencia=[0])
        old=np.median((a & x).sum((1,2))/np.minimum(a.sum((1,2)),x.sum((1,2))))
        assert len(T.distinct([row(a),row(x)]))==2-int(old>.7)
    assert np.isnan(M.containment(a[0],~np.ones_like(a[0])))


def test_near_matches_full_scan_at_cuts_and_after_updates():
    from areas_round import Map
    m=Map.__new__(Map)
    n=900
    m.ok=np.random.default_rng(133).random(n)>.35
    m.shot=np.searchsorted([1,43,240,770,899],np.arange(n),'right')
    for g in range(n):
        m.ok[g]=True
        for reach in (1,2,3,12):
            k=np.flatnonzero(m.ok & (m.shot==m.shot[g]))
            k=k[(np.abs(k-g)<=reach) & (k!=g)]
            assert m.near(g,reach)==list(k[np.argsort(np.abs(k-g))])


def test_rotation_trigger_checks_new_links_only():
    from areas_round import Map,yaw
    class Links(dict):
        def items(self):raise AssertionError('varredura do histórico')
    m=Map.__new__(Map)
    m.ok=np.zeros(9,bool)
    m.shot=np.zeros(9,int)
    m.keys=[0]
    m.hits=np.zeros(9)
    m.R=np.zeros((9,3,3))
    m.t=np.zeros((9,3))
    m.edges=Links({(0,1):(.9,50)})
    adjusted=[]
    m.even=lambda:adjusted.append(1)
    pose=dict(R=np.eye(3),t=np.zeros(3),soma=40)
    for g,(angle,weight) in enumerate(((0.,20),(.35,45),(.01,30)),2):
        m.add(g,pose,[(weight,0,yaw(np.array(angle)),np.zeros(3))],{})
    assert len(adjusted)==1


def test_fast_mask_geometry_matches_reference():
    from areas_way import Same
    import areas_dense as dense

    rng = np.random.default_rng(14)
    for shape in [(1, 1), (2, 7), (73, 115), (70, 64)]:
        for density in (0., .01, .5, 1.):
            a = rng.random(shape) < density
            for mask in (a, a.T, a[::-1, ::2], a.astype(np.uint8)*255, a.astype(float)):
                original = mask.copy()
                center, size = Same.spot(mask)
                y, x = np.nonzero(mask)
                assert size == np.sqrt(len(x))
                if len(x):
                    np.testing.assert_array_equal(center, [x.mean(), y.mean()])
                    np.testing.assert_array_equal(dense.contour_only(mask), dense.measure(mask)["contorno"])
                else:
                    assert np.isnan(center).all()
                np.testing.assert_array_equal(mask, original)


def test_outline_keeps_unmeasured_frames():
    masks = np.zeros((3, 19, 31), bool)
    masks[1, 3:9, 5:11] = True
    poly = T.outline(masks, .5)
    assert np.isnan(poly[[0, 2]]).all()
    assert np.isfinite(poly[1]).all()


def test_subpixel_peak_is_bounded_and_rejects_bad_neighborhoods():
    from areas_way import Trace
    y, x = np.mgrid[-1:2, -1:2]
    q = .9 - .2*(x-.25)**2 - .2*(y+.125)**2
    np.testing.assert_allclose(Trace._peak(q, (1, 1)), [1.25, .875])
    for a in (np.ones_like(q), q*0 + np.nan, .8-.1*x*x+.1*y*y, q[::-1]*0-1):
        np.testing.assert_array_equal(Trace._peak(a, (1, 1)), [1, 1])
    np.testing.assert_array_equal(Trace._peak(q, (0, 0)), [0, 0])


def test_trace_rejects_absent_target_and_refines_translation():
    from areas_way import Trace
    rng = np.random.default_rng(93)
    frame = cv2.GaussianBlur(rng.integers(0, 256, (128, 128, 3), dtype=np.uint8), (9, 9), 1.6)
    shifted = cv2.warpAffine(frame, np.float32([[1, 0, .5], [0, 1, -.5]]), (128, 128))
    t = Trace(None, [frame, shifted, np.zeros_like(frame)])
    mask = np.zeros((128, 128), bool)
    mask[56:72, 56:72] = True
    t.keep(0, mask)
    assert t.find(2, [63.5, 63.5], 16, 2.) is None
    at, _ = t.find(1, [63.5, 63.5], 16, 2.)
    assert np.linalg.norm(at - [64, 63]) < .35
