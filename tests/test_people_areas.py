import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"/"mov_to_3d_engine"))
from areas_people import associate


def test_cross_and_disappear():
    def person(x):
        return (np.array([[x,0.],[x+10,10.]]),)
    rows = [[person(i*3),person(25-i*3)][::(-1)**i] for i in range(9)]
    tracks = associate(rows+[[]]*7+rows[:3],4)
    assert list(map(len,tracks)) == [9,9,3,3]
    assert tracks[0][-1][1][0][0,0] == 24
    assert associate([[],[]],2)==[]


def test_inferred_feet_do_not_merge_two_people():
    def pose(x,feet):
        p = np.full((33,2),[float(x),20.])
        p[11,0]-=50
        p[12,0]+=50
        p[28]=[feet,3000]
        return (p,)
    rows=[[pose(80,3000),pose(400,-3000)][::(-1)**i] for i in range(5)]
    tracks=associate(rows,2)
    assert [len(t) for t in tracks]==[5,5]
    for t in tracks:
        assert np.ptp([r[0][0,0] for _,r in t])==0


def test_portrait_windows_return_to_full_frame():
    from areas_people import portrait_windows, restore_face
    xyz = np.array([[.25,.75,-.1]])
    for x,y,s,flip in portrait_windows(540,960):
        assert x+s <= 540 and y+s <= 960
        p, = restore_face(xyz,x,y,s,flip)
        np.testing.assert_allclose(p, [[405 if flip else 135, y+(135 if flip else 405), -54]])
    np.testing.assert_allclose(xyz, [[.25,.75,-.1]])
