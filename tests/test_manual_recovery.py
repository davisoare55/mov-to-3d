import cv2
import numpy as np
import pytest

from areas_manual_recovery import ManualRecovery
from areas_solve import Lens, solve_point, solve_surface

cv2.setNumThreads(1)


def texture(seed):
    rng = np.random.default_rng(seed)
    large = rng.integers(28,245,(32,36),dtype=np.uint8)
    glyph = cv2.resize(large,(144,128),interpolation=cv2.INTER_CUBIC)
    return glyph


def media(*, twin=False):
    genuine, rival = texture(71), texture(199)
    origins = [(50+2*i,73) for i in range(8)] + [None]*6
    origins += [(229+2*(i-14),98) for i in range(14,24)]
    origins += [(45+2*(i-24),65) for i in range(24,30)]
    frames, centers = [], np.full((len(origins),2),np.nan)
    ref = np.float32([[0,0],[144,0],[144,128],[0,128]])
    for i, loc in enumerate(origins):
        canvas=np.full((260,440),17,np.uint8)
        if i in range(8,14):
            # The identically sized competitor occupies the old location during the loss.
            canvas[73:201,64:208]=rival
        if loc is not None:
            x,y=loc
            shift = np.float32([[0,0],[3,2],[0,6],[1,-2]]) if i>=14 else np.zeros((4,2),dtype=np.float32)
            H = cv2.getPerspectiveTransform(ref,ref+np.float32([x,y])+shift)
            if twin and i in range(14,23):
                for offset in (0,195):
                    canvas[98:226,35+offset:179+offset]=genuine
            else:
                cv2.warpPerspective(genuine,H,(440,260),canvas,flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_TRANSPARENT)
                centers[i]=cv2.perspectiveTransform(np.float32([[[72,64]]]),H)[0,0]
                if i in (18,19):
                    # Occlude the marked pixel only; the plane retains support around it.
                    a,b=np.round(centers[i]).astype(int)
                    canvas[b-16:b+17,a-16:a+17]=25
        frames.append(canvas)
    return frames, centers


def supported(result):
    return np.flatnonzero(np.asarray(result.states) != "ausente")


def test_point_does_not_attach_to_a_rival_or_interpolate_across_occlusion():
    frames, centers = media()
    result=ManualRecovery(frames,1.,[24]).point([(0,*centers[0])])
    assert result.states[0]=="marcada"
    assert result.states[8:14]==["ausente"]*6
    assert result.states[14]=="recuperada"
    assert result.states[18:20]==["ausente"]*2
    assert result.states[20]=="recuperada"
    assert result.states[24:]==["ausente"]*6
    good=supported(result)
    assert len(good)==16
    assert np.linalg.norm(result.position[good]-centers[good],axis=1).max() < 1.0
    lens=Lens((440,260),440)
    lens.cuts=[24]
    row=solve_point(dict(n=30,size=(440,260)),lens,[(0,*centers[0])],evidence=result)
    assert not np.isfinite(row["pontos3d"][8:14]).any()
    assert row["recuperacao"]["ligadas"]==2


def test_surface_returns_with_perspective_but_stops_at_cut():
    frames,_=media()
    result=ManualRecovery(frames,1.,[24]).surface(0,(50,73,144,128))
    assert result.states[8:14]==["ausente"]*6
    assert result.states[14]=="recuperada"
    assert result.states[18:20]==["medida"]*2
    assert result.states[24:]==["ausente"]*6
    assert result.report["ligadas"]==1
    assert len(supported(result))==18
    lens=Lens((440,260),440)
    lens.cuts=[24]
    row=solve_surface(dict(tracks=np.empty((0,30,2))),lens,0,(50,73,144,128),evidence=result)
    assert row["estado"][14]=="recuperada"
    assert row["erro_px"][14] < 2
    assert not np.isfinite(row["obs"][:,8:14]).any()


@pytest.mark.parametrize("plane", [True,False])
def test_twin_competitors_are_ambiguous(plane):
    frames,centers=media(twin=True)
    job=ManualRecovery(frames,1.,[24])
    result=job.surface(0,(50,73,144,128)) if plane else job.point([(0,*centers[0])])
    assert result.states[14:23]==["ausente"]*9
    assert result.states[23]=="recuperada"


def test_exit_and_return_uses_pixels_of_original_video():
    frames, centers = media()
    shrink=.5
    scaled=[cv2.resize(v,None,fx=shrink,fy=shrink,interpolation=cv2.INTER_AREA) for v in frames]
    result=ManualRecovery(scaled,shrink,[24]).point([(0,*centers[0])])
    assert result.states[14]=="recuperada"
    assert np.linalg.norm(result.position[14]-centers[14])<2.


def test_areas_dispatch_and_off_skip_image_loading():
    from areas import solve
    from areas_options import Options
    from areas_targets import select_targets

    frames, centers = media()
    offsets=np.array([(i,j) for i in (-15,-7,0,7,15) for j in (-14,-4,4,14)])
    tracks=np.full((len(offsets),len(frames),2),np.nan)
    for f in range(8):
        tracks[:,f]=centers[f]+offsets
    data=dict(size=np.array([440,260]), n=len(frames), first=0, fps=30, tracks=tracks,
              cls=np.zeros(len(tracks),int),face=np.full((len(frames),468,3),np.nan))
    boxes=[(0,50,73,144,128)]
    anchors=[[(0,*centers[0])]]

    def unread():
        pytest.fail("off read images")

    old=solve(data,areas=(),focal=440,surfaces=boxes,points=anchors,cuts=[24],read=unread,
              options=Options(recovery="off"))
    new=solve(data,areas=(),focal=440,surfaces=boxes,points=anchors,cuts=[24],read=lambda:(frames,1.))
    for name in ("Ponto_1","Superficie_1"):
        column=new["areas"][name]
        assert "recuperacao" not in old["areas"][name]
        assert old["areas"][name]["estado"][14] == "estimada"
        assert column["estado"][14] == "recuperada"
        assert column["recuperacao"]["eventos"][0]["estado"] == "aceita"
        assert column["recuperacao"]["eventos"][0]["retorno"] == 14
        assert column["estado"][8:14] == ["ausente"]*6
        assert column["estado"][24:] == ["ausente"]*6
    assert new["areas"]["Superficie_1"]["estado_2d"][14] == "recuperada"
    targets = select_targets(new, [{"id":"Ponto_1"},{"id":"Superficie_1"}])
    for target in targets:
        assert target["estados"][14] == "recuperada"
        assert np.isfinite(target["xyz"][14]).all()
        assert target["estados"][8:14] == ["ausente"]*6



def test_anonymous_competitor_does_not_restart_a_planar_track():
    frames, centers = media()
    offsets=np.array([(i,j) for i in (-15,-7,0,7,15) for j in (-14,-4,4,14)])
    n=len(frames)
    tracks=np.full((2*len(offsets),n,2),np.nan)
    for f in range(8):
        tracks[:len(offsets),f]=centers[f]+offsets
    for f in range(8,14):
        tracks[len(offsets):,f]=centers[7]+[f-8,0]+offsets
    lens=Lens((440,260),440)
    lens.cuts=[24]
    data=dict(size=np.array([440,260]),n=n,tracks=tracks,cls=np.zeros(len(tracks),int))
    legacy_plane=solve_surface(data,lens,0,(50,73,144,128))
    legacy_point=solve_point(data,lens,[(0,*centers[0])])
    assert legacy_plane["estado"][9:14]==["medida"]*5
    assert legacy_point["estado"][8:13]==["textura"]*5
    track=ManualRecovery(frames,1.,[24])
    assert track.surface(0,(50,73,144,128)).states[8:14]==["ausente"]*6
    assert track.point([(0,*centers[0])]).states[8:14]==["ausente"]*6


def test_point_zoom_contract_keeps_one_coordinate_per_frame():
    from areas_zoom import to_contract
    restored=to_contract(dict(tipo="ponto",estado=["marcada","ausente","recuperada"],
                              pontos2d=np.array([[20,25],[np.nan,np.nan],[25,20]])),
                         [1,1.2,2],np.array([20,20]))
    np.testing.assert_allclose(restored["pontos2d"],[[20,25],[np.nan,np.nan],[30,20]])
