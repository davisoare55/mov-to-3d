from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "mov_to_3d_engine"))
import areas_blocks as B
import areas_sensor as S


def test_concurrent_read_and_eviction():
    a = np.random.default_rng(15).integers(0,256,(61,32,32,3),dtype=np.uint8)
    b = B.Blocks(a[0], a[0].nbytes*3, 2)
    for f in a:
        b.append(f)
    order = np.random.default_rng(42).permutation(len(a))
    with ThreadPoolExecutor(3) as pool:
        out = list(pool.map(b.__getitem__,order,timeout=5))
    np.testing.assert_array_equal(out,a[order])
    np.testing.assert_array_equal(b[::-3],a[::-3])
    assert len(b.blocks) == 2
    assert S.digest_stream(b) == S.digest(*a)
    b[-1] = a[0]
    np.testing.assert_array_equal(b[-1],a[0])
    with pytest.raises(IndexError):
        b[len(b)]
    with pytest.raises(ValueError):
        b.append(a[0,:1])
    b.file.close()


def test_disk_full_and_truncated(monkeypatch):
    a = np.ones((10,10),np.uint8)
    b = B.Blocks(a)
    with monkeypatch.context() as m:
        m.setattr(B.shutil,"disk_usage",lambda p: SimpleNamespace(free=100))
        with pytest.raises(OSError,match="Espaço"):
            b.append(a)
    assert len(b)==0
    b.append(a)
    b.file.truncate(2)
    with pytest.raises(OSError, match="parcial"):
        b[0]
    b.file.close()


def test_decode_and_track(tmp_path,monkeypatch):
    video=tmp_path/"pan.mp4"
    w=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*"mp4v"),30,(128,96))
    a=np.random.default_rng(77).integers(0,256,(96,128,3),np.uint8)
    for i in range(48):
        w.write(np.roll(a,i,axis=1))
    w.release()
    monkeypatch.setattr(B.sys,"platform","darwin")
    orig=S.load_frames(video,0,0,128,timing=True)
    assert isinstance(orig[0],list)
    monkeypatch.setattr(B,"LIMIT",1)
    initial=B.Blocks.__init__
    def tiny(self,frame):
        initial(self,frame,2*frame.nbytes,2)
    monkeypatch.setattr(B.Blocks,"__init__",tiny)
    new=S.load_frames(video,0,0,128,timing=True)
    assert isinstance(new[0],B.Blocks)
    for x,y in zip(orig,new,strict=True):
        np.testing.assert_array_equal(x,y)
    def run(frames):
        qa={}
        cv2.setRNGSeed(5)
        result=S.point_lens(frames,np.zeros((48,96,128),np.uint8),12,diagnostics=qa)
        return (*result,*qa.values())
    for x,y in zip(run(orig[0]),run(new[0]),strict=True):
        np.testing.assert_array_equal(x,y)
    assert len(new[0].blocks)<=2


def test_unknown_count_and_queue(monkeypatch):
    monkeypatch.setattr(B.sys,"platform","darwin")
    monkeypatch.setattr(B,"LIMIT",512)
    frames = []
    for i in range(150):
        frames=B.append_frame(frames,np.full((8,8),i,np.uint8))
    with ThreadPoolExecutor(3) as pool:
        assert B.map_frames(pool,lambda im:int(im[0,0]),frames)==list(range(150))
    frames.file.close()
