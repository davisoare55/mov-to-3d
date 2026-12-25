"""Gaussians 4D: conjunto fixo, conjunto móvel com identidade e giro, e vazio onde nada foi visto."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/mov_to_3d_engine"))
import areas_gaussians as G

W, H, N = 160, 96, 12


def turn_y(a):
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def camera(n=N, move=.01):
    return G.Camera(dict(tamanho=[W, H], mundo=dict(rotacao_camera=[np.eye(3).tolist()] * n, focal_px=[150.] * n,
                                                    origem_camera=[[move * i, 0, 0] for i in range(n)])), W, H)


@pytest.fixture(scope="module")
def scene():
    """Parede fixa a 2 m; quadrado texturizado a 1 m que anda, com máscara e profundidade conhecidas."""
    cam, rng = camera(), np.random.default_rng(1)
    texture = cv2.resize(rng.integers(40, 215, (30, 50, 3), np.uint8), (400, 240), interpolation=cv2.INTER_CUBIC)
    skin = cv2.resize(rng.integers(40, 215, (10, 10, 3), np.uint8), (40, 40), interpolation=cv2.INTER_CUBIC)
    frames, depth, masks = [], [], []
    for t in range(N):
        s = np.float32([[1, 0, -100 - .75 * t], [0, 1, -60]])
        f = cv2.warpAffine(texture, s, (W, H), flags=cv2.INTER_LINEAR)
        x = 40 + 2 * t
        f[30:70, x:x+40] = skin
        z, m = np.full((H, W), 2., np.float32), np.zeros((H, W), np.uint8)
        z[30:70, x:x+40], m[30:70, x:x+40] = 1, 1
        frames.append(f); depth.append(z); masks.append(m)
    keys = np.array([0, 4, 8, 11])
    go, back = G.flows(frames)
    return cam, frames, keys, np.stack(depth)[keys], np.stack(masks)[keys], go, back


def test_static_is_on_the_wall_and_matches_the_video(scene):
    cam, frames, keys, depth, masks, go, back = scene
    blocked, _ = G.spread_masks(masks, keys, go, back)
    s = G.static_set(cam, frames, keys, depth, blocked, 3)
    assert len(s["xyz"]) > 500 and np.abs(s["xyz"][:, 2] - 2).max() < .01
    image, cover, _ = G.render(cam, 0, s["xyz"], s["R"], s["scale"], s["color"], s["opacity"])
    ok = (cover > .5) & ~blocked[0]
    assert ok.sum() > 3000 and G.psnr(image, frames[0] / 255., ok) > 20


def test_never_seen_stays_empty(scene):
    """O quadrado parado o tempo todo esconde a parede: ali não pode nascer cenário."""
    cam, frames, keys, depth, masks, go, back = scene
    hidden = [np.zeros((H, W), bool) for _ in keys]
    for h in hidden:
        h[20:80, 30:130] = True
    s = G.static_set(cam, frames, keys, depth, hidden, 3)
    uv, _ = cam.project(s["xyz"], 5)
    assert not ((uv > [45, 30]) & (uv < [110, 70])).all(1).any()


def test_contradicted_piece_is_dropped(scene):
    """Sem a máscara de um quadro-chave, os outros desmentem a pessoa e ela não vira cenário."""
    cam, frames, keys, depth, masks, go, back = scene
    masks = masks.copy()
    masks[1] = 0
    s = G.static_set(cam, frames, keys, depth, [m > 0 for m in masks], 3)
    assert (s["xyz"][:, 2] < 1.5).mean() < .02


def test_missing_mask_is_recovered_from_neighbours(scene):
    *_, keys, depth, masks, go, back = scene
    broken = masks.copy()
    broken[1] = 0
    blocked, full = G.spread_masks(broken, keys, go, back)
    assert blocked[1][masks[1] > 0].mean() > .95
    assert (full[1] > 0)[masks[1] > 0].mean() > .8


def test_same_id_follows_the_same_point(scene):
    cam, frames, keys, depth, masks, go, back = scene
    d = G.dynamic_set(cam, frames, keys, depth, masks, 3, go, back)
    assert len(np.unique(d["label"])) == 1
    whole = (d["state"] > 0).all(0)
    assert whole.sum() > 60
    truth = np.array([[(2 * t) / 150 + .01 * t, 0, 0] for t in range(N)])     # imagem mais câmera, a 1 m
    miss = np.linalg.norm(d["xyz"][:, whole] - d["xyz"][:1, whole] - truth[:, None], axis=2)
    assert np.median(miss[-1]) < .01
    assert set(np.unique(d["state"])) <= {G.ABSENT, G.SEEN, G.GUESSED}
    assert np.isnan(d["xyz"][d["state"] == G.ABSENT]).all()
    assert not d["measured"][[t for t in range(N) if t not in keys]].any()    # entre chaves é estimado


def test_rotation_per_frame():
    rng, n = np.random.default_rng(2), 5
    p = np.column_stack((rng.uniform(-.2, .2, (80, 2)), .05 * rng.normal(size=80)))
    xyz = np.stack([p @ turn_y(.1 * t).T + [0, 0, 2] for t in range(n)])
    out = G.rotations(None, xyz, np.ones((n, 80), np.uint8), np.zeros(80, int), np.zeros(80, int))
    angle = np.arctan2(out[-1, :, 0, 2], out[-1, :, 0, 0])
    assert np.allclose(out[0], np.eye(3)) and abs(np.median(angle) - .4) < .08
    assert np.allclose(np.linalg.det(out.reshape(-1, 3, 3)), 1)


def test_ply_roundtrip(tmp_path):
    R = np.stack([turn_y(.3), np.eye(3)])
    s = dict(xyz=np.array([[1., 2, 3], [4, 5, 6]]), R=R, scale=np.full((2, 3), .01), color=np.array([[.1, .5, .9]] * 2), opacity=np.full(2, .95))
    G.save_ply(tmp_path / "a.ply", s)
    head, body = (tmp_path / "a.ply").read_bytes().split(b"end_header\n")
    rows = np.frombuffer(body, "<f4").reshape(2, 14)
    assert b"element vertex 2" in head and np.allclose(rows[:, :3], s["xyz"])
    assert np.allclose(rows[0, 3:6] * .28209479177387814 + .5, [.9, .5, .1], atol=1e-6)      # vídeo é BGR, arquivo é RGB
    assert np.allclose(np.exp(rows[:, 7:10]), .01) and np.allclose(G.matrix(rows[:, 10:]), R, atol=1e-6)


def test_motion_masks_preserve_nearer_people():
    masks=np.zeros((1,H,W),np.uint8)
    masks[0,48,80]=1
    depth=np.full((1,H,W),2.1)
    wall=[[-.4,-.3,2],[.4,-.3,2],[.4,.3,2],[-.4,.3,2]]
    d=dict(mundo=dict(tomada=[0]),tamanho=[W,H],focal_px=150,areas=dict(
        wall=dict(tipo="superficie",estado=["medida"],fixo=[dict(tomada=0,estado="fixo",vertices=wall)]),
        dot=dict(tipo="ponto",estado=["medida"],centro=[[.1,0,1]],fixo=[dict(tomada=0,estado="movel")])))
    assert G.classified_masks(d,camera(),[0],masks)["movel"]>0
    assert G.classified_masks(d,camera(),[0],masks,depth)["fixo"]>0
    assert masks[0,48,80]==1 and masks[0,48,95]==2
    assert depth[0,48,80]==depth[0,48,95]==2.1 and depth[0,48,70]==2.


def test_return_with_new_local_id_and_crossing():
    groups=np.zeros((5,40,80),np.uint8)
    frames=np.zeros((5,40,80,3),np.uint8)
    for t in range(5):
        x=5+12*t
        if t!=2:
            groups[t,1:19,x:x+18]=1+t
            frames[t,1:19,x:x+18]=[20,200,40]
        x=53-12*t
        groups[t,21:39,x:x+18]=8-t
        frames[t,21:39,x:x+18]=[20,30,200]
    ids,recovered=G.track_masks(frames,np.arange(5),groups)
    assert ids[0,10,10]==ids[4,10,60]!=ids[4,30,10]==ids[0,30,60]
    assert len(recovered)==1 and recovered[0]["retorno"]==3
    assert not ids[2,:20].any()
    # Mesma cor e forma de dois lados após uma ausência: nada de forçar a união.
    frames[groups>0]=[20,30,200]
    groups[2]=0
    ids,recovered=G.track_masks(frames,np.arange(5),groups)
    assert not recovered and not set(ids[1][ids[1]>0]) & set(ids[3][ids[3]>0])


def test_color_fit_validation_and_rollback(scene):
    cam,frames,keys,depth,masks,go,back=scene
    s=G.static_set(cam,frames,keys,depth,[m>0 for m in masks],3)
    d=G.dynamic_set(cam,frames,keys,depth,masks,3,go,back)
    s["color"] *= .7
    d["color"] *= .7
    info=G.fit_colors(cam,frames,keys,s,d)
    assert info["aplicado"] and set(info["validacao"]).isdisjoint(keys)
    for before,after in info["erro_quadratico_antes_depois"]:
        assert after<before
    previous=s["color"].copy()
    corrupted=[np.full_like(f,255 if i in keys else 0) for i,f in enumerate(frames)]
    assert not G.fit_colors(cam,corrupted,keys,s,d)["aplicado"]
    np.testing.assert_array_equal(s["color"],previous)


def test_residue_never_creates_a_person():
    groups=np.zeros((3,40,80),np.uint8)
    groups[[0,2],10:35,20:40]=1
    frames=np.zeros((3,40,80,3),np.uint8)
    frames[:,10:35,20:40]=[20,180,220]
    blocked=groups>0
    G.exclude_residue(frames,[0,1,2],groups,blocked)
    assert blocked[1,20,30] and not groups[1].any() and not blocked[1,10,65]


def test_occlusion_does_not_connect_different_people():
    masks=np.zeros((3,40,80),np.uint16)
    masks[0,10:35,20:40]=1
    masks[2,10:35,20:40]=2
    zero=np.zeros((40,80,2),np.float32)
    blocked,full=G.spread_masks(masks,[0,1,2],[zero,zero],[zero,zero])
    assert blocked[1][20,30] and not full[1].any()
    masks[2,10:35,20:40]=1
    _,full=G.spread_masks(masks,[0,1,2],[zero,zero],[zero,zero])
    assert full[1,20,30]==1


def test_color_gap_requires_visible_pixels_and_respects_other_masks():
    groups=np.zeros((4,60,80),np.uint16)
    frames=np.zeros((4,60,80,3),np.uint8)
    for t in (0,1,3):
        frames[t,10:44,20:45]=[10,50,220]
    groups[[0,3],10:44,20:45]=1
    groups[1,10:20,20:45]=2
    visible=groups.copy()
    G.exclude_residue(frames,np.arange(4),groups,[np.zeros((60,80),bool) for _ in frames],visible)
    assert visible[1,25,25]==1 and visible[1,15,25]==2
    assert not visible[2].any()
