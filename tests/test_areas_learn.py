"""Aprendizado 4D: desenho na placa, vida curta e movimento entre quadros."""
import sys
from pathlib import Path
import cv2
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "mov_to_3d_engine"))
torch = pytest.importorskip("torch")
GPU = "mps" if torch.backends.mps.is_available() else "cuda"
if GPU == "cuda" and not torch.cuda.is_available():
    pytest.skip("precisa da placa de vídeo", allow_module_level=True)
import areas_film as F
import areas_gaussians as G
import areas_learn as L


def camera(n=9, w=64, h=48):
    return G.Camera(dict(tamanho=[w, h], mundo=dict(rotacao_camera=[np.eye(3).tolist()]*n, origem_camera=[[.01*t, 0, 0] for t in range(n)], focal_px=[60.]*n)), w, h)


def cloud(k=300, seed=0):
    r = np.random.default_rng(seed)
    q = G.matrix(r.normal(size=(k, 4)) / 1)
    return dict(xyz=np.column_stack((r.uniform(-1, 1, k), r.uniform(-.8, .8, k), r.uniform(1.5, 3, k))), R=np.linalg.qr(q)[0], scale=r.uniform(.01, .08, (k, 3)),
                color=r.uniform(.1, .9, (k, 3)), opacity=r.uniform(.3, .9, k))


def test_mesma_imagem_e_gradiente_em_qualquer_placa():
    """O Windows (NVIDIA ou processador) precisa desenhar e aprender igual ao Metal do Mac."""
    out = []
    for dev in (GPU, "cpu"):
        view, scene = L.Views(camera(), dev), L.Scene(cloud(3000), None, dev)
        image, cover = L.draw(view, 2, *scene.at(2))
        (image * torch.linspace(0, 1, 64, device=dev)[None, :, None] + cover[..., None]).sum().backward()
        weight = L.draw(view, 2, *(x.detach() for x in scene.at(2)), weight=True)
        out.append(dict({k: v.grad.cpu().numpy() for k, v in scene.p.items()}, imagem=image.detach().cpu().numpy(), peso=weight.cpu().numpy()))
    for k, a in out[0].items():
        assert np.abs(a - out[1][k]).max() <= 2e-4 * max(1., np.abs(a).max()), k


@pytest.mark.skipif(GPU != "cuda" or not torch.version.cuda, reason="só em placa NVIDIA")
def test_desenho_rapido_liga_na_nvidia():
    """Sem ele tudo funciona, só que muito mais devagar, e ninguém percebe."""
    import areas_cuda
    assert areas_cuda.ready()


def test_media_7x7_e_gradiente():
    x = torch.rand(1, 1, 40, 50, device=GPU, requires_grad=True)
    y = L.box(x)
    y.square().sum().backward()
    c = x.detach().cpu().double().requires_grad_()
    z = torch.nn.functional.avg_pool2d(c, 7, 1)
    z.square().sum().backward()
    assert abs(y.detach().cpu() - z.detach()).max() < 1e-3 and abs(x.grad.cpu() - c.grad).max() < 1e-2


def test_vida_curta_anda_e_some():
    one = {k: v[:1] for k, v in cloud().items()}
    one["opacity"] = np.array([.9])
    b = dict(one, v=np.array([[.1, 0, 0]]), born=np.array([4.]), life=np.array([1.]), label=np.array([1]))
    s = L.Scene(cloud(), b, GPU)
    at = lambda t: [x[300:301].detach().cpu().numpy() for x in s.at(t)]
    assert at(5)[0][0, 0] - at(4)[0][0, 0] == pytest.approx(.1, abs=1e-4)
    assert at(4)[4][0] > at(5)[4][0] > 0
    assert s.at(8)[4][300:].sum() == 0


def test_treino_melhora_quadro_fora_da_conta():
    """Um quadrado claro atravessa um cenário parado; o quadro 5 nunca entra no treino."""
    n, w, h = 11, 64, 48
    cam = camera(n, w, h)
    r = np.random.default_rng(1)
    import cv2
    wall = cv2.resize(r.integers(40, 200, (12, 16, 3)).astype(np.uint8), (w, h), interpolation=cv2.INTER_CUBIC)
    patch = cv2.resize(r.integers(90, 255, (5, 4, 3)).astype(np.uint8), (12, 14), interpolation=cv2.INTER_CUBIC)
    frames, mask = [], np.zeros((n, h, w), np.uint8)
    for t in range(n):
        f = wall.copy()
        x = 10 + 3*t
        f[18:32, x:x+12] = patch
        mask[t, 18:32, x:x+12] = 1
        frames.append(f)
    cam.C[:] = 0
    keys = np.array([0, 5, 10])
    M = F.Motion(cam, frames, keys, np.where(mask[keys] > 0, 1.5, 3.).astype(np.float32), mask)
    static = L.seeds(cam, frames, 0, np.full((h, w), 3., np.float32), np.ones((h, w)) > 0, 2, 1, mask[0])
    B = M.births([5])
    assert 5 not in B and len(B) >= 4
    seed = L.merge([L.seeds(cam, frames, t, M.at(t), mask[t] > 0, 2, 2, mask[t], M.speed(t)) for t in B])
    ln = L.Learner(cam, frames, static, seed, [5], 200)
    before = L.score(ln.scene, ln.view, frames, [5])[0][1]
    for _ in range(200):
        ln.step()
    after = L.score(ln.scene, ln.view, frames, [5])[0][1]
    assert after > before + 1 and after > 20
    out = ln.scene.arrays(cam)
    assert (np.diff(out["brief"]["born"]) >= 0).all() and out["brief"]["life"].max() <= 12.01


def still_scene(n=24, w=64, h=48):
    """Parede parada, câmera andando de lado, um bloco que anda por conta própria e outro parado."""
    f, z = 60., 2.
    cam = G.Camera(dict(tamanho=[w, h], mundo=dict(rotacao_camera=[np.eye(3).tolist()]*n, origem_camera=[[.01*t, 0, 0] for t in range(n)], focal_px=[f]*n)), w, h)
    r = np.random.default_rng(1)
    wall = cv2.GaussianBlur(r.uniform(0, 255, (h, 4*w, 3)).astype(np.float32), (0, 0), 1.2)
    wall = ((wall - wall.min()) / np.ptp(wall) * 255).astype(np.uint8)
    frames, mask = [], np.zeros((n, h, w), np.uint8)
    for t in range(n):
        M = np.array([[1, 0, -w - .01*t*f/z], [0, 1, 0]])
        im = cv2.warpAffine(wall, M, (w, h))
        x = min(8 + t, w - 14)                      # anda contra a câmera
        im[28:44, x:x+14] = wall[2:18, 10:24]
        mask[t, 28:44, x:x+14] = 1
        mask[t, 4:24, 36:56] = 1                    # "pessoa" parada: mesma textura da parede
        frames.append(im)
    return cam, frames, mask, np.full((h, w), z, np.float32)


def test_parado_dentro_da_mascara_vira_cenario():
    cam, frames, mask, depth = still_scene()
    keys = np.arange(0, 24, 4)
    M = F.Motion(cam, frames, keys, np.stack([depth]*len(keys)), mask)
    calm = M.still(12)
    assert calm[8:20, 40:52].mean() > .9
    assert calm[30:42, 22:32].mean() < .1
    assert not calm[mask[12] == 0].any()


def test_quem_posa_e_depois_anda_nao_vira_cenario():
    cam, frames, mask, depth = still_scene(100)
    # o bloco "parado" (mesma textura da parede) sai do lugar só a partir do quadro 50
    r = np.random.default_rng(7)
    skin = cv2.resize(r.integers(0, 255, (6, 6, 3)).astype(np.uint8), (20, 20), interpolation=cv2.INTER_CUBIC)
    for t, im in enumerate(frames):
        im[28:44] = im[24:25]
        x = int(round(36 - .3*t)) if t < 50 else 21 + t - 50
        mask[t] = 0
        if x <= 44:
            im[4:24, x:x+20] = skin
            mask[t, 4:24, x:x+20] = 1
    M = F.Motion(cam, frames, np.arange(0, 100, 10), np.stack([depth]*10), mask)
    on = mask[15] > 0
    assert M.still(15, far=())[on].mean() > .7          # olhando só de perto, engana
    assert M.still(15, far=(40, 55))[on].mean() < .2


def test_instante_sem_nada_se_mexendo_nao_quebra():
    cam, frames, mask, depth = still_scene()
    M = F.Motion(cam, frames, np.arange(0, 24, 4), np.stack([depth]*6), mask)
    s = L.seeds(cam, frames, 12, M.at(12), np.zeros_like(mask[12]) > 0, 3, 4, mask[12], M.speed(12))
    assert len(s["born"]) == 0 and s["v"].shape == (0, 3)
    learner = L.Learner(cam, frames, cloud(), s, rounds=4)
    assert learner.count()[1] == 0
    learner.step()
    learner.add(s)
    assert learner.count()[1] == 0
    new = L.seeds(cam, frames, 12, M.at(12), mask[12] > 0, 3, 4, mask[12], M.speed(12))
    learner.add(new)
    for _ in range(3):
        learner.step()
    learner.prune()
    assert learner.count()[1] > 0


def test_quadros_de_conferencia_e_controle():
    hold = F.held(100, 5)
    assert hold == [*range(3, 8), *range(53, 58)] and F.held(100, 0) == [] and len(F.held(100, 1)) == 10
    ramp = [np.full((4, 4, 3), 2*t, np.uint8) for t in range(100)]
    assert min(F.between(ramp, hold).values()) > 60          # variação linear: a média dos vizinhos acerta tudo
    m = F.Motion.__new__(F.Motion)
    m.n, m.mask, m.go = 100, np.zeros((100, 4, 4)), []
    assert not set(m.births(hold)) & set(hold)


def test_outline_between_two_frames_sits_in_the_middle():
    import areas_film as F
    a, b = (np.zeros((40, 60), np.uint8) for _ in range(2))
    a[10:30, 10:30] = 1
    b[10:30, 16:36] = 1
    x = np.flatnonzero(F.halfway(a, b, .5)[20])
    assert abs(x.min() - 13) <= 1 and abs(x.max() - 32) <= 1
    assert not F.halfway(a, b * 0, .6).any() and F.halfway(a, b * 0, .4).any()


def test_hidden_gaussian_weighs_nothing_and_a_dark_one_still_counts():
    import areas_raster as A
    G = torch.tensor([[8., 8, .02, 0, .02, .999], [8, 8, .02, 0, .02, .9], [24, 8, .02, 0, .02, .9]], device=GPU)
    color = torch.tensor([[1., 1, 1], [.2, .9, .1], [0, 0, 0]], device=GPU)
    cols, rows = -(-32 // A.TILE), -(-16 // A.TILE)
    first = torch.arange(cols * rows + 1, dtype=torch.int32, device=GPU) * 3
    items = torch.tensor([0, 1, 2], dtype=torch.int32, device=GPU).repeat(cols * rows)
    score = A.weigh(G, color, (first, items, cols), 32, 16).cpu().numpy()
    # Mesma largura deixa o segundo visível nas bordas. Confira contra composição em CPU.
    y, x = np.mgrid[:16,:32]
    alpha = []
    for cx,cy,xx,_,yy,o in G.cpu().numpy():
        e = xx*(x-cx)**2 + yy*(y-cy)**2
        alpha.append(np.where(e<9.2,np.minimum(.995,o*np.exp(-e/2)),0))
    def render(skip):
        img = np.zeros((16,32,4))
        for j in reversed(range(3)):
            if j != skip:
                img += alpha[j][...,None]*(np.r_[color[j].cpu().numpy(),1.] - img)
        return img
    ref = [np.square(render(-1)-render(j)).sum() for j in range(3)]
    np.testing.assert_allclose(score, ref, rtol=.01)
    # Ponto menor atrás da região opaca, sem bordas expostas.
    G[1,2] = G[1,4] = .2
    score = A.weigh(G, color, (first, items, cols), 32, 16).cpu().numpy()
    assert score[0] > 8 * score[1] and score[2] > 8 * score[1]
