from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "src" / "mov_to_3d_engine"))
import areas_forearm
import areas_grip as grip
from areas import partial_scales


def disc(shape, x, y, r):
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    return (np.hypot(xx - x, yy - y) <= r).astype(np.uint8)


def test_palma_ignora_o_antebraco():
    mask = disc((200, 200), 60, 60, 30)
    mask[60:200, 50:72] = 1
    at, radius = grip._palm(mask, 1.)
    assert np.hypot(*(at - 60.5)) < 4 and abs(radius - 30) < 3


def test_deteccao_minuscula_sai_da_sequencia():
    masks = {i: disc((200, 200), 100, 100, 30) for i in range(12)}
    hand = np.random.default_rng(1).uniform(0, 1, (21, 2))
    hand = (hand - hand.min(0)) / np.ptp(hand, axis=0)
    points = {i: 40 + hand * 110 for i in range(12)}
    points[0] = 90 + hand * 15
    kept = grip._sound(points, masks, 1.)
    assert sorted(kept) == list(range(1, 12))


def test_caixa_segue_a_palma_antes_da_primeira_leitura():
    hand = np.array([[x, y] for x in (0, 50, 100) for y in range(7)], float)
    hand[:, 1] *= 100 / 6
    masks = {i: disc((400, 400), 100 + 10 * i, 200, 30) for i in range(10)}
    points = {i: hand + [50 + 10 * i, 150] for i in range(4, 10)}
    box = grip._boxes(points, masks, 1., range(10), (400, 400))
    assert abs(box[0, 0] - 100) < 12 and abs(box[0, 1] - 200) < 4 and abs(box[0, 2] - 190) < 6


def test_le_todo_quadro_sem_deteccao_e_poucos_em_linha_reta():
    ids = np.arange(20)
    seen = {i: np.ones((21, 2)) * i for i in range(20) if i not in (4, 5, 6)}
    pick = grip._needed(ids, seen, np.full(20, 100.), 4)
    assert {4, 5, 6} <= set(pick) and pick[0] == 0 and pick[-1] == 19 and not {13, 14, 15} & set(pick)


def test_quadros_entre_leituras_ficam_parados_no_mundo():
    ids = np.arange(5)
    world = dict(origem_camera=[[.1 * i, 0, 0] for i in ids], rotacao_camera=[np.eye(3)] * 5)
    known = np.array([0, 4])
    still = np.array([[0, 0, 1.], [.1, 0, 1.]])
    joints = np.stack([still - [.1 * i, 0, 0] for i in known])
    turn, pose, out = grip._spread(ids, known, np.stack([np.eye(3)] * 2), np.array([[[0., 0, 0]], [[0, 0, 1.]]]), joints, world, None)
    assert np.allclose(out + np.array(world["origem_camera"])[:, None], still)
    assert np.allclose(pose[:, 0, 2], [0, .25, .5, .75, 1]) and np.allclose(turn, np.eye(3))


def test_distancia_ate_o_cilindro():
    torch = pytest.importorskip("torch")
    p = torch.tensor([[2., 0, 0], [0, 0, 0], [0, 3., 0], [.5, 0, 0]])
    d = grip._distance(p, 1., 2., torch).numpy()
    assert np.allclose(d, [1, -1, 1, -.5], atol=1e-3)


def test_faixa_das_juntas_e_humana():
    for low, high in grip.RANGE.values():
        assert all(a < b for a, b in zip(low, high))
    assert all(grip.RANGE[a][0][2] >= -10 for a in (3, 4, 7, 8, 11, 12, 15, 16))


def test_mao_ajustada_nao_recebe_escala_de_previa():
    v = np.array([[x, y, 2.] for x in (-.2, 0, .2) for y in np.linspace(-.2, .2, 7)])
    hand = dict(tipo="mascara", nome="hand", estado=["medida"] * 2, malha_parcial=[dict(vertices=v.tolist(), faces=[])] * 2)
    near = (v * .5).tolist()
    track = dict(tipo="mao", inicio=0, estado=["medida"] * 2, pontos3d=[near, near], ajustada=[True, False])
    partial_scales(dict(areas=dict(h=hand, m=track), mundo=dict(tomada=[0, 0]), tamanho=[100, 100], focal_px=100))
    scale = track.get("escala_previa")
    assert scale is None or scale[0] == 1.


def test_direcao_do_braco_se_mantem_com_o_punho_na_borda():
    turn = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    ring = np.c_[np.zeros(8), .03 * np.cos(turn), .03 * np.sin(turn)]
    arm = np.vstack([ring + [-.02 * k, 0, 0] for k in range(1, 11)])
    joints = np.zeros((43, 3))
    joints[40] = [-.25, 0, 0]
    parts = dict(hand=(ring, []), arm=(arm, [[0, 1, 2]]), _seam=(np.arange(8), []))
    rows, samples = [], []
    for i in range(9):
        x = [.2, .2, .2, .47, .5, .47, .2, .2, .2][i]
        seam = ring[:, [1, 0, 2]] + [x, 0, 1.]
        root = np.array([x * 100 + 50, 50.])
        # Na borda, o recorte aponta para o lado errado.
        way = np.array([1., 0]) if 3 <= i <= 5 else np.array([0, 1.])
        pixels = root + np.outer(np.linspace(1, 30, 40), way)
        rows.append((i, 0, 1., seam, pixels))
        samples.append({})
    data = dict(tamanho=[100, 100], focal_px=100, fps=30)
    areas_forearm.stabilize(data, dict(malha_parcial=samples), rows, joints, parts)
    for s in samples:
        a, b = np.array(s["osso_estimado"])
        way = (b - a) / np.linalg.norm(b - a)
        assert way[0] < .1 and way[1] > abs(way[0])  # o recorte da borda puxava para +x


def test_caixa_sem_juntas_nao_herda_uma_leitura_ruim():
    hand = np.array([[x, y] for x in (0, 50, 100) for y in range(7)], float)
    hand[:, 1] *= 100 / 6
    masks = {i: disc((400, 400), 200, 200, 30) for i in range(12)}
    points = {i: hand + [150, 150] for i in range(4, 12)}
    points[4] = hand * 1.45 + [130, 130]  # a primeira junta vista saiu grande demais
    box = grip._boxes(points, masks, 1., range(12), (400, 400))
    assert abs(box[0, 2] - 190) < 6


def test_pontas_sem_juntas_saem_quando_fogem_do_recorte():
    square = np.array([[40., 40], [60, 40], [60, 60], [40, 60]])
    faces = [[0, 1, 2], [0, 2, 3]]
    masks = {i: np.zeros((100, 100), np.uint8) for i in range(8)}
    for m in masks.values():
        m[40:61, 40:61] = 1
    uv = np.stack([square + [35 * (i in (0, 3, 7)), 0] for i in range(8)])
    # O quadro 3 também foge, mas fica no meio: a sequência não abre buraco.
    assert grip._ends(np.arange(8), {2, 3, 4, 5}, masks, uv, faces) == (1, 7)
    assert grip._ends(np.arange(8), set(range(8)), masks, uv, faces) == (0, 8)


def test_falha_na_leitura_dos_dedos_nao_derruba_o_rastreio(monkeypatch):
    import areas_carry
    ran = []
    monkeypatch.setattr(areas_carry, "refine_carried_cans", lambda *a: ran.append(1))
    monkeypatch.setattr(grip, "prepare", lambda *a: 1 / 0)
    data = {}
    grip.together(data, None, None)
    assert ran and data["avisos"] == ["Pose dos dedos indisponível · ZeroDivisionError"]


def body(elbow, wrist, state="medida"):
    flat, deep = np.zeros((33, 2)), np.zeros((33, 3))
    flat[13], flat[15] = elbow, wrist
    flat[14], flat[16] = [900, 900], [950, 950]
    deep[13], deep[15] = [0, .2, 1.1], [0, 0, 1.]
    deep[14], deep[16] = [1, 1, 1], [1, 1.2, 1]
    return dict(inicio=0, estado=[state], pontos2d=[flat.tolist()], pontos3d=[deep.tolist()])


def test_cotovelo_do_corpo_so_vale_para_o_proprio_braco():
    pixels = np.c_[np.full(50, 100.), np.linspace(100, 200, 50)]
    found = areas_forearm.elbow([body([100, 180], [101, 99])], 0, np.array([100., 100]), pixels)
    assert np.allclose(found[0], [100, 180]) and found[1] > 0  # mais longe da câmera que o punho
    assert areas_forearm.elbow([body([300, 180], [101, 99])], 0, np.array([100., 100]), pixels) is None
    assert areas_forearm.elbow([body([100, 180], [101, 99], "perdida")], 0, np.array([100., 100]), pixels) is None


def forearm(left):
    turn = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    # Punho sem simetria: o molde do lado errado não se encaixa por rotação.
    ring = np.c_[.006 * np.cos(turn + .4), .035 * np.cos(turn) + .008 * np.cos(2 * turn), .02 * np.sin(turn) + .006 * np.sin(3 * turn + .5)]
    arm = np.vstack([ring + [-.004 - .02 * k, 0, 0] for k in range(12)])
    joints = np.zeros((43, 3))
    joints[40] = [-.24, 0, 0]
    parts = dict(hand=(ring, []), arm=(arm, [[0, 1, 2]]), _seam=(np.arange(12), []))
    seen = ring * ([-1, 1, 1] if left else [1, 1, 1])
    axis = np.array([1., 0]) if left else np.array([-1., 0])
    rows, samples = [], [{} for _ in range(9)]
    for i in range(9):
        root = np.array([50., 50])
        rows.append((i, 0, 1., seen + [0, 0, 1.], root + np.outer(np.linspace(1, 24, 40), axis)))
    areas_forearm.stabilize(dict(tamanho=[100, 100], focal_px=100, fps=30), dict(malha_parcial=samples), rows, joints, parts)
    return [(np.array(s["vertices"])[:len(arm)], s["faces"][0]) for s in samples]


def test_antebraco_esquerdo_e_o_espelho_do_direito():
    for (right, face), (left, back) in zip(forearm(False), forearm(True)):
        assert np.allclose(left, right * [-1, 1, 1], atol=1e-5)
        assert face == [0, 1, 2] and back == [2, 1, 0]
