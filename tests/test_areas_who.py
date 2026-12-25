"""Duas pessoas sobrepostas: a leitura do corpo fica com a dona dos braços."""
import numpy as np
import cv2
import areas_who as W

H, L = 200, 120
SIZE = np.array([L, H])


def scene(n=9, mix=True):
    """Cabeça de uma pessoa em cima, braço de outra embaixo, andando 1 px por quadro."""
    rng = np.random.default_rng(0)
    paper = cv2.GaussianBlur(rng.integers(0, 255, (H, L + 40), np.uint8), (0, 0), 2)
    paper = cv2.normalize(paper, None, 0, 255, cv2.NORM_MINMAX)
    gray = [paper[:, 40 - f:40 - f + L].copy() for f in range(n)]
    top, low = np.zeros((2, n, H, L), bool)
    body, score = np.zeros((n, 33, 2)), np.ones((n, 33))
    for f in range(n):
        top[f, 10:60, 20 + f:70 + f] = True
        low[f, 100:180, 20 + f:80 + f] = True
        body[f, :11] = 40 + f, 30
        body[f, 11:] = 40 + f, 140 if mix else 30
    return gray, top, low, body, score


def found(frames, *masks, name="person"):
    rows = [[k, 0, .8 - .1 * i] for k in range(len(frames)) for i in range(len(masks))]
    bits = [np.packbits(m[f]) for f in frames for m in masks]
    return name, dict(frames=np.array(frames), shape=np.array([H, L]), obj=np.array(rows), obj_masks=np.array(bits))


def test_mistura_escolhe_a_dona_dos_bracos():
    _, top, low, body, score = scene()
    f, mask = W.owner(W.people([found([0, 4, 8], top, low)]), body, score, SIZE)
    assert (mask == low[f]).all()


def test_pessoa_inteira_nao_muda_nada():
    _, top, low, body, score = scene(mix=False)
    assert W.owner(W.people([found([0, 4, 8], top, low)]), body, score, SIZE) is None


def test_uma_mistura_so_nao_basta():
    _, top, low, body, score = scene()
    assert W.owner(W.people([found([4], top, low)]), body, score, SIZE) is None


def test_mao_solta_nao_e_pessoa():
    _, top, low, body, score = scene()
    seen = W.people([found([0, 4, 8], low, name="hand"), found([0, 4, 8], top, low)])
    assert all(len(v) == 2 for v in seen.values())


def test_recorte_acompanha_e_ignora_achado_de_outra_pessoa():
    gray, top, low, *_ = scene()
    seen = {0: [(.8, low[0])], 4: [(.9, top[4])], 8: [(.8, low[8])]}
    mask, keys = W.follow(gray, seen, 0, low[0])
    assert keys == [0, 8]
    assert min(W.same(a, b) for a, b in zip(mask, low)) > .9
