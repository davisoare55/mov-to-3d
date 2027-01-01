import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from areas_cuboid import BOX, FACES
import areas_reproject as ar


@pytest.mark.parametrize("kind", ["egg", "torus", "cone"])
def test_mask_vote_and_partial_occlusion(tmp_path, kind):
    n = 18
    V, F = ar.surface(kind)
    assert sum(V[face[0]] @ np.cross(V[face[i]], V[face[i + 1]]) for face in F for i in range(1, len(face) - 1)) > 0
    r = Rotation.from_euler("ZX", [[0.05 + i * 0.01, 1.05 if kind == "torus" else 0.24] for i in range(n)]).as_matrix()
    t = np.tile([0.0, 0.0, 3.0], (n, 1))
    m = np.array([ar.silhouette(ar.project(V, R, T, 360, [100, 100]), F, (200, 200), kind == "torus") for R, T in zip(r, t)])
    m[7:10, :, 103:] = 0
    a = dict(
        tipo="objeto",
        movimento="rigido",
        nome="unknown",
        estado=["medida"] * n,
        R=[np.eye(3).tolist()] * n,
        t=t.tolist(),
        recorte=dict(arquivo="bits.npz", parte="m", lados=[200, 200]),
        geometria=dict(metodo="caixa_estimada", vertices=BOX.tolist(), faces=FACES),
    )
    d = dict(quadros=n, tamanho=[200, 200], mundo=dict(focal_px=[360] * n, centro_px=[100, 100], tomada=[0] * n))
    ar.refine(a, d, tmp_path)
    assert "R" not in a["geometria"]
    np.savez(tmp_path / "bits.npz", m=np.packbits(m.reshape(n, -1), axis=1))
    a["geometria"]["apoio_mao"] = True
    ar.refine(a, d, tmp_path)
    assert "R" not in a["geometria"]
    del a["geometria"]["apoio_mao"]
    ar.refine(a, d, tmp_path)
    g = a["geometria"]
    assert g["reprojecao"]["forma"] == kind and g["quadros_interpolados"] == [7, 8, 9]
    assert np.allclose(np.linalg.det(g["R"]), 1) and np.array_equal(t, a["t"])
    assert (np.array(g["R"])[:, :, 1] * r[:, :, 1]).sum(1).min() > 0.97
    saved = repr(g)
    ar.refine(a, d, tmp_path)
    assert saved == repr(g)


@pytest.mark.parametrize("method", ["caixa_arestas", "envoltoria_3d_do_recorte", "cilindro", "esfera_cone_tangente"])
def test_existing_guides_resume(tmp_path, method):
    V = BOX * 0.75
    m = ar.silhouette(ar.project(V, np.eye(3), np.array([0, 0, 3]), 320, [100, 100]), FACES, (200, 200), False)
    mask = np.repeat(m[None], 10, 0)
    mask[4:6] = 0
    np.savez(tmp_path / "m.npz", m=np.packbits(mask.reshape(10, -1), axis=1))
    a = dict(
        tipo="objeto",
        movimento="rigido",
        estado=["medida"] * 4 + ["ausente"] * 2 + ["medida"] * 4,
        R=[np.eye(3).tolist()] * 10,
        t=[[0.045, 0, 3]] * 10,
        recorte=dict(arquivo="m.npz", parte="m", lados=[200, 200]),
        geometria=dict(metodo=method, vertices=V.tolist(), faces=FACES),
    )
    d = dict(quadros=10, tamanho=[200, 200], mundo=dict(focal_px=[320] * 10, centro_px=[100, 100], tomada=[0] * 5 + [1] * 5))
    ar.refine(a, d, tmp_path)
    g = a["geometria"]
    assert g["t"][4:6] == a["t"][4:6] and abs(g["t"][6][0]) < 0.045
    assert all(j not in (4, 5) and after > before for j, before, after in g["reprojecao"]["medidas"])


@pytest.mark.parametrize("gap,offset,accept", [(3, 0, True), (4, 0, False), (3, 50, False)])
def test_separate_spike(tmp_path, gap, offset, accept):
    n = 18
    v, faces = ar.surface("cone")
    r = Rotation.from_euler("ZX", [0.25, 0.18]).as_matrix()

    def render(z):
        return ar.silhouette(ar.project(v, r, np.array([0.0, 0.0, z]), 360, [100, 100]), faces, (200, 200), False)

    m = np.array([render(3.0) for _ in range(n)])
    m[8 : 8 + gap, :, 101:] = 0
    m[15] = np.roll(render(3.76), offset, axis=1)
    np.savez(tmp_path / "bits.npz", m=np.packbits(m.reshape(n, -1), axis=1))
    a = dict(
        nome="cone",
        tipo="objeto",
        movimento="rigido",
        estado=["medida"] * n,
        R=[np.eye(3).tolist()] * n,
        t=[[0.0, 0.0, 3.0]] * n,
        recorte=dict(arquivo="bits.npz", parte="m", lados=[200, 200]),
        geometria=dict(metodo="caixa_estimada", vertices=BOX.tolist(), faces=FACES),
    )
    d = dict(quadros=n, tamanho=[200, 200], mundo=dict(focal_px=[360] * n, centro_px=[100, 100], tomada=[0] * n))
    ar.refine(a, d, tmp_path)
    g = a["geometria"]
    assert ("reprojecao" in g) == accept
    if accept:
        assert g["quadros_interpolados"] == [8, 9, 10, 15]
        assert np.max(np.abs(np.diff(g["t"], axis=0))) < 0.01
