"""Boxes measured on a zoom-free image return to the original pixels."""
import areas_zoom as z
import numpy as np


def test_sparse_mask_boxes_back_to_pixels():
    c = np.array([540., 960.])
    zoom = np.array([1., 1.2, .35])
    original = np.array([[220., 335., 245., 386.]] * 3)
    rows = z.flat_rows([dict(medidas=np.c_[np.ones((3,3)), original], trilhas=np.zeros((1,3,2)))], zoom, c)
    boxes = np.c_[[0,2], rows[0]["medidas"][[0,2],3:]]
    a = dict(tipo="objeto", estado=["medida"]*3, recorte={}, caixas=boxes)
    out = z.to_contract(a, zoom, c)
    np.testing.assert_allclose(out["caixas"][:,1:], original[[0,2]])
    assert not np.shares_memory(out["caixas"], boxes)
    a.pop("recorte")
    np.testing.assert_array_equal(z.to_contract(a, zoom, c)["caixas"], boxes)
