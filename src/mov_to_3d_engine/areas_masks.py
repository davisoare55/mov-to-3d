"""Operações de leitura sobre máscaras binárias sem copiar a sequência."""
import cv2
import numpy as np


def bounds(mask):
    # bool e uint8 têm um byte por pixel. boundingRect só testa se é zero.
    if mask.dtype == np.bool_:
        mask = mask.view(np.uint8)
    return cv2.boundingRect(mask.astype(np.uint8, copy=False))


def containment(a, b):
    count = min(np.count_nonzero(a), np.count_nonzero(b))
    if not count:
        return np.nan
    return np.count_nonzero(a & b) / count
