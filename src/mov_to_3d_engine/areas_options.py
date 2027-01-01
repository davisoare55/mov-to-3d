"""One-click defaults and explicit overrides shared by the engine entry points."""
from dataclasses import dataclass
import os
import struct

import numpy as np

PROFILES = {
    "auto": ("can", "cell phone", "hand", "arm", "foot", "head", "person", "bottle", "cup", "ball", "book",
             "laptop", "box", "bag", "microphone", "car", "animal", "toy", "tool", "train car", "bus", "truck", "dog", "bird", "horse", "cat", "goat", "camel"),
    "product": ("cell phone", "can", "bottle", "box", "book", "cup", "laptop", "microphone",
                "tool", "computer screen", "camera", "watch", "glasses", "hand"),
    "sports": ("ball", "racket", "skateboard", "bicycle", "helmet", "shoe", "person", "hand", "head"),
    "organic": ("animal", "dog", "cat", "horse", "bird", "fabric", "shirt", "flag", "towel", "scarf", "dress"),
    "street": ("car", "truck", "bus", "motorcycle", "bicycle", "sign", "traffic light", "person", "helmet"),
}


@dataclass(frozen=True)
class Options:
    solids: bool = True
    deformable: bool = True
    flexible: tuple = ()
    recovery: str = "auto"
    share: bool = True
    maps: bool = True

    def __post_init__(self):
        if self.recovery not in ("auto", "off", "dense"):
            raise ValueError("Escolha auto, off ou dense")
        if self.flexible and not self.deformable:
            raise ValueError("Os alvos flexíveis precisam do rastreio de deformáveis")


def labels(names, profile="auto", automatic=False, flexible=()):
    from areas_sensor import COMMON, SAM_NAMES, plain
    def key(x):
        return SAM_NAMES.get(plain(x), x.strip().lower())
    named = [key(x) for item in names for x in (COMMON if plain(item) == "comuns" else [item])]
    forced = list(dict.fromkeys(key(x) for x in flexible))
    explicit = list(dict.fromkeys([*named, *forced]))
    if any(not x or x.startswith("-") for x in explicit):
        raise ValueError("Informe um nome de alvo válido")
    search = PROFILES[profile] if automatic or profile != "auto" else ()
    if automatic and profile=="auto":
        from areas_interaction import EXTRA
        search=(*search,*EXTRA)
    return list(dict.fromkeys([*explicit, *search])), set(explicit), tuple(forced)


def focal_pixels(size, px=None, mm=None):
    if px is not None and mm is not None:
        raise ValueError("Use uma só unidade para a distância focal")
    if mm is not None:
        if not 4 <= mm <= 1200:
            raise ValueError("Use 4 a 1200 mm equivalentes em sensor de 36 mm no lado maior")
        return float(max(size)) * mm / 36
    if px is not None and not 1 <= px <= 1e6:
        raise ValueError("Distância focal inválida")
    return px


def _boxes(f, end):
    """Caixas do QuickTime/MP4 entre a posição atual e end: (tipo, início do conteúdo, fim)."""
    while f.tell() + 8 <= end:
        at = f.tell()
        size, kind = struct.unpack(">I4s", f.read(8))
        head = 8
        if size == 1:
            size, head = struct.unpack(">Q", f.read(8))[0], 16
        elif size == 0:
            size = end - at
        if size < head or at + size > end:
            return
        yield kind, at + head, at + size
        f.seek(at + size)


def file_lens(video, size):
    """Focal em pixels que a câmera gravou no arquivo, sem o recorte da estabilização. None sem essa informação.

    É uma pista, nunca uma ordem: estabilização e zoom digital só fecham o quadro a partir dela.
    """
    key = b"com.apple.quicktime.camera.focal_length.35mm_equivalent"
    found = []
    def meta(f, a, b):
        f.seek(a)
        parts = {k: (i, j) for k, i, j in _boxes(f, b)}
        if b"keys" not in parts or b"ilst" not in parts or parts[b"keys"][1] - parts[b"keys"][0] > 1 << 20:
            return
        i, j = parts[b"keys"]
        f.seek(i + 8)
        names = []
        while f.tell() + 8 <= j:
            n = struct.unpack(">I4s", f.read(8))[0]
            if n < 8:
                return
            names.append(f.read(n - 8))
        i, j = parts[b"ilst"]
        f.seek(i)
        for kind, p, q in _boxes(f, j):
            n = int.from_bytes(kind, "big")
            if 1 <= n <= len(names) and names[n - 1] == key:
                f.seek(p)
                for k, u, v in _boxes(f, q):
                    if k == b"data" and 8 < v - u <= 32:
                        f.seek(u)
                        code = int.from_bytes(f.read(4), "big") & 0xffffff
                        f.seek(u + 8)
                        raw = f.read(v - u - 8)
                        if code == 23 and len(raw) == 4:
                            found.append(struct.unpack(">f", raw)[0])
                        elif code == 24 and len(raw) == 8:
                            found.append(struct.unpack(">d", raw)[0])
                        elif code == 1:      # alguns iPhones gravam o número como texto
                            found.append(float(raw.decode("ascii")))
                        else:
                            found.append(float(int.from_bytes(raw, "big")))
                        return
                return
    def walk(f, a, b, deep=0):
        f.seek(a)
        for kind, i, j in _boxes(f, b):
            if kind == b"meta":
                meta(f, i, j)
            elif kind in (b"moov", b"trak") and deep < 3:
                walk(f, i, j, deep + 1)
            f.seek(j)
    try:
        with open(video, "rb") as f:
            walk(f, 0, os.fstat(f.fileno()).st_size)
    except (OSError, struct.error, ValueError, OverflowError):
        return None
    found = [mm for mm in found if 8 <= mm <= 400]
    if not found or max(found) > 1.02 * min(found):      # lentes diferentes no mesmo arquivo: nenhuma vale para tudo
        return None
    # O equivalente em 35 mm compara diagonais: 43,27 mm do filme e 1,25 vez o lado maior de um sensor 4:3.
    return found[0] / 43.2666 * 1.25 * max(size)


def image_lens(world, size):
    """Ignore corrupt or unusable model estimates, never override a measured lens."""
    try:
        intrinsic = np.asarray(world.get("depth_K"), float)
    except (TypeError, ValueError, OverflowError):
        return None
    if intrinsic.ndim != 3 or intrinsic.shape[1:] != (3, 3):
        return None
    fx, fy = intrinsic[:, 0, 0] * size[0], intrinsic[:, 1, 1] * size[1]
    good = (np.isfinite(fx) & np.isfinite(fy) & (np.minimum(fx, fy) >= max(size) / 9)
            & (np.maximum(fx, fy) <= 1200 / 36 * max(size)) & (abs(fx - fy) <= .25 * np.maximum(fx, fy)))
    if good.sum() < max(1, int(np.ceil(.5 * len(fx)))):
        return None
    return float(np.median(np.r_[fx[good], fy[good]]))
