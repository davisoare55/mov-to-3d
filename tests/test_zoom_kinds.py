"""Zoom óptico, digital, em degraus, parado e falso: a conta precisa separar lente de deslocamento."""
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/mov_to_3d_engine"))
import areas_solve as S
from areas_options import file_lens

N = 120
s = np.linspace(0, 1, N)
RAMP = 1 / (1 + np.exp(-(s - .5) * 14))
KINDS = {
    "fixa": np.ones(N),
    "optico": 1 + .8 * RAMP,
    "abre": (1.8 - .8 * RAMP) / (1.8 - .8 * RAMP[0]),
    "digital": np.interp(s, [.45, .48], [1, 1.8]),
    "degraus": np.select([s < .33, s < .66], [1., 1.3], 1.7),
    "parado": 1 + .8 * RAMP,
    "vertigo": 1 + .5 * s,
}


@pytest.mark.parametrize("kind", KINDS)
def test_zoom_is_told_apart_from_travel(kind):
    zoom, size, rng = KINDS[kind], (1080, 1920), np.random.default_rng(1)
    X = np.c_[rng.uniform(-3, 3, 600), rng.uniform(-4, 4, 600), rng.uniform(3, 10, 600)]
    R = S.rodrigues(np.c_[.08 * np.sin(3 * s), .25 * s, .03 * s])
    t = (kind != "parado") * np.c_[-1.2 * s, .3 * np.sin(4 * s), (1.2 if kind == "vertigo" else -.6) * s]
    P = np.einsum("tij,pj->pti", R, X) + t
    O = P[..., :2] / P[..., 2:] * (1000 * zoom)[None, :, None] + np.array(size) / 2 + rng.normal(size=(600, N, 2)) * .3
    O[((O < 0) | (O > size)).any(-1) | (P[..., 2] < .2)] = np.nan
    f, lens = np.arange(0, N, 6), S.Lens(size, 1000.)
    depth = S.Depth(dict(depth_frames=f, depth=np.full((len(f), 32, 18), 6.),
                         depth_E=np.concatenate([R, t[..., None]], 2)[f]), lens, N)
    c = S.choose_camera(dict(tracks=O, cls=np.zeros(600, int), size=size, n=N), lens, depth)
    assert c["movimento"] == ("gira" if kind == "parado" else "anda")
    assert np.abs(np.log(np.asarray(c["zoom"]) / zoom)).max() < .01


def box(kind, *parts):
    body = b"".join(parts)
    return struct.pack(">I4s", 8 + len(body), kind) + body


@pytest.mark.parametrize("code,raw", [(21, b"\0\x18"), (1, b"24"), (23, struct.pack(">f", 24))])
def test_lens_written_by_the_phone(tmp_path, code, raw):
    name = b"com.apple.quicktime.camera.focal_length.35mm_equivalent"
    meta = box(b"meta", box(b"keys", struct.pack(">II", 0, 1), box(b"mdta", name)),
               box(b"ilst", box(struct.pack(">I", 1), box(b"data", struct.pack(">II", code, 0), raw))))
    p = tmp_path / "a.mov"
    p.write_bytes(box(b"ftyp", b"qt  ") + box(b"moov", box(b"trak", meta)))
    assert abs(file_lens(p, (2160, 3840)) - 2662.6) < 1
    p.write_bytes(p.read_bytes()[:-9])
    assert file_lens(p, (2160, 3840)) is None
    p.write_bytes(b"nada")
    assert file_lens(p, (2160, 3840)) is None


def scene(zoom, size=(1080, 1920), offset=(0, 0), seed=1):
    rng = np.random.default_rng(seed)
    X = np.c_[rng.uniform(-3, 3, 600), rng.uniform(-4, 4, 600), rng.uniform(3, 10, 600)]
    R = S.rodrigues(np.c_[.08 * np.sin(3 * s), .25 * s, .03 * s])
    t = np.c_[-1.2 * s, .3 * np.sin(4 * s), -.6 * s]
    P = np.einsum("tij,pj->pti", R, X) + t
    shift = (zoom > 1)[None, :, None] * np.array(offset)
    O = P[..., :2] / P[..., 2:] * (1000 * zoom)[None, :, None] + np.array(size) / 2 + shift + rng.normal(size=(600, N, 2)) * .3
    O[((O < 0) | (O > size)).any(-1) | (P[..., 2] < .2)] = np.nan
    f = np.arange(0, N, 6)
    world = dict(depth_frames=f, depth=np.full((len(f), 32, 18), 6.), depth_E=np.concatenate([R, t[..., None]], 2)[f])
    return dict(tracks=O, cls=np.zeros(600, int), size=size, n=N), world


@pytest.mark.parametrize("steps", [{50: 1.3}, {40: 1.5, 80: 1 / 1.5}, {60: .7}])
def test_digital_jump_is_zoom_and_not_a_cut(steps):
    zoom = np.ones(N)
    for f, k in steps.items():
        zoom[f:] *= k
    D, world = scene(zoom)
    cuts, factor = S.digital_zooms(D, list(steps))
    assert cuts == [] and np.abs(np.log(factor / zoom)).max() < .005
    lens = S.Lens(D["size"], 1000.)
    c = S.choose_camera(dict(D, zoom_digital=factor), lens, S.Depth(world, lens, N))
    z = np.log(np.asarray(c["zoom"]) / zoom)
    assert np.ptp(z) < .01 and c["movimento"] == "anda"
    assert np.median([e for e in c["erro_px"] if e is not None]) < .8


def test_real_cut_and_reframed_crop_stay_cuts():
    a, _ = scene(np.ones(N))
    b, _ = scene(np.ones(N), seed=7)
    other = dict(a, tracks=np.concatenate([np.where(np.arange(N)[None, :, None] < 50, a["tracks"], b["tracks"])]))
    assert S.digital_zooms(other, [50]) == ([50], None)
    moved, _ = scene(np.where(np.arange(N) < 50, 1., 1.4), offset=(300, 0))
    assert S.digital_zooms(moved, [50])[0] == [50]
    assert S.digital_zooms(a, [50]) == ([50], None)      # sem salto de tamanho não há o que desfazer


def test_clear_zoom_is_not_called_doubtful():
    zoom = np.exp(.4 * np.sin(np.linspace(0, np.pi, N)))
    D, world = scene(zoom)
    lens = S.Lens(D["size"], 1000.)
    c = S.choose_camera(D, lens, S.Depth(world, lens, N))
    assert np.ptp(np.log(np.asarray(c["zoom"]) / zoom)) < .02
    assert all(t["ressalva"] is None for t in c["tomadas"])
