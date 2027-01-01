"""What was seen, lost and found again must neither blink nor be invented."""
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import areas_target as T
from areas import body_unseen
from areas_place import place
from test_retain_geometry import scene

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / (".venv-sam31/Scripts/python.exe" if sys.platform == "win32" else ".venv-sam31/bin/python")


def still(boxes, camera=None):
    """A fixed can in the middle of the picture, seen only in `boxes`."""
    d = scene()
    a, n = d["areas"]["Can_1"], d["quadros"]
    d["mundo"]["origem_camera"] = np.zeros((n, 3)).tolist() if camera is None else camera
    d["areas"]["Camera"]["t"] = (-np.array(d["mundo"]["origem_camera"])).tolist()
    a["recuperacao"]["eventos"] = []
    a["caixas"] = [[f, *b] for f, b in boxes.items()]
    return d


HERE, PIECE, AWAY = (620, 320, 660, 400), (615, 330, 635, 380), (100, 600, 140, 680)
GAP = range(5, 10)


def states(d):
    return place(d)["areas"]["Can_1"]["estado"][5:10]


@pytest.mark.parametrize("box", [HERE, PIECE])
def test_a_fixed_object_covered_for_a_moment_stays_where_it_is(box):
    assert states(still({f: box for f in range(16) if f not in GAP})) == ["estimada"] * 5


@pytest.mark.parametrize("change", ["elsewhere", "cut", "off", "camera", "taken", "moves"])
def test_a_place_the_image_does_not_confirm_is_never_shown(change):
    d = still({f: AWAY if change == "elsewhere" and f == 10 else HERE for f in range(16) if f not in GAP and (change != "taken" or f < 5)})
    if change == "cut":
        d["cortes"] = [8]
    if change == "off":
        d["opcoes"] = {"recuperacao": "off"}
    if change == "camera":
        d["areas"]["Camera"]["estado"] = ["estimada"] * 16
    if change == "moves":
        d["areas"]["Can_1"]["fixo"][0]["movel_desde"] = 5
    assert states(d) == ["ausente"] * 5


def test_a_loose_point_does_not_make_the_object_larger():
    d = still({f: AWAY if f == 10 else HERE for f in range(16) if f not in GAP})
    row = d["areas"]["Can_1"]["fixo"][0]
    row["vertices"] = np.array(row["vertices"]).tolist() * 6 + [[-3., 3., 3.]]
    assert states(d) == ["ausente"] * 5


def test_a_piece_at_the_edge_of_the_picture_is_not_proof_that_it_moved():
    piece = {f: (0, 600, 30, 680) if f < 12 else HERE for f in range(10, 16)}
    assert states(still({f: HERE for f in range(5)} | piece)) == ["estimada"] * 5


def test_out_of_the_picture_until_the_end_it_keeps_its_place():
    camera = np.zeros((16, 3))
    camera[5:, 0] = 1.9
    assert states(still({f: HERE for f in range(5)}, camera.tolist())) == ["estimada"] * 5


def test_a_track_that_came_back_on_the_wrong_thing_returns_to_the_right_one(monkeypatch):
    import torch
    red, blue = np.zeros((90, 140), bool), np.zeros((90, 140), bool)
    red[20:40, 20:40], blue[60:80, 100:120] = True, True
    image = np.full((90, 140, 3), 90, np.uint8)
    image[red], image[blue] = (90, 90, 150), (150, 95, 80)
    asked = []

    class Model:
        device = SimpleNamespace(type="cpu")

        def add_new_mask(self, state, f, *args):
            asked.append(f)
            state["output_dict_per_obj"].setdefault(0, {"non_cond_frame_outputs": {}})

        def propagate_in_video(self, state, start_frame_idx, max_frame_num_to_track, reverse):
            for d in range(max_frame_num_to_track + 1):
                f = start_frame_idx + d * (-1 if reverse else 1)
                seen = not 8 <= f <= 11
                state["output_dict_per_obj"][0]["non_cond_frame_outputs"][f] = {"object_score_logits": torch.tensor(10. if seen else -10.)}
                yield f, None, torch.ones((1, 1, 8, 8))

    monkeypatch.setattr(T.D, "new_state", lambda *a: {"cached_features": {}, "frames_tracked_per_obj": {}, "output_dict_per_obj": {}})
    # Backwards from 19 it loses the red one at 11 and comes back, from 7 on, on the blue one, until 0 is found.
    monkeypatch.setattr(T.D.Window, "paste", lambda self, f, *a: red if f > 11 or 0 in asked else blue)
    masks, _, anchors = T.pursue(Model(), [image] * 20, {0: [(red, .9)]}, (19, red))
    assert 0 in anchors and not any((masks[f] & blue).any() for f in masks)
    assert all(f in masks for f in range(8))
    # Without a search that finds it somewhere else, nothing is thrown away.
    asked.clear()
    masks, _, _ = T.pursue(Model(), [image] * 20, {}, (19, red))
    assert (masks[0] == blue).all()


def seen(name, *boxes):
    masks = np.zeros((len(boxes), 96, 54), bool)
    for m, (x0, y0, x1, y1) in zip(masks, boxes):
        m[y0:y1, x0:x1] = True
    return name, dict(frames=np.array([3]), shape=np.array([96, 54]), obj=np.array([[0, 0, .9, 0, 0, 0, 0]] * len(boxes), float).reshape(-1, 7),
                      obj_masks=np.packbits(masks.reshape(len(boxes), 96 * 54), 1))


def skeleton():
    p = np.zeros((7, 33, 2))
    p[:] = np.random.default_rng(1).uniform((180, 180), (360, 260), (33, 2))         # head
    p[:, 11:25] = np.random.default_rng(2).uniform((180, 400), (360, 900), (14, 2))     # trunk and arms
    return dict(size=np.array([540, 960]), body=p, body_score=np.ones((7, 33)))


def test_a_skeleton_over_furniture_is_refused_and_a_person_is_kept():
    head, person = (16, 16, 38, 28), (14, 14, 40, 95)
    assert body_unseen(skeleton(), [seen("person"), seen("head"), seen("laptop", person)])
    assert not body_unseen(skeleton(), [seen("person"), seen("head", head)])
    assert not body_unseen(skeleton(), [seen("person", person), seen("head")])
    assert body_unseen(skeleton(), [seen("person", person), seen("head"), seen("arm", person)])     # only an arm
    assert not body_unseen(skeleton(), [seen("laptop", person)])         # nobody looked for people


@pytest.mark.skipif(not PYTHON.exists(), reason="second environment not installed")
def test_the_depth_model_in_pieces_gives_the_same_numbers():
    code = """
import sys; sys.path.insert(0, sys.argv[1])
from types import SimpleNamespace as O
from dataclasses import dataclass
import mlx.core as mx, numpy as np, areas_world as W
from mlx_cv.backbones.vision.dinov2.anyview import DA3Attention
@dataclass
class Part: data: object
@dataclass
class Own: intermediates: list
@dataclass
class Inp: features: object
head = lambda inp: O(data=dict(depth=inp.features.intermediates[0].data * 2))
a = DA3Attention(32, 4, qk_norm=True)
x = mx.random.normal((2, 57, 32)); whole = np.array(a(x))
y = Inp(Own([Part(mx.random.normal((1, 26, 5)))])); full = np.array(head(y).data["depth"])
m = O(backbone=O(blocks=[O(attn=a)]), head=head)
W.ROOM = 8 * 2 * 4 * 57 * 10
W.slim(m)
assert type(a) is not DA3Attention
assert np.abs(np.array(a(x)) - whole).max() < 1e-5
assert np.array_equal(np.array(m.head(y).data["depth"]), full)
"""
    # placas NVIDIA novas arredondam mais por conta própria (TF32); aqui só interessa a divisão em pedaços
    env = dict(os.environ, MLX_ENABLE_TF32="0")
    done = subprocess.run([PYTHON, "-c", code, ROOT / "src/mov_to_3d_engine"], capture_output=True, text=True, timeout=120, env=env)
    assert done.returncode == 0, done.stderr


def test_a_job_leaves_the_computer_free_for_the_person(monkeypatch):
    from mov_to_3d import engine
    monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)
    monkeypatch.setattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0x4000, raising=False)
    monkeypatch.setattr(engine, "WINDOWS", True)
    assert engine.background() == {"creationflags": 0x08004000}


def test_animal_head_does_not_prove_human_pose():
    head, person = (16, 16, 38, 28), (14, 14, 40, 95)
    dog = seen("dog", person)
    assert body_unseen(skeleton(), [seen("person"), seen("head", head), dog])
    assert not body_unseen(skeleton(), [seen("person", person), seen("head", head), dog])
    assert not body_unseen(skeleton(), [seen("person"), seen("head", head), seen("dog", (0,0,8,8))])
