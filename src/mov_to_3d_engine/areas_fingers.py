"""Leitura da mão em 3D a partir do recorte (o ramo de mãos do SAM 3D Body, MLX). Roda no ambiente da placa de vídeo.

Trabalho (JSON): video, primeiro, linhas [[quadro, cx, cy, lado, focal, esquerda], ...] em pixels do vídeo, pesos, saida (.npz).
Com "guia" (21 juntas em pixels por linha, ou nulo), a própria leitura decide se a mão é a direita ou a esquerda.
Saída por linha, na câmera do quadro e já desfeito o espelho da mão esquerda: juntas 42 a 64 do esqueleto (posição e rotação),
os 21 pontos e o tamanho da mão. Molde: a malha inteira em repouso, no tamanho desta pessoa. A distância absoluta é incerta; a pose dos dedos é o que interessa.
"""
import json
from pathlib import Path
import sys
import time

import cv2
import mlx.core as mx
import numpy as np

import areas_compact
import areas_flesh
from areas_clip import seek

FIRST, LAST = 42, 65
SCALE = 10.                                             # escala da câmera do ramo de mãos na configuração publicada


def rename(raw):
    """Os pesos do ramo de mãos com o nome das peças do corpo que eles substituem."""
    out = []
    for k, v in raw.items():
        head, _, rest = k.partition(".")
        if head.endswith("_hand"):
            out.append((head[:-5] + ("." + rest if rest else ""), v))
    return out


def load(folder):
    from body_mlx.mhr_utils import euler_xyz_to_rotmat
    model = areas_flesh.load(folder)
    raw = areas_compact.load(Path(folder) / "model.safetensors")
    model.load_weights(rename(raw), strict=False)
    head, body = model.head_pose, model.head_pose.body_model
    keep = np.ones(204, np.float32)
    keep[np.array(head.nonhand_param_idxs)] = 0
    keep = mx.array(keep)[None]

    def centred(shape, params, face):
        """A rede da mão gira em torno do punho; o esqueleto, em torno da raiz."""
        R = euler_xyz_to_rotmat(params[:, 3:6]) @ head.local_to_world_wrist
        rot = mx.stack([mx.arctan2(R[:, 2, 1], R[:, 2, 2]), mx.arcsin(mx.clip(-R[:, 2, 0], -1, 1)), mx.arctan2(R[:, 1, 0], R[:, 0, 0])], 1)
        move = -(mx.einsum("bij,j->bi", R, head.right_wrist_coords - head.root_coords) + head.root_coords)
        return body(shape, mx.concatenate([move * 10, rot, params[:, 6:]], 1) * keep, face)

    right = mx.array(((np.arange(70) >= 21) & (np.arange(70) < 42)).astype(np.float32))[None, :, None]
    plain = type(head).__call__

    class Hand(type(head)):
        def __call__(self, x, init_estimate=None):
            self.body_model = centred
            try:
                out = plain(self, x, init_estimate)
            finally:
                self.body_model = body
            out["pred_keypoints_3d"] = out["pred_keypoints_3d"] * right
            return out
    head.__class__ = Hand
    pe = model.hand_pe_layer
    points = model.prompt_encoder

    class Prompt(type(points)):
        def get_dense_pe(self, h, w):
            x, y = np.meshgrid((np.arange(w) + .5) / w, (np.arange(h) + .5) / h)
            return pe(mx.array(np.stack([x, y], -1).reshape(1, h * w, 2).astype(np.float32))).reshape(1, h, w, -1)
    points.__class__ = Prompt
    camera = model.head_camera

    class Camera(type(camera)):
        def __call__(self, x, init_estimate=None):
            out = super().__call__(x, init_estimate)
            return mx.concatenate([out[:, :1] * SCALE, out[:, 1:]], 1)
    camera.__class__ = Camera
    model.rest = body
    return model


def read(model, images, rows):
    """images: BGR cheios; rows: [cx, cy, lado, focal, esquerda]."""
    h, w = images[0].shape[:2]
    config, cuts, box = model.config, [], []
    edge = (areas_flesh.SIDE - config.image_size[1]) // 2
    for image, (x, y, side, _, left) in zip(images, rows):
        if left:
            image, x = image[:, ::-1], w - 1 - x
        g = areas_flesh.SIDE / side
        cut = cv2.warpAffine(image, np.float32([[g, 0, 256 - g * x], [0, g, 256 - g * y]]), (512, 512), flags=cv2.INTER_AREA if g < 1 else cv2.INTER_LINEAR)
        cuts.append((cut[:, edge:512 - edge, ::-1].astype(np.float32) / 255 - np.float32(config.image_mean)) / np.float32(config.image_std))
        box.append((x, y, side))
    B, K = mx.array(np.float32(box)), mx.array(np.float32([[r[3], w / 2, h / 2] for r in rows]))
    tight = mx.concatenate([(B[:, :2] - K[:, 1:]) / K[:, :1], B[:, 2:] / K[:, :1]], 1)
    body, cam = model(mx.array(np.stack(cuts)), cliff_condition=tight, bbox=B, img_size=(h, w), cam_int=K)
    at = model.translation(cam, B, K)[:, None]
    s = body["skeleton_state"][:, FIRST:LAST]
    out = body["pred_keypoints_3d"][:, 21:42] + at, s, at, body["pred_model_params"], body["pred_shape"]
    mx.eval(*out)
    return [np.array(o.astype(mx.float32)) for o in out]


def turn(q):
    x, y, z, w = np.moveaxis(q / np.linalg.norm(q, axis=-1, keepdims=True), -1, 0)
    return np.stack([1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w), 2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w), 2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)], -1).reshape(*q.shape[:-1], 3, 3)


MEDIAPIPE = [20, 3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, 19, 18, 17, 16]


def side(model, video, first, rows, guide):
    """Lê a mesma mão como direita e como esquerda em seis quadros; fica a que cai sobre as juntas vistas."""
    known = [k for k, g in enumerate(guide) if g is not None]
    known = [known[int(j)] for j in np.unique(np.linspace(0, len(known) - 1, 6).round())]
    cap, at, images = cv2.VideoCapture(video), 0, {}
    seek(cap, first, video)
    want = {rows[k][0]: k for k in known}
    while at <= max(want):
        ok, frame = cap.read()
        if not ok:
            break
        if at in want:
            images[want[at]] = frame
        at += 1
    error = []
    for left in (0, 1):
        one = []
        for k, image in images.items():
            r = rows[k]
            p, _, o, *_ = read(model, [image], [[*r[1:5], left]])
            uv = p[0][MEDIAPIPE] * (np.float32([-1, 1, 1]) if left else 1)
            uv = uv[:, :2] / uv[:, 2:] * r[4] + np.float32([image.shape[1], image.shape[0]]) / 2
            g = np.float32(guide[k])
            one.append(np.median(np.linalg.norm(uv - g, axis=1)) / np.ptp(g, axis=0).max())
        error.append(float(np.median(one)))
    return int(error[1] < error[0]), error


def main():
    job, start = json.loads(Path(sys.argv[1]).read_text()), time.time()
    rows = sorted(job["linhas"])
    model = load(job["pesos"])
    error = [0., 0.]
    if job.get("guia"):
        left, error = side(model, job["video"], job["primeiro"], rows, job["guia"])
        rows = [[*r[:5], left] for r in rows]
    cap, at, frame = cv2.VideoCapture(job["video"]), 0, None
    seek(cap, job["primeiro"], job["video"])
    out, wait = [], []

    def flush():
        if wait:
            p, s, o, *extra = read(model, [i for i, _ in wait], [r[1:] for _, r in wait])
            flip = np.float32([1, -1, -1])
            pos, rot = s[..., :3] / 100 * flip + o, flip[:, None] * turn(s[..., 3:7])
            for k, (_, r) in enumerate(wait):
                m = np.float32([-1, 1, 1]) if r[5] else np.ones(3, np.float32)      # câmera de volta do espelho
                out.append((p[k] * m, pos[k] * m, m[:, None] * rot[k], s[k, 0, 7], *(e[k] for e in extra)))
            wait.clear()
            mx.clear_cache()
            from areas_progress import report
            report("Pose dos dedos|Finger pose", len(out), len(rows))
            print(f"MAO={len(out)}/{len(rows)}", flush=True)
    for r in rows:
        while at <= r[0]:
            ok, frame = cap.read()
            at += 1
            if not ok:
                raise ValueError("O vídeo tem menos quadros que o pedido")
        wait.append((frame, r))
        if len(wait) == areas_flesh.BATCH:
            flush()
    flush()
    # O molde desta pessoa: a mão aberta, com o tamanho e a forma medianos de todos os quadros.
    params, shape = (np.median([o[k] for o in out], 0).astype(np.float32) for k in (4, 5))
    params[:136] = 0
    mould, state = model.rest(mx.array(shape)[None], mx.array(params)[None], mx.zeros((1, 72)))
    names = "pontos", "juntas", "giros", "escala", "parametros", "forma"
    np.savez(job["saida"], linhas=np.array(rows, np.float32), lados=np.float32(error), **{n: np.array(v, np.float32) for n, v in zip(names, zip(*out))},
             molde=np.array(mould[0].astype(mx.float32)) / 100, molde_juntas=np.array(state[0, :, :3].astype(mx.float32)) / 100,
             molde_giros=turn(np.array(state[0, :, 3:7].astype(mx.float32))), segundos=time.time() - start, memoria_gb=mx.get_peak_memory() / 2**30)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
