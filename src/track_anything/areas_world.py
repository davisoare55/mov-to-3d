"""Lentes do mundo: o que é cada coisa (por nome) e a que distância está. Roda na placa de vídeo (MLX).

Recebe os quadros-chave já lidos por areas_sensor. A imagem é codificada uma vez
e a mesma codificação responde a todos os nomes.
"""
import json
from pathlib import Path
import sys
import time

import numpy as np


def depth_lens(frames, folder, group=26):
    """Profundidade, focal e câmera coerentes entre os quadros-chave (Depth Anything 3).

    A memória cresce com o quadrado do número de vistas: acima de `group` a conta é feita
    em grupos vizinhos, e só a profundidade é comparável entre eles (após acertar a escala).
    """
    import cv2
    import mlx.core as mx
    from mlx_cv.models.depth_anything_v3 import DA3MultiViewConfig, DepthAnythingV3MultiView
    model = DepthAnythingV3MultiView.from_pretrained(str(folder), config=DA3MultiViewConfig.small())
    h, w = frames.shape[1:3]
    k = 504 / max(h, w)
    H, W = (max(14, round(v * k / 14) * 14) for v in (h, w))
    x = np.stack([cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA)[..., ::-1] for f in frames]) / 255.
    x = (x - [.485, .456, .406]) / [.229, .224, .225]
    x = x.transpose(0, 3, 1, 2).astype(np.float32)
    n = len(frames)
    parts = []
    for rows in np.array_split(np.arange(n), -(-n // group)):
        out = model(mx.array(x[rows][None])).data
        parts.append({k: np.array(out[k]).astype(np.float32).reshape(len(rows), *out[k].shape[2:]) for k in ("depth", "intrinsics", "extrinsics")})
        del out
        mx.clear_cache()
    get = lambda k: np.concatenate([p[k] for p in parts])
    K = get("intrinsics").reshape(n, 3, 3)
    K[:, 0] /= W
    K[:, 1] /= H    # focal e centro em fração do quadro
    return dict(depth=get("depth").reshape(n, H, W).astype(np.float16), depth_K=K,
                depth_E=get("extrinsics").reshape(n, -1, 4)[:, :3])


class Once:
    """Codifica cada imagem uma vez para todos os nomes."""

    def __init__(self, encoder):
        self.encoder, self.out = encoder, None

    def __call__(self, x):
        if self.out is None:
            self.out = self.encoder(x)
        return self.out


def name_lens(frames, names, folder, score, only=None):
    """Máscaras por nome em texto livre (SAM 3.1)."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_cv.models.sam3.sam31_predictor import SAM3Processor
    p = SAM3Processor.from_pretrained(str(folder), local_files_only=True, score_threshold=score)
    nn.quantize(p.model, group_size=64, bits=4,
                class_predicate=lambda _, m: isinstance(m, nn.Linear) and m.weight.shape[-1] % 64 == 0)
    mx.eval(p.model.parameters())
    once = Once(p.model.vision_encoder)
    p.model.vision_encoder = once
    rows, masks = [], []
    for i, f in enumerate(frames):
        if only is not None and i not in only:
            continue
        once.out = None
        for name in names:
            r = p.predict(f[..., ::-1].copy(), name)
            for box, s, m in zip(r.detections.boxes, r.detections.scores, r.masks.data):
                rows.append((i, names.index(name), float(s), *map(float, box)))
                masks.append(np.packbits(m))
    return dict(obj=np.array(rows, np.float32).reshape(-1, 7),
                obj_masks=np.stack(masks) if masks else np.zeros((0, (frames[0][..., 0].size + 7) // 8), np.uint8))


def main():
    job = json.loads(Path(sys.argv[1]).read_text())
    frames = np.load(job["frames"])
    out, times = {}, {}
    if job.get("depth"):
        t = time.time()
        out.update(depth_lens(frames, job["depth"]))
        times["profundidade"] = round(time.time() - t, 2)
    if job.get("names"):
        import mlx.core as mx
        mx.clear_cache()
        t = time.time()
        out.update(name_lens(frames, job["names"], job["sam"], job.get("score", .5), job.get("look")))
        times["identificação"] = round(time.time() - t, 2)
    np.savez(job["out"], times=np.array(json.dumps(times, ensure_ascii=False)), **out)


if __name__ == "__main__":
    main()
