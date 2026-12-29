"""Lentes do mundo: o que é cada coisa (por nome) e a que distância está. Roda na placa de vídeo (MLX).

Recebe os quadros-chave já lidos por areas_sensor. A imagem é codificada uma vez
e a mesma codificação responde a todos os nomes.
"""
import json
from pathlib import Path
import sys
import time
from areas_progress import measured, report

import numpy as np


ROOM = 384 << 20    # memória de vídeo para a tabela de atenção de cada faixa


def slim(model):
    """A mesma rede em pedaços, para caber numa placa de 8 GB sem travar o computador.

    Inteira, só a tabela que cruza 26 quadros passa de 8 GB, e o Windows a joga na memória comum.
    Cada ponto só olha para a própria linha da tabela, e a parte final trata cada quadro sozinho: dividir não muda a conta.
    """
    from dataclasses import replace
    import mlx.core as mx
    from mlx_cv.backbones.vision.dinov2.anyview import DA3Attention, apply_da3_rope

    class Bands(DA3Attention):
        def __call__(self, x, *, pos=None):
            n, m, c = x.shape
            q, k, v = (self.qkv(x).reshape(n, m, 3, self.num_heads, self.head_dim)[:, :, i].transpose(0, 2, 1, 3) for i in range(3))
            q, k = self.q_norm(q), self.k_norm(k)
            if self.rope_frequency is not None and pos is not None:
                q, k = (apply_da3_rope(a, pos, frequency=self.rope_frequency) for a in (q, k))
            step = max(1, ROOM // (8 * n * self.num_heads * m))
            parts = []
            for i in range(0, m, step):
                parts.append(mx.softmax((q[:, :, i:i + step] @ k.swapaxes(2, 3)) * self.scale, axis=-1) @ v)
                mx.eval(parts[-1])
            return self.proj(mx.concatenate(parts, 2).transpose(0, 2, 1, 3).reshape(n, m, c))

    class Few:
        """Quatro quadros por vez na parte final."""

        def __init__(self, head):
            self.head = head

        def __call__(self, inp, **k):
            own, parts = inp.features, []
            for i in range(0, own.intermediates[0].data.shape[1], 4):
                cut = [replace(m, data=m.data[:, i:i + 4]) for m in own.intermediates]
                out = self.head(replace(inp, features=replace(own, intermediates=cut)), **k)
                parts.append(out.data["depth"])
                mx.eval(parts[-1])
            out.data = dict(depth=mx.concatenate(parts, 1))
            return out
    for b in model.backbone.blocks:
        b.attn.__class__ = Bands
    model.head = Few(model.head)


def depth_lens(frames, folder, group=26):
    """Profundidade, focal e câmera coerentes entre os quadros-chave (Depth Anything 3).

    A memória cresce com o quadrado do número de vistas: acima de `group` a conta é feita
    em grupos vizinhos, e só a profundidade é comparável entre eles (após acertar a escala).
    """
    import cv2
    import mlx.core as mx
    from mlx_cv.models.depth_anything_v3 import DA3MultiViewConfig, DepthAnythingV3MultiView
    import areas_cpu
    import areas_host
    model = DepthAnythingV3MultiView.from_pretrained(str(folder), config=DA3MultiViewConfig.small())
    areas_cpu.dense(model)
    if areas_host.WINDOWS and not areas_cpu.active():
        slim(model)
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
        report("Profundidade · quadros-chave|Depth · keyframes",int(rows[-1])+1,n)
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
    import areas_cpu
    from mlx_cv.models.sam3.sam31_predictor import SAM3Processor
    p = SAM3Processor.from_pretrained(str(folder), local_files_only=True, score_threshold=score)
    if areas_cpu.active():
        areas_cpu.dense(p.model)
    else:
        nn.quantize(p.model, group_size=64, bits=4,
                    class_predicate=lambda _, m: isinstance(m, nn.Linear) and m.weight.shape[-1] % 64 == 0)
    mx.eval(p.model.parameters())
    once = Once(p.model.vision_encoder)
    p.model.vision_encoder = once
    rows, masks = [], []
    # Reuse deterministic detections only on byte-identical image samples.
    import hashlib
    known = {}
    ids = [i for i in range(len(frames)) if only is None or i in only]
    for i in measured(ids,"Identificação · quadros-chave|Detection · keyframes"):
        f=frames[i]
        key = hashlib.sha256(np.ascontiguousarray(f)).digest()
        if key in known and np.array_equal(frames[known[key][0]],f):
            _,start,end = known[key]
            for j in range(start,end):
                rows.append((i,*rows[j][1:]))
                masks.append(masks[j])
            continue
        start=len(rows)
        once.out = None
        for name in names:
            r = p.predict(f[..., ::-1].copy(), name)
            for box, s, m in zip(r.detections.boxes, r.detections.scores, r.masks.data):
                rows.append((i, names.index(name), float(s), *map(float, box)))
                masks.append(np.packbits(m))
        known[key]=(i,start,len(rows))
    return dict(obj=np.array(rows, np.float32).reshape(-1, 7),
                obj_masks=np.stack(masks) if masks else np.zeros((0, (frames[0][..., 0].size + 7) // 8), np.uint8))


def names_nvidia(job):
    """No Windows com NVIDIA a identificação roda em PyTorch: mesmo modelo, sem estourar a memória da placa."""
    import subprocess
    import tempfile
    import areas_host
    python = areas_host.python(Path(__file__).resolve().parents[2] / ".venv")
    if not areas_host.WINDOWS or not python.is_file():
        return None
    with tempfile.TemporaryDirectory() as tmp:
        ask, answer = Path(tmp) / "j.json", Path(tmp) / "o.npz"
        ask.write_text(json.dumps(dict(job, out=str(answer))), encoding="utf-8")
        r = subprocess.run([str(python), str(Path(__file__).with_name("areas_names.py")), str(ask)], stderr=subprocess.PIPE, text=True)
        if r.returncode == 3:    # sem placa NVIDIA
            return None
        if r.returncode:
            raise RuntimeError(r.stderr.strip()[-400:])
        with np.load(answer) as z:
            return {k: z[k] for k in z.files}


def main():
    job = json.loads(Path(sys.argv[1]).read_text())
    frames = np.load(job["frames"])
    out, times = {}, {}
    if job.get("depth"):
        t = time.time()
        out.update(depth_lens(frames, job["depth"]))
        times["profundidade"] = round(time.time() - t, 2)
    if job.get("names"):
        if "depth" in job:
            import mlx.core as mx
            mx.clear_cache()
        t = time.time()
        out.update(names_nvidia(job) or name_lens(frames, job["names"], job["sam"], job.get("score", .5), job.get("look")))
        times["identificação"] = round(time.time() - t, 2)
    np.savez(job["out"], times=np.array(json.dumps(times, ensure_ascii=False)), **out)


if __name__ == "__main__":
    main()
