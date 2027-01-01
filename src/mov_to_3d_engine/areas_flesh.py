"""Corpo inteiro em 3D a partir de um quadro só (SAM 3D Body, MLX). Roda no ambiente da placa de vídeo.

Trabalho (JSON): video, primeiro, linhas [[quadro, x0, y0, x1, y1, focal], ...] em pixels do vídeo, saida (.npz).
Com recorte (.npz: m, uma linha por linha do trabalho, em ordem de quadro), só a pessoa recortada fica na imagem.
Saída por linha: malha (18.439 pontos) e 70 juntas na câmera do quadro, na escala do modelo (perto de metros).
Uma lente longa não diz a distância absoluta com precisão; a forma e a distância RELATIVA de cada parte, sim.
"""
import json
from pathlib import Path
import sys
import time

import cv2
import mlx.core as mx
import mlx.nn as nn
import numpy as np

import areas_compact
import areas_cpu
from areas_clip import seek

SIDE = 512
BATCH = 4


def load(folder):
    from body_mlx.config import SAM3DConfig
    from body_mlx.model import SAM3DBody
    folder = Path(folder)
    config = SAM3DConfig.load(folder / "config.json")
    config.image_size = SIDE, SIDE * 3 // 4             # o arquivo diz quadrado, mas a rede lê só o miolo 3:4
    model = SAM3DBody(config)
    bits = json.loads((folder / "quantization.json").read_text())
    bits, group = bits["bits_by_module"], bits["group_size"]
    nn.quantize(model, group_size=group, bits=4, class_predicate=lambda k, m: dict(bits=bits[k], group_size=group) if k in bits else False)
    model.load_all_weights(str(folder))
    raw = areas_compact.load(folder / "model.safetensors")    # o leitor pula o viés de k_proj, que na versão compacta é usado
    model.load_weights([(k + ".biases", raw[k + ".biases"]) for k in bits if k.endswith(".k_proj")], strict=False)
    model.eval()
    return swift(model) if roomy() else areas_cpu.dense(model)


def roomy(need=5):
    """Placa NVIDIA com memória para os pesos abertos? No Mac e no processador o caminho é outro."""
    if sys.platform == "darwin" or areas_cpu.active():
        return False
    try:
        d = mx.device_info()
        return d.get("total_memory", d.get("memory_size", 0)) >= need * 1e9
    except (AttributeError, RuntimeError):
        return False


def swift(model):
    """Os pesos compactos abertos em 16 bits, para a placa não desfazer a compactação a cada conta.

    A malha muda em média 0,3 mm, o mesmo que ela já muda conforme o tamanho do lote.
    """
    from mlx.utils import tree_flatten, tree_map, tree_unflatten
    swap = []
    for name, m in tree_flatten(model.leaf_modules(), is_leaf=nn.Module.is_module):
        if isinstance(m, nn.QuantizedLinear):
            new = nn.Linear(1, 1, "bias" in m)
            new.weight = mx.dequantize(m.weight, m.scales, m.get("biases"), m.group_size, m.bits).astype(mx.float16)
            if "bias" in m:
                new.bias = m.bias
            swap.append((name, new))
    model.update_modules(tree_unflatten(swap))
    for b in model.backbone.blocks:
        b.half = mx.float16
        for part in (b.attention, b.mlp):
            part.update(tree_map(lambda v: v.astype(mx.float16), part.parameters()))
    mx.eval(model.parameters())
    mx.clear_cache()
    return model


def square(box):
    """Centro e lado do recorte quadrado que o modelo espera: caixa em 3:4 com um quarto de folga."""
    x0, y0, x1, y1 = box
    return (x0 + x1) / 2, (y0 + y1) / 2, max((x1 - x0) / .75, y1 - y0) * 1.25


def crop(image, box, config):
    x, y, s = square(box)
    g = SIDE / s
    cut = cv2.warpAffine(image, np.float32([[g, 0, SIDE/2 - g*x], [0, g, SIDE/2 - g*y]]), (SIDE, SIDE),
                         flags=cv2.INTER_AREA if g < 1 else cv2.INTER_LINEAR)
    edge = (SIDE - config.image_size[1]) // 2
    return (cut[:, edge:SIDE-edge, ::-1].astype(np.float32) / 255 - np.float32(config.image_mean)) / np.float32(config.image_std)


def run(model, images, boxes, focal, size):
    """images: BGR cheios; devolve malhas e juntas (N, ..., 3) na câmera."""
    w, h = size
    B = mx.array(np.float32([square(b) for b in boxes]))
    K = mx.array(np.float32([[f, w / 2, h / 2] for f in focal]))
    x = mx.array(np.stack([crop(i, b, model.config) for i, b in zip(images, boxes)]))
    tight = mx.concatenate([(B[:, :2] - K[:, 1:]) / K[:, :1], B[:, 2:] / K[:, :1]], 1)
    body, cam = model(x, cliff_condition=tight, bbox=B, img_size=(h, w), cam_int=K)
    at = model.translation(cam, B, K)[:, None]
    out = body["pred_vertices"] + at, body["pred_keypoints_3d"] + at, body["skeleton_state"], at
    mx.eval(*out)
    return [np.array(o.astype(mx.float32)) for o in out]


def alone(image, mask):
    """O quadro só com a pessoa do recorte, sobre cinza."""
    m = cv2.resize(mask.astype(np.float32), image.shape[1::-1], interpolation=cv2.INTER_LINEAR)[..., None]
    return (image * m + 128 * (1 - m)).astype(np.uint8)


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    job, start = json.loads(Path(sys.argv[1]).read_text()), time.time()
    rows = sorted(job["linhas"])
    model = load(job["pesos"])
    batch = 2 * BATCH if roomy(7) and mx.device_info().get("free_memory", 0) > 4e9 else BATCH      # livre depois de carregar
    only = np.load(job["recorte"])["m"] if job.get("recorte") else None
    cap, at, frame = cv2.VideoCapture(job["video"]), 0, None
    seek(cap, job["primeiro"], job["video"])
    mesh, joints, wait, pose, origin = [], [], [], [], []

    def flush():
        if wait:
            m, k, s, o = run(model, [i for i, _ in wait], [r[1:5] for _, r in wait], [r[5] for _, r in wait], wait[0][0].shape[1::-1])
            mesh.extend(m)
            pose.extend(s)
            origin.extend(o)
            joints.extend(k)
            wait.clear()
            mx.clear_cache()
            from areas_progress import report
            report("Malha corporal · vistas|Body mesh · views",len(mesh),len(rows))
            print(f"CORPO={len(mesh)}/{len(rows)}", flush=True)
    for i, r in enumerate(rows):
        while at <= r[0]:
            ok, frame = cap.read()
            at += 1
            if not ok:
                raise ValueError("O vídeo tem menos quadros que o pedido")
        wait.append((frame if only is None else alone(frame, only[i]), r))
        if len(wait) == batch:
            flush()
    flush()
    rig = {k:np.array(getattr(model.head_pose.body_model,k).astype(mx.float32)) for k in ("joint_parents","vert_indices","skin_indices","skin_weights")}
    np.savez(job["saida"], **rig, pose=np.array(pose), origin=np.array(origin), linhas=np.array(rows, np.float32), malha=np.array(mesh, np.float32), juntas=np.array(joints, np.float32),
             faces=np.array(model.head_pose.faces), segundos=time.time() - start, memoria_gb=mx.get_peak_memory() / 2**30)


if __name__ == "__main__":
    main()
