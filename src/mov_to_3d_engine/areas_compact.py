"""Os modelos no menor tamanho que dá o mesmo resultado, e a leitura deles.

Cada um perde só o que o programa já não usava: zeros guardados um a um, peças que nunca são chamadas, casas
decimais que a própria conta já descartava e, na identificação, a redução a 4 bits que antes era refeita a cada abertura.
A conversão é a mesma em qualquer Mac: o arquivo final tem tamanho e SHA-256 conhecidos (models.json).

Uso: areas_compact.py NOME ORIGEM DESTINO. Corpo, identificação e profundidade rodam no ambiente da placa de vídeo;
sam2.1_hiera_tiny.pt e geocalib-pinhole.tar, no principal. Arquivos originais continuam sendo lidos como antes.
"""
import json
from pathlib import Path
import struct
import sys

import numpy as np

FORMAT = "mov3d-compact-1"
KINDS = {"F32": np.float32, "F16": np.float16, "I32": np.int32, "U32": np.uint32, "U16": np.uint16, "U8": np.uint8, "BF16": np.uint16}
SPARSE = ("head_pose.body_model.pc_linear_weight", "head_pose.keypoint_mapping", "head_pose.body_model.face_shape_vectors")
BODY_UNUSED = tuple("head_pose.body_model." + k for k in ("parameter_limits", "pmi", "texcoord_faces", "texcoords"))


def header(path):
    with open(path, "rb") as f:
        n, = struct.unpack("<Q", f.read(8))
        if n > 100_000_000:
            raise ValueError("header")
        return json.loads(f.read(n)), 8 + n


def compact(path):
    return Path(path).is_file() and header(path)[0].get("__metadata__", {}).get("mov3d") == FORMAT


def raw(path):
    """{nome: (tipo, forma, números)} sem carregar o arquivo; BF16 aparece como inteiros de 16 bits."""
    head, start = header(path)
    head.pop("__metadata__", None)
    return {k: (v["dtype"], v["shape"], np.memmap(path, KINDS[v["dtype"]], "r", start + v["data_offsets"][0], tuple(v["shape"]))
                if v["data_offsets"][1] > v["data_offsets"][0] else np.zeros(v["shape"], KINDS[v["dtype"]])) for k, v in head.items()}


def write(path, tensors, **meta):
    """safetensors sempre na mesma ordem, para o SHA-256 ser um só."""
    head, at = {"__metadata__": dict(sorted({"mov3d": FORMAT, **meta}.items()))}, 0
    # Os tipos maiores primeiro: cada bloco começa alinhado ao próprio tamanho.
    order = sorted(tensors, key=lambda k: (-np.dtype(KINDS[tensors[k][0]]).itemsize, k))
    for k in order:
        kind, value = tensors[k]
        head[k] = dict(dtype=kind, shape=list(value.shape), data_offsets=[at, at + value.nbytes])
        at += value.nbytes
    text = json.dumps(head, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(text)) + text)
        for k in order:
            f.write(np.ascontiguousarray(tensors[k][1]).tobytes())


def body(source, target):
    out = {}
    for k, (kind, _, v) in raw(source).items():
        if k.startswith(BODY_UNUSED):
            continue
        if k in SPARSE:
            flat = np.asarray(v).reshape(len(v), -1)
            row, col = np.nonzero(flat)
            if flat.shape[1] > 65536:
                raise ValueError(k)
            out[k + ".values"] = "F32", flat[row, col]
            out[k + ".columns"] = "U16", col.astype(np.uint16)
            out[k + ".counts"] = "I32", np.bincount(row, minlength=len(flat)).astype(np.int32)
            out[k + ".shape"] = "I32", np.array(v.shape, np.int32)
        else:
            out[k] = kind, v
    write(target, out)


def expand(tensors):
    """Desfaz `body`: os zeros voltam ao lugar. Original passa intacto."""
    import mlx.core as mx
    tensors = dict(tensors)
    for k in SPARSE:
        if k + ".values" in tensors:
            value, col, count, shape = (np.array(tensors.pop(f"{k}.{x}")) for x in ("values", "columns", "counts", "shape"))
            full = np.zeros((len(count), int(np.prod(shape[1:]))), np.float32)
            full[np.repeat(np.arange(len(count)), count), col] = value
            tensors[k] = mx.array(full.reshape(shape))
    return tensors


def load(path):
    import mlx.core as mx
    return expand(mx.load(str(path)))


def four(_, m):
    """As camadas que a identificação usa em 4 bits."""
    import mlx.nn as nn
    return isinstance(m, nn.Linear) and m.weight.shape[-1] % 64 == 0


# Só o rastreador de vídeo do SAM 3.1 usa estes dois ramos; a identificação por nome, não.
SPARE = ("interactive_neck", "propagation_neck")


def quantized(v):
    """A mesma conta de mx.quantize(v, 64, 4) na placa de vídeo, número por número: o meio exato arredonda para longe do zero.

    No processador, mx.quantize arredonda o meio para o par e muda a identificação.
    """
    f = np.float32
    away = lambda x: np.trunc(x) + np.copysign((np.abs(x - np.trunc(x)) >= .5).astype(f), x)
    g = v.reshape(len(v), -1, 64)
    low, high = g.min(-1), g.max(-1)
    scale = np.maximum((high - low) / f(15), f(1e-7))
    side = np.abs(low) > np.abs(high)
    scale, edge = np.where(side, scale, -scale), np.where(side, low, high)
    steps = away(edge / scale)
    some = steps != 0
    scale = np.where(some, edge / np.where(some, steps, f(1)), scale).astype(f)
    bias = np.where(some, edge, f(0)).astype(f)
    q = np.clip(away((g - bias[..., None]) / scale[..., None]), 0, 15).astype(np.uint32).reshape(len(v), -1, 8)
    return (q << (4 * np.arange(8, dtype=np.uint32))).sum(-1, dtype=np.uint32), brain(scale), brain(bias)


def brain(x):
    """float32 para bfloat16, meio exato para o par."""
    u = x.view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def names(source, target):
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_cv.models.sam3.sam31_checkpoint import load_sam3_weights
    from mlx_cv.models.sam3.sam31_modeling import SAM3Model
    model = load_sam3_weights(SAM3Model(), source)
    for k in SPARE:
        delattr(model.vision_encoder, k)
    small, out = {k + ".weight" for k, m in model.named_modules() if four(k, m)}, {}
    for k, v in tree_flatten(model.parameters()):
        if k in small:
            if v.dtype != mx.bfloat16:
                raise ValueError(k)
            q, scale, bias = quantized(np.array(v.astype(mx.float32)))
            base = k.removesuffix("weight")
            out[k], out[base + "scales"], out[base + "biases"] = ("U32", q), ("BF16", scale), ("BF16", bias)
        elif v.dtype == mx.bfloat16:
            out[k] = "BF16", np.array(v.view(mx.uint16))
        else:
            out[k] = {mx.float32: "F32"}[v.dtype], np.array(v)
    write(target, out)


def namer(folder, score):
    """SAM3Processor com os pesos já em 4 bits; com o arquivo original, reduz agora."""
    import mlx.core as mx
    import mlx.nn as nn
    import areas_cpu
    from mlx_cv.models.sam3.sam31_predictor import SAM3Processor
    path = Path(folder) / "model.safetensors"
    if compact(path):
        from mlx_cv.models.sam3.sam31_modeling import SAM3Model
        model = SAM3Model()
        for k in SPARE:
            setattr(model.vision_encoder, k, lambda _: ((), ()))
        nn.quantize(model, group_size=64, bits=4, class_predicate=four)
        model.load_weights(list(mx.load(str(path)).items()), strict=True)
        p = SAM3Processor(model, bpe_path=path.with_name("bpe_simple_vocab_16e6.txt.gz"), score_threshold=score)
    else:
        p = SAM3Processor.from_pretrained(str(folder), local_files_only=True, score_threshold=score)
        if not areas_cpu.active():
            nn.quantize(p.model, group_size=64, bits=4, class_predicate=four)
    if areas_cpu.active():
        areas_cpu.dense(p.model)
    mx.eval(p.model.parameters())
    return p


def depth(source, target):
    """A entrada de câmeras conhecidas (cam_enc) nunca é chamada: aqui as câmeras são a resposta, não a pergunta."""
    write(target, {k: (kind, v) for k, (kind, _, v) in raw(source).items() if ".cam_enc." not in k})


def deep(folder):
    import mlx.core as mx
    from mlx.utils import tree_flatten, tree_unflatten
    from mlx_cv.models.depth_anything_v3 import DA3MultiViewConfig, DepthAnythingV3MultiView
    path, config = Path(folder) / "model.safetensors", DA3MultiViewConfig.small()
    if not compact(path):
        return DepthAnythingV3MultiView.from_pretrained(str(folder), config=config)
    from mlx_cv.models.depth_anything_v3 import convert
    model = DepthAnythingV3MultiView(config)
    state = {k: np.array(v) for k, v in mx.load(str(path)).items()}
    rows = list(convert._with_default_aux_layernorm_items(convert.convert_da3_multiview_state_dict(state)))
    have, need = {k: tuple(v.shape) for k, v in rows}, {k: tuple(v.shape) for k, v in tree_flatten(model.parameters()) if not k.startswith("cam_enc.")}
    if have != need:
        raise ValueError("da3-small")
    model.update(tree_unflatten(rows))
    model.cam_enc = None
    mx.eval(model.parameters())
    return model


def halved(source, target, pick):
    """Grava em 16 bits os pesos escolhidos; o PyTorch volta a 32 sozinho ao preencher a rede."""
    import io
    import torch

    def walk(x, name=""):
        if isinstance(x, torch.Tensor):
            return x.half() if x.dtype == torch.float32 and pick(name, x) else x
        return type(x)((k, walk(v, f"{name}.{k}")) for k, v in x.items()) if isinstance(x, dict) else x

    held = io.BytesIO()     # num arquivo, o nome temporário entraria no conteúdo e mudaria o SHA-256
    torch.save(walk(torch.load(source, map_location="cpu", weights_only=True)), held)
    Path(target).write_bytes(held.getbuffer())


def gravity(source, target):
    """A diferença (centésimos de grau) é a mesma que o leitor já tem entre duas leituras iguais."""
    halved(source, target, lambda name, x: True)


def dense(source, target):
    """Só as matrizes da imagem e da memória, que o rastreador já multiplica em 16 bits: a máscara sai igual."""
    halved(source, target, lambda name, x: name.endswith(".weight") and x.ndim in (2, 4) and name.startswith((".model.image_encoder.", ".model.memory_attention.")))


MAKERS = {"sam3d-body-6bit/model.safetensors": body, "sam31-mlx/model.safetensors": names, "da3-small/model.safetensors": depth,
          "sam2.1_hiera_tiny.pt": dense, "geocalib-pinhole.tar": gravity}

if __name__ == "__main__":
    MAKERS[sys.argv[1]](sys.argv[2], sys.argv[3])
