"""Segue cada alvo por nome em TODOS os quadros, com máscara própria.

O modelo de imagem (areas_world) acha o alvo nos quadros-chave. Aqui um rastreador
de vídeo leve (SAM 2.1 tiny) liga esses achados quadro a quadro, dentro de uma janela
que acompanha o alvo. A janela dá resolução a alvos distantes e deixa a conta leve.
Quando o alvo some, o quadro fica sem máscara: nada é inventado.
"""
from collections import OrderedDict
import os
from pathlib import Path

import cv2
from areas_masks import bounds
import numpy as np

import areas_host

os.environ.setdefault("TQDM_DISABLE", "1")     # a barra do SAM 2 enche o registro do Studio

SIDE = 512          # lado que o rastreador enxerga
KEEP = 640          # lado maior da máscara guardada
RECALL = 4          # conferências mais próximas que o rastreador relê a cada quadro
LOST = 12           # quadros sem ver o alvo até desistir de um trecho auxiliar


class Brisk:
    """torch.nn.functional com a atenção em 16 bits: na NVIDIA é a única forma que usa o caminho rápido da placa.

    Um terço a menos de tempo por quadro. A máscara muda menos do que com um nível de ruído na imagem.
    """

    def __init__(self, plain):
        self.plain = plain

    def __getattr__(self, name):
        return getattr(self.plain, name)

    def scaled_dot_product_attention(self, q, k, v, *rest, **more):
        import torch
        if q.device.type != "cuda" or q.dtype != torch.float32:
            return self.plain.scaled_dot_product_attention(q, k, v, *rest, **more)
        return self.plain.scaled_dot_product_attention(q.half(), k.half(), v.half(), *rest, **more).float()


def brisk():
    """Liga a atenção rápida só dentro do SAM 2; o resto do PyTorch fica como está."""
    from sam2.modeling.backbones import hieradet
    from sam2.modeling.sam import transformer
    for part in (hieradet, transformer):
        if not isinstance(part.F, Brisk):
            part.F = Brisk(part.F)


def swift(model):
    """Na Apple, a leitura da imagem e a da memória vão em 16 bits: menos da metade do tempo por quadro.

    A máscara é desenhada e guardada em precisão cheia.
    """
    import functools
    import torch

    def half(run):
        @functools.wraps(run)
        def go(*a, **k):
            with torch.autocast("mps", dtype=torch.float16):
                return full(run(*a, **k))
        return go

    def full(x):
        if isinstance(x, torch.Tensor):
            return x.float() if x.dtype == torch.float16 else x
        if isinstance(x, dict):
            return {k: full(v) for k, v in x.items()}
        return type(x)(map(full, x)) if isinstance(x, (list, tuple)) else x
    model.forward_image = half(model.forward_image)
    model.memory_attention.forward = half(model.memory_attention.forward)


def predictor(folder, device=None):
    from hydra import initialize_config_module
    from hydra.core.global_hydra import GlobalHydra
    from sam2.build_sam import build_sam2_video_predictor
    if not GlobalHydra.instance().is_initialized():
        initialize_config_module("sam2", version_base="1.2")
    device = device or areas_host.device()
    if str(device).startswith("cuda"):
        brisk()
    model = build_sam2_video_predictor("configs/sam2.1/sam2.1_hiera_t.yaml", str(Path(folder) / "sam2.1_hiera_tiny.pt"),
                                      device=device, hydra_overrides_extra=[f"++model.image_size={SIDE}"])
    # SAM2's optional connected-component extension is not built here: without it every frame throws and skips the step.
    model.fill_hole_area = 0
    if str(device).startswith("mps"):
        swift(model)
    model.max_cond_frames_in_attn = RECALL      # sem teto, cada conferência deixa todos os quadros seguintes mais lentos
    return model


def box_of(mask):
    x, y, a, b = bounds(mask)
    return np.array([x, y, x + a, y + b], float) if a else None


class Window:
    """Quadrado que acompanha o alvo; cresce enquanto ele está perdido."""

    def __init__(self, frames, anchors, *, detail=False):
        # Keep context for body parts and the original dense pass.
        self.margin = 1.85 if detail else 3.0
        self.frames, self.shape = frames, frames[0].shape[:2]
        self.full = float(max(self.shape))
        self.fixed = {f: self.around(box_of(m)) for f, m in anchors.items()}
        self.at, self.now, self.speed = {}, None, np.zeros(2)

    def around(self, box):
        side = np.clip(self.margin * max(box[2] - box[0], box[3] - box[1]), 160, self.full)
        return np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2, side])

    def square(self, f):
        if f in self.fixed:
            self.now = self.fixed[f]
        elif self.now is None:
            self.now = np.array([self.shape[1] / 2, self.shape[0] / 2, self.full])
        self.at[f] = self.now.copy()
        return self.at[f]

    def matrix(self, w):
        k = SIDE / w[2]
        return np.array([[k, 0, SIDE / 2 - k * w[0]], [0, k, SIDE / 2 - k * w[1]]])

    def crop(self, f):
        w = self.square(f)
        inter = cv2.INTER_AREA if w[2] > SIDE else cv2.INTER_LINEAR
        return cv2.warpAffine(self.frames[f], self.matrix(w), (SIDE, SIDE), flags=inter, borderMode=cv2.BORDER_CONSTANT,
                              borderValue=(104, 116, 124))

    def paste(self, f, logits):
        M = self.matrix(self.at[f])
        h, w = self.shape
        return cv2.warpAffine(logits, M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT,
                              borderValue=-20.) > 0

    def advance(self, box):
        """Escolhe a janela do próximo quadro."""
        if box is None:
            self.speed *= 0
            self.now = np.array([*self.now[:2], min(self.full, self.now[2] * 1.12)])
            if self.now[2] >= self.full * .98:
                self.now = np.array([self.shape[1] / 2, self.shape[0] / 2, self.full])
            return
        new = self.around(box)
        self.speed = .5 * self.speed + .5 * np.clip(new[:2] - self.now[:2], -.3 * new[2], .3 * new[2])
        new[:2] += .5 * self.speed
        new[2] = np.exp(.7 * np.log(self.now[2]) + .3 * np.log(new[2])) if new[2] < self.now[2] else new[2]
        self.now = new


class Lazy:
    """Quadros recortados só na hora em que o rastreador pede."""

    def __init__(self, window, n):
        self.window, self.n = window, n

    def __len__(self):
        return self.n

    def __getitem__(self, f):
        import torch
        x = self.window.crop(f)[..., ::-1].astype(np.float32) / 255
        x = (x - np.float32([.485, .456, .406])) / np.float32([.229, .224, .225])
        return torch.from_numpy(x.transpose(2, 0, 1).copy())


def new_state(model, images):
    device = model.device
    return dict(images=images, num_frames=len(images), offload_video_to_cpu=True, offload_state_to_cpu=False,
                video_height=SIDE, video_width=SIDE, device=device, storage_device=device,
                point_inputs_per_obj={}, mask_inputs_per_obj={}, cached_features={}, constants={},
                obj_id_to_idx=OrderedDict(), obj_idx_to_id=OrderedDict(), obj_ids=[], output_dict_per_obj={},
                temp_output_dict_per_obj={}, frames_tracked_per_obj={})


def follow(model, frames, anchors, lo, hi, tick=lambda: None):
    """Máscaras de um alvo entre lo e hi. anchors: {quadro: máscara no tamanho do quadro}."""
    import torch
    anchors = {f: m for f, m in anchors.items() if lo <= f < hi and m.sum() >= 12}
    masks, scores = {}, {}
    if not anchors:
        return masks, scores
    window = Window(frames, anchors)
    ctx = areas_host.exact(model.device.type)
    with torch.inference_mode(), ctx:
        state = new_state(model, Lazy(window, hi))
        for f, m in anchors.items():
            window.square(f)
            small = cv2.warpAffine(m.astype(np.float32), window.matrix(window.at[f]), (SIDE, SIDE), flags=cv2.INTER_AREA) > .5
            model.add_new_mask(state, f, 1, small)
            masks[f], scores[f] = m.astype(bool), 1.

        def run(start, stop, step, limit=None):
            missing = 0
            window.speed[:] = 0
            for f, _, out in model.propagate_in_video(state, start_frame_idx=start, max_frame_num_to_track=abs(stop - start), reverse=step < 0):
                if f == start or f in anchors:
                    window.now = window.fixed.get(f, window.now)
                    window.speed[:] = 0
                    missing = 0
                    if f != start and step < 0 and limit is not None:
                        break
                    continue
                row = state["output_dict_per_obj"][0]["non_cond_frame_outputs"][f]
                score = float(torch.sigmoid(row["object_score_logits"].float()).item())
                m = window.paste(f, out[0, 0].float().cpu().numpy()) if score > .5 else None
                ok = m is not None and m.sum() >= 12
                tick()
                if limit is not None and f in masks:
                    break   # encontrou o que já estava seguido
                if ok:
                    masks[f], scores[f] = m, score
                missing = 0 if ok else missing + 1
                if limit and missing > limit:
                    break
                window.advance(box_of(m) if ok else None)
        first = min(anchors)
        run(first, hi - 1, 1)
        if first > lo:
            run(first, lo, -1)
        # O alvo reapareceu entre dois quadros-chave: volta de cada um até onde ele foi visto.
        for f in sorted(anchors)[1:]:
            if f - 1 not in masks:
                run(f, lo, -1, LOST)
    return masks, scores


def iou(a, b):
    u = np.count_nonzero(a | b)
    return np.count_nonzero(a & b) / u if u else 0.


def measure(mask):
    """Medidas do alvo na imagem: área, centro, caixa e contorno."""
    m = mask.astype(np.uint8)
    lines, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    big = max(lines, key=cv2.contourArea)
    M = cv2.moments(m, True)
    poly = _sample_outline(big)
    (_, _), (a, b), angle = cv2.minAreaRect(big)
    return dict(area=M["m00"], centro=[M["m10"] / M["m00"], M["m01"] / M["m00"]], caixa=box_of(mask), contorno=poly,
                lados=[max(a, b), min(a, b)], angulo=float(angle if a >= b else angle + 90))


def contour_only(mask):
    """Mesmo contorno externo, sem calcular centro, área e caixa girada."""
    m = mask.view(np.uint8) if mask.dtype == np.bool_ else mask.astype(np.uint8, copy=False)
    lines, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return _sample_outline(max(lines, key=cv2.contourArea))


def _sample_outline(big):
    poly = big[:, 0].astype(float)
    if len(poly) > 48:
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.r_[poly, poly[:1]], axis=0), axis=1))]
        s = np.linspace(0, d[-1], 49)[:-1]
        loop = np.r_[poly, poly[:1]]
        poly = np.stack([np.interp(s, d, loop[:, a]) for a in (0, 1)], 1)
    return poly
