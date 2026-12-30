"""Identificação por nome (SAM 3.1) em PyTorch, para placas NVIDIA.

É o mesmo detector e são os mesmos pesos do caminho MLX usado no Mac. A diferença é a conta:
aqui a atenção não guarda a matriz inteira na memória de vídeo, a imagem é codificada uma vez,
os nomes são respondidos juntos e a máscara só é desenhada para o que foi encontrado.
"""
import importlib.util
import json
import math
from pathlib import Path
import struct
import sys

import numpy as np
import torch
import torch.nn.functional as F

SIZE, PATCH, GRID, WINDOW, WHOLE = 1008, 14, 72, 24, (7, 15, 23, 31)
TOGETHER = 7    # nomes por vez


def tokenizer(folder):
    """Separador de palavras do próprio modelo; é um arquivo Python puro do ambiente de visão."""
    import areas_host
    root = areas_host.vision_python().parents[1]
    found = next(iter(root.glob("[Ll]ib/**/mlx_cv/models/sam3/tokenizer.py")), None)
    if found is None:
        raise ValueError("O separador de palavras do SAM 3.1 não foi encontrado")
    spec = importlib.util.spec_from_file_location("sam31_tokenizer", found)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.SAM3Tokenizer(Path(folder) / "bpe_simple_vocab_16e6.txt.gz", clean="lower")


def read_weights(path, device):
    """Só a parte que detecta: a imagem em meia precisão, o restante em precisão cheia."""
    skip = ("interactive_neck", "propagation_neck", "text_encoder.text_projection")
    with open(path, "rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        table = json.loads(f.read(size))
    raw = np.memmap(path, np.uint8, "c", offset=8 + size)
    kinds = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
    out = {}
    for name, item in table.items():
        if not name.startswith("detector.") or any(s in name for s in skip):
            continue
        a, b = item["data_offsets"]
        v = torch.from_numpy(raw[a:b]).view(kinds[item["dtype"]]).reshape(item["shape"])
        if v.ndim == 4:    # canais por último no arquivo, primeiro no PyTorch
            v = v.permute(3, 0, 1, 2) if ".scale_layers." in name else v.permute(0, 3, 1, 2)
        half = ".backbone." in name or ".text_model." in name
        out[name[9:]] = v.contiguous().to(device, torch.bfloat16 if half and device == "cuda" else torch.float32)
    return out


def sine(x, n=128, scale=2 * math.pi):
    t = torch.arange(n, device=x.device, dtype=torch.float32)
    p = x[..., None] * scale / 10000 ** (2 * (t // 2) / n)
    return torch.stack([p[..., 0::2].sin(), p[..., 1::2].cos()], -1).flatten(-2)


class Detector:
    def __init__(self, folder, device):
        self.w, self.device = read_weights(Path(folder) / "model.safetensors", device), device
        self.tokens = tokenizer(folder)
        steps = torch.arange(1, GRID + 1, device=device, dtype=torch.float32) / (GRID + 1e-6)
        y, x = torch.meshgrid(steps, steps, indexing="ij")
        self.place = torch.cat([sine(y), sine(x)], -1).reshape(1, GRID * GRID, 256)
        self.turn = {n: self.rotary(n, WINDOW / n) for n in (WINDOW, GRID)}

    def rotary(self, n, scale):
        f = 1 / 10000 ** (torch.arange(0, 64, 4, device=self.device, dtype=torch.float32) / 64)
        i = torch.arange(n * n, device=self.device)
        a = torch.cat([torch.outer((i % n) * scale, f), torch.outer((i // n) * scale, f)], -1).repeat_interleave(2, -1)
        return a.cos(), a.sin()

    def linear(self, name, x):
        return F.linear(x, self.w[name + ".weight"], self.w.get(name + ".bias"))

    def norm(self, name, x):
        w = self.w[name + ".weight"]
        return F.layer_norm(x, w.shape, w, self.w[name + ".bias"], 1e-5)

    def heads(self, name, x, n):
        return self.linear(name, x).unflatten(-1, (n, -1)).transpose(1, 2)

    def attend(self, name, q, k, v, mask=None, n=8, end="o_proj"):
        out = F.scaled_dot_product_attention(self.heads(name + ".q_proj", q, n), self.heads(name + ".k_proj", k, n),
                                             self.heads(name + ".v_proj", v, n), attn_mask=mask)
        return self.linear(f"{name}.{end}", out.transpose(1, 2).flatten(2))

    def mlp(self, name, x, act=F.relu):
        return self.linear(name + ".fc2", act(self.linear(name + ".fc1", x)))

    def stack(self, name, x, n):
        for i in range(1, n):
            x = F.relu(self.linear(f"{name}.layer{i}", x))
        return self.linear(f"{name}.layer{n}", x)

    def image(self, pixels):
        """Características da imagem nas três escalas que a detecção usa."""
        at = "vision_encoder.backbone."
        w = self.w[at + "embeddings.patch_embeddings.projection.weight"]
        x = F.conv2d(pixels.to(w.dtype), w, stride=PATCH).permute(0, 2, 3, 1)
        x = x + self.w[at + "embeddings.position_embeddings"].reshape(1, 24, 24, -1).repeat(1, 3, 3, 1)
        x = self.norm(at + "layer_norm", x)
        b, c = len(x), x.shape[-1]
        for i in range(32):
            name, whole = f"{at}layers.{i}.", i in WHOLE
            h = self.norm(name + "layer_norm1", x)
            n = GRID if whole else WINDOW
            if not whole:
                h = h.reshape(b, GRID // n, n, GRID // n, n, c).transpose(2, 3)
            h = h.reshape(-1, n * n, c)
            cos, sin = self.turn[n]
            q, k, v = (self.heads(f"{name}attention.{p}_proj", h, 16) for p in "qkv")
            q, k = (((s * cos) + torch.stack([-s[..., 1::2], s[..., 0::2]], -1).flatten(-2) * sin).to(v.dtype)
                    for s in (q.float(), k.float()))
            h = self.linear(name + "attention.o_proj", F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2))
            if not whole:
                h = h.reshape(b, GRID // n, GRID // n, n, n, c).transpose(2, 3)
            x = x + h.reshape(b, GRID, GRID, c)
            x = x + self.mlp(name + "mlp", self.norm(name + "layer_norm2", x), F.gelu)
        x, out = x.permute(0, 3, 1, 2).float(), []
        for i, ups in enumerate(((0, 2), (0,), ())):
            name, h = f"vision_encoder.neck.fpn_layers.{i}.", x
            for j in ups:
                if j:
                    h = F.gelu(h)
                h = F.conv_transpose2d(h, self.w[f"{name}scale_layers.{j}.weight"], self.w[f"{name}scale_layers.{j}.bias"], stride=2)
            h = F.conv2d(h, self.w[name + "proj1.weight"], self.w[name + "proj1.bias"])
            out.append(F.conv2d(h, self.w[name + "proj2.weight"], self.w[name + "proj2.bias"], padding=1))
        return out

    def words(self, names):
        """Cada nome vira a pergunta feita à imagem; serve para todos os quadros."""
        ids = torch.from_numpy(self.tokens(list(names))).to(self.device)
        at = "text_encoder.text_model."
        x = self.w[at + "embeddings.token_embedding.weight"][ids] + self.w[at + "embeddings.position_embedding.weight"][:ids.shape[1]]
        n = ids.shape[1]
        mask = torch.full((n, n), -1e9, device=self.device).triu(1).to(x.dtype)[None, None]
        for i in range(24):
            name = f"{at}encoder.layers.{i}."
            h = self.norm(name + "layer_norm1", x)
            x = x + self.attend(name + "self_attn", h, h, h, mask, 16, "out_proj")
            x = x + self.mlp(name + "mlp", self.norm(name + "layer_norm2", x), F.gelu)
        return self.linear("text_projection", self.norm(at + "final_layer_norm", x).float()), ids != 0

    def nothing_drawn(self, low):
        """Sinal de que nenhuma caixa foi desenhada; o modelo sempre o recebe."""
        at = "geometry_encoder."
        x = self.norm(at + "prompt_layer_norm", self.linear(at + "final_proj", self.w[at + "cls_embed.weight"][None]))
        for i in range(3):
            name = f"{at}layers.{i}."
            h = self.norm(name + "layer_norm1", x)
            x = x + self.attend(name + "self_attn", h, h, h)
            x = x + self.attend(name + "cross_attn", self.norm(name + "layer_norm2", x), low + self.place, low)
            x = x + self.mlp(name + "mlp", self.norm(name + "layer_norm3", x))
        return self.norm(at + "output_layer_norm", x)

    def near(self, boxes):
        """Quanto cada lugar da imagem pesa para cada caixa."""
        cx, cy, w, h = boxes.unbind(-1)
        c = torch.arange(GRID, device=self.device, dtype=torch.float32) / GRID

        def side(a, b, name):
            d = 8 * (c[None, None, :, None] - torch.stack([a, b], -1)[:, :, None])
            return self.stack(name, d.sign() * (d.abs() + 1).log() / math.log(8), 2)
        x = side(cx - w / 2, cx + w / 2, "detr_decoder.box_rpb_embed_x")
        y = side(cy - h / 2, cy + h / 2, "detr_decoder.box_rpb_embed_y")
        return F.pad((y[:, :, :, None] + x[:, :, None]).flatten(2, 3).permute(0, 3, 1, 2), (0, 0, 1, 0))

    def ask(self, scales, empty, text, valid, score):
        """Caixas, notas e máscaras (288x288) de cada nome."""
        b, low = len(text), scales[-1].flatten(2).transpose(1, 2)
        prompt = torch.cat([text, empty.expand(b, -1, -1)], 1)
        valid = torch.cat([valid, valid.new_ones(b, 1)], 1)
        mask = ((~valid) * -1e9).float()[:, None, None]
        x = low.expand(b, -1, -1)
        with torch.autocast(self.device, torch.bfloat16, enabled=self.device == "cuda"):    # a parte mais pesada; as caixas seguem em precisão cheia
            for i in range(6):
                name = f"detr_encoder.layers.{i}."
                h = self.norm(name + "layer_norm1", x)
                x = x + self.attend(name + "self_attn", h + self.place, h + self.place, h)
                x = x + self.attend(name + "cross_attn", self.norm(name + "layer_norm2", x), prompt, prompt, mask)
                x = x + self.mlp(name + "mlp", self.norm(name + "layer_norm3", x))
        at, seen = "detr_decoder.", x
        boxes = self.w[at + "reference_points.weight"].sigmoid()[None].expand(b, -1, -1)
        h = torch.cat([self.w[at + "presence_token.weight"], self.w[at + "query_embed.weight"]])[None].expand(b, -1, -1)
        for i in range(6):
            name = f"{at}layers.{i}."
            cx, cy, w, t = boxes.unbind(-1)
            pos = F.pad(self.stack(at + "ref_point_head", torch.cat([sine(v) for v in (cy, cx, w, t)], -1), 2), (0, 0, 1, 0))
            h = self.norm(name + "self_attn_layer_norm", h + self.attend(name + "self_attn", h + pos, h + pos, h))
            h = self.norm(name + "text_cross_attn_layer_norm", h + self.attend(name + "text_cross_attn", h + pos, prompt, prompt, mask))
            h = self.norm(name + "vision_cross_attn_layer_norm",
                          h + self.attend(name + "vision_cross_attn", h + pos, seen + self.place, seen, self.near(boxes)))
            h = self.norm(name + "mlp_layer_norm", h + self.mlp(name + "mlp", h))
            q = self.norm(at + "output_layer_norm", h[:, 1:])
            back = (boxes.clamp(min=1e-3) / (1 - boxes).clamp(min=1e-3)).log()
            boxes = (self.stack(at + "box_head", q, 3) + back).sigmoid()
        there = self.stack(at + "presence_head", self.norm(at + "presence_layer_norm", h[:, :1]), 3)[..., 0].clamp(-10, 10).sigmoid()
        at = "dot_product_scoring."
        p = self.norm(at + "text_mlp_out_norm", prompt + self.stack(at + "text_mlp", prompt, 2))
        p = (p * valid[..., None]).sum(1) / valid.sum(1, keepdim=True)
        s = (self.linear(at + "query_proj", q) @ self.linear(at + "text_proj", p)[..., None])[..., 0] / 16
        s = (s.clamp(-12, 12).sigmoid() * there).clamp(1e-3, 1 - 1e-3)    # nota conjunta; a presença conta duas vezes, como no original
        s = (s / (1 - s)).log().clamp(-10, 10).sigmoid() * there
        keep = s >= score
        rows = keep.any(1).nonzero()[:, 0]
        found = [None] * b
        if len(rows):
            masks = self.draw(scales, seen[rows], prompt[rows], mask[rows], q[rows])
            for r, m in zip(rows.tolist(), masks):
                found[r] = boxes[r][keep[r]], s[r][keep[r]], m[keep[r]]
        return found

    def draw(self, scales, seen, prompt, mask, queries):
        at = "mask_decoder."
        x = seen + self.attend(at + "prompt_cross_attn", self.norm(at + "prompt_cross_attn_norm", seen), prompt, prompt, mask)
        x = x.transpose(1, 2).unflatten(-1, (GRID, GRID))
        for i, skip in enumerate((scales[1], scales[0])):
            x = F.interpolate(x, skip.shape[-2:], mode="nearest") + skip
            x = F.conv2d(x, self.w[f"{at}pixel_decoder.conv_layers.{i}.weight"], self.w[f"{at}pixel_decoder.conv_layers.{i}.bias"], padding=1)
            x = F.relu(F.group_norm(x, 8, self.w[f"{at}pixel_decoder.norms.{i}.weight"], self.w[f"{at}pixel_decoder.norms.{i}.bias"]))
        x = F.conv2d(x, self.w[at + "instance_projection.weight"], self.w[at + "instance_projection.bias"])
        for i in range(3):
            queries = self.linear(f"{at}mask_embedder.layers.{i}", queries)
            if i < 2:
                queries = F.relu(queries)
        return torch.einsum("bqc,bchw->bqhw", queries, x)


@torch.inference_mode()
def name_lens(frames, names, folder, score, only=None, device=None):
    """Mesmo contrato de areas_world.name_lens."""
    import hashlib
    from PIL import Image
    from areas_progress import measured
    import areas_host
    device = device or areas_host.device()
    torch.set_float32_matmul_precision("high")
    net = Detector(folder, device)
    text, valid = net.words(names)
    height, width = frames.shape[1:3]
    ys = np.clip(np.floor(np.arange(height) * (SIZE / height) + .5).astype(int), 0, SIZE - 1)
    xs = np.clip(np.floor(np.arange(width) * (SIZE / width) + .5).astype(int), 0, SIZE - 1)
    pick = tuple(torch.from_numpy(v).to(device) for v in np.ix_(ys, xs))
    size = torch.tensor([width, height, width, height], device=device)
    rows, masks, known = [], [], {}
    ids = [i for i in range(len(frames)) if only is None or i in only]
    for i in measured(ids, "Identificação · quadros-chave|Detection · keyframes"):
        key = hashlib.sha256(np.ascontiguousarray(frames[i])).digest()
        if key not in known:
            image = Image.fromarray(frames[i][..., ::-1].copy()).resize((SIZE, SIZE), Image.Resampling.BILINEAR)
            pixels = torch.from_numpy(np.asarray(image, np.float32) / 127.5 - 1).permute(2, 0, 1)[None].to(device)
            scales = net.image(pixels)
            empty = net.nothing_drawn(scales[-1].flatten(2).transpose(1, 2))
            known[key] = []
            for a in range(0, len(names), TOGETHER):
                for j, hit in enumerate(net.ask(scales, empty, text[a:a + TOGETHER], valid[a:a + TOGETHER], score), a):
                    if hit is None:
                        continue
                    (cx, cy, w, h), notes = hit[0].unbind(-1), hit[1].tolist()
                    corners = (torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1).clamp(0, 1) * size).tolist()
                    for box, note, m in zip(corners, notes, hit[2]):
                        big = F.interpolate(m[None, None], (SIZE, SIZE), mode="bilinear")[0, 0] > 0
                        known[key].append(((j, note, *box), np.packbits(big[pick].cpu().numpy())))
        for row, mask in known[key]:
            rows.append((i, *row))
            masks.append(mask)
    return dict(obj=np.array(rows, np.float32).reshape(-1, 7),
                obj_masks=np.stack(masks) if masks else np.zeros((0, (height * width + 7) // 8), np.uint8))


def main():
    if not torch.cuda.is_available():
        sys.exit(3)
    job = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    np.savez(job["out"], **name_lens(np.load(job["frames"]), job["names"], job["sam"], job.get("score", .5), job.get("look")))


if __name__ == "__main__":
    main()
