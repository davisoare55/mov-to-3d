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
    import areas_compact
    import areas_cpu
    model = areas_compact.deep(folder)
    areas_cpu.dense(model)
    if sys.platform != "darwin" and not areas_cpu.active():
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


def fused(model):
    """A mesma atenção, na versão pronta da placa da Apple: não monta a tabela inteira na memória."""
    import mlx.core as mx
    from mlx_cv.models.sam3.real_detr import Sam3Attention
    from mlx_cv.models.sam3.real_vision import Sam3ViTRoPEAttention, apply_rotary_pos_emb_2d

    def attend(self, q, k, v, turn=None, mask=None):
        heads = getattr(self, "num_heads", None) or self.num_attention_heads
        q, k, v = (f(x).reshape(x.shape[0], -1, heads, self.head_dim).transpose(0, 2, 1, 3)
                   for f, x in ((self.q_proj, q), (self.k_proj, k), (self.v_proj, v)))
        if turn is not None:
            q, k = apply_rotary_pos_emb_2d(q, k, *turn)
        kind, wide = v.dtype, self.head_dim
        # Só a comparação vai em 16 bits, que o M5 acelera; somas e normas seguem em 32.
        q, k, v = (x.astype(mx.float16) for x in (q, k, v))
        if wide < 64:       # a versão pronta começa em 64: zeros no fim não mudam a conta
            q, k, v = (mx.pad(x, [(0, 0)] * 3 + [(0, 64 - wide)]) for x in (q, k, v))
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scaling, mask=None if mask is None else mask.astype(mx.float16))
        return self.o_proj(out[..., :wide].astype(kind).transpose(0, 2, 1, 3).reshape(out.shape[0], out.shape[2], -1))

    class Mixed(Sam3Attention):
        def __call__(self, q, k, v, mask=None):
            return attend(self, q, k, v, mask=mask)

    class Turned(Sam3ViTRoPEAttention):
        def __call__(self, x, turn):
            return attend(self, x, x, x, turn).reshape(x.shape)
    for _, m in model.named_modules():
        if type(m) in (Sam3Attention, Sam3ViTRoPEAttention):
            m.__class__ = Mixed if type(m) is Sam3Attention else Turned


class Names:
    """Todos os nomes na mesma imagem: imagem e textos são lidos uma vez, e só nome achado ganha máscara.

    As contas são as de SAM3Processor.predict; muda só o que deixa de ser repetido.
    """
    def __init__(self, processor, names, few=4):
        import mlx.core as mx
        self.p, self.names, self.few = processor, names, few
        m = processor.model
        fused(m)
        ids = mx.concatenate([mx.array(processor.tokenizer(x)) for x in names])
        self.valid = mx.concatenate([ids != 0, mx.ones((len(names), 1), dtype=mx.bool_)], 1)
        self.text = m.get_text_features(ids, None)
        mx.eval(self.text, self.valid)

    def __call__(self, image):
        import mlx.core as mx
        from mlx_cv.models.sam3.sam31_modeling import _key_padding_mask, inverse_sigmoid
        from mlx_cv.models.sam3.sam31_session import _resize_bilinear_nhwc
        p, m = self.p, self.p.model
        ready, context = p.processor.preprocess([image])
        turn = context.frames[0].transform
        see = m.vision_encoder(mx.array(ready["pixel_values"]))
        maps, low, place = list(see.fpn_hidden_states), see.fpn_hidden_states[-1], see.fpn_position_encoding[-1]
        h, w, c = low.shape[1:]
        shape = m.geometry_encoder.encode_empty_prompt(low.reshape(1, -1, c), place.reshape(1, -1, c))
        mx.eval(maps, place, shape)
        for a in range(0, len(self.names), self.few):
            text, valid = self.text[a:a + self.few], self.valid[a:a + self.few]
            n = len(text)
            many = lambda x: mx.broadcast_to(x, (n, *x.shape[1:]))
            prompt, mask = mx.concatenate([text, many(shape)], 1), _key_padding_mask(valid)
            enc = m.detr_encoder(vision_features=[many(low)], text_features=prompt, vision_pos_embeds=[many(place)], prompt_cross_attn_mask=mask)
            dec = m.detr_decoder(vision_features=enc.last_hidden_state, text_features=prompt, vision_pos_encoding=enc.pos_embeds_flattened,
                                 text_cross_attn_mask=mask, spatial_shapes=[(h, w)])
            last, there = dec.intermediate_hidden_states[-1:], mx.sigmoid(dec.presence_logits[-1])
            boxes = mx.sigmoid(inverse_sigmoid(dec.reference_boxes[-1]) + m.detr_decoder.box_head(last[0]))
            logits = m.dot_product_scoring(last, prompt, valid)[-1, ..., 0]
            scores = mx.sigmoid(mx.clip(inverse_sigmoid(mx.sigmoid(logits) * there), -10., 10.)) * there
            mx.eval(scores, boxes, last, enc.last_hidden_state)
            for i in range(n):
                keep = np.flatnonzero(np.asarray(scores[i]) >= p.score_threshold)
                if not len(keep):
                    continue
                x, y, u, v = np.moveaxis(np.asarray(boxes[i], np.float32)[keep], -1, 0)
                box = turn.invert_boxes(np.stack([x - u / 2, y - v / 2, x + u / 2, y + v / 2], -1) * 1008., clip=True).astype(np.float32)
                one = None if mask is None else mask[i:i + 1]
                drawn = m.mask_decoder(decoder_queries=last[0, i:i + 1], backbone_features=maps, encoder_hidden_states=enc.last_hidden_state[i:i + 1],
                                       prompt_features=prompt[i:i + 1], prompt_cross_attn_mask=one).pred_masks[0]
                drawn = np.asarray(_resize_bilinear_nhwc(mx.take(drawn, mx.array(keep), axis=0)[..., None], (1008, 1008))[..., 0])
                yield a + i, box, np.asarray(scores[i], np.float32)[keep], [turn.invert_mask(k > 0) for k in drawn]


def name_lens(frames, names, folder, score, only=None):
    """Máscaras por nome em texto livre (SAM 3.1)."""
    import areas_compact
    import areas_cpu
    p = areas_compact.namer(folder, score)
    quick = None
    if sys.platform == "darwin" and not areas_cpu.active():
        try:
            quick = Names(p, names)
        except Exception as e:      # outra versão da biblioteca: segue pelo caminho de antes
            print(f"Identificação rápida indisponível: {type(e).__name__}: {e}", flush=True)
    once = None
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
        if quick is not None:
            try:
                found = list(quick(f[..., ::-1].copy()))
            except Exception as e:
                print(f"Identificação rápida indisponível: {type(e).__name__}: {e}", flush=True)
                quick = None
        if quick is not None:
            for j, boxes, scores, drawn in found:
                rows += [(i, j, float(s), *map(float, box)) for box, s in zip(boxes, scores)]
                masks += [np.packbits(np.asarray(m, bool)) for m in drawn]
            known[key]=(i,start,len(rows))
            continue
        if once is None:
            once = p.model.vision_encoder = Once(p.model.vision_encoder)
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
    """No Windows e no Linux com NVIDIA a identificação roda em PyTorch: mesmo modelo, sem estourar a memória da placa."""
    import subprocess
    import tempfile
    import areas_host
    python = areas_host.python(Path(__file__).resolve().parents[2] / ".venv")
    if sys.platform == "darwin" or not python.is_file():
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
