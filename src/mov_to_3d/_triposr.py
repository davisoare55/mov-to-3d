"""Mac TripoSR Q6 inference. Caller owns the model for one serial export."""

import gguf, torch as t, torch.nn.functional as F, numpy as np, mcubes, trimesh


device = "mps"
w = {}


def pair(k):
    return w[k + ".weight"], w.get(k + ".bias")


def L(x, k):
    return F.linear(x, *pair(k))


def N(x, k, e=1e-5):
    return F.layer_norm(x, (x.shape[-1],), *pair(k), eps=e)


def A(q, k, v):
    def head(x):
        return x.reshape(1, x.size(1), -1, 64).transpose(1, 2)

    return F.scaled_dot_product_attention(head(q), head(k), head(v)).transpose(1, 2).reshape(q.shape)


def planes(im):
    a = "image_tokenizer.model."
    b = a + "embeddings."
    im = ((im - t.tensor([0.485, 0.456, 0.406])) / t.tensor([0.229, 0.224, 0.225])).permute(2, 0, 1)[None].to(device)
    x = F.conv2d(im, *pair(b + "patch_embeddings.projection"), stride=16).flatten(2).transpose(1, 2)
    pos = w[b + "position_embeddings"]
    pp = F.interpolate(pos[:, 1:].reshape(1, 14, 14, 768).permute(0, 3, 1, 2).cpu(), size=(32, 32), mode="bicubic", align_corners=False).to(device)
    x = t.cat([w[b + "cls_token"], x], 1) + t.cat([pos[:, :1], pp.flatten(2).transpose(1, 2)], 1)
    for i in range(12):
        k = a + f"encoder.layer.{i}."
        u = N(x, k + "layernorm_before", 1e-12)
        x = x + L(A(*(L(u, k + "attention.attention." + s) for s in ["query", "key", "value"])), k + "attention.output.dense")
        x = x + L(F.gelu(L(N(x, k + "layernorm_after", 1e-12), k + "intermediate.dense")), k + "output.dense")
    c = N(x, a + "layernorm", 1e-12)
    z = w["tokenizer.embeddings"].permute(1, 0, 2, 3).reshape(1, 1024, -1)
    x = L(F.group_norm(z, 32, *pair("backbone.norm"), eps=1e-6).transpose(1, 2), "backbone.proj_in")
    for i in range(16):
        k = f"backbone.transformer_blocks.{i}."
        for j in [1, 2]:
            b = k + f"attn{j}.to_"
            u = N(x, k + "norm" + str(j))
            v = u if j == 1 else c
            x = x + L(A(L(u, b + "q"), L(v, b + "k"), L(v, b + "v")), b + "out.0")
        u, g = L(N(x, k + "norm3"), k + "ff.net.0.proj").chunk(2, -1)
        x = x + L(u * F.gelu(g), k + "ff.net.2")
    x = L(x, "backbone.proj_out").transpose(1, 2) + z
    return F.conv_transpose2d(x.reshape(1024, 3, 32, 32).transpose(0, 1), *pair("post_processor.upsample"), stride=2)


def field(p, n):
    s = t.linspace(-1, 1, n)
    xyz = t.stack(t.meshgrid(s, s, s, indexing="ij"), -1).reshape(-1, 3)
    out = []
    for x in xyz.split(32768):
        grid = t.stack([x[:, [0, 1]], x[:, [0, 2]], x[:, [1, 2]]])[:, None].to(device)
        u = F.grid_sample(p, grid, align_corners=False).reshape(120, -1).T.contiguous()
        for j in range(9):
            u = F.silu(L(u, f"decoder.layers.{2 * j}"))
        out.append(L(u, "decoder.layers.18")[:, 0].cpu())
    return t.cat(out).numpy().reshape(n, n, n)


def load(path):
    global w
    if not t.backends.mps.is_available():
        raise RuntimeError("Q6 requires Apple Metal")
    r = gguf.GGUFReader(str(path))
    w = {a.name: t.from_numpy(gguf.dequantize(a.data, a.tensor_type).astype("f")).to(device) for a in r.tensors}


@t.inference_mode()
def reconstruct(im):
    p = planes(t.from_numpy(im).float() / 255)
    n = 112
    d = field(p, n)
    if not np.isfinite(d).all() or not d.min() < np.log(25) + 1 < d.max():
        raise ValueError("No surface")
    v, f = mcubes.marching_cubes(d, np.log(25) + 1)
    from manifold3d import Mesh, Manifold

    raw = Manifold(Mesh(np.ascontiguousarray((v / (n - 1) * 2 - 1) * 0.87, dtype="f"), np.ascontiguousarray(f[:, ::-1], dtype=np.uint32)))
    if not raw.num_tri():
        raise ValueError("Invalid surface")
    body = max(raw.decompose(), key=lambda a: abs(a.volume()))
    for eps in [0.003, 0.0045, 0.006, 0.008, 0.012]:
        sm = body.simplify(eps)
        if sm.num_tri() <= 2000:
            break
    model = sm.to_mesh()
    mesh = trimesh.Trimesh(model.vert_properties[:, :3], model.tri_verts, process=False)
    mesh.fix_normals()
    mesh.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
    if not mesh.is_volume:
        raise ValueError("Open surface")
    return mesh
