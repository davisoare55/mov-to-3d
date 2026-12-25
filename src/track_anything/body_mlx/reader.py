"""Leitura dos pesos pelo próprio MLX, sem o pacote safetensors (nosso)."""
import mlx.core as mx


class safe_open:
    def __init__(self, path, framework=None):
        self.weights = mx.load(str(path))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.weights.clear()

    def keys(self):
        unused = {"head_pose.body_model." + k for k in ("parameter_limits", "pmi", "texcoord_faces", "texcoords")}
        return [k for k in self.weights if k not in unused]

    def get_tensor(self, key):
        return self.weights[key]
