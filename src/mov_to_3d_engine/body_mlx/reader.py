"""Leitura dos pesos pelo próprio MLX, sem o pacote safetensors (nosso)."""
from areas_compact import load


class safe_open:
    def __init__(self, path, framework=None):
        self.weights = load(path)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.weights.clear()

    def keys(self):
        unused = {"head_pose.body_model." + k for k in ("parameter_limits", "pmi", "texcoord_faces", "texcoords")}
        return [k for k in self.weights if k not in unused]

    def get_tensor(self, key):
        return self.weights[key]
