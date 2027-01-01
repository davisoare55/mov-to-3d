"""MOV.3D relight: camera-space OpenGL RGB (+X right, +Y up, +Z toward camera)."""
import argparse
from contextlib import ExitStack, contextmanager
from fractions import Fraction
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import tempfile
import time

import numpy as np


REPO = Path(__file__).resolve().parents[1]
IO_TIMEOUT = 60


def normals(depth, intrinsics):
    """Convert DA3 optical Z and normalized pinhole intrinsics into unit normals."""
    z = np.asarray(depth, dtype=np.float64)
    k = np.asarray(intrinsics, dtype=np.float64)
    if (z.ndim != 2 or min(z.shape) < 3 or not np.isfinite(z).all()
            or np.any(z <= 0)):
        raise ValueError("Mapa de profundidade inválido (esperado Z positivo e finito)")
    if (k.shape != (3, 3) or not np.isfinite(k).all()
            or min(k[0, 0], k[1, 1]) <= 0
            or not np.allclose(k[2], [0, 0, 1])
            or not np.allclose([k[0, 1], k[1, 0]], 0)):
        raise ValueError("Intrínsecos pinhole inválidos")
    h, w = z.shape
    x = (np.arange(w) / w - k[0, 2]) / k[0, 0]
    y = (np.arange(h) / h - k[1, 2]) / k[1, 1]
    points = np.stack((z * x, z * y[:, None], z), axis=-1)
    n = np.cross(np.gradient(points, axis=1), np.gradient(points, axis=0))
    # Camera CV (right, down, away), flip the facing direction and convert basis.
    n *= [-1, 1, 1]
    return unit(n)


def unit(vectors):
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    if np.any(lengths <= 0) or not np.isfinite(lengths).all():
        raise ValueError("Normais degeneradas")
    return (vectors / lengths).astype(np.float32)


class LocalDepth:
    """Load the same resident DA3 model as areas_world.depth_lens, once per export."""

    def __init__(self, folder):
        import cv2
        import mlx.core as mx
        import areas_compact
        import areas_cpu

        self.cv2, self.mx = cv2, mx
        self.model = areas_cpu.dense(areas_compact.deep(folder))

    def __call__(self, rgb):
        h, w = rgb.shape[:2]
        H, W = (max(14, round(v * 504 / max(h, w) / 14) * 14) for v in (h, w))
        x = self.cv2.resize(rgb, (W, H), interpolation=self.cv2.INTER_AREA) / 255.
        x = ((x - [.485, .456, .406]) / [.229, .224, .225]).transpose(2, 0, 1)
        out = self.model(self.mx.array(x[None, None].astype(np.float32))).data
        z = np.array(out["depth"], dtype=np.float32).reshape(H, W)
        k = np.array(out["intrinsics"], dtype=np.float32).reshape(3, 3)
        k[0] /= W
        k[1] /= H
        del out
        return z, k


def probe(path, *, count=False):
    cmd = ["ffprobe", "-v", "error"]
    if count:
        cmd += ["-count_frames"]
    cmd += ["-show_streams", "-of", "json", str(path)]
    result = subprocess.run(cmd, check=True, capture_output=True, timeout=120)
    streams = json.loads(result.stdout)["streams"]
    video = next((s for s in streams if s["codec_type"] == "video"
                  and not s.get("disposition", {}).get("attached_pic")), None)
    if video is None:
        raise ValueError("Arquivo não possui faixa de vídeo")
    if count:
        if len(streams) != 1 or result.stderr:
            raise ValueError("MOV inválido: erro de leitura ou faixa adicional")
    return video


@contextmanager
def pipe(cmd, **kwargs):
    with subprocess.Popen(cmd, bufsize=0, **kwargs) as process:
        try:
            yield process
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()


def transfer(fd, data, *, writing=False):
    """Bound pipe read/write time even when a codec stalls mid-frame."""
    pending = memoryview(data)
    deadline = time.monotonic() + IO_TIMEOUT
    while pending:
        readers, writers, _ = select.select(
            [] if writing else [fd], [fd] if writing else [], [],
            max(0, deadline - time.monotonic()))
        if not (readers or writers):
            raise TimeoutError("FFmpeg não respondeu durante a transferência de um quadro")
        try:
            size = os.write(fd, pending) if writing else os.readv(fd, [pending])
        except BlockingIOError:
            continue
        if not size:
            raise ValueError("Vídeo terminou antes do fim do intervalo pedido")
        pending = pending[size:]


def encode_frame(rgb, depth, cv2):
    z, k = depth(rgb)
    n = normals(z, k)
    if n.shape[:2] != rgb.shape[:2]:
        h, w = rgb.shape[:2]
        n = cv2.resize(n, (w, h), interpolation=cv2.INTER_LINEAR)
    # Limit normalization scratch buffers even for vertical 4K plates.
    out = np.empty(n.shape, dtype="<u2")
    for row in range(0, n.shape[0], 128):
        tile = unit(n[row:row+128])
        np.clip(tile, -1, 1, out=tile)
        tile += 1
        tile *= 32767.5
        np.rint(tile, out=tile)
        out[row:row+128] = tile
    return out


def export(video, dest, start, duration, depth_factory):
    import cv2

    video, dest = Path(video).resolve(), Path(os.path.abspath(dest))
    start, duration = Fraction(start), Fraction(duration)
    if start < 0 or duration <= 0:
        raise ValueError("Início deve ser não negativo e duração positiva")
    if not video.is_file() or dest.suffix.lower() != ".mov" or not dest.parent.is_dir():
        raise ValueError("Informe um vídeo local e um destino .mov em pasta existente")
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(f"Destino já existe: {dest}")
    stream = probe(video)
    angle = next((s["rotation"] for s in stream.get("side_data_list", []) if "rotation" in s),
                 stream.get("tags", {}).get("rotate", 0))
    if float(angle) % 90:
        raise ValueError("Rotação de vídeo não ortogonal")
    w, h = stream["width"], stream["height"]
    if float(angle) % 180:
        w, h = h, w
    rate = Fraction(stream["avg_frame_rate"])
    if not (0 < rate <= 240 and 3 <= w <= 8192 and 3 <= h <= 8192 and w*h <= 35_400_000):
        raise ValueError("Geometria ou FPS não suportado")
    count = -(-(duration * rate - Fraction(1, 1000000)) // 1)
    if count < 1:
        raise ValueError("Trecho vazio")
    fps = f"{rate.numerator}/{rate.denominator}"
    sar = stream.get("sample_aspect_ratio", "1:1")
    if sar in ("N/A", "0:1"):
        sar = "1:1"
    ratio = Fraction(sar.replace(":", "/"))
    if ratio <= 0:
        raise ValueError("Aspecto de pixel inválido")
    if ratio != 1:
        raise ValueError("Vídeo anamórfico: normalize para pixels quadrados antes")
    common = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-xerror"]
    decode = common + [
        "-threads", "2", "-ss", f"{float(start):.9f}", "-i", str(video),
        "-map", f"0:{stream['index']}", "-an", "-sn", "-dn", "-filter_threads", "2",
        "-vf", f"fps={fps}:start_time=0:round=up", "-frames:v", str(count),
        "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"]
    depth = depth_factory()
    rgb = np.empty((h, w, 3), dtype=np.uint8)
    with tempfile.TemporaryDirectory(prefix=".mov3d-normals-", dir=dest.parent) as tmp:
        candidate = Path(tmp) / "normals.mov"
        encode = common + [
            "-f", "rawvideo", "-pix_fmt", "rgb48le", "-video_size", f"{w}x{h}",
            "-framerate", fps, "-i", "pipe:0", "-an", "-filter_threads", "2",
            "-vf", "scale=in_range=full:out_range=tv:out_color_matrix=bt709",
            "-c:v", "prores_ks", "-profile:v", "4444", "-threads", "2",
            "-pix_fmt", "yuv444p10le", "-colorspace", "bt709", "-color_range", "tv",
            "-movflags", "+write_colr", str(candidate)]
        with ExitStack() as stack:
            decoder = stack.enter_context(pipe(decode, stdout=subprocess.PIPE))
            encoder = stack.enter_context(pipe(encode, stdin=subprocess.PIPE))
            src, dst = decoder.stdout.fileno(), encoder.stdin.fileno()
            os.set_blocking(src, False)
            os.set_blocking(dst, False)
            for _ in range(count):
                transfer(src, memoryview(rgb).cast("B"))
                transfer(dst, memoryview(encode_frame(rgb, depth, cv2)).cast("B"), writing=True)
            encoder.stdin.close()
            if decoder.wait(timeout=IO_TIMEOUT) or encoder.wait(timeout=IO_TIMEOUT):
                raise ValueError("FFmpeg falhou ao ler ou gravar o trecho")
        result = probe(candidate, count=True)
        if (result["codec_name"] != "prores" or result["codec_tag_string"] != "ap4h"
                or result["pix_fmt"] not in ("yuv444p10le", "yuv444p12le")
                or (result["width"], result["height"]) != (w, h)
                or Fraction(result["avg_frame_rate"]) != rate
                or int(result["nb_read_frames"]) != count):
            raise ValueError("MOV não corresponde ao codec, geometria ou duração esperados")
        # Publication is atomic and never overwrites, even with concurrent exports.
        os.link(candidate, dest)


def local_factory():
    src = REPO / "src" / "mov_to_3d_engine"
    if not (src / "areas_world.py").is_file():
        raise ValueError(f"Motor MOV.3D ausente: {src}")
    sys.path.insert(0, str(src))
    sys.dont_write_bytecode = True
    import areas_host

    folder = Path(os.environ.get("MOV_TO_3D_MODELS") or areas_host.support() / "models").expanduser() / "da3-small"
    if not (folder / "model.safetensors").is_file():
        raise ValueError(f"Pesos DA3 locais ausentes: {folder}")
    python = areas_host.vision_python().expanduser().absolute()
    if not python.is_file():
        raise ValueError(f"Ambiente de visão local ausente: {python}")
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               PYTHONDONTWRITEBYTECODE="1")
    # Compare paths without resolving the symlink to the base interpreter.
    if Path(sys.executable).resolve() != python.resolve() or Path(sys.prefix).resolve() != python.parents[1].resolve():
        os.execve(python, [str(python), "-B", str(Path(__file__).resolve()), *sys.argv[1:]], env)  # noqa: S606 - fixed local vision interpreter
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    return LocalDepth(folder)


def seconds(value):
    try:
        return Fraction(value)
    except (ValueError, ZeroDivisionError):
        raise argparse.ArgumentTypeError("informe segundos finitos") from None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video")
    parser.add_argument("destino")
    parser.add_argument("inicio", type=seconds)
    parser.add_argument("duracao", type=seconds)
    args = parser.parse_args()

    def interrupt(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    try:
        export(args.video, args.destino, args.inicio, args.duracao, local_factory)
    except KeyboardInterrupt:
        print("Exportação interrompida", file=sys.stderr)
        return 130
    except Exception as error:
        print(f"Mapa de normais: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
