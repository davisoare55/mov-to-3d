"""Local multicamera alignment. Independent clips keep native pixels and PTS."""

import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
from fractions import Fraction

import cv2
import numpy as np
from scipy.signal import correlate

HZ = 4000


def probe(path):
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-protocol_whitelist",
        "file",
        "-show_entries",
        "stream=codec_type,codec_name,avg_frame_rate,start_time,duration:stream_tags=timecode:format=duration:format_tags=timecode",
        "-of",
        "json",
        str(path),
    ]
    data = json.loads(subprocess.check_output(cmd, timeout=15, stderr=subprocess.DEVNULL))
    video = next(s for s in data["streams"] if s["codec_type"] == "video")
    audio = next((s for s in data["streams"] if s["codec_type"] == "audio"), None)
    tc = video.get("tags", {}).get("timecode") or data.get("format", {}).get("tags", {}).get("timecode")
    fps = float(Fraction(video["avg_frame_rate"]))
    duration = float(video.get("duration") or data["format"]["duration"])
    if not (0 < fps <= 1000 and 0 < duration < 86400):
        raise ValueError("invalid duration")
    start = float(video.get("start_time", 0))
    return dict(fps=fps, duration=duration, codec=video["codec_name"], tc=tc, start=start, audio=None if audio is None else float(audio.get("start_time", 0)) - start)


def timecode(meta):
    tc = meta["tc"]
    if not tc:
        return None
    try:
        h, m, s, f = map(int, tc.replace(";", ":").split(":"))
        rate = round(meta["fps"])
        if not (0 <= h < 24 and 0 <= m < 60 and 0 <= s < 60 and 0 <= f < rate):
            return None
        frames = ((h * 60 + m) * 60 + s) * rate + f
        if ";" in tc:
            if rate not in (30, 60) or abs(meta["fps"] - rate / 1.001) > 0.01:
                return None
            frames -= (rate // 15) * ((60 * h + m) - ((60 * h + m) // 10))
        return frames / meta["fps"]
    except (ValueError, TypeError):
        return None


def sound(path, start, duration):
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-protocol_whitelist",
        "file",
        "-ss",
        str(start),
        "-i",
        str(path),
        "-map",
        "0:a:0",
        "-t",
        str(duration),
        "-ac",
        "1",
        "-ar",
        str(HZ),
        "-af",
        "highpass=f=160",
        "-f",
        "f32le",
        "-",
    ]
    # Input seeking to exactly zero can apply AAC encoder priming twice.
    if start == 0:
        at = cmd.index("-ss")
        del cmd[at : at + 2]
    return np.frombuffer(subprocess.check_output(cmd, timeout=40, stderr=subprocess.DEVNULL), "<f4")


def match(a, b, hz=HZ, visual=False):
    """Fit secondary time = intercept + slope * primary time from independent windows."""
    width = int(min(1.5 * hz, min(len(a), len(b)) // 4))
    if width < 0.35 * hz or not (np.isfinite(a).all() and np.isfinite(b).all()):
        return None
    b = np.asarray(b, float)
    total = np.r_[0.0, np.cumsum(b)]
    sq = np.r_[0.0, np.cumsum(b * b)]
    energy = sq[width:] - sq[:-width] - (total[width:] - total[:-width]) ** 2 / width
    hits = []
    for i in np.unique(np.linspace(0, len(a) - width, min(13, max(5, len(a) // width)), dtype=int)):
        x = a[i : i + width].astype(float)
        x -= x.mean()
        norm = np.linalg.norm(x)
        if norm < 1e-5:
            continue
        c = correlate(b, x, mode="valid", method="fft") / (norm * np.sqrt(np.maximum(energy, 1e-10)))
        c[energy < 1e-8] = 0
        if not visual:
            c = abs(c)
        j = int(c.argmax())
        peak = c[j]
        c[max(0, j - int(hz * 0.12)) : j + int(hz * 0.12) + 1] = 0
        if peak >= (0.89 if visual else 0.22) and peak - c.max() > (0.13 if visual else 0.065):
            hits.append(((i + width / 2) / hz, (j - i) / hz))
    if len(hits) < 3:
        return None
    t, lag = np.array(hits).T
    limit = 0.055 if visual else 0.009
    best = np.zeros(len(t), bool)
    for i in range(len(t)):
        for j in range(i):
            slope = (lag[i] - lag[j]) / (t[i] - t[j])
            if abs(slope) > 0.003:
                continue
            keep = abs(lag - lag[i] - slope * (t - t[i])) < limit
            if keep.sum() > best.sum():
                best = keep
    if best.sum() < max(3, 0.7 * len(t)) or np.ptp(t[best]) < 0.8:
        return None
    slope, off = np.polyfit(t[best], lag[best], 1)
    if abs(slope) > 0.003:
        return None
    return float(off), float(1 + slope), int(best.sum())


def motion(path, start, duration):
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-protocol_whitelist",
        "file",
        "-ss",
        str(start),
        "-i",
        str(path),
        "-t",
        str(duration),
        "-an",
        "-vf",
        "fps=25,scale=64:36,format=gray",
        "-f",
        "rawvideo",
        "-",
    ]
    raw = subprocess.check_output(cmd, timeout=45, stderr=subprocess.DEVNULL)
    frames = np.frombuffer(raw, np.uint8).reshape(-1, 64 * 36).astype(np.float32)
    return np.abs(np.diff(frames, axis=0)).mean(axis=1)


def appearance(primary, other, start, base, span, extent):
    # A similar view can survive a codec change even when optical flow is periodic.
    def read(path, t, length):
        args = ["ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file"]
        if t > 0:
            args += ["-ss", str(t)]
        args += ["-i", str(path), "-t", str(length), "-an", "-vf", "fps=30,scale=20:12,format=gray", "-f", "rawvideo", "-"]
        raw = subprocess.check_output(args, timeout=45, stderr=subprocess.DEVNULL)
        return np.frombuffer(raw, np.uint8).reshape(-1, 240).astype(np.float32)

    x, y = read(primary, start, span), read(other, base, extent)
    if min(len(x), len(y)) < 30:
        return None
    votes = []
    for i in np.linspace(0, len(x) - 1, 15, dtype=int):
        error = np.mean(np.abs(y - x[i]), axis=1)
        j = int(error.argmin())
        best = error[j]
        error[max(0, j - 4) : j + 5] = np.inf
        if best < 5 and error.min() > max(2.0, 2 * best):
            votes.append((i, j - i))
    if len(votes) < 5:
        return None
    i, delta = np.array(votes).T
    center = np.median(delta)
    valid = abs(delta - center) <= 1
    if valid.sum() < max(5, 0.8 * len(delta)) or np.ptp(i[valid]) < 24:
        return None
    return float(np.median(delta[valid]) / 30), 1.0, int(valid.sum())


def align(primary, other, a, b, start, length):
    # Search a bounded neighbourhood. Preserve the absolute clip clock on both sides.
    tc1, tc2 = timecode(a), timecode(b)
    hint = None if tc1 is None or tc2 is None or not (tc1 or tc2) else (tc1 - tc2 + 43200) % 86400 - 43200
    if hint is not None and (start + hint >= b["duration"] or start + length + hint <= 0):
        hint = None
    left = max(0, start - 2)
    span = min(120, a["duration"] - left, length + 4)
    base = max(0, start + (hint or 0) - 60)
    if base >= b["duration"]:
        base = 0
    extent = min(b["duration"] - base, span + 120)
    for visual in (False, True):
        if not visual and (a["audio"] is None or b["audio"] is None):
            continue
        read = motion if visual else sound
        try:
            fit = appearance(primary, other, left, base, span, extent) if visual else None
            if fit is None:
                fit = match(read(primary, left, span), read(other, base, extent), 25 if visual else HZ, visual)
        except subprocess.SubprocessError:
            continue
        if fit:
            off, rate, hits = fit
            offset = base + off - rate * left
            if not visual:
                offset += max(0, b["audio"] - base) - rate * max(0, a["audio"] - left)
            if hint is not None and abs(hint - offset) > 0.1:
                return dict(method="conflict")
            if length > span + 2 and hint is None:
                return dict(method="partial")
            return dict(method="visual" if visual else "audio", offset=offset, rate=rate, hits=hits)
    if hint is not None:
        return dict(method="timecode", offset=hint, rate=1.0, hits=0)
    return dict(method="independent")


def frame_map(times, other, fit, fps):
    other = np.asarray(other, float)
    times = np.asarray(times, float)
    if "offset" not in fit or len(other) < 2 or not np.isfinite(other).all() or np.any(np.diff(other) <= 0):
        return np.full(len(times), -1, int)
    target = times * fit["rate"] + fit["offset"]
    i = np.searchsorted(other, target).clip(1, len(other) - 1)
    i -= abs(other[i - 1] - target) < abs(other[i] - target)
    return np.where((abs(other[i] - target) <= 0.55 / fps) & (target >= other[0] - 1e-6), i, -1)


def clip_range(path, meta, fit, start, length):
    if "offset" not in fit:
        return 0, min(round(meta["duration"] * meta["fps"]), max(3, round(length * meta["fps"])))
    lo = max(0, start * fit["rate"] + fit["offset"] - 0.1)
    hi = min(meta["duration"], (start + length) * fit["rate"] + fit["offset"] + 0.1)
    if hi <= lo:
        raise ValueError("no overlap")
    raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-protocol_whitelist",
            "file",
            "-select_streams",
            "v:0",
            "-show_entries",
            "frame=best_effort_timestamp_time",
            "-of",
            "csv=p=0",
            "-read_intervals",
            f"%{hi + 1}",
            str(path),
        ],
        timeout=45,
        stderr=subprocess.DEVNULL,
    )
    pts = np.array([float(v.split(b",")[0]) for v in raw.splitlines() if v.strip()]) - meta["start"]
    if len(pts) < 3 or not np.isfinite(pts).all() or np.any(np.diff(pts) <= 0):
        raise ValueError("PTS")
    first = max(0, int(np.searchsorted(pts, lo)) - 1)
    return first, int(np.searchsorted(pts, hi)) - first


def run_aux(cmd, timeout=1800):
    child = subprocess.Popen(cmd, start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        if child.wait(timeout):
            raise RuntimeError("tracking")
    finally:
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(4)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()


def aux(path, first, count, quality, folder):
    if count < 3:
        raise ValueError("no overlap")
    st = path.stat()
    stamp = hashlib.sha256(str((str(path), st.st_size, st.st_mtime_ns, first, count, quality)).encode())
    for name in ("areas.py", "areas_maps.py", "areas_solve.py", "areas_anchor.py", "areas_multicam.py"):
        stamp.update(Path(__file__).with_name(name).read_bytes())
    dst = folder / (stamp.hexdigest() + ".json")
    if dst.is_file() and not dst.is_symlink():
        try:
            cached = json.loads(dst.read_bytes())
            if cached.get("formato") == "mov-to-3d-areas/1" and cached.get("primeiro_quadro") == first and cached.get("quadros") == count:
                return cached
        except (ValueError, AttributeError):
            pass
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        out = Path(tmp) / "aux.json"
        run_aux(
            [
                sys.executable,
                "-u",
                str(Path(__file__).with_name("areas.py")),
                str(path),
                str(out),
                "--inicio",
                str(first),
                "--quadros",
                str(count),
                "--qualidade",
                quality,
                "--areas",
                "camera",
                "profundidade",
                "corpo",
            ]
        )
        result = json.loads(out.read_bytes())
        if result["quadros"] < 3 or result["primeiro_quadro"] != first:
            raise ValueError("incomplete")
        os.replace(out, dst)
        return result


def triangulate(main, side, f, g, transform):
    """Independent 3D controls. Keep the original rig intact."""

    def rays(d, i):
        body = d["areas"].get("Corpo")
        w = d["mundo"]
        if not body or "visivel" not in body or "pontos2d" not in body or d["areas"]["Camera"]["estado"][i] != "medida":
            return None
        k = i - int(body.get("inicio", 0))
        if k < 0 or k >= len(body["estado"]) or body["estado"][k] != "medida":
            return None
        uv = np.asarray(body["pontos2d"][k], float)[:, :2]
        focal = w["focal_px"][i]
        center = np.array(d["tamanho"]) / 2
        v = np.column_stack(((uv - center) / focal, np.ones(len(uv)))) @ np.asarray(w["rotacao_camera"][i]).T
        return np.asarray(w["origem_camera"][i]), v / np.linalg.norm(v, axis=1)[:, None], np.asarray(body["visivel"][k], bool), focal

    a, b = rays(main, f), rays(side, g)
    if not a or not b or a[1].shape != b[1].shape:
        return []
    x, u, vis, fx = a
    y, v, seen, fy = b
    r = np.asarray(transform["R"])
    y = transform["escala"] * (r @ y) + transform["t"]
    v = v @ r.T
    cross = np.sum(u * v, axis=1)
    den = 1 - cross**2
    ok = vis & seen & (den > 0.0076)
    i = np.flatnonzero(ok)
    if len(i) < 5:
        return []
    p, q = u[i] @ (y - x), v[i] @ (y - x)
    s = (p - cross[i] * q) / den[i]
    t = (cross[i] * p - q) / den[i]
    left = x + s[:, None] * u[i]
    right = y + t[:, None] * v[i]
    err = np.linalg.norm(left - right, axis=1) * 0.5 * np.maximum(fx / np.maximum(s, 1e-8), fy / np.maximum(t, 1e-8))
    good = (err < 3) & (s > 0) & (t > 0)
    if good.sum() < max(5, 0.6 * len(i)):
        return []
    return [[int(j), *xyz.tolist()] for j, xyz in zip(i[good], ((left + right) / 2)[good])]


def fuse(result, side, info):
    from areas_maps import _register, unpack_reference

    try:
        world = result["mundo"]
        primary = dict(result, mundo=dict(world, tomada=np.asarray(world["tomada"]).tolist()))
        a, b = unpack_reference(primary), unpack_reference(side)
    except ValueError:
        return
    scene = result["areas"].get("Cenario")
    if not scene:
        return
    links = []
    for dst in sorted({v["s"] for v in a}):
        for src in sorted({v["s"] for v in b}):
            match3d = _register([v for v in b if v["s"] == src], [v for v in a if v["s"] == dst])
            if match3d is None:
                continue
            meta, points = match3d
            links.append(dict(meta, origem=src, destino=dst, externa=True, pontos=len(points), camera=info["camera"]))
            scene["pontos"] = np.vstack((scene["pontos"], points))
            scene["tomada_por_ponto"] = np.r_[scene["tomada_por_ponto"], np.full(len(points), dst, int)]
    info["points"] = sum(row["pontos"] for row in links)
    if not links:
        return
    result["mundo"].setdefault("mapas_unidos", []).extend(links)
    if info["method"] not in ("audio", "timecode") or not info.get("single", False):
        return
    controls = {}
    for f, g in enumerate(info["frames"]):
        if g < 0:
            continue
        link = next((l for l in links if l["destino"] == result["mundo"]["tomada"][f] and l["origem"] == side["mundo"]["tomada"][g]), None)
        if link:
            pts = triangulate(result, side, f, g, link["transformacao"])
            if pts:
                controls[str(f)] = pts
    if len(controls) >= 3:
        info["controls"] = controls


def integrate(result, args, cache, report):
    primary = Path(args.video).resolve()
    seen = {primary}
    rows = []
    start = float(result["tempo"]["segundos"][0])
    length = float(result["tempo"]["segundos"][-1]) - start + 1 / result["fps"]
    for number, name in enumerate(args.camera_extra, 2):
        path = Path(name).resolve()
        row = dict(camera=number, method="unavailable", points=0, frames=[], single=args.pessoas == 1)
        rows.append(row)
        report(f"Câmera {number} · comparando tempos|Camera {number} · matching timestamps")
        try:
            if path in seen or any(path.samefile(x) for x in seen):
                row["method"] = "duplicate"
                continue
            a, b = probe(primary), probe(path)
            seen.add(path)
            row.update(fps=b["fps"], codec=b["codec"])
            fit = dict(method="independent") if getattr(args, "somente_cenario", False) else align(primary, path, a, b, start, length)
            row.update(fit)
            first, count = clip_range(path, b, fit, start, length)
            report(f"Câmera {number} · rastreando|Camera {number} · tracking")
            folder = Path(cache) / "multicam"
            folder.mkdir(parents=True, exist_ok=True)
            side = aux(path, first, count, args.qualidade, folder)
            ids = frame_map(result["tempo"]["segundos"], side["tempo"]["segundos"], fit, b["fps"])
            row.update(first=first, frames=ids.tolist(), matched=int(np.sum(ids >= 0)))
            fuse(result, side, row)
        except subprocess.TimeoutExpired:
            row["error"] = "timeout"
        except (OSError, subprocess.SubprocessError, ValueError, IndexError, TypeError, KeyError, RuntimeError, ZeroDivisionError, StopIteration, cv2.error, OverflowError) as exc:
            row["error"] = type(exc).__name__
        if row.get("error"):
            result["avisos"].append(f"Câmera {number} indisponível ({row['error']}).")
    result["multicam"] = rows
