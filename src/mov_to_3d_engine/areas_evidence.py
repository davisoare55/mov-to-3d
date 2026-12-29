"""Reuse optical evidence across lens/geometry revisions, never the solved transforms."""
import json
from pathlib import Path

import cv2
import numpy as np

from areas_sensor import digest, load_part, save_part


def code(*names):
    here = Path(__file__).parent
    return digest(cv2.__version__, np.__version__, *(here.joinpath(name + ".py").read_text() for name in names))


def context(rows, names, scale, cuts, pixels, mode):
    """Hash all competitors, including detections not promoted to full tracks."""
    regions = [digest(r["nome"], r["m"], r["tem"], r.get("recorte")) for r in rows]
    sequence = digest(pixels, float(scale), list(map(int, cuts)), regions)
    checks = [digest(name, *(np.asarray(d[k]) for k in ("frames", "shape", "obj", "obj_masks"))) for name, d in names]
    targets = code("areas_evidence", "areas_target", "areas_recovery", "areas_again", "screen_edges")
    return sequence, digest(sequence, mode, checks, targets)


def valid(tracks, n):
    return (tracks.dtype == np.float32 and tracks.ndim == 3 and tracks.shape[1:] == (n, 2)
            and not np.isinf(tracks).any()
            and np.array_equal(np.isnan(tracks[:, :, 0]), np.isnan(tracks[:, :, 1])))


def write(path, payload, log):
    try:
        save_part(path, payload)
    except OSError as exc:
        log(f"Cache de trilhas indisponível ({exc.errno}). Mantido o cálculo em memória.")


def recover_part(path, n, mode):
    entry = load_part(path)
    if entry is None:
        return None
    try:
        t, seeds, sizes = (entry[k] for k in ("trilhas", "plantio", "medidas"))
        if not valid(t, n) or seeds.shape != (len(t),) or seeds.dtype.kind not in "iu" or np.any((seeds < 0) | (seeds >= n)):
            return None
        if sizes.shape != (n, 7) or sizes.dtype.kind != "f" or np.isinf(sizes).any():
            return None
        row = dict(trilhas=t, plantio=seeds, medidas=sizes)
        if mode:
            report = json.loads(entry["eventos"].item())
            if (report["modo"] != mode or not isinstance(report["eventos"], list)
                    or not 0 <= report["ligadas"] <= report["lacunas"] <= n):
                return None
            for event in report["eventos"]:
                if not event.get("estado") or not 0 <= event["referencia"] < event["retorno"] < n:
                    return None
            row["recuperacao"] = report
        if "linhas" in entry:
            lines = entry["linhas"]
            if (lines.ndim != 2 or lines.dtype.kind != "f" or len(lines) > n
                    or (len(lines) and (lines.shape[1] != 5 or not np.isfinite(lines).all()
                        or np.any(lines[:, 0] != np.floor(lines[:, 0])) or np.any(np.diff(lines[:, 0]) <= 0)
                        or lines[0, 0] < 0 or lines[-1, 0] >= n))):
                return None
            row["linhas_tela"] = [[int(i), *values] for i, *values in lines.tolist()]
        return row
    except (KeyError, TypeError, ValueError, IndexError, AttributeError, OverflowError):
        return None


def persist(path, row, log):
    payload = {k: row[k] for k in ("trilhas", "plantio", "medidas")}
    if "linhas_tela" in row:
        lines = row["linhas_tela"]
        payload["linhas"] = np.asarray(lines, float) if lines else np.empty((0, 5))
    if "recuperacao" in row:
        report = row["recuperacao"]
        transient = {"tempo_esgotado", "fluxo_indisponivel"}
        if any(e.get(k) in transient for e in report["eventos"] for k in ("estado", "motivo_fluxo")):
            return
        payload["eventos"] = json.dumps(report, allow_nan=False, default=lambda v: v.item())
    write(path, payload, log)


def background(cache, sequence, n, compute, log):
    if not cache:
        return compute()
    path = Path(cache) / f"elos-{digest(code('areas_link', 'areas_evidence', 'areas_target'), sequence)}.npz"
    saved = load_part(path)
    if saved is not None and "tracks" in saved and valid(saved["tracks"], n):
        log("Trilhas de fundo reutilizadas")
        return saved["tracks"]
    tracks = compute()
    if tracks is not None:
        write(path, dict(tracks=tracks), log)
    return tracks
