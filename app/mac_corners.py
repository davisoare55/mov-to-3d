"""Export a continuous, verified planar track as an After Effects Corner Pin.

Coordinates refer to the displayed (rotation-corrected) raster. Video sampling
uses decoded presentation timestamps; key times are absolute video times.
"""

import argparse
import json
import math
import os
from pathlib import Path
import tempfile

import cv2
import numpy as np


class TrackError(ValueError):
    pass


def validate_quad(q, width, height):
    edges = np.roll(q, -1, axis=0) - q
    nxt = np.roll(edges, -1, axis=0)
    turns = edges[:, 0] * nxt[:, 1] - edges[:, 1] * nxt[:, 0]
    area = cv2.contourArea(q.astype(np.float32))
    if (not np.isfinite(q).all() or (turns <= 0).any() or area < 100
            or (np.linalg.norm(edges, axis=1) < 10).any()
            or (q < 0).any() or (q > [width, height]).any()):
        raise TrackError("quadrilátero inválido, pequeno ou fora do quadro (TL TR BR BL)")
    return area


class PlanarTrack:
    def __init__(self, gray, quad):
        self.gray, self.quad = gray, quad
        h, w = gray.shape
        self.area = validate_quad(quad, w, h)
        mask = np.zeros_like(gray)
        cv2.fillConvexPoly(mask, np.rint(quad).astype(np.int32), 255)
        # Keep patch centers away from the background beyond the plane.
        mask = cv2.erode(mask, np.ones((11, 11), np.uint8))
        self.ref = cv2.goodFeaturesToTrack(gray, 250, 0.012, 5, mask=mask)
        if self.ref is None or len(self.ref) < 10:
            raise TrackError("textura insuficiente no plano inicial")
        self.guess = self.ref.copy()
        self.last_area = self.area

    def update(self, gray):
        if gray.shape != self.gray.shape:
            raise TrackError("dimensões do vídeo mudaram")
        lk = dict(winSize=(21, 21), maxLevel=3,
                  criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 0.01))
        found, status, err = cv2.calcOpticalFlowPyrLK(
            self.gray, gray, self.ref, self.guess.copy(),
            flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **lk)
        good = status.ravel().astype(bool) & (err.ravel() < 22)
        good &= np.isfinite(found).all(axis=(1, 2))
        if good.sum() < 10:
            raise TrackError("perda de textura ou oclusão")
        src, dst = self.ref[good], found[good]
        back, valid, _ = cv2.calcOpticalFlowPyrLK(
            gray, self.gray, dst, src.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **lk)
        ok = valid.ravel().astype(bool) & (np.linalg.norm(back - src, axis=2).ravel() <= 1.25)
        src, dst = src[ok], dst[ok]
        if len(src) < 10:
            raise TrackError("fluxo ida/volta inconsistente")
        matrix, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 2.0)
        if matrix is None or inliers is None:
            raise TrackError("homografia não encontrada")
        keep = inliers.ravel().astype(bool)
        hull = cv2.convexHull(src[keep]) if keep.sum() >= 3 else None
        if (keep.sum() < 10 or keep.mean() < 0.6
                or cv2.contourArea(hull) < 0.25 * self.area):
            raise TrackError("apoio geométrico insuficiente no plano")
        denom = np.column_stack((self.quad, np.ones(4))) @ matrix[2]
        if not (np.all(denom > 0) or np.all(denom < 0)):
            raise TrackError("homografia cruza o horizonte do plano")
        q = cv2.perspectiveTransform(self.quad[None], matrix)[0]
        area = validate_quad(q, gray.shape[1], gray.shape[0])
        if not 0.55 <= area / self.last_area <= 1.8:
            raise TrackError("mudança brusca na área do plano")
        self.last_area = area
        self.guess = cv2.perspectiveTransform(self.ref, matrix)
        return q


def track(video, start, duration, normalized):
    if not (math.isfinite(start) and start >= 0 and math.isfinite(duration)
            and duration > 0 and math.isfinite(start + duration) and start + duration > start):
        raise TrackError("início e duração inválidos")
    normalized = np.asarray(normalized, dtype=np.float64).reshape(4, 2)
    if not np.isfinite(normalized).all() or (normalized < 0).any() or (normalized > 1).any():
        raise TrackError("coordenadas devem estar entre 0 e 1")
    # FFmpeg honors standard display rotation, as the Mac preview does.
    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG)
    try:
        if not cap.isOpened():
            raise TrackError("não foi possível abrir o vídeo")
        if not cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1):
            raise TrackError("o decodificador não aceita orientação automática")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise TrackError("FPS inválido")
        end = start + duration
        # Decode from the start for VFR sources. A frame-number seek uses average fps.
        keys = []
        index = -1
        previous = None
        last_pts = None
        while True:
            success, frame = cap.read()
            if not success:
                if last_pts is None or end > last_pts + 1.5/fps:
                    raise TrackError("intervalo excede o vídeo")
                break
            index += 1
            pts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not math.isfinite(pts) or (last_pts is not None and pts <= last_pts):
                raise TrackError("tempo de apresentação inválido")
            last_pts = pts
            if pts + 1e-7 < start:
                continue
            if pts + 1e-7 >= end:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            try:
                if not keys:
                    height, width = gray.shape
                    quad = (normalized * [width, height]).astype(np.float32)
                    tracker = PlanarTrack(gray, quad)
                else:
                    try:
                        quad = tracker.update(gray)
                    except TrackError:
                        # Re-anchor on the last measured image, never on a prediction.
                        # The same optical, spatial and geometric tests still apply.
                        if tracker.gray is previous:
                            raise
                        tracker = PlanarTrack(previous, quad)
                        quad = tracker.update(gray)
                previous = gray
            except TrackError as exc:
                raise TrackError(f"quadro {index} ({pts:.3f}s): {exc}") from exc
            keys.append([pts, quad.tolist()])
        if not keys:
            raise TrackError("intervalo não contém quadros")
        return width, height, keys
    finally:
        cap.release()


def jsx(width, height, keys):
    data = json.dumps(keys, separators=(",", ":"), allow_nan=False)
    return f"""// MOV.3D — Corner Pin. Times relative to the start of the comp.
(function () {{
    var comp = app.project.activeItem;
    if (!(comp instanceof CompItem) || comp.selectedLayers.length !== 1)
        throw new Error("Select one AV layer in the target composition.");
    if (comp.width !== {width} || comp.height !== {height})
        throw new Error("The composition must match the oriented video raster.");
    var layer = comp.selectedLayers[0];
    if (!(layer instanceof AVLayer) || !layer.hasVideo || layer.threeDLayer ||
        layer.parent || layer.collapseTransformation || layer.locked ||
        typeof layer.compPointToSource !== "function")
        throw new Error("Select an unlocked, unparented 2D layer without collapsed transformations.");
    var effects = layer.property("ADBE Effect Parade");
    if (!effects || !effects.canAddProperty("ADBE Corner Pin"))
        throw new Error("The selected layer cannot accept Corner Pin.");
    var keys = {data}, times = [], values = [[], [], [], []];
    var order = [0, 1, 3, 2], zero = comp.displayStartTime, oldTime = comp.time;
    if (keys[0][0] + zero < layer.inPoint - 1e-6 ||
        keys[keys.length - 1][0] + zero >= layer.outPoint)
        throw new Error("The selected layer does not span the tracking interval.");
    try {{
        for (var i = 0; i < keys.length; ++i) {{
            comp.time = keys[i][0] + zero;
            times.push(keys[i][0] + zero);
            for (var j = 0; j < 4; ++j) {{
                var p = layer.compPointToSource(keys[i][1][order[j]]);
                if (!p || !isFinite(p[0]) || !isFinite(p[1]))
                    throw new Error("Could not convert the pin to layer coordinates.");
                values[j].push(p);
            }}
        }}
    }} finally {{ comp.time = oldTime; }}
    app.beginUndoGroup("MOV.3D Corner Pin");
    var pin;
    try {{
        pin = effects.addProperty("ADBE Corner Pin");
        for (var k = 0; k < 4; ++k) {{
            var prop = pin.property("ADBE Corner Pin-000" + (k + 1));
            if (!prop) throw new Error("Corner Pin properties not found.");
            prop.setValuesAtTimes(times, values[k]);
            for (var n = 1; n <= times.length; ++n)
                prop.setInterpolationTypeAtKey(n, KeyframeInterpolationType.LINEAR);
        }}
    }} catch (err) {{
        if (pin) pin.remove();
        throw err;
    }} finally {{ app.endUndoGroup(); }}
}}());
"""


def publish_new(destination, source):
    # A sibling temporary file allows an atomic no-clobber publication.
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8",
                                     dir=destination.parent, suffix=".tmp") as output:
        output.write(source)
        output.flush()
        os.link(output.name, destination)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("destination", type=Path, metavar="DESTINO.jsx")
    parser.add_argument("start", type=float)
    parser.add_argument("duration", type=float)
    for i in range(4):
        for axis in ("x", "y"):
            parser.add_argument(f"{axis}{i}", type=float)
    args = parser.parse_args(argv)
    try:
        if args.destination.suffix.lower() != ".jsx" or not args.destination.parent.is_dir():
            raise TrackError("destino deve ser um .jsx em uma pasta existente")
        if os.path.lexists(args.destination):
            raise TrackError("destino já existe; escolha outro nome")
        if not args.video.is_file():
            raise TrackError("arquivo de vídeo não encontrado")
        xy = [getattr(args, f"{axis}{i}") for i in range(4) for axis in ("x", "y")]
        width, height, keys = track(args.video, args.start, args.duration, xy)
        publish_new(args.destination, jsx(width, height, keys))
    except (TrackError, OSError, cv2.error) as exc:
        parser.exit(1, f"Erro: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
