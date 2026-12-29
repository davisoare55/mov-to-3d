"""Export editable After Effects cameras and nulls without embedding footage."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mov_to_3d_engine.areas_place import physical_rigid_pose, place


def frame_timing(data):
    if data.get("formato") not in ("mov-to-3d-areas/1", "track-anything-areas/1"):
        raise ValueError("Invalid tracking format")
    w, h = map(int, data["tamanho"])
    fps, n = float(data["fps"]), int(data["quadros"])
    if not (1 <= fps <= 99 and n > 0 and 1 <= w <= 30000 and 1 <= h <= 30000):
        raise ValueError("Unsupported composition dimensions or timing")
    first = int(data["primeiro_quadro"])
    timing = data.get("tempo", {})
    times = np.asarray(timing.get("segundos", (first + np.arange(n)) / fps), float)
    if times.shape != (n,) or not np.all(np.isfinite(times)) or times[0] < 0 or np.any(np.diff(times) <= 0):
        raise ValueError("Invalid video timestamps")
    base = float(data["focal_px"])
    if not np.isfinite(base) or base <= 0:
        raise ValueError("Invalid focal length")
    return w, h, fps, n, first, times, base


def lens_samples(camera, n, base):
    zoom = np.asarray(camera.get("zoom", np.ones(n)), float)
    if zoom.shape != (n,) or not np.all(np.isfinite(zoom)) or np.any(zoom <= 0):
        raise ValueError("Invalid camera zoom")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        focal = base * zoom
    if not np.all(np.isfinite(focal)) or np.any(focal <= 0):
        raise ValueError("Invalid camera focal samples")
    return zoom, focal


def angles(matrices):
    if not len(matrices):
        return []
    radians = Rotation.from_matrix(matrices).as_euler("XYZ")
    return np.degrees(np.unwrap(radians, axis=0)).tolist()


def _samples(values, n, shape):
    samples = np.full((n, *shape), np.nan)
    for i, value in enumerate(values[:n]):
        if value is None:
            continue
        sample = np.asarray(value, float)
        if sample.shape == shape:
            samples[i] = sample
    return samples


def _usable_rotation(values):
    good = np.isfinite(values).all(axis=(1, 2))
    good[good] = np.linalg.det(values[good]) > 1e-8
    return good


def _states(area, n):
    supplied = area.get("estado")
    if supplied is None or len(supplied) == 0:
        return ["desconhecida"] * n
    return [str(state) for state in supplied[:n]] + ["ausente"] * max(0, n - len(supplied))


def _unavailable(state):
    return state in ("ausente", "incerta", "incerto", "perdida", "perdido")


def _anatomy_track(area):
    """Represent an articulated result by one stable torso or palm null, never a moving subset."""
    if area.get("tipo") not in ("mao", "corpo") or area.get("pontos3d") is None:
        return area
    # The same support landmarks used in areas_unite and areas_solve.
    support = [11, 12, 23, 24] if area["tipo"] == "corpo" else [0, 5, 9, 13, 17]
    frames = area["pontos3d"]
    visible = area.get("visivel")
    states = _states(area, len(frames))
    centers = []
    for i, frame in enumerate(frames):
        p = np.asarray(frame, float)
        if p.ndim != 2 or p.shape[1] != 3 or len(p) <= max(support):
            centers.append(None)
            continue
        anchor = p[support]
        if not np.isfinite(anchor).all() or (anchor[:, 2] <= 0).any():
            centers.append(None)
            continue
        centers.append(anchor.mean(axis=0))
        if visible is not None and not _unavailable(states[i]):
            mask = np.asarray(visible[i]) if i < len(visible) else np.array([])
            if mask.ndim != 1 or len(mask) <= max(support) or not np.all(mask[support] == 1):
                states[i] = "estimada"
    return dict(tipo=area["tipo"], inicio=area.get("inicio"), centro=centers, estado=states)


def local_tracks(data, zoom, *, retain_offscreen=True):
    """Return optical camera-local poses with indices for present samples only."""
    n = len(zoom)
    areas = data["areas"]
    to_place = {
        name: area for name, area in areas.items()
        if name != "Camera" and (area.get("validacao") or area.get("continuidade") or (area.get("geometria") or {}).get("continuidade") or (area.get("geometria") or {}).get("apoio_mao") or {"R", "t"} <= (area.get("geometria") or {}).keys() or
                                 any(area.get(k) for k in ("fixo", "fator_apoio", "ajuste_cenario")))
    }
    placed = place({**data, "areas": to_place}, retain_offscreen=retain_offscreen)["areas"] if to_place else {}
    for name, source in areas.items():
        if name == "Camera":
            continue
        area = _anatomy_track(placed.get(name, source))
        field = "pontos3d" if area.get("tipo") == "ponto" else "t" if area.get("t") is not None else "centro"
        if area.get(field) is None:
            continue
        first = int(area.get("inicio") or 0)
        if not 0 <= first < n:
            continue
        count = min(len(area[field]), n - first)
        frame_zoom = zoom[first:first + count]
        points = _samples(area[field], count, (3,))
        rotation = None
        if area.get("R") is not None:
            rotation = _samples(area["R"], count, (3, 3))
            r, t = physical_rigid_pose({"R": rotation, "t": points}, frame_zoom)
            rotation = np.asarray(r).reshape(count, 3, 3)
            points = np.asarray(t).reshape(count, 3)
        else:
            points[:, 2] *= frame_zoom
        states = _states(area, count)
        valid = np.isfinite(points).all(axis=1) & (points[:, 2] > 0)
        if rotation is not None:
            valid &= _usable_rotation(rotation)
        for j, state in enumerate(states):
            if _unavailable(state):
                valid[j] = False
            elif not valid[j]:
                states[j] = "invalida"
        yield dict(
            name=name,
            frames=np.flatnonzero(valid) + first,
            points=points[valid],
            rotation=rotation[valid] if rotation is not None else None,
            states=["ausente"] * first + states + ["ausente"] * (n - first - count),
        )


def _holds(frames, cuts):
    return [
        idx + 1 for idx, (a, b) in enumerate(zip(frames, frames[1:]))
        if b != a + 1 or b in cuts
    ]


def scene(data, video):
    w, h, fps, n, first, times, base = frame_timing(data)
    camera = data["areas"].get("Camera")
    if not camera or len(camera.get("R", ())) != n or "zoom" not in camera:
        raise ValueError("Camera tracking required / Rastreie a câmera primeiro")
    zoom, focal = lens_samples(camera, n, base)
    rotation = _samples(camera["R"], n, (3, 3)).transpose(0, 2, 1)
    t = _samples(camera.get("t", np.zeros((n, 3))), n, (3,))
    usable_camera = _usable_rotation(rotation) & np.isfinite(t).all(axis=1)
    cam_states = _states(camera, n)
    usable_camera &= np.array([not _unavailable(state) for state in cam_states])
    cam_ids = np.flatnonzero(usable_camera)
    if not len(cam_ids):
        raise ValueError("No usable camera pose")
    for i in np.flatnonzero(~usable_camera):
        if not _unavailable(cam_states[i]):
            cam_states[i] = "invalida"
    center = np.array([w / 2, h / 2, 0])
    cuts = set(data.get("cortes", ()))

    def world(points, ids):
        return (center + 1000 * np.einsum("nij,nj->ni", rotation[ids], points - t[ids])).tolist()

    tracks = []
    for track in local_tracks(data, zoom):
        ids = track["frames"]
        kept = usable_camera[ids]
        states = track["states"]
        for i in ids[~kept]:
            states[i] = "camera_indisponivel"
        ids = ids[kept]
        local_rotation = track["rotation"]
        tracks.append(dict(
            name=track["name"], sampleFrames=ids.tolist(), pos=world(track["points"][kept], ids),
            rot=angles(rotation[ids] @ local_rotation[kept]) if local_rotation is not None else None,
            states=states, holdKeys=_holds(ids, cuts),
        ))
    return dict(
        w=w, h=h, fps=fps, first=first, start=float(times[0]), times=(times - times[0]).tolist(),
        sourceTimes=times.tolist(), sourceTimeMeasured=data.get("tempo", {}).get("medido"),
        video=str(video), pos=world(np.zeros((len(cam_ids), 3)), cam_ids), rot=angles(rotation[cam_ids]),
        zoom=focal.tolist(), zoomHoldKeys=_holds(np.arange(n), cuts), states=cam_states, sampleFrames=cam_ids.tolist(),
        holdKeys=_holds(cam_ids, cuts), tracks=tracks,
    )


JSX = """
(function(d){
    function sampleTimes(data) {
        var times=[];
        for(var k=0;k<data.sampleFrames.length;k++) times.push(d.times[data.sampleFrames[k]]);
        return times;
    }
    function keys(prop, times, values, holds) {
        if(!times.length) return;
        prop.setValuesAtTimes(times,values);
        for(var k=1;k<=times.length;k++)
            prop.setInterpolationTypeAtKey(k,KeyframeInterpolationType.LINEAR,KeyframeInterpolationType.LINEAR);
        for(var j=0;j<holds.length;j++)
            prop.setInterpolationTypeAtKey(holds[j],KeyframeInterpolationType.LINEAR,KeyframeInterpolationType.HOLD);
    }
    function pose(layer, data) {
        var tr=layer.property("ADBE Transform Group"), times=sampleTimes(data);
        keys(tr.property("ADBE Position"),times,data.pos,data.holdKeys);
        if(data.rot) keys(tr.property("ADBE Orientation"),times,data.rot,data.holdKeys);
    }
    function markers(layer, data) {
        for(var j=0;j<data.states.length;j++){
            if(!j || data.states[j]!=data.states[j-1]){
                var marker=new MarkerValue(String(data.states[j]));
                marker.setParameters({"segundos_fonte":String(d.sourceTimes[j]),"quadro_fonte":String(d.first+j)});
                layer.property("ADBE Marker").setValueAtTime(d.times[j],marker);
            }
        }
    }
    function visibility(layer, data) {
        var prop=layer.property("ADBE Transform Group").property("ADBE Opacity");
        var sample=0, last=-1, times=[], values=[];
        for(var j=0;j<d.times.length;j++){
            var visible=(data.sampleFrames[sample]===j)?100:0;
            if(visible) sample++;
            if(visible!==last){times.push(d.times[j]); values.push(visible); last=visible;}
        }
        prop.setValuesAtTimes(times,values);
        for(var k=1;k<=times.length;k++)
            prop.setInterpolationTypeAtKey(k,KeyframeInterpolationType.HOLD,KeyframeInterpolationType.HOLD);
    }
    var file=new File(d.video);
    if(!file.exists) file=File.openDialog("MOV.3D - Locate original video");
    if(!file) return;
    app.beginUndoGroup("MOV.3D");
    try {
        var proj=app.project || app.newProject();
        var duration=d.times[d.times.length-1]+1/d.fps;
        var footage;
        try { footage=proj.importFile(new ImportOptions(file)); }
        catch(e){  // After Effects does not read every format. The tracking still comes in, over an empty plate to replace.
            footage=proj.importPlaceholder(file.displayName.substr(0,31),d.w,d.h,d.fps,d.start+duration);
            alert("MOV.3D: After Effects cannot read this video format. Convert the video and use Replace Footage on the placeholder.");
        }
        var comp=proj.items.addComp("MOV.3D",d.w,d.h,1,duration,d.fps);
        var plate=comp.layers.add(footage);
        plate.startTime=-d.start;
        plate.locked=true;
        var cam=comp.layers.addCamera("MOV.3D Camera",[d.w/2,d.h/2]);
        cam.autoOrient=AutoOrientType.NO_AUTO_ORIENT;
        pose(cam,d);
        markers(cam,d);
        keys(cam.property("ADBE Camera Options Group").property("ADBE Camera Zoom"),d.times,d.zoom,d.zoomHoldKeys);
        for(var i=0;i<d.tracks.length;i++){
            var a=d.tracks[i], layer=comp.layers.addNull(duration);
            layer.threeDLayer=true;
            layer.name=a.name;
            pose(layer,a);
            visibility(layer,a);
            markers(layer,a);
        }
        comp.openInViewer();
    } finally { app.endUndoGroup(); }
})(PAYLOAD);
"""


def export(result, video, dest):
    video = Path(video).resolve()
    dest = Path(dest)
    if dest.suffix.lower() != ".jsx" or not video.is_file():
        raise ValueError("Expected a video and a new .jsx file")
    data = scene(json.loads(Path(result).read_text(encoding="utf8")), video)
    payload = json.dumps(data, allow_nan=False, ensure_ascii=True, separators=(",", ":"))
    with dest.open("x", encoding="ascii") as f:
        f.write(JSX.replace("PAYLOAD", payload))


if __name__ == "__main__":
    try:
        export(*sys.argv[1:])
    except Exception as exc:
        sys.exit(str(exc)[:500])
