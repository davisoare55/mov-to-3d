"""Export an editable After Effects composition without embedding footage."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def angles(m):
    a = Rotation.from_matrix(m).as_euler("XYZ")
    return (np.degrees(np.unwrap(a, axis=0))).tolist()


def scene(d, video):
    if d.get("formato") not in ("mov-to-3d-areas/1", "track-anything-areas/1"):
        raise ValueError("Invalid tracking format")
    w, h = map(int, d["tamanho"])
    fps, n = float(d["fps"]), int(d["quadros"])
    if not (1 <= fps <= 99 and n > 0 and 1 <= w <= 30000 and 1 <= h <= 30000):
        raise ValueError("Unsupported composition dimensions or timing")
    c = d["areas"].get("Camera")
    if not c or len(c.get("R", ())) != n:
        raise ValueError("Camera tracking required / Rastreie a câmera primeiro")
    r = np.asarray(c["R"], float).transpose(0, 2, 1)
    t = np.asarray(c.get("t", np.zeros((n, 3))), float)
    z = np.asarray(c["zoom"], float)
    if r.shape != (n, 3, 3) or t.shape != (n, 3) or z.shape != (n,) or np.any(z <= 0):
        raise ValueError("Invalid camera samples")
    times = np.asarray(d.get("tempo", {}).get("segundos", (int(d["primeiro_quadro"]) + np.arange(n)) / fps), float)
    if times.shape != (n,) or times[0] < 0 or np.any(np.diff(times) <= 0):
        raise ValueError("Invalid video timestamps")
    center = np.array([w / 2, h / 2, 0])

    def world(p):
        return (center + 1000 * np.einsum("nij,nj->ni", r, p - t)).tolist()

    tracks = []
    for name, a in d["areas"].items():
        if name == "Camera":
            continue
        if a["tipo"] == "ponto":
            p = a["pontos3d"]
        elif "t" in a:
            p = a["t"]
        elif "centro" in a:
            p = a["centro"]
        else:
            continue
        p = np.array(p, float)
        if p.shape != (n, 3):
            continue
        p[:, 2] *= z
        tracks.append(dict(name=name, pos=world(p), rot=angles(r @ np.asarray(a["R"])) if "R" in a else None, states=a.get("estado", [])))
    return dict(
        w=w,
        h=h,
        fps=fps,
        start=float(times[0]),
        times=(times - times[0]).tolist(),
        video=str(video),
        pos=world(np.zeros_like(t)),
        rot=angles(r),
        zoom=(float(d["focal_px"]) * z).tolist(),
        tracks=tracks,
    )


JSX = """
(function(d){
    function keys(layer, data) {
        var tr=layer.property("ADBE Transform Group");
        tr.property("ADBE Position").setValuesAtTimes(d.times,data.pos);
        if(data.rot) tr.property("ADBE Orientation").setValuesAtTimes(d.times,data.rot);
    }
    var file=new File(d.video);
    if(!file.exists) file=File.openDialog("MOV.3D - Locate original video");
    if(!file) return;
    app.beginUndoGroup("MOV.3D");
    try {
        var proj=app.project || app.newProject();
        var footage=proj.importFile(new ImportOptions(file));
        var duration=d.times[d.times.length-1]+1/d.fps;
        var comp=proj.items.addComp("MOV.3D",d.w,d.h,1,duration,d.fps);
        var plate=comp.layers.add(footage);
        plate.startTime=-d.start;
        plate.locked=true;
        var cam=comp.layers.addCamera("MOV.3D Camera",[d.w/2,d.h/2]);
        cam.autoOrient=AutoOrientType.NO_AUTO_ORIENT;
        keys(cam,d);
        cam.property("ADBE Camera Options Group").property("ADBE Camera Zoom").setValuesAtTimes(d.times,d.zoom);
        for(var i=0;i<d.tracks.length;i++){
            var a=d.tracks[i], layer=comp.layers.addNull(duration);
            layer.threeDLayer=true;
            layer.name=a.name;
            keys(layer,a);
            for(var j=0;j<a.states.length && j<d.times.length;j++){
                if(!j || a.states[j]!=a.states[j-1])
                    layer.property("ADBE Marker").setValueAtTime(d.times[j],new MarkerValue(String(a.states[j])));
            }
        }
        comp.openInViewer();
    } finally { app.endUndoGroup(); }
})(PAYLOAD);
"""


def export(result, video, dest):
    video = Path(video).resolve()
    dest = Path(dest)
    if dest.suffix.lower() != ".jsx" or video.suffix.lower() not in (".mov", ".mp4", ".m4v") or not video.is_file():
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
