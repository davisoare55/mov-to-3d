import copy
import json
import re
import shutil
import subprocess

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import export_after as ae
import export_fusion as fusion


def tracking():
    zoom = np.array([1.0, 1.2, 1.5, 1.7, 2.0, 1.4])
    camera_r = Rotation.from_euler("zy", [[j * 3, j * -4] for j in range(6)], degrees=True).as_matrix()
    camera_t = [[j * -.001, j * .002, j * .009] for j in range(6)]
    solid_r = Rotation.from_euler("xyz", [[12, 24, 6], [24, 12, 5], [12, 52, 6], [23, 34, 5]], degrees=True).as_matrix()
    contracted = solid_r.copy()
    contracted[:, 2] /= zoom[1:5, None]
    p = [[.2, -.1, 2.0], [.04, .01, 1.7], [.3, -.2, 1.1], [-.15, .15, 1.8]]
    data = {
        "formato": "mov-to-3d-areas/1",
        "fps": 30,
        "tamanho": [1280, 720],
        "quadros": 6,
        "primeiro_quadro": 100,
        "focal_px": 950,
        "cortes": [4],
        "tempo": {"segundos": [3.4, 3.435, 3.475, 3.51, 3.545, 3.57], "medido": True},
        "areas": {
            "Camera": {"tipo": "camera", "R": camera_r.tolist(), "t": camera_t, "zoom": zoom.tolist(), "estado": ["medida"] * 6},
            "Celular A": {
                "tipo": "objeto", "inicio": 1,
                "estado": ["medida", "ausente", "estimada", "detectada"],
                "R": np.repeat(np.eye(3)[None, :, :], 4, axis=0).tolist(), "t": [[99, 99, 99]] * 4,
                "geometria": {"R": contracted.tolist(), "t": p, "metodo": "bordas_visiveis"},
            },
            "Celular/A": {"tipo": "ponto", "estado": ["ausente"] * 6, "pontos3d": [[0, 0, 1]] * 6},
        },
    }
    return data, solid_r, np.array(p)


def test_after_geometry_rotation_zoom_and_relative_exact_time():
    data, angles, points = tracking()
    original = copy.deepcopy(data)
    result = ae.scene(data, "clip.mp4")
    present = result["tracks"][0]
    ids = [1, 3, 4]
    assert present["sampleFrames"] == ids
    assert present["holdKeys"] == [1, 2]
    assert present["states"] == ["ausente", "medida", "ausente", "estimada", "detectada", "ausente"]
    camera = Rotation.from_euler("XYZ", np.array(result["rot"])[ids], degrees=True).inv()
    local = camera.apply(np.subtract(present["pos"], np.array(result["pos"])[ids]))
    expected = points[[0, 2, 3]]
    np.testing.assert_allclose(local[:, :2] / local[:, 2:] * np.array(result["zoom"])[ids, None],
                               expected[:, :2] / expected[:, 2:] * data["focal_px"], atol=1e-8)
    object_world = Rotation.from_euler("XYZ", present["rot"], degrees=True)
    np.testing.assert_allclose((camera * object_world).as_matrix(), angles[[0, 2, 3]], atol=1e-8)
    assert result["tracks"][1]["sampleFrames"] == []
    assert result["sourceTimes"] == data["tempo"]["segundos"]
    assert result["sourceTimeMeasured"] is True
    assert result["times"][1] == 3.435 - 3.4
    assert result["first"] == 100 and data == original
    json.dumps(result, allow_nan=False)


def test_after_unavailable_and_nonfinite_samples_are_not_keyed():
    data, _, _ = tracking()
    data["areas"]["Camera"]["estado"][3] = "ausente"
    data["areas"]["Celular A"]["geometria"]["t"][3][0] = float("nan")
    result = ae.scene(data, "clip.mp4")
    assert result["sampleFrames"] == [0, 1, 2, 4, 5]
    assert result["zoom"] == pytest.approx(np.array(data["areas"]["Camera"]["zoom"]) * data["focal_px"])
    assert result["tracks"][0]["sampleFrames"] == [1]
    assert result["tracks"][0]["states"][3:5] == ["camera_indisponivel", "invalida"]
    json.dumps(result, allow_nan=False)
    data["tempo"]["segundos"][1] = float("nan")
    with pytest.raises(ValueError, match="timestamps"):
        ae.scene(data, "clip.mp4")


def test_after_jsx_marks_exact_source_and_holds_without_keys_in_gaps(tmp_path):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is required for the isolated JSX runtime mock")
    data, _, _ = tracking()
    video, result, dest = (tmp_path / f for f in ("clip.mov", "data.json", "clip.jsx"))
    video.touch()
    result.write_text(json.dumps(data))
    ae.export(result, video, dest)
    mock = """
    var snapshots=[], item, comp={layers:{
        add:function(){return {};},
        addCamera:layer, addNull:layer
    },openInViewer:function(){}};
    function layer(){
        var row={events:{}};
        snapshots.push(row);
        item=row;
        return {property:function(name){return prop(row,name);}};
    }
    function prop(row,name){
        var events=row.events[name]=row.events[name]||{};
        return {property:function(child){return prop(row,child);},
        setValuesAtTimes:function(times,values){events.keys=[times,values];},
        setValueAtTime:function(time,marker){(events.markers=events.markers||[]).push([time,marker]);},
        setInterpolationTypeAtKey:function(index,left,right){(events.types=events.types||{})[index]=[left,right];}};
    }
    function MarkerValue(comment){this.comment=comment;this.setParameters=function(params){this.params=params;};}
    function File(){this.exists=true;}
    function ImportOptions(){}
    var AutoOrientType={NO_AUTO_ORIENT:0};
    var KeyframeInterpolationType={LINEAR:"linear",HOLD:"hold"};
    var app={project:{importFile:function(){},items:{addComp:function(){return comp;}}},
        beginUndoGroup:function(){},endUndoGroup:function(){}};
    """
    run = subprocess.run([node], input=mock + dest.read_text() + "\nconsole.log(JSON.stringify(snapshots));", text=True, capture_output=True, check=True)
    nodes = json.loads(run.stdout)
    track = nodes[1]["events"]
    assert len(track["ADBE Position"]["keys"][0]) == 3
    assert track["ADBE Position"]["types"]["1"] == ["linear", "hold"]
    assert track["ADBE Opacity"]["keys"][1] == [0, 100, 0, 100, 0]
    marker = track["ADBE Marker"]["markers"][2][1]
    assert marker == {"comment": "ausente", "params": {"segundos_fonte": "3.475", "quadro_fonte": "102"}}
    assert "keys" not in nodes[2]["events"]["ADBE Position"]


def test_fusion_projection_coordinates_and_absence_encoding(tmp_path):
    data, _, points = tracking()
    start = 25
    tracks = list(fusion.projections(data, start))
    name, frames, ids, xy = tracks[0]
    assert name == "Celular A" and ids.tolist() == [1, 3, 4]
    assert frames.tolist() == pytest.approx([25, 26.05, 27.25, 28.3, 29.35, 30.1])
    expected = .5 + data["focal_px"] * points[[0, 2, 3], :2] / points[[0, 2, 3], 2, None] / [1280, -720]
    np.testing.assert_allclose(xy, expected)
    assert tracks[1][2].tolist() == []
    # Imported settings have named, linked tools and editable key tables.
    data["areas"]['"; os.execute'] = data["areas"]["Celular/A"]
    result, dest = tmp_path / "tracking.json", tmp_path / "comp.setting"
    result.write_text(json.dumps(data))
    fusion.export(result, dest, start_frame=start)
    contents = dest.read_text()
    labels = set(re.findall(r"^        (\w+) = (?:BezierSpline|Transform|XYPath)", contents, re.MULTILINE))
    assert set(re.findall(r'SourceOp = "(\w+)"', contents)) <= labels
    assert {"MOV3D_1_Celular_A", "MOV3D_2_Celular_A", "MOV3D_3_os_execute"} <= labels
    assert 'os.execute' not in contents and "Expression" not in contents
    assert contents.count("{") == contents.count("}")
    assert "Blend = Input { Value = 0 }" in contents
    rows = contents.split("MOV3D_1_Celular_A_X = BezierSpline", 1)[1].split("MOV3D_1_Celular_A_Y =", 1)[0]
    key_times = [float(value) for value in re.findall(r"\[([^\]]+)\] =", rows)]
    assert key_times == pytest.approx([frames[1], frames[3], frames[4] - .001, frames[4]])
    assert frames[2] not in key_times
    blend = fusion._blend_keys(frames, ids)
    assert [value for time, value in blend if time in frames] == [0, 1, 0, 1, 0]
    with pytest.raises(FileExistsError):
        fusion.export(result, dest)
    with pytest.raises(ValueError, match=".setting"):
        fusion.export(result, dest.with_suffix(".lua"))


@pytest.mark.parametrize("kind,count", [("corpo", 33), ("mao", 21)])
def test_joint_null_keeps_offset_visibility_and_supported_center(kind, count):
    data, _, _ = tracking()
    q = np.tile([.25, .05, 2.], (5, count, 1))
    q[:, 3] = [10., 20., 30.]  # An articulating extremity is not part of the center.
    visible = np.ones((5, count), int)
    visible[1, 11 if kind == "corpo" else 5] = 0
    points = q.tolist()
    points[3] = None
    data["areas"] = {"Camera": data["areas"]["Camera"], "joint": {
        "tipo": kind, "inicio": 1, "pontos3d": points, "visivel": visible.tolist(),
        "estado": ["medida", "medida", "ausente", "medida", "recuperada"],
        "fator_apoio": [1.2] * 5,
    }}
    before = json.dumps(data)
    track = ae.scene(data, "video.mov")["tracks"][0]
    assert track["sampleFrames"] == [1, 2, 5]
    assert track["states"] == ["ausente", "medida", "estimada", "ausente", "invalida", "recuperada"]
    name, _, ids, xy = next(fusion.projections(data, estimates=True))
    assert name == "joint_with_estimates" and ids.tolist() == [1, 2, 5]
    expected = .5 + 950 * np.array([.25, .05]) / 2. / [1280, -720]
    np.testing.assert_allclose(xy, np.tile(expected, (3, 1)))
    assert next(fusion.projections(data, estimates=False))[2].tolist() == [1, 5]
    assert json.dumps(data) == before


def test_fusion_can_project_camera_local_tracks_without_camera():
    data, _, _ = tracking()
    del data["areas"]["Camera"]
    assert list(fusion.projections(data))[0][2].tolist() == [1, 3, 4]
    with pytest.raises(ValueError, match="Camera tracking"):
        ae.scene(data, "clip.mp4")



def test_scene_scale_is_applied_to_export_even_without_a_guide():
    data, _, _ = tracking()
    n = data["quadros"]
    data["mundo"] = {"rotacao_camera": [np.eye(3).tolist()] * n, "origem_camera": [[0, 0, 0]] * n,
                     "tomada": [0] * n, "focal_px": [data["focal_px"]] * n}
    data["areas"] = {"P": {"tipo": "ponto", "pontos3d": [[.1, .2, 1.]] * n, "estado": ["medida"] * n,
                           "ajuste_cenario": [{"tomada": 0, "aplicado": True, "fator": 3.}], "fator_apoio": [.5] * n}}
    result = next(ae.local_tracks(data, np.ones(n)))
    np.testing.assert_allclose(result["points"], np.tile([.15, .3, 1.5], (n, 1)))



def test_local_cli_exports_use_real_code_and_refuse_replacement(tmp_path, clips, monkeypatch, capfd):
    from mov_to_3d.cli import main
    import sys

    monkeypatch.setenv("MOV_TO_3D_PYTHON", sys.executable)
    source = tmp_path / "track.json"
    source.write_text(json.dumps(tracking()[0]))
    for editor, suffix, extra in (("after", "jsx", [str(clips / "clip.mp4")]), ("fusion", "setting", [])):
        path = tmp_path / ("scene." + suffix)
        args = [editor, *extra, str(source), str(path)]
        assert main(args) == 0
        stdout = json.loads(capfd.readouterr().out)
        assert stdout[editor] == str(path)
        data = path.read_bytes()
        assert data and b"Celular" in data
        assert main(args) == 1
        assert "never replaced" in json.loads(capfd.readouterr().err.splitlines()[-1])["error"]
        assert path.read_bytes() == data


@pytest.mark.skipif(not shutil.which("node"), reason="Node is needed for cross-platform calibration comparison")
def test_mac_and_windows_agree_on_equivalent_lenses():
    from pathlib import Path
    from areas_options import focal_pixels

    code = """
    const {calibration} = require('./calibration.cjs')
    const rows = []
    for (const [w,h] of [[1080,1920],[1920,1080],[2048,860],[1080,1080]]) {
      for (const focal of [4,16,24,35,50,85,200,1200]) {
        const camera=calibration(w/h,focal)
        rows.push([w,h,focal,camera.f/Math.max(...camera.bounds.slice(2))])
      }
    }
    console.log(JSON.stringify(rows))
    """
    out = subprocess.run(["node", "-e", code], cwd=Path(__file__).resolve().parents[1] / "windows",
                         capture_output=True, text=True, timeout=15, check=True)
    for w, h, mm, normalized in json.loads(out.stdout):
        assert normalized == pytest.approx(focal_pixels((w, h), mm=mm) / max(w, h))
