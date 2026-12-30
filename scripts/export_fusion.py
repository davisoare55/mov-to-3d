"""Write plain Fusion settings with editable 2D projection paths and a validity curve."""

import argparse
import json
import math
import re
import unicodedata
from pathlib import Path

import numpy as np

from export_after import frame_timing, lens_samples, local_tracks


def projections(data, start_frame=0, *, estimates=None):
    """None preserves legacy exports. The app explicitly chooses continuous or observed samples."""
    w, h, fps, n, _, times, base = frame_timing(data)
    zoom, focal = lens_samples(data["areas"].get("Camera", {}), n, base)
    frames = (times - times[0]) * fps + start_frame
    if not np.all(np.isfinite(frames)) or np.any(np.diff(frames) <= 0):
        raise ValueError("Invalid Fusion frame times")
    for track in local_tracks(data, zoom, retain_offscreen=estimates is True):
        ids, p = track["frames"], track["points"]
        with np.errstate(over="ignore", invalid="ignore"):
            px = p[:, :2] / p[:, 2, None] * focal[ids, None]
            centers = 0.5 + px / np.array([w, -h])
        keep = np.isfinite(centers).all(axis=1)
        name = track["name"]
        if estimates is not None:
            area = data["areas"][name]
            solid = area.get("geometria") or {}
            # An offscreen world lock has no image location. Never clamp it to an edge.
            outside = {i for lock in solid.get("fixos", ()) for i in lock.get("quadros_fora", ())}
            keep &= ~np.isin(ids, list(outside))
            predicted = np.asarray(track["states"])[ids] == "estimada"
            if not estimates:
                keep &= ~predicted
            elif np.any(keep & predicted):
                name += "_with_estimates"
        yield name, frames, ids[keep], centers[keep]


def _number(value):
    if not math.isfinite(value):
        raise ValueError("Nonfinite Fusion value")
    return format(float(value), ".17g")


def _center_keys(frames, ids, coordinates, cuts):
    keys = []
    for j, idx in enumerate(ids):
        if j and idx == ids[j - 1] + 1 and idx in cuts:
            # Keep the previous display pose until immediately before a cut.
            before = _before(frames[idx - 1], frames[idx])
            if before > frames[idx - 1]:
                keys.append((before, coordinates[j - 1]))
        keys.append((frames[idx], coordinates[j]))
    return keys


def _before(previous, current):
    return current - min(.001, (current - previous) / 2)


def _blend_keys(frames, ids):
    valid = set(ids)
    last = -1
    keys = []
    for i, frame in enumerate(frames):
        value = int(i in valid)
        if value == last:
            continue
        if i:
            before = _before(frames[i - 1], frame)
            if before > keys[-1][0]:
                keys.append((before, last))
        keys.append((frame, value))
        last = value
    return keys


def _link(name):
    return f'Input {{ SourceOp = "{name}", Source = "Value" }}'


def _spline(name, keys, color):
    red, green, blue = color
    values = []
    for i, (frame, value) in enumerate(keys):
        fields = [_number(value)]
        for neighbor, side in ((i - 1, "LH"), (i + 1, "RH")):
            if 0 <= neighbor < len(keys):
                adjacent_frame, adjacent_value = keys[neighbor]
                handle_frame = 2 / 3 * frame + 1 / 3 * adjacent_frame
                handle_value = 2 / 3 * value + 1 / 3 * adjacent_value
                fields.append(f"{side} = {{ {_number(handle_frame)}, {_number(handle_value)} }}")
        fields.append("Flags = { Linear = true }")
        values.append(f"                [{_number(frame)}] = {{ " + ", ".join(fields) + " },")
    rows = "\n".join(values)
    return (
        f"        {name} = BezierSpline {{\n"
        f"            SplineColor = {{ Red = {red}, Green = {green}, Blue = {blue} }}, NameSet = true,\n"
        f"            KeyFrames = {{\n{rows}\n            }},\n        }},"
    )


def settings(data, start_frame=0, *, estimates=None):
    tools = []
    cuts = set(data.get("cortes", ()))
    for i, (label, frames, ids, centers) in enumerate(projections(data, start_frame, estimates=estimates), 1):
        ascii_label = unicodedata.normalize("NFKD", label).encode("ascii", "ignore").decode("ascii")
        safe_label = re.sub("[^A-Za-z0-9_]+", "_", ascii_label).strip("_")[:40]
        name = f"MOV3D_{i}_{safe_label or 'Track'}"
        path, x, y, blend = (f"{name}_{suffix}" for suffix in ("Path", "X", "Y", "Presence"))
        initial = int(len(ids) > 0)
        inputs = []
        if initial:
            inputs.append(f"                Center = {_link(path)},")
        if 0 < len(ids) < len(frames):
            inputs.append(f"                Blend = {_link(blend)},")
            tools.append(_spline(blend, _blend_keys(frames, ids), (200, 200, 200)))
        else:
            inputs.append(f"                Blend = Input {{ Value = {initial} }},")
        input_rows = "\n".join(inputs)
        tools.append(
            f"        {name} = Transform {{\n"
            f"            Inputs = {{\n{input_rows}\n            }},\n"
            f"            ViewInfo = OperatorInfo {{ Pos = {{ {200 * ((i - 1) % 5)}, {80 * ((i - 1) // 5)} }} }},\n        }},"
        )
        if initial:
            tools.extend([
                f'        {path} = XYPath {{\n'
                f'            ShowKeyPoints = false, DrawMode = "ModifyOnly",\n'
                f'            Inputs = {{ X = {_link(x)}, Y = {_link(y)} }},\n        }},',
                _spline(x, _center_keys(frames, ids, centers[:, 0], cuts), (255, 0, 0)),
                _spline(y, _center_keys(frames, ids, centers[:, 1], cuts), (0, 255, 0)),
            ])
    if not tools:
        raise ValueError("No exportable tracks")
    return "{\n    Tools = ordered() {\n" + "\n".join(tools) + "\n    },\n}\n"


def export(result, dest, *, start_frame=0, estimates=None):
    dest = Path(dest)
    if dest.suffix.lower() != ".setting":
        raise ValueError("Expected a new .setting file")
    data = json.loads(Path(result).read_text(encoding="utf8"))
    rendered = settings(data, start_frame, estimates=estimates)
    with dest.open("x", encoding="ascii") as output:
        output.write(rendered)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result")
    parser.add_argument("dest")
    parser.add_argument("--start-frame", type=int, default=0, help="Frame where the tracked segment starts in the Fusion comp")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--with-estimates", dest="estimates", action="store_true", help="Include supported predictions")
    choice.add_argument("--observations-only", dest="estimates", action="store_false", help="Skip estimated locations")
    parser.set_defaults(estimates=None)
    args = parser.parse_args()
    try:
        export(args.result, args.dest, start_frame=args.start_frame, estimates=args.estimates)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.exit(1, str(exc)[:500] + "\n")
