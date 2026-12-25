"""track-anything: the engine from the terminal, with JSON output for scripts and agents."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from . import __version__, engine


def parser():
    p = argparse.ArgumentParser(prog="track-anything", description=__doc__)
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("doctor", help="show what is installed").add_argument("--verify-models", action="store_true", help="recompute every SHA-256")
    s = sub.add_parser("models", help="download the pinned models")
    s.add_argument("--accept-licenses", action="store_true", help="you read THIRD_PARTY.md and accept the model licences")
    sub.add_parser("inspect", help="video size, frame rate and length").add_argument("video")
    s = sub.add_parser("track", help="track a video range")
    s.add_argument("video"); s.add_argument("output", help="new .json file")
    s.add_argument("--start-frame", type=int, default=0); s.add_argument("--frames", type=int, default=0)
    s.add_argument("--areas", nargs="*", default=["camera", "depth"], choices=list(engine.AREAS))
    s.add_argument("--names", nargs="*", default=[]); s.add_argument("--people", type=int, default=1)
    s.add_argument("--quality", default="light", choices=list(engine.QUALITY)); s.add_argument("--automatic", action="store_true")
    s.add_argument("--surface", dest="surfaces", action="append", default=[], metavar="FRAME,X,Y,W,H")
    s.add_argument("--point", dest="points", action="append", default=[], metavar="FRAME,X,Y")
    s.add_argument("--focal-px", type=float); s.add_argument("--ground", default="auto")
    s = sub.add_parser("gaussians", help="build the moving 3D gaussian scene")
    s.add_argument("video"); s.add_argument("result"); s.add_argument("output", help="new .ta4d file"); s.add_argument("--light", action="store_true")
    s = sub.add_parser("blender", help="save an editable .blend")
    s.add_argument("video"); s.add_argument("result"); s.add_argument("output", help="new .blend file"); s.add_argument("--gaussians")
    sub.add_parser("summary", help="what was measured in a result").add_argument("result")
    s = sub.add_parser("mcp", help="local MCP server over stdio")
    s.add_argument("--allow", action="append", default=[], metavar="FOLDER", help="folder with videos the agent may read, repeatable")
    s.add_argument("--output", help="folder for agent jobs")
    return p


def run(command):
    """Engine messages go to stderr, so stdout stays valid JSON."""
    code = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=sys.stderr, env=engine.environment()).returncode
    if code:
        raise RuntimeError("The engine stopped. See the messages above")


def main(argv=None):
    a = parser().parse_args(argv)
    try:
        if a.action == "mcp":
            from .mcp_server import serve
            serve(a.allow, a.output)
            return 0
        if a.action == "doctor":
            out = engine.doctor()
            if a.verify_models:
                from .models import status
                out["wrong_models"] = status(deep=True)
        elif a.action == "models":
            from .models import install
            if not a.accept_licenses:
                raise ValueError("Read THIRD_PARTY.md, then run again with --accept-licenses")
            install(lambda text: print(text, file=sys.stderr))
            out = dict(models=str(engine.models_dir()))
        elif a.action == "inspect":
            out = engine.inspect_video(a.video)
        elif a.action == "summary":
            out = engine.summarize(a.result)
        else:
            video = engine.video_file(a.video)
            output = engine.new_file(a.output, dict(track=".json", gaussians=".ta4d", blender=".blend")[a.action])
            if a.action == "track":
                marks = {k: [[float(v) for v in row.split(",")] for row in getattr(a, k)] for k in ("surfaces", "points")}
                run(engine.track_command(video, output, a.start_frame, a.frames, a.areas, a.people, a.names, a.quality, a.automatic,
                                         focal_px=a.focal_px, ground=a.ground, **marks))
                out = dict(result=str(output), **engine.summarize(output))
            else:
                result = Path(a.result).expanduser().resolve(strict=True)
                engine.load_result(result)
                run(engine.splats_command(video, result, output, a.light) if a.action == "gaussians" else
                    engine.blender_command(video, result, output, a.gaussians and Path(a.gaussians).expanduser().resolve(strict=True)))
                out = {a.action: str(output)}
    except (ValueError, OSError, RuntimeError) as e:
        print(json.dumps(dict(error=str(e)), ensure_ascii=False), file=sys.stderr)
        return 1
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0
