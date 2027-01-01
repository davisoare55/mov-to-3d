"""mov-to-3d: the engine from the terminal, with JSON output for scripts and agents."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from . import __version__, engine


def parser():
    p = argparse.ArgumentParser(prog="mov-to-3d", description=__doc__)
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("doctor", help="show what is installed").add_argument("--verify-models", action="store_true", help="recompute every SHA-256")
    s = sub.add_parser("models", help="download the pinned models")
    s.add_argument("--accept-licenses", action="store_true", help="you read THIRD_PARTY.md and accept the model licences")
    sub.add_parser("inspect", help="video size, frame rate and length").add_argument("video")
    s = sub.add_parser("lowpoly", help="export separate experimental Q6 meshes from cached object masks (Mac)")
    s.add_argument("video")
    s.add_argument("result")
    s.add_argument("output", help="new directory for individual GLBs")
    s.add_argument("--weights", required=True, type=Path)
    s.add_argument("--cache", type=Path, default=Path.home() / "Library/Caches/MOVto3D")
    s.add_argument("--next", dest="more", action="append", nargs=3, metavar=("VIDEO", "RESULT", "OUTPUT"),
                   help="process another video using the same Q6 weights and cache")
    s = sub.add_parser("track", help="track a video range")
    s.add_argument("video"); s.add_argument("output", help="new .json file")
    s.add_argument("--start-frame", type=int, default=0); s.add_argument("--frames", type=int, default=0)
    s.add_argument("--areas", nargs="*", default=["camera", "depth"], choices=list(engine.AREAS))
    s.add_argument("--names", nargs="*", default=[]); s.add_argument("--people", type=int, default=1)
    s.add_argument("--quality", default="light", choices=list(engine.QUALITY)); s.add_argument("--automatic", action="store_true")
    s.add_argument("--surface", dest="surfaces", action="append", default=[], metavar="FRAME,X,Y,W,H")
    s.add_argument("--point", dest="points", action="append", default=[], metavar="FRAME,X,Y")
    s.add_argument("--lowpoly", type=Path, metavar="Q6_GGUF", help="also export meshes to a new sibling .meshes directory on Mac")
    s.add_argument("--ground", default="auto")
    focal = s.add_mutually_exclusive_group()
    focal.add_argument("--focal-px", type=float)
    focal.add_argument("--focal-mm", type=float, help="Equivalent on a 36 mm long sensor edge")
    s.add_argument("--profile", choices=engine.PROFILES, default="auto")
    s.add_argument("--recovery", choices=engine.RECOVERY, default="auto", help="auto combines evidence, off retains classic matching")
    s.add_argument("--flexible", action="append", default=[], help="Custom deformable target, repeatable")
    s.add_argument("--reference", help="A previous MOV.3D tracking JSON to align if independently verified")
    s.add_argument("--anchor-check", action="store_true", help="Reserve points to validate camera corrections")
    s.add_argument("--fine-depth", action="store_true", help="Sample depth more often")
    for opt in ("solids", "deformable", "share", "maps"):
        s.add_argument("--no-" + opt, dest=opt, action="store_false")
    s = sub.add_parser("gaussians", help="build the moving 3D gaussian scene")
    s.add_argument("video"); s.add_argument("result"); s.add_argument("output", help="new .ta4d file"); s.add_argument("--light", action="store_true")
    s = sub.add_parser("blender", help="save an editable .blend")
    s.add_argument("video"); s.add_argument("result"); s.add_argument("output", help="new .blend file"); s.add_argument("--gaussians")
    for editor, suffix in engine.COMPOSITORS.items():
        s = sub.add_parser(editor, help="write editable After Effects nulls" if editor == "after" else "write Fusion 2D transforms")
        if editor == "after":
            s.add_argument("video")
        s.add_argument("result")
        s.add_argument("output", help=f"new {suffix} file")
    sub.add_parser("summary", help="what was measured in a result").add_argument("result")
    s = sub.add_parser("studio", help="open the full window: video, body, objects, gaussians and exports")
    s.add_argument("--output", help="folder for the results")
    s.add_argument("--video", help="open the window with this video")
    s.add_argument("--no-window", action="store_true", help="only print the local address")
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
        if a.action == "studio":
            from .studio import run as open_studio
            open_studio(a.output, not a.no_window, a.video)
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
        elif a.action in engine.COMPOSITORS:
            result = Path(a.result).expanduser().resolve(strict=True)
            engine.load_result(result)
            output = Path(a.output).expanduser().absolute()
            run(engine.compositor_command(a.action, result, output, getattr(a, "video", None)))
            out = {a.action: str(output)}
        elif a.action == "lowpoly":
            from .lowpoly import export_batch
            jobs = [(engine.video_file(v), engine.load_result(r), Path(o), a.cache)
                    for v, r, o in [(a.video, a.result, a.output), *(a.more or [])]]
            reports = export_batch(jobs, a.weights)
            out = reports if a.more else reports[0]
        elif a.action == "summary":
            out = engine.summarize(a.result)
        else:
            video = engine.video_file(a.video)
            output = engine.new_file(a.output, dict(track=".json", gaussians=".ta4d", blender=".blend")[a.action])
            if a.action == "track":
                marks = {k: [[float(v) for v in row.split(",")] for row in getattr(a, k)] for k in ("surfaces", "points")}
                run(engine.track_command(video, output, a.start_frame, a.frames, a.areas, a.people, a.names, a.quality, a.automatic,
                                         focal_px=a.focal_px, focal_mm=a.focal_mm, ground=a.ground,
                                         profile=a.profile, recovery=a.recovery, flexible=a.flexible, reference=a.reference,
                                         anchor_check=a.anchor_check, fine_depth=a.fine_depth, solids=a.solids,
                                         deformable=a.deformable, share=a.share, maps=a.maps, **marks))
                out = dict(result=str(output), **engine.summarize(output))
                if a.lowpoly:
                    from .lowpoly import export_objects
                    try:
                        out["lowpoly"] = export_objects(video, engine.load_result(output), output.with_suffix(".meshes"), a.lowpoly)
                    except (ValueError, RuntimeError, OSError) as exc:
                        out["lowpoly_error"] = str(exc)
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
