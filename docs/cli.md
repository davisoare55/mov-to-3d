# Command line

Run commands from the repository with `uv run track-anything`, or call `.venv/bin/track-anything` from anywhere. Results go to stdout as JSON and messages go to stderr. Existing files are never replaced.

| Command | What it does |
| --- | --- |
| `doctor [--verify-models]` | What is installed. The option checks every model again |
| `models --accept-licenses` | Downloads the pinned models |
| `inspect VIDEO` | Size, frame rate and length |
| `track VIDEO OUTPUT.json` | Tracks a range |
| `summary RESULT.json` | What was measured |
| `gaussians VIDEO RESULT.json OUTPUT.ta4d [--light]` | Builds the moving 3D scene |
| `blender VIDEO RESULT.json OUTPUT.blend [--gaussians FILE.ta4d]` | Saves an editable scene |
| `mcp --allow FOLDER` | Local server for [AI agents](agents.md) |

## Options of `track`

| Option | Meaning |
| --- | --- |
| `--start-frame N`, `--frames N` | Range to track, 3 to 600 frames. `--frames 0` reads to the end of a short video |
| `--areas camera depth face hands body` | What to solve. Default: `camera depth` |
| `--people N` | How many people to follow, 1 to 6 |
| `--names cup "red car"` | Objects to find by name |
| `--automatic` | Lets the engine find people and common objects |
| `--surface FRAME,X,Y,W,H` | A flat region, in pixels. Can be repeated |
| `--point FRAME,X,Y` | One point, in pixels. Can be repeated |
| `--quality light\|standard\|maximum` | More quality takes longer |
| `--focal-px N` | Focal length in pixels, if you know it |
| `--ground auto\|none\|Superficie_1` | How to level the floor |

In marks, frame 0 is the start of the range.

## Example

```bash
uv run track-anything track shot.mov shot.json --areas camera depth face hands body --people 2
uv run track-anything gaussians shot.mov shot.json shot.ta4d
uv run track-anything blender shot.mov shot.json shot.blend --gaussians shot.ta4d
```

## Settings

| Variable | Use |
| --- | --- |
| `TRACK_ANYTHING_MODELS` | Another models folder |
| `BLENDER` | Path of the Blender program |
| `TRACK_ANYTHING_PYTHON`, `TRACK_ANYTHING_SAM31_PYTHON` | Other Python environments |
