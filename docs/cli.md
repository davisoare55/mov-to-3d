# Command line

Run commands from the repository with `uv run mov-to-3d`, or call `.venv/bin/mov-to-3d` from anywhere. Results go to stdout as JSON and messages go to stderr. Existing files are never replaced.

| Command | What it does |
| --- | --- |
| `doctor [--verify-models]` | What is installed. The option checks every model again |
| `models --accept-licenses` | Downloads the pinned models |
| `inspect VIDEO` | Size, frame rate and length |
| `track VIDEO OUTPUT.json` | Tracks a range |
| `summary RESULT.json` | What was measured |
| `gaussians VIDEO RESULT.json OUTPUT.ta4d [--light]` | Builds the moving 3D scene |
| `blender VIDEO RESULT.json OUTPUT.blend [--gaussians FILE.ta4d]` | Saves an editable scene |
| `after VIDEO RESULT.json OUTPUT.jsx` | Exports an editable After Effects camera and nulls. The script references the video. |
| `fusion RESULT.json OUTPUT.setting` | Exports 2D projections with visibility keys for Fusion. |
| `mcp --allow FOLDER` | Local server for [AI agents](agents.md) |

## Options of `track`

| Option | Meaning |
| --- | --- |
| `--start-frame N`, `--frames N` | Range to track, at least 3 frames. `--frames 0` reads to the end of the video |
| `--areas camera depth face hands body` | What to solve. Default: `camera depth` |
| `--people N` | How many people to follow, 1 to 6 |
| `--names cup "red car"` | Objects to find by name |
| `--automatic` | Lets the engine find people and common objects |
| `--surface FRAME,X,Y,W,H` | A flat region, in pixels. Can be repeated |
| `--point FRAME,X,Y` | One point, in pixels. Can be repeated |
| `--quality light\|standard\|maximum` | More quality takes longer |
| `--profile auto\|product\|sports\|organic\|street` | Search list for automatic tracking. Add other targets with `--names` |
| `--focal-px N` or `--focal-mm N` | Pixels, or equivalent focal length on a 36 mm long edge. Choose one |
| `--recovery auto\|dense\|off` | Combine reference and dense matches, use dense matches only, or retain classic matching |
| `--flexible NAME` | Treat a named target as deformable. Repeat for other targets |
| `--reference result.json` | Add static landmarks only if a second view validates the alignment |
| `--anchor-check`, `--fine-depth` | Check camera changes with held-out points, or sample depth more often |
| `--no-solids`, `--no-deformable`, `--no-share`, `--no-maps` | Turn off individual automatic steps |
| `--ground auto\|none\|Superficie_1` | How to level the floor |

In marks, frame 0 is the start of the range.

## Example

```bash
uv run mov-to-3d track shot.mov shot.json --areas camera depth face hands body --people 2
uv run mov-to-3d gaussians shot.mov shot.json shot.ta4d
uv run mov-to-3d blender shot.mov shot.json shot.blend --gaussians shot.ta4d
```

## Settings

| Variable | Use |
| --- | --- |
| `MOV_TO_3D_MODELS` | Another models folder |
| `BLENDER` | Path of the Blender program |
| `MOV_TO_3D_PYTHON`, `MOV_TO_3D_SAM31_PYTHON` | Other Python environments |
