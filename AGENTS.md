# Guide for AI agents

## Using the tool

- Prefer the MCP server (`track-anything mcp --allow FOLDER`). Without MCP, use the `track-anything` commands: they print JSON on stdout and messages on stderr. See `docs/agents.md` and `docs/cli.md`.
- Start with `track-anything doctor`. If models are missing, ask the user to read `THIRD_PARTY.md` and run `track-anything models --accept-licenses`. Do not accept licences for them.
- Report measured, detected, estimated and absent frames. Never describe distances as real measurements.

## Changing the code

- `src/track_anything/`: engine and Blender add-on. `areas.py` is the entry point, `areas_splats.py` builds gaussians, `areas_ui.py` is the Blender panel.
- `src/track_anything_studio/`: command line, MCP server, model downloads.
- `scripts/`: setup and Blender export. `app/Studio.swift`: the Mac app.
- `src/track_anything/geocalib/` and `body_mlx/`: code from other projects. Change as little as possible and record it in `THIRD_PARTY.md`.
- Two environments: `.venv` (Python 3.12) and `.venv-sam31` (Python 3.13, `envs/sam31`). Do not merge them.
- Result keys and engine options are in Portuguese and are part of the format. Do not rename them.

Check before you finish:

```bash
uv run pytest -q
uv run ruff check src scripts tests examples
app/build.sh   # only if app/ changed
```

Never commit footage of real people, client names, models, keys or `.blend` files. Never weaken path checks, hash checks or the "no overwrite" rule to make something pass.
