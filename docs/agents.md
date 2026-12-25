# For AI agents

The MCP server is the recommended way: it is typed, checks each value and limits which files the agent can reach. An agent that only has a terminal can use the [command line](cli.md), which gives the same results as JSON.

## Set up

After the [quick start](../README.md#quick-start), add this to your MCP client:

```json
{
  "mcpServers": {
    "mov-to-3d": {
      "command": "/path/to/mov-to-3d/.venv/bin/mov-to-3d",
      "args": ["mcp", "--allow", "/path/to/your/videos"]
    }
  }
}
```

For Claude Code:

```bash
claude mcp add mov-to-3d -- /path/to/mov-to-3d/.venv/bin/mov-to-3d mcp --allow /path/to/your/videos
```

Repeat `--allow` for more folders. Without it, no video can be read. Use `--output FOLDER` to choose where jobs are saved. The default is `~/Library/Application Support/MOVto3D/agent-jobs`.

## Skill

[`skills/mov-to-3d/SKILL.md`](../skills/mov-to-3d/SKILL.md) teaches an agent which steps to follow, what to track and how to report the result. It works with MCP or with the terminal alone. For Claude Code, copy it from the repository to your skills folder:

```bash
mkdir -p ~/.claude/skills && cp -R skills/mov-to-3d ~/.claude/skills/
```

For other agents, copy the same folder to where that agent reads skills.

## Tools

| Tool | What it does | Changes files |
| --- | --- | --- |
| `check_setup` | Engine, models, Blender and allowed folders | No |
| `inspect_video` | Size, frame rate and length | No |
| `start_tracking` | Starts tracking and returns a `job_id` | New files |
| `get_job` | State, files and, on failure, the end of the log | No |
| `list_jobs` | The 50 most recent jobs | No |
| `cancel_job` | Stops the running job | Keeps finished files |
| `get_summary` | Tracks with measured, detected, estimated and absent frames | No |
| `read_track` | Position and rotation of one track, up to 120 frames per call | No |
| `start_gaussians` | Builds the moving 3D scene. Needs camera and depth | New file |
| `export_blender` | Saves an editable `.blend` | New file |

## A normal sequence

1. `check_setup`, then `inspect_video`.
2. `start_tracking` with `{"video": "/videos/demo.mp4", "names": ["cup"]}`.
3. `get_job` every 10 seconds or more, until `state` is `done`.
4. `get_summary`. Tell the user what was measured and what was only estimated.
5. If wanted: `start_gaussians`, wait, `export_blender`, wait.

Use English names, such as `cup` or `red car`. One video range has up to 600 frames.

## Good to know

- **Keep the conversation open.** When the client closes the server, the running job stops. Finished files stay.
- One job runs at a time. A second one gets a clear refusal.
- Scale is estimated, and the depth of moving things can be well off.
- Nothing is overwritten or deleted. Jobs stay on disk until the user removes the folder.
- The protections are described in [SECURITY.md](../SECURITY.md).
