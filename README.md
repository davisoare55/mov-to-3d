# Track Anything Studio

**Turn one ordinary video into an editable 3D scene: camera, objects, people, hands and faces. Runs on your Mac, and AI agents can drive it.**

[![CI](https://github.com/davisoare55/track-anything-studio/actions/workflows/ci.yml/badge.svg)](https://github.com/davisoare55/track-anything-studio/actions/workflows/ci.yml)
[![License: GPL-3.0-or-later](https://img.shields.io/badge/license-GPL--3.0--or--later-blue)](LICENSE)
![Mac with Apple silicon](https://img.shields.io/badge/Mac-Apple%20silicon-black)

![Tracked points on the video, beside the solved 3D scene](docs/images/tracking.gif)

[Português](README.pt-BR.md) · [Command line](docs/cli.md) · [For AI agents](docs/agents.md) · [Result format](docs/format.md) · [Security](SECURITY.md)

## What it does

- **Camera:** solves the camera path and lens, and builds a cloud of scene points.
- **Objects by name:** type `cup` or `red car`, or mark a flat surface or a point.
- **People:** face, hands, body joints and a full body mesh.
- **Moving 3D scene:** builds 3D gaussians (soft coloured dots that rebuild the look of the scene) for the whole clip.
- **Blender:** saves one editable `.blend` with the camera, tracks, body mesh and gaussians.
- **Honest results:** every frame says whether a position was measured, detected, estimated or absent.

There are four ways in, all on the same engine: a Mac app, a Blender add-on, a command line and a local MCP server (the standard way for AI agents to use tools).

## Quick start

You need a Mac with Apple silicon, [uv](https://docs.astral.sh/uv/getting-started/installation/) and about 10 GB free. Blender 4.4 or newer is optional.

```bash
git clone https://github.com/davisoare55/track-anything-studio.git
cd track-anything-studio
scripts/setup.sh
```

The models are a separate step, because some have their own licences. Read [THIRD_PARTY.md](THIRD_PARTY.md), then:

```bash
uv run track-anything models --accept-licenses
uv run track-anything doctor
```

Track the demo clip in this repository:

```bash
uv run track-anything track examples/demo.mp4 demo.json --names cup
uv run track-anything blender examples/demo.mp4 demo.json demo.blend
```

No models yet? `examples/demo.areas.json` is a finished result, ready for the `blender` and `summary` commands.

### Mac app

```bash
app/build.sh
open "app/Track Anything.app"
```

It needs Apple's command line tools (`xcode-select --install`). The interface is in Portuguese for now. English is a welcome [contribution](CONTRIBUTING.md).

### Blender add-on

```bash
/Applications/Blender.app/Contents/MacOS/Blender --command extension build --source-dir src/track_anything
```

Install the `.zip` from Blender's preferences, then set the add-on's *Track Anything Studio folder* to this repository.

## Use it from an AI agent

Add this to your MCP client, with your own paths:

```json
{
  "mcpServers": {
    "track-anything": {
      "command": "/path/to/track-anything-studio/.venv/bin/track-anything",
      "args": ["mcp", "--allow", "/path/to/your/videos"]
    }
  }
}
```

Then ask: *"Track the cup in demo.mp4 and make a Blender scene."*

The server opens no network port. The agent reads only videos in the folders you allow, writes only in its own jobs folder and cannot run commands of its choice. See [docs/agents.md](docs/agents.md).

## How accurate is it

The demo clip is synthetic, so the true answer is known. Check it yourself with `uv run python examples/check_accuracy.py examples/demo.areas.json`.

| Demo clip, 90 frames at 960 × 540 | Result |
| --- | --- |
| Camera position error | 0.09 cm median, 0.33 cm worst, over a 2.1 m path |
| Focal length | 852.3 px, true value 853.3 px |
| Cup followed in the image | 90 of 90 frames |
| Cup position in 3D | about 55 cm off, see the first limit below |

This is one easy, textured clip. It is not a benchmark, and real footage is harder.

### Known limits

- **Distance of moving things:** a single camera cannot tell "small and near" from "large and far". Moving objects follow the image closely, but their depth can be well off.
- **Scale is estimated.** Measure something real in the scene if you need true units.
- Up to 600 frames per run.
- Blur, plain walls, reflections and pure zooms lower the quality. The result says so in its frame states and notes.
- Mac with Apple silicon only.

## Privacy

Your videos stay on your Mac. There is no account, no telemetry and no upload. The network is used only by `scripts/setup.sh` and `track-anything models`. Intermediate files are kept in `~/Library/Caches/TrackAnythingStudio`, which you can delete at any time.

## Contributing and licence

See [CONTRIBUTING.md](CONTRIBUTING.md). Report security problems privately, as described in [SECURITY.md](SECURITY.md).

The code is [GPL-3.0-or-later](LICENSE). Models are not included and keep their own licences: the SAM licence, for example, allows commercial use but forbids military use. Credits are in [THIRD_PARTY.md](THIRD_PARTY.md).

This project is not affiliated with [gaomingqi/Track-Anything](https://github.com/gaomingqi/Track-Anything), a separate research project for video segmentation.
