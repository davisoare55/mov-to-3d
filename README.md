<!-- mcp-name: io.github.davisoare55/mov-to-3d -->
# MOV.3D

**[Windows 11 · EXE](https://github.com/davisoare55/mov-to-3d/releases/download/windows-build-7/MOV3D-Setup.exe)**  |  **[Mac Apple silicon · DMG](https://github.com/davisoare55/mov-to-3d/releases/download/mac-build-7/MOV.3D-Mac-arm64.dmg)**  |  **[Source code · ZIP](https://github.com/davisoare55/mov-to-3d/releases/download/mac-build-7/mov-to-3d.zip)**

Local, open-source 3D camera, object, body, hand, and face tracking plus 4D Gaussian Splatting from a single video. Runs on **macOS (Apple silicon)** and **Windows 11 (NVIDIA CUDA & CPU)**, with native apps, Blender add-on, CLI, and an **MCP server for AI agents**. Exports editable scenes to **Blender**, **Adobe After Effects**, and **DaVinci Resolve Fusion**. The Windows app is not digitally signed yet.

**Mac Build 7** requires Apple silicon and macOS 15 or later. Open the DMG and drag MOV.3D to Applications. First setup downloads dependencies. Models require separate consent. Multicamera tracking requires FFmpeg and ffprobe installed separately via Homebrew. This build is ad-hoc signed and has not been notarized by Apple.

## Demos

[![Full scene](https://github.com/davisoare55/mov-to-3d/releases/download/tracking-gallery/01-Completa.gif)](https://github.com/davisoare55/mov-to-3d/releases/download/tracking-gallery/01-Completa.mp4)

Select a preview for the MP4. The ball trajectory includes estimated positions. [Mixkit](https://mixkit.co/free-stock-video/man-bouncing-a-basketball-ball-2272/)

### Can rotation in wireframe

[![Can rotation in wireframe](https://github.com/davisoare55/mov-to-3d/releases/download/tracking-gallery/06-Lata.gif)](https://github.com/davisoare55/mov-to-3d/releases/download/tracking-gallery/06-Lata.mp4)

| Original vs. 4D Gaussians | Object tracking |
|---|---|
| [![Original vs. 4D Gaussians](https://github.com/davisoare55/mov-to-3d/releases/download/tracking-gallery/02-Comparacao.gif)](https://github.com/davisoare55/mov-to-3d/releases/download/tracking-gallery/02-Comparacao.mp4) | [![Object tracking](https://github.com/davisoare55/mov-to-3d/releases/download/tracking-gallery/03-Objeto.gif)](https://github.com/davisoare55/mov-to-3d/releases/download/tracking-gallery/03-Objeto.mp4) |
| **Gaussian orbit** | **Camera tracking** |
| [![Gaussian orbit](https://github.com/davisoare55/mov-to-3d/releases/download/tracking-gallery/04-Gaussian.gif)](https://github.com/davisoare55/mov-to-3d/releases/download/tracking-gallery/04-Gaussian.mp4) | [![Camera tracking](https://github.com/davisoare55/mov-to-3d/releases/download/tracking-gallery/05-Camera.gif)](https://github.com/davisoare55/mov-to-3d/releases/download/tracking-gallery/05-Camera.mp4) |

[Português](README.pt-BR.md) · [Command line](docs/cli.md) · [For AI agents](docs/agents.md) · [llms.txt](llms.txt) · [Result format](docs/format.md) · [Security](SECURITY.md)

The synthetic demo follows a cup for 90 frames. The camera and the cup line up in the image, but the cup’s depth is off by about 55 cm. [See the measurements](#how-accurate-is-it) or [download the clip](examples/demo.mp4).

## Editor exports

Use **Export to Resolve Fusion…** on Mac for a `.setting` file with editable 2D paths and a visibility curve. Align the beginning of the tracked range to frame 0. Missing observations have zero visibility. Blender keeps the full 3D scene.

### After Effects

Track the camera, then choose **Export tracking to After Effects…**. In After Effects use **File → Scripts → Run Script File…** and select the generated JSX. Keep the original video available. The script references its local path. Only run scripts you trust.

Creates a composition with the video, animated camera and zoom, and 3D nulls for point and object tracks, including partial tracks. Markers show tracking state changes. Scale is estimated. Meshes and Gaussian splats remain available through Blender.

## Windows

Download **MOV3D-Setup.exe** (about 450 MB) and open it. It needs 64-bit Windows 11, lets you choose the install folder (Program Files is the default) and downloads nothing. To remove it, use Settings > Apps > Installed apps. The app is not signed, so SmartScreen may warn you. Choose **More info → Run anyway** only if the file came from the releases page of this project.

- **Tracks** the camera over the full video or a range, objects (bottles, cans, balls and boxes), flat surfaces such as screens and signs, faces, hands and bodies.
- **Depth maps and normal maps** use optional models, downloaded from inside the app. Normal maps, for relighting, can still flicker.
- **Projects** keep each shot in one `.mov3d` file, with undo and redo.
- **Each tool works by itself.** You do not need to track the camera first.
- **Exports** to After Effects (with optional wireframes), Blender and Fusion. Surfaces, depth and normal maps go to After Effects only. The Fusion export is experimental and has not been tested inside Fusion or Resolve yet.
- **In English and Portuguese**, with a manual inside the app.

It uses its own tracker. Finding objects by name, the full body mesh and gaussians are not available on Windows. Unmeasured frames stay empty, estimated positions are marked and scale is estimated.

## What it does

| Capability | Details |
| --- | --- |
| **Camera tracking (matchmove)** | Solves 3D camera trajectory, focal length, and scene point cloud from a single video |
| **Object & surface tracking** | Track objects by English name (`cup`, `red car`), planar surfaces, or 2D/3D points |
| **Human tracking** | Full 3D body mesh, body joints, hands, and face (1–6 people) |
| **3D / 4D Gaussian Splatting** | Builds a moving 3D Gaussian scene (`.ta4d`) for the entire clip |
| **VFX & 3D exports** | Editable `.blend` (Blender), `.jsx` camera + 3D nulls (After Effects), `.setting` (DaVinci Resolve Fusion) |
| **Platforms & interfaces** | macOS 15+ (Apple silicon) & Windows 11 (NVIDIA CUDA / CPU) · Desktop apps, Blender add-on, JSON CLI, MCP server |
| **Honest frame states** | Every frame reports whether a position was `measured`, `detected`, `estimated`, or `absent` |

Input formats include MOV, MP4 and M4V.

## Quick start

Building the Mac app from source requires Apple silicon, macOS 15 or later, Apple Command Line Tools, [uv](https://docs.astral.sh/uv/getting-started/installation/) and about 10 GB free. Blender 4.4 or newer is optional.

```bash
git clone https://github.com/davisoare55/mov-to-3d.git
cd mov-to-3d
scripts/setup.sh
```

### Try the included result without downloading models

Inspect the saved tracks. Look for `Camera` and `Cup_1`, each with 90 measured frames. With Blender installed, use the second command to save an editable scene.

```bash
uv run mov-to-3d summary examples/demo.areas.json
uv run mov-to-3d blender examples/demo.mp4 examples/demo.areas.json preview.blend
```

### Track a new clip

Read [the model licences](THIRD_PARTY.md). If you agree, download the models and check the installation.

```bash
uv run mov-to-3d models --accept-licenses
uv run mov-to-3d doctor
```

Track the demo clip in this repository:

```bash
uv run mov-to-3d track examples/demo.mp4 demo.json --names cup
uv run mov-to-3d blender examples/demo.mp4 demo.json demo.blend
```

For your own shot, replace `examples/demo.mp4` with your video path and `cup` with an English object name. Choose new output filenames for each run.

### Mac app

```bash
app/build.sh
open "app/MOV to 3D.app"
```

It needs Apple's command line tools (`xcode-select --install`).

### Blender add-on

```bash
/Applications/Blender.app/Contents/MacOS/Blender --command extension build --source-dir src/mov_to_3d_engine
```

Install the `.zip` from Blender's preferences, then set the add-on's *MOV to 3D folder* to this repository.

## Use it from an AI agent

Add this to your MCP client, with your own paths:

```json
{
  "mcpServers": {
    "mov-to-3d": {
      "command": "/path/to/mov-to-3d/.venv/bin/mov-to-3d",
      "args": ["mcp", "--allow", "/path/to/mov-to-3d/examples"]
    }
  }
}
```

Replace both paths with absolute paths. This example grants access only to videos in the demo folder. Try this read-only prompt first:

> Check the setup and inspect demo.mp4 in the allowed folder. Report its size, frame rate and length. Do not start tracking or download models.

Expect **960 × 540, 30 fps, 90 frames**. Then ask the agent to track the cup and export a Blender scene.

There is also a ready-made [skill](skills/mov-to-3d/SKILL.md) that teaches an agent the steps.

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
- Longer clips require more memory. Select a range if needed.
- Blur, plain walls, reflections and pure zooms lower the quality. The result says so in its frame states and notes.
- The full engine requires Apple silicon. The Windows app uses a separate tracker.

## Privacy

MOV to 3D processes video locally without an account, telemetry or footage uploads. Installing dependencies and models requires network access. If you use an AI client, review its privacy settings. It may send tool results such as filenames and logs to its provider. Intermediate files are kept in `~/Library/Caches/MOVto3D`, which you can delete at any time.

## Contributing and licence

[Report a bug or request a feature](https://github.com/davisoare55/mov-to-3d/issues/new/choose), read the [contribution guide](CONTRIBUTING.md) or review the [OpenSSF evidence checklist](docs/best-practices.md). Report security problems privately, as described in [SECURITY.md](SECURITY.md).

The code is [GPL-3.0-or-later](LICENSE). Models are not included and keep their own licences: the SAM licence, for example, allows commercial use but forbids military use. Credits are in [THIRD_PARTY.md](THIRD_PARTY.md).

## Support

MOV.3D is free and open source. [Join me on Patreon](https://www.patreon.com/c/emontagem) for free. You can also support development by subscribing to [LETR Pro](https://apps.apple.com/app/id6771157732), my animated captions app. You can also [report a tracking issue](https://github.com/davisoare55/mov-to-3d/issues) or contribute code.

[![CI](https://github.com/davisoare55/mov-to-3d/actions/workflows/ci.yml/badge.svg)](https://github.com/davisoare55/mov-to-3d/actions/workflows/ci.yml)
[![License: GPL-3.0-or-later](https://img.shields.io/badge/license-GPL--3.0--or--later-blue)](LICENSE)
![Mac with Apple silicon](https://img.shields.io/badge/Mac-Apple%20silicon-black)
![Windows 11](https://img.shields.io/badge/Windows-11-0078D6)
![MCP Server](https://img.shields.io/badge/MCP-Server-6E56CF)
