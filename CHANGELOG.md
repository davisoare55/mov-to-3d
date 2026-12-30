# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## 0.5.0 Build 6

Windows:

- Any aspect ratio, long shots and range selection.
- Object, face, hand and body tracking, and depth maps. Each tool works without tracking the camera first.
- Camera tracking ignores people and handles repeated frames.
- Exports to After Effects (with optional wireframes), Blender and, as an experiment, Fusion.
- New interface in Portuguese and English, with a manual inside the app.
- The installer lets you choose the folder and the shortcuts, shows its progress, and appears in Installed apps with an uninstaller. It can be run again to repair or update the app.

## 0.5.0 Build 5

- Full video or a selected range on Mac. Windows streams the full clip.
- Added checks for point recovery after interruptions and cuts.
- Windows remains a separate 16:9 tracking preview with JSON output.

## 0.5.0 - 2026-12-25

First public version.

- Tracking engine for camera, surfaces, points, named objects, faces, hands and bodies.
- Moving 3D gaussian scenes.
- Mac app, Blender add-on and editable Blender export.
- `mov-to-3d` command line and local MCP server for AI agents, with a ready-made agent skill.
