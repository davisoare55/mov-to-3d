# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## 0.5.0 Build 7

Mac (Apple silicon, macOS 15+):

- Save and reopen .mov3d projects. Track planar surfaces and export corner pins.
- Improve rigid object tracking during occlusion, including pen length stability and fingertip contact on cylindrical rods.
- Update multicamera tools, scene preview, Gaussian 4D and normal map export.
- Contact and hidden positions are estimates. Fingers can still intersect a thin object or separate from it.

Windows:

- New look: menus, tools on the left, layers on the timeline, properties and export tabs, home screen, new logo and icons.
- Projects in one .mov3d file, with recent projects, undo and redo. Opening the app again brings its window to the front.
- Surface tracking: mark the four corners of a screen or sign. After Effects gets a pinned precomposition to replace and a null.
- Normal maps for relighting (optional model download). They can still flicker in some videos.
- Depth maps and normal maps are saved as one ProRes 4444 video.
- 3D scene tab, point trails, camera graph, zoom, loop, and a color for each layer.
- Brand files in windows/brand.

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
