# Result format: `mov-to-3d-areas/1`

One JSON file per range. Keys are in Portuguese and stable within version 1. To read it without learning the keys, use `mov-to-3d summary` or the MCP tool `read_track`.

## Top level

| Key | Meaning |
| --- | --- |
| `formato` | Always `mov-to-3d-areas/1`. Older `track-anything-areas/1` files still open |
| `tamanho` | Width and height in pixels |
| `fps`, `primeiro_quadro`, `quadros` | Frame rate, first video frame, number of frames |
| `focal_px` | Focal length in pixels |
| `escala` | `estimada` means the scale is estimated |
| `avisos` | Notes for the user |
| `mundo` | Camera path: `origem_camera` (position), `rotacao_camera` (3 × 3 matrix) and `focal_px`, one per frame |
| `areas` | The tracks, by name |

## A track

| Key | Meaning |
| --- | --- |
| `tipo` | `camera`, `superficie`, `objeto`, `corpo`, `cenario` and others |
| `estado` | One word per frame, see below |
| `R`, `t` | Rotation and position per frame |
| `centro` | Centre per frame, when there is one |
| `erro_px` | Error in the image per frame, in pixels |
| `inicio` | First frame of the track inside the range, when it is not 0 |

| `estado` | Meaning |
| --- | --- |
| `medida`, `textura`, `marcada` | Measured in the image |
| `detectada` | Found by a model |
| `estimada` | Filled in between measurements |
| `ausente` | Not there. Do not use the position |

Axes of camera space: x right, y down, z forward.

A file straight from the engine keeps each track in its own scale. `place()` in `src/mov_to_3d_engine/areas_place.py` puts every track in the same scene. The app, the add-on, the exporter and `read_track` already call it.

`.ta4d` files hold the gaussians for the app and Blender. They can be rebuilt from the video and the result, and their format can change.
