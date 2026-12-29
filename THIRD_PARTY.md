# Credits and licences

The code of this project is GPL-3.0-or-later. **Models are not part of this repository.** `mov-to-3d models --accept-licenses` downloads them from their publishers, at a pinned version checked with SHA-256. By running it you accept the licences below.

## Models

| Model | Used for | Licence |
| --- | --- | --- |
| [MediaPipe](https://github.com/google-ai-edge/mediapipe) face, hand and pose | People | Apache-2.0 |
| [RTMO and RTMPose](https://github.com/open-mmlab/mmpose) medium, outside macOS only | Second reading of bodies and hands | Apache-2.0 |
| [SAM 2.1](https://github.com/facebookresearch/sam2) tiny | Following a mask | Apache-2.0 |
| [SAM 3.1](https://github.com/facebookresearch/sam3), [MLX conversion](https://huggingface.co/appautomaton) | Finding objects by name | [SAM License](https://github.com/facebookresearch/sam3/blob/main/LICENSE) |
| [SAM 3D Body](https://github.com/facebookresearch/sam-3d-body), [MLX 6-bit conversion](https://huggingface.co/netprojects/SAM-3D-Body-DINOv3-MLX-6bit) | Body mesh | [SAM License](https://github.com/facebookresearch/sam-3d-body/blob/main/LICENSE); MHR body model Apache-2.0 |
| [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3) small | Depth | Apache-2.0 |
| [GeoCalib](https://github.com/cvg/GeoCalib) pinhole | Direction of gravity | CC BY 4.0 |

The **SAM License** is not an open source licence. It allows commercial use, but forbids some uses, including military ones. Read it before you use names or the body mesh.

## Code included in this repository

| Source | Where | Licence |
| --- | --- | --- |
| [GeoCalib](https://github.com/cvg/GeoCalib), inference only, with parts adapted by its authors from SegNeXt and Perspective Fields. Changed: kornia and `torch.jit.script` removed | `src/mov_to_3d_engine/geocalib/` | Apache-2.0, copy in the folder |
| [mlx-vlm](https://github.com/Blaizzy/mlx-vlm) 0.8.6, SAM 3D Body part. Changed: input geometry corrected | `src/mov_to_3d_engine/body_mlx/` | MIT, copy in the folder |
| [LichtFeld Studio](https://github.com/MrNeRF/LichtFeld-Studio), `pop_scores.cu` at commit `8912b3daf90b8b715b053419d6703aca69fd7450`. Rewritten in Metal, with an extra term against holes | `weigh` in `src/mov_to_3d_engine/areas_raster.py` | GPL-3.0-or-later |

The equations of [KissGsVanilla](https://github.com/OpsiClear/KissGsVanilla) (Apache-2.0, commit `5d5212a33a45a6668beb822f17b4b2d88e0f5f8a`) were consulted for the same function.

## Main libraries

Installed from the lock files, not included here: [OpenCV](https://github.com/opencv/opencv-python) (Python package MIT, library Apache-2.0), [NumPy](https://numpy.org) and [SciPy](https://scipy.org) (BSD-3-Clause), [PyTorch](https://pytorch.org) (BSD-3-Clause), [MLX](https://github.com/ml-explore/mlx) (MIT), [mlx-cv](https://github.com/appautomaton/mlx-cv) (MIT), [PyObjC](https://github.com/ronaldoussoren/pyobjc) (MIT) and the [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk) (MIT).

## Ideas, no code copied

[God's Eye View](https://github.com/bilawalsidhu/gods-eye-view), [MoVieS](https://github.com/chenguolin/MoVieS), [Shape of Motion](https://github.com/vye16/shape-of-motion), [MoSca](https://github.com/JiahuiLei/MoSca), [msplat](https://github.com/rayanht/msplat) and [TAPIP3D](https://github.com/zbw001/TAPIP3D).

## Rule for adding code

1. Only licences compatible with GPL-3.0 (MIT, BSD, Apache-2.0 and GPL-3.0 are fine). Never "non-commercial" or missing licences.
2. Keep the original copyright notice and licence beside the code.
3. Record the source file, commit and destination in this page.
