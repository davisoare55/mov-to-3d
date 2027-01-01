# Credits and licences

The code of this project is GPL-3.0-or-later. **Models are not part of this repository.** `mov-to-3d models --accept-licenses` downloads them from their publishers, at a pinned version checked with SHA-256. By running it you accept the licences below.

## Commercial integrations and redistribution

Using the software to create paid work is different from distributing a product that includes the software. The [GNU GPL](LICENSE) allows commercial use and resale subject to its terms. If you convey a covered modified work or binaries, follow sections 4–6, including the applicable notice, licensing and corresponding source requirements. Section 10 prohibits imposing royalties on the exercise of GPL rights. Running a service without conveying a copy is addressed separately in section 0.

If your proposed product needs permissions beyond those granted under the applicable licences, obtain them from the relevant rights holders before using the affected components. This notice grants no alternative licence and adds no restrictions. Each separately licensed model and dependency remains subject to its own terms.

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

## Windows app: files built into the installer

Not part of this repository. Put them beside `build.cmd` before building; the Setup copies them into the app folder. ONNX Runtime 1.31.1 is used through its native binding, without npm packages.

| File | What it is | SHA-256 |
| --- | --- | --- |
| `sam-image.onnx` | SAM 2.1 Hiera Tiny video, image encoder (`vision_encoder.onnx` renamed), Apache-2.0 | `aa7a8542942f042e235a993a1ab0ccf5f049918500577802a7f10ec1b39bb873` |
| `sam-mask.onnx` | SAM 2.1 Hiera Tiny video, mask decoder (`mask_decoder.onnx` renamed), Apache-2.0 | `0461896de3db00936fe1643506f129d71cb6d5d2ae15754811756b7ea1b070c6` |
| `sam-attention.onnx` | SAM 2.1 Hiera Tiny video, memory attention (`memory_attention.onnx` renamed), Apache-2.0 | `791e648ce8f5ef91ad00ba06e83066ff261ae5a645f0b042b4f46a89fd054baf` |
| `sam-memory.onnx` | SAM 2.1 Hiera Tiny video, memory encoder (`memory_encoder.onnx` renamed), Apache-2.0 | `580d246c109de88838f600ba7c1c0d03d1fe267f7641b06f8c88c5f0dc5834cd` |
| `sam-pointer.onnx` | SAM 2.1 Hiera Tiny video, positions of the object pointers (`pointer_tpos.onnx` renamed), Apache-2.0 | `7e71df1d75dba09bc18dd4ae745c2a2cceebdd14d84eadea2fe65d0205f101fc` |
| `sam-constants.json` | SAM 2.1 Hiera Tiny video, constants of the model (`constants.json` renamed), Apache-2.0 | `172edc70e892aab0aef6caedf97b8e4091fbf6c5d26dac5fd9ea69d093d927d3` |
| `palm.onnx` | MediaPipe palm detection (`palm_detection_mediapipe_2023feb.onnx` renamed), Apache-2.0 | `78ff51c38496b7fc8b8ebdb6cc8c1abb02fa6c38427c6848254cdaba57fcce7c` |
| `hand.onnx` | MediaPipe hand landmarks (`handpose_estimation_mediapipe_2023feb.onnx` renamed), Apache-2.0 | `db0898ae717b76b075d9bf563af315b29562e11f8df5027a1ef07b02bef6d81c` |
| `face-find.onnx` | MediaPipe face detector (`face_detector.onnx` renamed), Apache-2.0 | `c0a93c2f5bbe0fafeb24c0ae3443f9f941f0e3e9019e0ac69453a2e638cb3242` |
| `face.onnx` | MediaPipe face landmarks (`face_landmarks_detector.onnx` renamed), Apache-2.0 | `3cdfb2d9d9b3cfea1420e399e4a580b020083f91440ca68d3682bd0f2626a2e3` |
| `person.onnx` | MediaPipe person detection (`person_detection_mediapipe_2023mar.onnx` renamed), Apache-2.0 | `47fd5599d6fa17608f03e0eb0ae230baa6e597d7e8a2c8199fe00abea55a701f` |
| `body.onnx` | MediaPipe pose landmarks (`pose_estimation_mediapipe_2023mar.onnx` renamed), Apache-2.0 | `9d89c599319a18fb7d2e28451a883476164543182bafca5f09eb2cf767ed2f3f` |
| `dfine.onnx` | D-FINE M COCO (`model.onnx` renamed), Apache-2.0 | `70aaa837978a06ba44ad17398c7079ae5a1a7b1a9032b5d7053981e1ada02d6b` |
| `onnxruntime_binding.node` | ONNX Runtime 1.31.1 Node binding, win32 x64, MIT | `8d9f996ff7dcc60c4899aa87aa7abe07d806f9c314882f44a001d0fd8a23d16f` |
| `onnxruntime.dll` | ONNX Runtime 1.31.1, MIT | `beb6e1edba0e74c132453fe4df113da2ea2b99ef8ea7dfc25696a872efd11c45` |

Sources:

- D-FINE M COCO: https://huggingface.co/onnx-community/dfine_m_coco-ONNX at revision `489756db2825cb068a588fe930af239a656d1fe1`
- SAM 2.1 Hiera Tiny, video model with memory: https://huggingface.co/square-zero-labs/sam2.1-tiny-video-onnx at revision `3b2984dd865f6e9d2cc6aed0be6a5a5c2eb352ce`
- MediaPipe palm detection: https://huggingface.co/opencv/palm_detection_mediapipe at revision `233e619dcea1759bf6de707b9b904fe30881ea55`
- MediaPipe hand landmarks: https://huggingface.co/opencv/handpose_estimation_mediapipe at revision `4b2a0b446e5cf2f11fb6b2c7251091c035d2c1f7`
- MediaPipe person detection: https://huggingface.co/opencv/person_detection_mediapipe at revision `531b6da87204aa40aa5cc680b4d032dd09b5055e`
- MediaPipe pose landmarks: https://huggingface.co/opencv/pose_estimation_mediapipe at revision `8cd55743af63a8578effaf144a68cb58f6450fe9`
- MediaPipe face detector and face landmarks: https://huggingface.co/t9749/mediapipe-face-landmarker-onnx at revision `5c3cc92b90fee044d05504404ed52983b3fd8eab`
- ONNX Runtime: npm package `onnxruntime-node` 1.31.1

Not built into the installer: `depth.onnx`, Video Depth Anything Small (Apache-2.0, Copyright 2025 Bytedance Ltd. and/or its affiliates, https://github.com/DepthAnything/Video-Depth-Anything), 116,528,885 bytes, SHA-256 `eb5926ad36741e911c43cb010cc2f74604aa524744feeaf57979c178ede4bb99`. The app downloads it only when the user asks, from https://huggingface.co/looplj/video-depth-anything-small-onnx at revision `ff810849333df46d37ea18a885fc11689661fe96`, into `%LOCALAPPDATA%\MOV3D`, and checks size and hash. NOTICE of that conversion (Reveric): dynamic spatial ONNX export with unchanged FP32 checkpoint weights; export-only adaptations preserve positional interpolation, replace specialized video reshapes, and express temporal attention with standard MatMul/Softmax operators.

Not built into the installer either: `normal.onnx`, Metric3D v2 ViT-Small (BSD-2-Clause, Copyright (c) 2024, Wei Yin and Mu Hu, https://github.com/YvanYin/Metric3D), in the ONNX conversion of onnx-community (marked CC0-1.0; `onnx/model_fp16.onnx` renamed), 75,778,144 bytes, SHA-256 `4afcc0893dbb3c0c63e270f8bb24bfa63ccf2dc68ab9c0c3601fdae4f0aafd9b`. The app downloads it only when the user asks, from https://huggingface.co/onnx-community/metric3d-vit-small at revision `ee63b95d92d2f629b3e019e88f57eea7c1e97d4b`, into `%LOCALAPPDATA%\MOV3D`, and checks size and hash. It is used together with `depth.onnx`.

Licence texts: `windows/AI-MODELS-LICENSE.txt` and `windows/ONNXRuntime-LICENSE.txt`.

## Code included in this repository

| Source | Where | Licence |
| --- | --- | --- |
| [GeoCalib](https://github.com/cvg/GeoCalib), inference only, with parts adapted by its authors from SegNeXt and Perspective Fields. Changed: kornia and `torch.jit.script` removed | `src/mov_to_3d_engine/geocalib/` | Apache-2.0, copy in the folder |
| [mlx-vlm](https://github.com/Blaizzy/mlx-vlm) 0.8.6, SAM 3D Body part. Changed: input geometry corrected | `src/mov_to_3d_engine/body_mlx/` | MIT, copy in the folder |
| [LichtFeld Studio](https://github.com/MrNeRF/LichtFeld-Studio), `pop_scores.cu` at commit `8912b3daf90b8b715b053419d6703aca69fd7450`. Adapted for Metal and CUDA, including an extra term against holes | `weigh` in `src/mov_to_3d_engine/areas_raster.py` (Metal) and `src/mov_to_3d_engine/areas_cuda.py` (CUDA) | GPL-3.0-or-later |

The equations of [KissGsVanilla](https://github.com/OpsiClear/KissGsVanilla) (Apache-2.0, commit `5d5212a33a45a6668beb822f17b4b2d88e0f5f8a`) were consulted for the same function.

## Main libraries

Installed from the lock files, not included here: [OpenCV](https://github.com/opencv/opencv-python) (Python package MIT, library Apache-2.0), [NumPy](https://numpy.org) and [SciPy](https://scipy.org) (BSD-3-Clause), [PyTorch](https://pytorch.org) (BSD-3-Clause), [MLX](https://github.com/ml-explore/mlx) (MIT), [mlx-cv](https://github.com/appautomaton/mlx-cv) (MIT), [PyObjC](https://github.com/ronaldoussoren/pyobjc) (MIT) and the [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk) (MIT).

## Ideas, no code copied

[God's Eye View](https://github.com/bilawalsidhu/gods-eye-view), [MoVieS](https://github.com/chenguolin/MoVieS), [Shape of Motion](https://github.com/vye16/shape-of-motion), [MoSca](https://github.com/JiahuiLei/MoSca), [msplat](https://github.com/rayanht/msplat) and [TAPIP3D](https://github.com/zbw001/TAPIP3D).

## Rule for adding code

1. Only licences compatible with GPL-3.0 (MIT, BSD, Apache-2.0 and GPL-3.0 are fine). Never "non-commercial" or missing licences.
2. Keep the original copyright notice and licence beside the code.
3. Record the source file, commit and destination in this page.
