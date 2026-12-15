# Third-party notices

`igpu-restore` contains only its own source code and documentation, licensed
under the MIT License (see [LICENSE](LICENSE)). It does **not** bundle any
engine binary or model weights.

On first use (or via `igpu-restore install`), the CLI downloads the components
below directly from their publishers into a local cache
(`%LOCALAPPDATA%\igpu-restore` on Windows, `~/.local/share/igpu-restore` on
Linux, or `$IGPU_RESTORE_HOME`) and verifies every byte against the SHA-256
digests pinned in [`src/igpu_restore/manifest.py`](src/igpu_restore/manifest.py).
Those components remain under their own terms:

| Component | Used for | Licence / terms | Publisher and pinned revision |
|---|---|---|---|
| `upscayl-bin` (ncnn-Vulkan CLI) | GPU upscaling engine | AGPL-3.0 (`upscayl/upscayl-ncnn`); ncnn itself is BSD-3-Clause | `upscayl/upscayl-ncnn` release `20251207-174704` |
| Real-ESRGAN x4plus weights (`realesrgan-x4plus.*`) | 4x super-resolution | BSD-3-Clause (Real-ESRGAN by Xintao Wang et al.) | `xinntao/Real-ESRGAN` weights, mirrored by `upscayl/upscayl` as `upscayl-standard-4x` at commit `a00d55fe…` |
| High Fidelity 4x weights (`high-fidelity-4x.*`, optional) | 4x super-resolution with more grain | Distributed by the Upscayl project; see `upscayl/upscayl` for model credits | `upscayl/upscayl` at commit `a00d55fe…` |
| CodeFormer (`codeformer.onnx`) | Face restoration (default) | S-Lab License 1.0 — **non-commercial** (CodeFormer by sczhou) | ONNX export in `facefusion/models-3.0.0` at revision `728b9659…` |
| GFPGAN 1.4 (`gfpgan_1.4.onnx`, optional) | Face restoration | Code Apache-2.0; the published weights carry no explicit licence and were trained on FFHQ (non-commercial research data) | ONNX export in `facefusion/models-3.0.0` at revision `728b9659…` |
| YuNet (`face_detection_yunet_2023mar.onnx`) | Face detection | MIT | `opencv/opencv_zoo` at commit `48b10fa5…` |

Python dependencies installed through `pyproject.toml`:

| Package | Licence |
|---|---|
| Pillow | MIT-CMU |
| NumPy | BSD-3-Clause |
| opencv-python-headless (OpenCV) | Apache-2.0 |
| onnxruntime / onnxruntime-directml (Microsoft) | MIT |

## Practical notes

- **Personal use:** everything above can be used locally for personal photo
  restoration at no cost.
- **Commercial use:** review the AGPL-3.0 terms of `upscayl-bin` and the
  non-commercial S-Lab 1.0 / FFHQ terms of the face restoration weights first.
  `--no-face` avoids the face models entirely.
- **Redistribution:** if you redistribute a package that includes any of these
  downloaded files, you must comply with their licences; this repository's MIT
  licence does not cover them.
- **Attribution:** Real-ESRGAN (Xintao Wang et al.), CodeFormer (Shangchen
  Zhou et al.), GFPGAN (TencentARC), YuNet / OpenCV Zoo, ncnn (Tencent),
  Upscayl and FaceFusion are the work of their respective authors.
