# igpu-restore

**Agent-first local photo restoration for AMD GPUs and integrated graphics.**

[![CI](https://github.com/orozcorgint/igpu-restore/actions/workflows/ci.yml/badge.svg)](https://github.com/orozcorgint/igpu-restore/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

`igpu-restore` turns small, soft, noisy or heavily compressed photos into clean
4x - 16x masters, entirely on your own machine. It uses two mature runtimes that
work on AMD integrated graphics without CUDA:

- **ncnn-Vulkan** for super-resolution (Real-ESRGAN x4plus), and
- **ONNX Runtime with DirectML** (or CPU fallback) for face restoration
  (CodeFormer, GFPGAN optional).

It ships as a scriptable CLI with JSON output, a [SKILL.md](SKILL.md) for AI
coding agents, and pinned, SHA-256-verified downloads of every tool and weight.

### Showcase: miniature rescue (131 x 126 -> 2096 x 2016)

![Miniature rescue: a 131 x 126 px BMP thumbnail restored to 2096 x 2016 px](examples/02-miniature-rescue/before_after.jpg)

A 131 x 126 pixel BMP thumbnail restored with the `rescue` preset: chroma-only
cleaning, two Real-ESRGAN passes on the GPU (16x) and CodeFormer face
reconstruction, in 57 seconds on an AMD Radeon integrated GPU.

More examples, including a full-size portrait and a conservative
low-resolution case, are in [`examples/`](examples/README.md).

---

## Why this project exists

Local AI photo restoration is effectively NVIDIA-first. Most guides, custom
nodes and one-click scripts assume PyTorch with CUDA; on a Windows laptop with
AMD integrated graphics - a very common machine - they either refuse to start or
crawl on the CPU.

Even open-source tools that *can* use a GPU are often unverified on AMD
integrated graphics. While testing this project on a Radeon iGPU with 2 GB of
reported memory:

- **RePixel 0.3.0** is a great local upscaler, but its GPU engine
  (Burn / cubecl-wgpu) failed on every GPU model with a device-lost error
  (`Failed to map buffer: BufferAsyncError`), and its generative "fine detail"
  model requires at least 8 GB of VRAM. Only its CPU route worked.
- PyTorch/CUDA pipelines such as the usual Real-ESRGAN or GFPGAN scripts do not
  run on this hardware at all.
- Cloud upscalers solve the compatibility problem by uploading private family
  photos to third-party servers.

What does work reliably on this class of hardware is a different pair of
runtimes: **ncnn-Vulkan** (battle-tested on mobile and integrated GPUs) and
**ONNX Runtime DirectML** (DirectX 12 on Windows, CPU everywhere else). With
them, Real-ESRGAN x4plus, CodeFormer and GFPGAN run in seconds to a few minutes.

But raw tools are not enough. A tiny 131 x 126 thumbnail and a 1280 x 1024 camera
photo need different scaling, denoising and - above all - different amounts of
face restoration, or faces come out looking "retouched" and no longer like the
person. And agents driving these tools need deterministic recipes, pinned
downloads and machine-readable output.

`igpu-restore` packages exactly that:

1. **AMD-friendly runtimes** that work without CUDA or ROCm.
2. **Tested automatic recipes** for scale, chroma-only denoising and
   conservative/natural face restoration, based on measurements of the input.
3. **An agent-first interface**: stable CLI, JSON results, `--dry-run`, a
   [SKILL.md](SKILL.md) following the Agent Skills standard, and English
   before/after sheets for reporting.
4. **Reproducibility**: every downloaded file is pinned to an immutable upstream
   revision and verified by SHA-256 before use. Nothing is bundled in this
   repository.

### What this project is not

- It is **not** a new super-resolution or face-restoration model. It wraps
  established open models (Real-ESRGAN, CodeFormer, GFPGAN, YuNet) in runtimes
  that work on AMD GPUs.
- It is **not** forensic software. Details added by the models are plausible
  reconstruction, not recovered ground truth.
- It is **not** a GUI. It is a CLI and an agent skill.

---

## Features

- **4x, 8x and 16x upscaling** on the GPU through ncnn-Vulkan: one pass for 4x,
  two passes for 8x and 16x, with a memory-safe default tile size of 128 px for
  2 GB integrated GPUs.
- **Face restoration** with YuNet detection, FFHQ-512 alignment, CodeFormer
  (default) or GFPGAN, and a feathered blend you can control.
- **Automatic recipe selection**: scale from source size, chroma-only cleaning
  when colour noise is detected, conservative or natural face settings depending
  on the face size, and a `rescue` preset for tiny, heavily compressed images.
- **Complete export set** per photo: lossless PNG master, JPEG quality 95,
  web-sized preview, labelled before/after sheet, three-panel face close-up
  (original / upscaled only / restored) and a `result.json` report.
- **Agent ready**: JSON output, deterministic exit codes, `--dry-run`, a
  `SKILL.md` for Claude Code, Codex, OpenCode, Cursor and other agents.
- **Reproducible assets**: downloads pinned to release tags, commit SHAs and
  Hugging Face revisions, each verified against a SHA-256 digest.
- **Honest documentation**: presets, automatic thresholds, timings and licence
  constraints are documented instead of hidden.

## How it works

```text
 input photo (JPEG, PNG, WebP, BMP, TIFF)
        |
        v
 1. Normalise        EXIF orientation, RGB PNG, alpha flattened onto white
 2. Analyse          chroma-noise score | source size -> scale plan
 3. Upscale (GPU)    ncnn-Vulkan (upscayl-bin) + Real-ESRGAN x4plus
                     4x = 1 pass | 8x = 4x + 2x pass | 16x = 4x + 4x passes
 4. Restore faces    YuNet -> FFHQ-512 -> CodeFormer (DirectML / CPU)
                     weight + blend -> feathered composite (optional)
 5. Export           PNG master, JPEG q95, preview, before/after, face sheet,
                     result.json
```

Every step is described in [`docs/recipes.md`](docs/recipes.md).

## Quick start

Requirements:

- Windows 10/11 x64 or Linux x64, Python 3.10 - 3.12.
- A working Vulkan driver (AMD Adrenalin on Windows, Mesa RADV on Linux). The
  upscaler does not need CUDA, ROCm or PyTorch.
- About 1 GB of disk space for all optional models, plus room for your outputs.

### Windows (PowerShell)

```powershell
git clone https://github.com/orozcorgint/igpu-restore.git
cd igpu-restore
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -e .
.\.venv\Scripts\igpu-restore doctor
.\.venv\Scripts\igpu-restore install --faces
.\.venv\Scripts\igpu-restore restore .\photo.jpg -o .\out
```

### Linux

```bash
git clone https://github.com/orozcorgint/igpu-restore.git
cd igpu-restore
python3 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/igpu-restore doctor
.venv/bin/igpu-restore install --faces
.venv/bin/igpu-restore restore ./photo.jpg -o ./out
```

On Linux, face restoration runs on the CPU through ONNX Runtime (DirectML is
Windows-only); the upscaler still uses Vulkan on the GPU.

`igpu-restore install` downloads and verifies the engine and the default
upscaler (about 70 MB). `--faces` adds the detector and CodeFormer (about
360 MB). `--all` installs every supported model (about 756 MB). Downloads go to
`%LOCALAPPDATA%\igpu-restore` on Windows or `~/.local/share/igpu-restore` on
Linux; set `IGPU_RESTORE_HOME` to use another folder.

## Usage

### Doctor

```shell
igpu-restore doctor            # human-readable report and live GPU probe
igpu-restore doctor --json     # same as JSON for agents
```

The report lists installed packages, ONNX Runtime providers (DirectML or CPU),
assets with their licences, and the Vulkan device found by a tiny 64 x 64
upscaling probe.

### Restore a photo

```shell
# Default automatic recipe
igpu-restore restore photo.jpg -o out

# Tiny, heavily compressed thumbnail: chroma clean + 16x + maximum reconstruction
igpu-restore restore thumbnail.bmp -o out --preset rescue

# Conservative face handling on a low-resolution portrait
igpu-restore restore portrait.jpg -o out --face-weight 1.0 --face-strength 0.5

# Pure upscaling, no face model
igpu-restore restore photo.jpg -o out --preset none

# Machine-readable run for agents and scripts
igpu-restore restore photo.jpg -o out --json

# Show the plan without downloading or processing anything
igpu-restore restore photo.jpg -o out --dry-run --json
```

### Presets

| Preset | Best for | Scale | Chroma clean | Face model |
|---|---|---|---|---|
| `auto` (default) | Most photos | auto (see below) | auto | CodeFormer; conservative for faces < 160 px wide, natural otherwise |
| `rescue` | Tiny, heavily compressed sources (<= ~160 px, colour speckles) | auto | 1.6 | CodeFormer w=0.6, blend 1.0 (more generative) |
| `none` | Pure upscaling or when faces must not change | auto | auto | disabled |

Scale with `auto`: longest side <= 160 px -> 16x, <= 400 px -> 8x, otherwise 4x.
Chroma clean with `auto`: applied (sigma 1.6) when the chroma-noise score is
>= 2.5; normal photos score about 1.0.

### `restore` options

| Option | Description |
|---|---|
| `input` | Input image (JPEG, PNG, WebP, BMP, TIFF). Never modified. |
| `-o, --out DIR` | Output folder (default: `<input folder>/<stem>_restored`). |
| `--preset auto\|rescue\|none` | Recipe preset (default `auto`). |
| `--scale auto\|2\|3\|4\|8\|16` | Output scale factor. |
| `--chroma-clean auto\|off\|SIGMA` | Chroma-only smoothing before upscaling. |
| `--model realesrgan-x4plus\|high-fidelity-4x` | Upscaler model. |
| `--face-model codeformer\|gfpgan\|none` | Face restoration model. |
| `--face-weight 0..1` | CodeFormer fidelity (`1.0` faithful, `0.6` more reconstruction). |
| `--face-strength 0..1` | Blend between the plain upscale and the restored face. |
| `--no-face` | Never run a face model. |
| `--tile N` | Engine tile size (default 128; safe for 2 GB integrated GPUs). |
| `--provider auto\|dml\|cpu` | ONNX Runtime provider for face restoration. |
| `--no-compare`, `--no-preview` | Skip the comparison sheets or the preview JPEG. |
| `--preview-width N`, `--jpeg-quality N` | Preview width (default 1920) and master JPEG quality (default 95). |
| `--offline` | Never download assets. |
| `--dry-run` | Print the plan without running. |
| `--keep-work`, `--debug-faces` | Keep intermediate files / aligned face crops. |
| `--json` | Print the full result manifest as JSON. |

### Outputs

For an input named `photo.jpg`, the output folder contains:

| File | Description |
|---|---|
| `photo_restored.png` | Lossless full-size master |
| `photo_restored.jpg` | Same master as JPEG quality 95, 4:4:4 |
| `photo_preview.jpg` | Preview scaled to at most 1920 px wide |
| `photo_before_after.jpg` | Labelled before/after sheet |
| `photo_face.jpg` | Face close-up: original / upscaled only / restored (if a face was restored) |
| `photo_result.json` | Full machine-readable report |

Example `result.json` excerpt:

```json
{
  "schema_version": 1,
  "input": { "name": "Photo.JPG", "width": 320, "height": 240, "format": "JPEG", "bytes": 16726 },
  "plan": {
    "preset": "auto", "model": "realesrgan-x4plus", "scale": 8, "passes": [4, 2],
    "output_width": 2560, "output_height": 1920,
    "chroma_noise": 0.96, "chroma_clean_sigma": 0.0,
    "face_model": "codeformer", "face_weight": 1.0, "face_strength": 0.5,
    "face_params_source": "auto-conservative", "tile": 128
  },
  "execution": {
    "status": "completed", "adapter": "AMD Radeon(TM) Graphics",
    "face_provider": "DmlExecutionProvider",
    "faces_detected": 1, "faces_restored": 1,
    "timings_s": { "upscale": 160.0, "face": 2.4, "total": 170.8 }
  },
  "outputs": { "master_png": "...", "master_jpg": "...", "preview_jpg": "...",
               "before_after_jpg": "...", "face_jpg": "...", "result_json": "..." },
  "warnings": [],
  "notes": ["Detail reconstructed by AI models is plausible, not recovered ground truth."]
}
```

## For AI agents

The repository ships a [SKILL.md](SKILL.md) that follows the
[Agent Skills](https://agentskills.io/specification) standard and works with
Claude Code, Codex, OpenCode, Cursor and other agents that read `SKILL.md`.

Install the skill by copying this folder into your agent's skills directory, for
example:

```bash
git clone https://github.com/orozcorgint/igpu-restore.git ~/.claude/skills/igpu-restore
# or ~/.agents/skills/igpu-restore, ~/.config/opencode/skills/igpu-restore, ...
```

Then ask the agent to restore a photo. Typical tool calls the skill teaches:

```shell
igpu-restore doctor --json
igpu-restore restore "old-photo.jpg" -o "restored" --json
```

The JSON output gives the agent the exact paths of every generated file, the
adapter and provider used, timings and warnings, so it can report accurately and
choose conservative settings (`--face-weight 1.0 --face-strength 0.5` or
`--preset none`) when a face should not be restyled.

## Verified hardware and performance

Reference machine: Lenovo 82KU, AMD Ryzen 5 5500U (6 cores / 12 threads),
AMD Radeon integrated graphics (2 GB reported), 18 GB RAM, Windows 11,
Python 3.12, `onnxruntime-directml` 1.24.

| Workload | Result | Time |
|---|---|---|
| GPU probe in `doctor` | 64 x 64 -> 256 x 256 | 5 - 7 s |
| Standard portrait (1280 x 1024) | 5120 x 4096, Real-ESRGAN 4x | ~154 s |
| Low-resolution photo (320 x 240) | 2560 x 1920, Real-ESRGAN 8x (two passes) | ~160 s |
| Miniature (131 x 126) | 2096 x 2016, Real-ESRGAN 16x (two passes) | ~40 s |
| Face restoration, CodeFormer on DirectML | 1 face | 1.5 - 2.5 s |
| Face restoration, CodeFormer on CPU | 1 face | 3 - 4 s |

Larger discrete Radeon cards should be considerably faster; `--tile 256` or
higher can be used there. Timings vary with driver version and thermals.

## Limitations and responsible use

- **AI reconstruction, not truth.** Super-resolution and face models invent
  plausible detail. With CodeFormer at low fidelity (`--face-weight 0.6`) a face
  can look brighter, show teeth, or otherwise change. `auto` keeps settings
  conservative for small faces; `--preset none` leaves faces untouched by any
  face model.
- **Not for forensic, legal or evidentiary use.** Do not present restored
  details as recovered facts.
- **Licences.** The pinned engine (`upscayl-bin`) is AGPL-3.0 and the face
  restoration weights (CodeFormer S-Lab 1.0, GFPGAN/FFHQ) are non-commercial;
  see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Use `--no-face` or
  `--preset none` to avoid the face models.
- **Input handling.** Alpha channels are flattened onto white; only the first
  page of multi-page files is read.
- **Platforms.** Windows and Linux x64. macOS is not supported by the current
  manifest.
- **Models.** Only Real-ESRGAN x4plus (default) and High Fidelity 4x are exposed
  as upscalers, and CodeFormer / GFPGAN as face models. The selection reflects
  what was validated on integrated AMD hardware; extra models can be added to
  the manifest with pinned hashes.

## Third-party assets and licences

Nothing third-party is bundled. `igpu-restore install` (or the first
`restore`) fetches each file from its publisher at a pinned revision and checks
its SHA-256 digest. Summary:

| Asset | Licence | Source |
|---|---|---|
| `upscayl-bin` engine | AGPL-3.0 | `upscayl/upscayl-ncnn` release `20251207-174704` |
| Real-ESRGAN x4plus weights | BSD-3-Clause | `xinntao/Real-ESRGAN`, mirrored by `upscayl/upscayl` |
| High Fidelity 4x weights | Upscayl community model | `upscayl/upscayl` |
| CodeFormer ONNX | S-Lab 1.0 (non-commercial) | `facefusion/models-3.0.0` export of sczhou's CodeFormer |
| GFPGAN 1.4 ONNX | Apache-2.0 code; weights without explicit terms (FFHQ) | `facefusion/models-3.0.0` export of TencentARC's GFPGAN |
| YuNet detector | MIT | `opencv/opencv_zoo` |

Full details, revisions and practical notes are in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The project's own code and
documentation are MIT licensed ([LICENSE](LICENSE)).

## Development

```bash
python -m pip install -e ".[dev]"
python -m pytest
```

The test suite (30 tests) runs without a GPU or network and covers the asset
manifest, planning rules, chroma cleaning, comparison sheets, CLI JSON output
and dry-run behaviour. CI runs it on Windows and Ubuntu with Python 3.10 and
3.12.

```text
src/igpu_restore/
  cli.py        command line interface (doctor, install, manifest, restore)
  pipeline.py   planning, orchestration, exports and result manifest
  manifest.py   pinned assets: URLs, SHA-256 digests, licences
  assets.py     download, verification and local asset store
  upscale.py    ncnn-Vulkan engine wrapper and multi-pass plans
  face.py       YuNet detection + CodeFormer/GFPGAN restoration + blending
  chroma.py     chroma-noise score and chroma-only smoothing
  compare.py    before/after and face close-up sheets
  doctor.py     environment and GPU probe
tests/          pytest suite (no GPU required)
examples/       three worked examples with inputs and outputs
docs/recipes.md automatic rules, timings and troubleshooting
SKILL.md        agent skill for Claude Code, Codex, OpenCode, Cursor, ...
```

## Credits

- [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) by Xintao Wang et al.
- [CodeFormer](https://github.com/sczhou/CodeFormer) by Shangchen Zhou et al.
- [GFPGAN](https://github.com/TencentARC/GFPGAN) by TencentARC.
- [Upscayl](https://github.com/upscayl/upscayl) and
  [upscayl-ncnn](https://github.com/upscayl/upscayl-ncnn), built on
  [ncnn](https://github.com/Tencent/ncnn).
- [FaceFusion](https://github.com/facefusion/facefusion) for the ONNX exports
  and FFHQ-512 alignment template.
- [OpenCV Zoo](https://github.com/opencv/opencv_zoo) for YuNet.
- [RePixel](https://github.com/juansebsol/re-pixel), whose documentation of its
  Windows hardware support helped map what does and does not run on AMD
  integrated graphics.

## License

[MIT](LICENSE) (c) 2026 orozcorgint. Third-party tools and weights remain under
their own licences; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
