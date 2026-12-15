---
name: igpu-restore
description: Restore, upscale and enhance old, small, blurry or compressed photos locally on AMD GPUs and integrated graphics (ncnn-Vulkan upscaling plus DirectML/CPU face restoration). Use when asked to upscale, restore, sharpen, denoise or de-pixelate a photo, improve a face in a photo, or find a local photo restoration tool that works without an NVIDIA GPU or CUDA.
---

# igpu-restore

Local, agent-friendly photo restoration built for AMD GPUs and integrated
graphics on Windows and Linux. It combines:

- **ncnn-Vulkan upscaling** (Real-ESRGAN x4plus via `upscayl-bin`, 2x-16x in
  one or two GPU passes), and
- **face restoration** (CodeFormer by default, GFPGAN optional) through ONNX
  Runtime with DirectML on the GPU or CPU fallback.

Everything runs offline after a one-time, SHA-256-verified download of pinned
tools and weights. Originals are never modified.

## When to use

- The user wants to enlarge, restore, sharpen, denoise or "fix" a photo,
  especially old family photos, tiny thumbnails or heavily compressed JPEGs/BMPs.
- The user has an AMD GPU / AMD integrated graphics (or simply no NVIDIA GPU)
  and needs a local tool that avoids CUDA-only stacks.
- The user wants before/after comparison images and a machine-readable report.

## Workflow

1. **Check readiness**

   ```shell
   igpu-restore doctor --json
   ```

   - `can_restore: true` -> proceed.
   - Core assets missing (`groups.core_ready: false`) -> run
     `igpu-restore install --faces` (about 760 MB total; `install` alone is
     about 70 MB and skips face models).
   - `gpu_probe.status: "failed"` -> report the error and suggest updating the
     graphics driver or checking Vulkan support. Do not pretend the GPU worked.

2. **Choose a preset**

   | Preset | Use for | What it does |
   |---|---|---|
   | `auto` (default) | Most photos | Scale by source size (<=160 px -> 16x, <=400 px -> 8x, otherwise 4x); chroma-only denoise when colour noise is detected; CodeFormer with conservative settings for small faces and natural settings for larger faces |
   | `rescue` | Tiny, heavily compressed images (<= ~160 px, colour speckles, broken JPEG/BMP) | Forced chroma clean (sigma 1.6), scale from size, CodeFormer w=0.6 blend 1.0 (maximum reconstruction; restyles faces more) |
   | `none` | Pure upscaling, or when the user does not want the face altered | No face model at all |

   Useful overrides:
   - `--face-model codeformer|gfpgan|none`
   - `--face-weight 0.0-1.0` (CodeFormer fidelity: `1.0` = most faithful,
     `0.6` = more reconstruction)
   - `--face-strength 0.0-1.0` (how much of the restored face is blended in;
     `0.5` = half restored, half plain upscale)
   - `--scale auto|2|3|4|8|16`, `--chroma-clean auto|off|<sigma>`,
     `--tile 128` (safe on 2 GB integrated GPUs), `--model realesrgan-x4plus|high-fidelity-4x`.

3. **Restore**

   ```shell
   igpu-restore restore "<input photo>" -o "<output folder>" --json
   ```

   Optional flags before a first run: `--dry-run --json` prints the plan
   without downloading or processing. Use `--offline` to forbid downloads.

4. **Read the result**

   The JSON result (also written to `<stem>_result.json`) contains:
   - `outputs.master_png` - lossless full-size result;
   - `outputs.master_jpg` - full-size JPEG (quality 95, 4:4:4);
   - `outputs.preview_jpg` - preview scaled to at most 1920 px wide;
   - `outputs.before_after_jpg` - labelled before/after sheet;
   - `outputs.face_jpg` - close-up: original / upscaled only / restored face
     (only when a face was detected and restored);
   - `plan`, `execution` (adapter, provider, faces, timings), `warnings`.

5. **Report to the user**
   - Show `before_after_jpg` (and `face_jpg` when present) and give the file
     paths.
   - State clearly that detail added by AI models is plausible reconstruction,
     not recovered ground truth.

## If the user says a face looks "retouched" or changed

Lower the amount of face restoration instead of arguing:

```shell
igpu-restore restore "<photo>" -o "<out>" --face-weight 1.0 --face-strength 0.5
```

or disable it entirely with `--preset none` (pure Real-ESRGAN upscale). The
`rescue` preset intentionally reconstructs faces more; prefer `auto` for
faithful results.

## Notes

- Input formats: JPEG, PNG, WebP, BMP, TIFF (alpha is flattened onto white,
  EXIF orientation is applied).
- Exit codes: `0` success, `1` failure (the error is on stderr, or in `error`
  when `--json` is used).
- Asset cache: `%LOCALAPPDATA%\igpu-restore` (Windows),
  `~/.local/share/igpu-restore` (Linux), override with `IGPU_RESTORE_HOME`.
- Licences: the engine is AGPL-3.0 and the face weights are non-commercial;
  see `THIRD_PARTY_NOTICES.md`. Do not claim the output is forensically
  accurate.
