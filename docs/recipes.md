# Recipes and automatic decisions

`igpu-restore` does not apply one fixed filter to every photo. Small, compressed
thumbnails and full-size camera photos need different handling, and faces need
careful blending so they do not look "retouched". These are the rules behind the
`auto` and `rescue` presets, all validated on real photos.

## 1. Scale factor (`--scale auto`)

| Longest side of the source | Output scale | Engine passes |
|---|---|---|
| <= 160 px | 16x | 4x, then 4x |
| 161 - 400 px | 8x | 4x, then a 4x-model pass rendered at 2x |
| > 400 px | 4x | one 4x pass |

Explicit values: `--scale 2|3|4|8|16`.

## 2. Chroma-only cleaning (`--chroma-clean auto`)

Colour speckles in tiny JPEG/BMP files become large blotches after
super-resolution. The tool measures high-frequency chroma energy in the YCrCb
colour space (average standard deviation of the high-pass Cr and Cb channels):

- normal photos score about 0.9 - 1.1;
- a heavily compressed 131 x 126 thumbnail scored 7.5.

With `auto`, sources scoring >= 2.5 get a Gaussian smoothing of sigma 1.6 applied
to Cr/Cb only; luminance is left untouched. Override with `--chroma-clean off`
or a number such as `--chroma-clean 1.2`.

## 3. Face restoration

Detection uses YuNet. Each face is aligned to the FFHQ-512 template; CodeFormer
(or GFPGAN) restores the aligned 512 x 512 crop; the result is blended back
with a feathered mask.

Two parameters matter:

- **fidelity weight** (`--face-weight`): CodeFormer's `w`. `1.0` stays closest
  to the low-quality input; `0.5 - 0.6` reconstructs more (brighter eyes, clearer
  teeth) and restyles more.
- **blend strength** (`--face-strength`): `1.0` replaces the face inside the
  mask with the restored crop; `0.5` mixes it 50/50 with the plain upscale.

Automatic choices with `auto` (based on the primary face width in the source):

| Face width in the source | Weight | Blend | Label in the result |
|---|---|---|---|
| < 160 px | 1.0 | 0.5 | `auto-conservative` |
| >= 160 px | 0.9 | 0.8 | `auto-natural` |

`rescue` uses `w=0.6`, blend `1.0` for maximum reconstruction. `none`, or
`--no-face`, skips face models completely.

Rule of thumb: if a face looks retouched or "like someone else", raise the
weight and lower the blend (`--face-weight 1.0 --face-strength 0.5`), or use
`--preset none`.

## 4. Upscaler model

| Model | Character | Notes |
|---|---|---|
| `realesrgan-x4plus` (default) | Clean, sharp, resistant to artefacts | Best all-round choice for degraded photos |
| `high-fidelity-4x` | Keeps more photographic grain | Can amplify colour noise on very compressed inputs |

## 5. Tile size

The default `--tile 128` is deliberately small: it keeps memory use low enough
for integrated GPUs with 2 GB of reported memory. On discrete cards
`--tile 256` or larger is faster.

## 6. Reference timings

Measured on a Lenovo 82KU (AMD Ryzen 5 5500U, AMD Radeon integrated graphics,
2 GB, Windows 11):

| Workload | Result | Time |
|---|---|---|
| GPU probe (64 x 64, 4x) | 256 x 256 | 5 - 7 s |
| 1280 x 1024 -> 5120 x 4096 | Real-ESRGAN 4x (1 pass) | ~154 s |
| 320 x 240 -> 2560 x 1920 | Real-ESRGAN 8x (2 passes) | ~160 s |
| 131 x 126 -> 2096 x 2016 | Real-ESRGAN 16x (2 passes) | ~40 s |
| Face restoration (CodeFormer, DirectML) | 1 face | 1.5 - 2.5 s |
| Face restoration (CodeFormer, CPU fallback) | 1 face | 3 - 4 s |

## 7. Troubleshooting

- **`doctor` says the GPU probe failed.** Update the graphics driver (AMD
  Adrenalin on Windows, Mesa RADV on Linux) and confirm Vulkan compute works.
  The engine is ncnn-Vulkan; there is no CUDA dependency.
- **DirectML is unavailable.** Face restoration falls back to the CPU
  automatically (slower, same result). No action needed.
- **Out of memory.** Keep `--tile 128` or lower it to `96`/`64`.
- **A face looks over-processed.** Use `--preset none`, `--no-face`, or the
  conservative settings above.
- **No internet access.** Run `igpu-restore install --all` once while online,
  then pass `--offline` to `restore`.
