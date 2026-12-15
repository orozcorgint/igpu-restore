# Examples

All three examples below were produced by the `igpu-restore` CLI itself on the
reference machine (Lenovo 82KU, AMD Ryzen 5 5500U, AMD Radeon integrated
graphics with 2 GB reported memory, Windows 11, Python 3.12). Timings include
upscaling, face restoration, exports and comparison sheets; downloads are not
included.

The source photos are personal photos included with their owner's permission
for demonstration only. Do not reuse them.

**Start with example 02 (Miniature rescue)** if you want to see the project's
potential at a glance: a 131 x 126 pixel thumbnail turned into a clean
2096 x 2016 master.

| # | Example | Input | Output | Preset / recipe | Time |
|---|---|---|---|---|---|
| 01 | [Portrait, standard photo](01-portrait-standard) | 1280 x 1024 JPEG (286 KB) | 5120 x 4096 PNG | `auto`: Real-ESRGAN 4x + CodeFormer w=0.9, blend 0.8 | 174 s |
| 02 | [Miniature rescue](02-miniature-rescue) | 131 x 126 BMP (49 KB) | 2096 x 2016 PNG | `rescue`: chroma clean 1.6 + Real-ESRGAN 16x (two passes) + CodeFormer w=0.6, blend 1.0 | 57 s |
| 03 | [Low-resolution, conservative face](03-lowres-conservative) | 320 x 240 JPEG (16 KB) | 2560 x 1920 PNG | `auto`: Real-ESRGAN 8x + CodeFormer w=1.0, blend 0.5 | 171 s |

## 01 - Portrait, standard photo

A sunlit 2006-era digital photo. The brick wall, jacket, hair, hand and glasses
gain real detail; the face is refined with the natural CodeFormer settings.

```powershell
igpu-restore restore input.jpg -o out
```

![Before and after](01-portrait-standard/before_after.jpg)

![Face close-up](01-portrait-standard/face.jpg)

## 02 - Miniature rescue

A 131 x 126 pixel thumbnail with heavy colour noise. This is the "rescue" case:
chroma cleaning removes the coloured speckles before upscaling, 16x is reached
with two Real-ESRGAN passes and CodeFormer reconstructs the face. This setting
is more generative than the default: use it when a source is too small to
recover any other way.

```powershell
igpu-restore restore input.bmp -o out --preset rescue
```

![Before and after](02-miniature-rescue/before_after.jpg)

![Face close-up](02-miniature-rescue/face.jpg)

## 03 - Low-resolution, conservative face

A soft 320 x 240 photo. With `auto`, the small face gets the conservative
CodeFormer settings (w=1.0, blend 0.5): expression, gaze and skin tone stay
close to the original while eyes, brows and lips become slightly clearer. The
middle panel shows what the upscaler alone does.

![Before and after](03-lowres-conservative/before_after.jpg)

![Face close-up](03-lowres-conservative/face.jpg)
