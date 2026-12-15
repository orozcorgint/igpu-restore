"""Before/after and face close-up sheets (all labels in English)."""

from __future__ import annotations

from pathlib import Path

BACKGROUND = (24, 24, 26)
TEXT = (244, 244, 246)
MUTED = (168, 168, 176)
ACCENT = (120, 220, 160)

_FONT_CANDIDATES = {
    "bold": [
        r"C:\Windows\Fonts\segoeuib.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
        "/Library/Fonts/Arial Bold.ttf",
    ],
    "regular": [
        r"C:\Windows\Fonts\segoeui.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans.ttf",
        "/Library/Fonts/Arial.ttf",
    ],
}


def _font(size: int, bold: bool = False):
    from PIL import ImageFont

    for candidate in _FONT_CANDIDATES["bold" if bold else "regular"]:
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def _draw_parts(draw, x: int, baseline_y: int, parts: list[tuple[str, int, bool, tuple]], max_width: int) -> None:
    """Draw ``[(text, size, bold, color), ...]`` left to right, shrinking to fit."""
    sizes = [part[1] for part in parts]

    def total_width(candidate_sizes):
        width = 0
        for (text, _size, bold, _color), size in zip(parts, candidate_sizes):
            width += draw.textlength(text, font=_font(size, bold))
        return width

    while total_width(sizes) > max_width and max(sizes) > 10:
        sizes = [max(10, int(size * 0.93)) for size in sizes]
    cursor = x
    for (text, _size, bold, color), size in zip(parts, sizes):
        font = _font(size, bold)
        draw.text((cursor, baseline_y), text, font=font, fill=color)
        cursor += draw.textlength(text, font=font)


def _face_crop_box(face_box, width: int, height: int):
    x, y, w, h = face_box
    margin_x = 0.38 * w
    margin_y = 0.38 * h
    left = max(0, int(round(x - margin_x)))
    top = max(0, int(round(y - margin_y)))
    right = min(width, int(round(x + w + margin_x)))
    bottom = min(height, int(round(y + h + margin_y)))
    if right - left < 8 or bottom - top < 8:
        return None
    return left, top, right, bottom


def make_comparisons(
    original_pil,
    final_pil,
    out_dir: Path,
    *,
    prefix: str,
    recipe_label: str,
    source_info: str,
    base_pil=None,
    face_box=None,
    face_label: str | None = None,
    upscale_label: str = "upscaled only",
    panel_width: int = 800,
) -> dict[str, str]:
    """Write ``<prefix>_before_after.jpg`` and, when a face box is known, ``<prefix>_face.jpg``."""
    from PIL import Image, ImageDraw

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, str] = {}
    orig_w, orig_h = original_pil.size
    final_w, final_h = final_pil.size

    # --- full-frame before / after ------------------------------------------------
    pw = panel_width
    ph = max(1, int(round(pw * orig_h / orig_w)))
    margin, gap, top, bottom = 16, 12, 56, 16
    canvas = Image.new(
        "RGB", (pw * 2 + gap + margin * 2, top + ph + bottom), BACKGROUND
    )
    left_img = original_pil.resize((pw, ph), Image.LANCZOS)
    right_img = final_pil.resize((pw, ph), Image.LANCZOS)
    canvas.paste(left_img, (margin, top))
    canvas.paste(right_img, (margin + pw + gap, top))
    draw = ImageDraw.Draw(canvas)
    _draw_parts(
        draw, margin, 14,
        [("ORIGINAL", 20, True, TEXT), ("   " + source_info, 14, False, MUTED)],
        pw,
    )
    _draw_parts(
        draw, margin + pw + gap, 15,
        [
            ("RESULT", 20, True, ACCENT),
            ("   " + recipe_label, 15, False, TEXT),
            (f"   |   {final_w} x {final_h} px PNG", 13, False, MUTED),
        ],
        pw,
    )
    before_after_path = out_dir / f"{prefix}_before_after.jpg"
    canvas.save(before_after_path, "JPEG", quality=92, optimize=True)
    written["before_after"] = str(before_after_path)

    # --- face close-up ------------------------------------------------------------
    if face_box is None:
        return written
    crop = _face_crop_box(face_box, orig_w, orig_h)
    if crop is None:
        return written
    x0, y0, x1, y1 = crop
    panel_count = 3 if (face_label and base_pil is not None) else 2
    fpw = 380 if panel_count == 2 else 320
    fph = max(1, int(round(fpw * (y1 - y0) / (x1 - x0))))

    def region_of(pil_image):
        factor = pil_image.size[0] / orig_w
        region = pil_image.crop(
            (
                int(round(x0 * factor)),
                int(round(y0 * factor)),
                int(round(x1 * factor)),
                int(round(y1 * factor)),
            )
        )
        return region.resize((fpw, fph), Image.LANCZOS)

    panels: list[tuple[str, str, object]] = []
    panels.append(
        ("ORIGINAL", "close-up from source (bicubic)",
         original_pil.crop(crop).resize((fpw, fph), Image.BICUBIC))
    )
    if face_label and base_pil is not None:
        panels.append(("UPSCALED ONLY", upscale_label, region_of(base_pil)))
    if face_label:
        panels.append(("RESTORED", face_label, region_of(final_pil)))
    else:
        panels.append(("RESULT", upscale_label, region_of(final_pil)))

    header = 50
    sheet = Image.new(
        "RGB", (len(panels) * fpw + (len(panels) - 1) * 8 + 16, header + fph + 12), BACKGROUND
    )
    sdraw = ImageDraw.Draw(sheet)
    for index, (title, subtitle, tile) in enumerate(panels):
        px = 8 + index * (fpw + 8)
        accent = ACCENT if index == len(panels) - 1 and face_label else TEXT
        _draw_parts(sdraw, px + 2, 5, [(title, 15, True, accent)], fpw - 4)
        _draw_parts(sdraw, px + 2, 25, [(subtitle, 12, False, MUTED)], fpw - 4)
        sheet.paste(tile, (px, header))
    face_path = out_dir / f"{prefix}_face.jpg"
    sheet.save(face_path, "JPEG", quality=93, optimize=True)
    written["face"] = str(face_path)
    return written
