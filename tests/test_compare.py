from PIL import Image

from igpu_restore.compare import make_comparisons


def _gradient(width, height, seed=0):
    image = Image.new("RGB", (width, height))
    pixels = image.load()
    for y in range(height):
        for x in range(width):
            pixels[x, y] = ((x * 3 + seed) % 256, (y * 5 + seed) % 256, ((x + y) * 2) % 256)
    return image


def test_make_comparisons_writes_sheets_without_face(tmp_path):
    original = _gradient(120, 90)
    final = _gradient(480, 360, seed=40)
    written = make_comparisons(
        original,
        final,
        tmp_path,
        prefix="sample",
        recipe_label="Real-ESRGAN 4x + no face model",
        source_info="120 x 90 px (PNG, 1.2 KB)",
        panel_width=300,
    )
    assert set(written) == {"before_after"}
    with Image.open(written["before_after"]) as image:
        assert image.format == "JPEG"
        assert image.size[0] > 600 and image.size[1] > 200


def test_make_comparisons_with_face_panels(tmp_path):
    original = _gradient(320, 240)
    base = _gradient(1280, 960, seed=20)
    final = _gradient(1280, 960, seed=60)
    written = make_comparisons(
        original,
        final,
        tmp_path,
        prefix="face",
        recipe_label="Real-ESRGAN 4x + CodeFormer w=0.9 (blend 0.8)",
        source_info="320 x 240 px (JPEG, 16 KB)",
        base_pil=base,
        face_box=(110.0, 40.0, 100.0, 120.0),
        face_label="+ CodeFormer w=0.9 (blend 0.8)",
        upscale_label="Real-ESRGAN 4x",
        panel_width=300,
    )
    assert set(written) == {"before_after", "face"}
    with Image.open(written["face"]) as face_sheet:
        assert face_sheet.format == "JPEG"
        # three panels -> wider than a single two-panel sheet
        assert face_sheet.size[0] > face_sheet.size[1]
        assert face_sheet.size[0] > 900


def test_make_comparisons_without_base_has_two_face_panels(tmp_path):
    original = _gradient(320, 240)
    final = _gradient(1280, 960, seed=60)
    written = make_comparisons(
        original,
        final,
        tmp_path,
        prefix="two",
        recipe_label="Real-ESRGAN 4x + CodeFormer w=1.0 (blend 0.5)",
        source_info="320 x 240 px (JPEG, 16 KB)",
        face_box=(110.0, 40.0, 100.0, 120.0),
        face_label="+ CodeFormer w=1.0 (blend 0.5)",
        panel_width=300,
    )
    assert set(written) == {"before_after", "face"}
    with Image.open(written["face"]) as sheet:
        assert 700 < sheet.size[0] < 900
