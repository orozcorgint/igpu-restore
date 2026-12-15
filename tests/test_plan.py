from pathlib import Path

import pytest

from igpu_restore.pipeline import RestoreOptions, resolve_settings
from igpu_restore.upscale import parse_adapter, pass_scales, plan_scale


@pytest.mark.parametrize(
    "width,height,expected",
    [(131, 126, 16), (160, 120, 16), (161, 120, 8), (320, 240, 8), (400, 300, 8),
     (401, 300, 4), (1280, 1024, 4), (1024, 1024, 4)],
)
def test_plan_scale_auto_thresholds(width, height, expected):
    assert plan_scale(width, height, "auto") == expected


def test_plan_scale_explicit_and_invalid():
    assert plan_scale(1280, 1024, 8) == 8
    assert plan_scale(1280, 1024, "4") == 4
    with pytest.raises(ValueError):
        plan_scale(100, 100, 5)


def test_pass_scales():
    assert pass_scales(2) == [2]
    assert pass_scales(3) == [3]
    assert pass_scales(4) == [4]
    assert pass_scales(8) == [4, 2]
    assert pass_scales(16) == [4, 4]
    with pytest.raises(ValueError):
        pass_scales(12)


def test_parse_adapter():
    text = "[0 AMD Radeon(TM) Graphics]  queueC=1[2]  queueG=0[1]  queueT=2[1]"
    assert parse_adapter(text) == "AMD Radeon(TM) Graphics"
    assert parse_adapter("no adapter here") is None


def test_resolve_settings_presets_and_overrides():
    auto = resolve_settings(RestoreOptions(out_dir=Path("out")))
    assert auto["scale"] == "auto" and auto["chroma_clean"] == "auto"
    assert auto["face"] is True and auto["face_model"] == "codeformer"
    assert auto["face_weight"] is None and auto["face_strength"] is None

    rescue = resolve_settings(RestoreOptions(out_dir=Path("out"), preset="rescue"))
    assert rescue["face_weight"] == 0.6 and rescue["face_strength"] == 1.0
    assert rescue["chroma_clean"] == "1.6"

    none = resolve_settings(RestoreOptions(out_dir=Path("out"), preset="none"))
    assert none["face"] is False and none["face_model"] == "none"

    override = resolve_settings(
        RestoreOptions(out_dir=Path("out"), preset="rescue", face_weight=1.0, face_enabled=False)
    )
    assert override["face_weight"] == 1.0 and override["face"] is False

    no_face = resolve_settings(RestoreOptions(out_dir=Path("out"), face_model="none"))
    assert no_face["face"] is False


def test_resolve_settings_validation():
    with pytest.raises(ValueError):
        resolve_settings(RestoreOptions(out_dir=Path("out"), preset="nope"))
    with pytest.raises(ValueError):
        resolve_settings(RestoreOptions(out_dir=Path("out"), face_weight=1.5))
    with pytest.raises(ValueError):
        resolve_settings(RestoreOptions(out_dir=Path("out"), face_strength=-0.1))
    with pytest.raises(ValueError):
        resolve_settings(RestoreOptions(out_dir=Path("out"), tile=8))
    with pytest.raises(ValueError):
        resolve_settings(RestoreOptions(out_dir=Path("out"), model="unknown-model"))
