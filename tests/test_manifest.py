import re

from igpu_restore import manifest


def _is_sha256(value: str) -> bool:
    return bool(re.fullmatch(r"[0-9a-f]{64}", value))


def test_all_assets_are_pinned_and_well_formed():
    assets = manifest.all_assets()
    assert len(assets) >= 6
    keys = [asset.key for asset in assets]
    assert len(keys) == len(set(keys)), "asset keys must be unique"
    for asset in assets:
        assert asset.url.startswith("https://"), asset.url
        assert _is_sha256(asset.sha256), asset.key
        assert asset.size > 0, asset.key
        if asset.is_archive:
            assert _is_sha256(asset.member_sha256 or ""), asset.key
            assert (asset.member_size or 0) > 0, asset.key
            assert asset.member and not asset.member.startswith("/")
        assert asset.license, asset.key


def test_urls_point_at_immutable_revisions():
    assets = manifest.all_assets()
    for asset in assets:
        if "githubusercontent.com" in asset.url:
            assert manifest.UPSCAYL_REPO_SHA in asset.url or manifest.OPENCV_ZOO_SHA in asset.url
        if "huggingface.co" in asset.url:
            assert manifest.FACEFUSION_REV in asset.url
        if "upscayl-ncnn/releases/download" in asset.url:
            assert manifest.UPSCAYL_NCNN_TAG in asset.url


def test_engines_for_supported_platforms():
    for platform in ("win32", "linux"):
        engine = manifest.engine_asset(platform)
        assert engine.kind == "engine"
        assert engine.is_archive and engine.executable
        assert engine.path.startswith("bin/")


def test_upscalers_are_param_bin_pairs():
    for name, spec in manifest.UPSCALERS.items():
        extensions = sorted(asset.path.rsplit(".", 1)[-1] for asset in spec["assets"])
        assert extensions == ["bin", "param"], name
    assert manifest.DEFAULT_UPSCALER in manifest.UPSCALERS


def test_face_groups_include_detector_and_model():
    for name in manifest.FACE_MODELS:
        assets = manifest.face_assets(name)
        kinds = {asset.kind for asset in assets}
        assert kinds == {"detector", "face"}


def test_human_size():
    assert manifest.human_size(512) == "512 B"
    assert manifest.human_size(2048) == "2.0 KB"
    assert manifest.human_size(5 * 1024 * 1024) == "5.0 MB"
