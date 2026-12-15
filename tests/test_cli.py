import json
import os
import subprocess
import sys
from pathlib import Path

from PIL import Image

from igpu_restore import __version__
from igpu_restore.pipeline import RestoreOptions, restore


def _run_cli(args, home: Path, extra_env=None):
    env = os.environ.copy()
    env["IGPU_RESTORE_HOME"] = str(home)
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [sys.executable, "-m", "igpu_restore", *args],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )


def test_version_flag(tmp_path):
    completed = _run_cli(["--version"], tmp_path)
    assert completed.returncode == 0
    assert __version__ in completed.stdout


def test_manifest_json(tmp_path):
    completed = _run_cli(["manifest", "--json"], tmp_path)
    assert completed.returncode == 0
    payload = json.loads(completed.stdout)
    assert payload["tool"]["name"] == "igpu-restore"
    keys = {asset["key"] for asset in payload["assets"]}
    assert "engine:ncnn-vulkan" in keys
    assert "face:codeformer" in keys
    assert all(len(asset["sha256"]) == 64 for asset in payload["assets"])


def test_restore_dry_run_json(tmp_path):
    image_path = tmp_path / "tiny.png"
    Image.new("RGB", (131, 126), (120, 90, 60)).save(image_path)
    home = tmp_path / "empty-home"
    out = tmp_path / "out"
    completed = _run_cli(["restore", str(image_path), "-o", str(out), "--dry-run", "--json"], home)
    assert completed.returncode == 0, completed.stderr
    payload = json.loads(completed.stdout)
    assert payload["execution"]["status"] == "dry-run"
    assert payload["plan"]["scale"] == 16
    assert payload["plan"]["passes"] == [4, 4]
    assert payload["plan"]["output_width"] == 131 * 16
    assert payload["outputs"] == {}
    assert not home.exists(), "a dry run must not download or install anything"


def test_restore_dry_run_offline_with_preset(tmp_path):
    image_path = tmp_path / "photo.jpg"
    Image.new("RGB", (1280, 1024), (100, 120, 140)).save(image_path, "JPEG")
    result = restore(
        image_path,
        RestoreOptions(out_dir=tmp_path / "out", preset="none", dry_run=True, offline=True),
        log=lambda _message: None,
    )
    assert result["plan"]["scale"] == 4
    assert result["plan"]["face_enabled"] is False
    assert result["execution"]["status"] == "dry-run"


def test_doctor_json_reports_missing_assets(tmp_path):
    completed = _run_cli(["doctor", "--json", "--no-probe"], tmp_path / "empty-home")
    assert completed.returncode == 0
    report = json.loads(completed.stdout)
    assert report["groups"]["core_ready"] is False
    assert report["can_restore"] is False
    assert report["hints"]
