"""Environment, asset and GPU diagnostics (``igpu-restore doctor``)."""

from __future__ import annotations

import importlib.metadata
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import __version__, manifest
from . import assets as asset_store
from .upscale import parse_adapter


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _probe_engine(engine: Path, home: Path, timeout: int = 120) -> dict:
    """Run the pinned ncnn-Vulkan engine on a tiny synthetic image."""
    from PIL import Image

    try:
        with tempfile.TemporaryDirectory(prefix="igpu-restore-probe-") as tmp:
            tmp_dir = Path(tmp)
            probe = Image.new("RGB", (64, 64))
            pixels = probe.load()
            for y in range(64):
                for x in range(64):
                    pixels[x, y] = (x * 4, y * 4, (x + y) * 2)
            probe_path = tmp_dir / "probe.png"
            out_path = tmp_dir / "probe_out.png"
            probe.save(probe_path, "PNG")
            command = [
                str(engine),
                "-i", str(probe_path),
                "-o", str(out_path),
                "-m", str(home / "models"),
                "-n", manifest.DEFAULT_UPSCALER,
                "-z", "4",
                "-s", "4",
                "-t", "32",
                "-j", "1:1:1",
            ]
            started = time.perf_counter()
            completed = subprocess.run(
                command, capture_output=True, text=True, encoding="utf-8",
                errors="replace", timeout=timeout,
            )
            elapsed = round(time.perf_counter() - started, 2)
            combined = (completed.stderr or "") + "\n" + (completed.stdout or "")
            adapter = parse_adapter(combined)
            if completed.returncode == 0 and out_path.is_file() and out_path.stat().st_size > 0:
                return {"status": "ok", "adapter": adapter, "seconds": elapsed, "error": None}
            tail = " | ".join(line.strip() for line in combined.strip().splitlines()[-3:])
            return {
                "status": "failed",
                "adapter": adapter,
                "seconds": elapsed,
                "error": tail or f"exit code {completed.returncode}",
            }
    except subprocess.TimeoutExpired:
        return {"status": "failed", "adapter": None, "seconds": timeout, "error": "probe timed out"}
    except OSError as exc:
        return {"status": "failed", "adapter": None, "seconds": 0.0, "error": str(exc)}


def collect(verify: bool = False, home: Path | None = None, probe: bool = True) -> dict:
    """Inspect the machine, Python environment, assets and GPU readiness."""
    home = home or asset_store.default_home()
    issues: list[str] = []
    hints: list[str] = []

    packages = {
        name: _package_version(name)
        for name in ("pillow", "numpy", "opencv-python-headless", "onnxruntime-directml", "onnxruntime")
    }
    onnx_info: dict = {"available": False, "version": None, "providers": [],
                       "directml": False, "supports_face_restore": False}
    try:
        import onnxruntime as ort

        providers = list(ort.get_available_providers())
        onnx_info = {
            "available": True,
            "version": ort.__version__,
            "providers": providers,
            "directml": "DmlExecutionProvider" in providers,
            "supports_face_restore": "CPUExecutionProvider" in providers or "DmlExecutionProvider" in providers,
        }
    except Exception as exc:  # pragma: no cover - environment dependent
        issues.append(f"ONNX Runtime could not be imported: {exc}")

    asset_rows = []
    installed_map = {}
    for asset in manifest.all_assets():
        installed = asset_store.is_installed(asset, home, verify=verify)
        installed_map[asset.key] = installed
        asset_rows.append(
            {
                "key": asset.key,
                "path": asset.path,
                "kind": asset.kind,
                "installed": installed,
                "download_bytes": asset.size,
                "installed_bytes": asset.target_size,
                "license": asset.license,
            }
        )

    core_ready = all(installed_map[a.key] for a in manifest.engine_assets())
    faces_ready = all(installed_map[a.key] for a in manifest.face_assets(manifest.DEFAULT_FACE_MODEL))

    if probe and core_ready:
        engine = home / manifest.engine_asset().path
        gpu_probe = _probe_engine(engine, home)
    elif core_ready:
        gpu_probe = {"status": "skipped", "adapter": None, "seconds": 0.0, "error": None}
    else:
        gpu_probe = {"status": "not-run", "adapter": None, "seconds": 0.0,
                     "error": "core assets are not installed"}

    if not core_ready:
        hints.append("Install the upscaling engine and default model: igpu-restore install")
    if not faces_ready:
        hints.append("Optional face restoration models (about 680 MB): igpu-restore install --faces")
    if gpu_probe["status"] == "failed":
        issues.append(f"Vulkan engine probe failed: {gpu_probe['error']}")
        hints.append(
            "Update the graphics driver (AMD Adrenalin on Windows, Mesa RADV on Linux) and make sure "
            "Vulkan compute works. ncnn-Vulkan is the only route this project relies on."
        )
    if sys.platform == "win32" and not onnx_info["directml"] and onnx_info["available"]:
        hints.append(
            "DirectML is not available in this ONNX Runtime build; face restoration will run on the CPU."
        )

    return {
        "tool": {"name": "igpu-restore", "version": __version__},
        "system": {
            "platform": sys.platform,
            "release": platform.release(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "packages": packages,
        },
        "asset_home": str(home),
        "assets": asset_rows,
        "groups": {"core_ready": core_ready, "faces_ready": faces_ready},
        "onnxruntime": onnx_info,
        "gpu_probe": gpu_probe,
        "can_restore": bool(core_ready and gpu_probe["status"] == "ok"),
        "issues": issues,
        "hints": hints,
    }


def render(report: dict) -> str:
    """Human-friendly rendering of :func:`collect`."""
    lines: list[str] = []
    tool = report["tool"]
    system = report["system"]
    lines.append(f"{tool['name']} {tool['version']} - environment report")
    lines.append("")
    lines.append(f"Platform      : {system['platform']} {system['release']} ({system['machine']}), Python {system['python']}")
    packages = ", ".join(f"{name} {version or 'missing'}" for name, version in system["packages"].items() if version or name in ("pillow", "numpy"))
    lines.append(f"Packages      : {packages}")
    onnx_info = report["onnxruntime"]
    if onnx_info["available"]:
        providers = ", ".join(onnx_info["providers"]) or "none"
        lines.append(f"ONNX Runtime  : {onnx_info['version']} (providers: {providers})")
        lines.append(f"DirectML      : {'yes' if onnx_info['directml'] else 'no (face restoration will use the CPU)'}")
    else:
        lines.append("ONNX Runtime  : unavailable")
    lines.append(f"Asset home    : {report['asset_home']}")
    lines.append("")
    lines.append("Assets:")
    for asset in report["assets"]:
        mark = "ok     " if asset["installed"] else "missing"
        lines.append(f"  [{mark}] {asset['key']:<34} {manifest.human_size(asset['download_bytes']):>9}  {asset['license']}")
    lines.append("")
    probe = report["gpu_probe"]
    if probe["status"] == "ok":
        lines.append(f"GPU probe     : ok - Vulkan device: {probe['adapter'] or 'detected'} ({probe['seconds']} s)")
    elif probe["status"] == "failed":
        lines.append(f"GPU probe     : FAILED - {probe['error']}")
    elif probe["status"] == "skipped":
        lines.append("GPU probe     : skipped")
    else:
        lines.append("GPU probe     : not run (assets missing)")
    lines.append("")
    if report["can_restore"]:
        lines.append("Status: ready to restore photos.")
        if not report["groups"]["faces_ready"]:
            lines.append("Face restoration models are not installed yet (optional): igpu-restore install --faces")
    elif report["groups"]["core_ready"] and probe["status"] != "ok":
        lines.append("Status: NOT ready - the upscaler assets are installed but the Vulkan probe failed.")
    else:
        lines.append("Status: NOT ready - run 'igpu-restore install' first.")
    for hint in report["hints"]:
        lines.append(f"Hint: {hint}")
    for issue in report["issues"]:
        lines.append(f"Issue: {issue}")
    return "\n".join(lines)
