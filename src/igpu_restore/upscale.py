"""ncnn-Vulkan upscaling through the pinned upscayl-bin engine."""

from __future__ import annotations

import re
import subprocess
import time
from pathlib import Path

_ADAPTER_RE = re.compile(r"\[(\d+)\s+([^\]]+)\]\s+queue")


class UpscaleError(RuntimeError):
    """The ncnn-Vulkan engine failed or produced no output."""


def plan_scale(width: int, height: int, requested: str | int = "auto") -> int:
    """Choose the output scale factor.

    ``auto`` follows the recipes validated for this project:
    tiny sources (<= 160 px) get 16x, low-resolution sources (<= 400 px) get
    8x and everything else gets 4x.
    """
    if str(requested).lower() != "auto":
        scale = int(requested)
        if scale not in (2, 3, 4, 8, 16):
            raise ValueError("scale must be auto or one of 2, 3, 4, 8, 16")
        return scale
    longest = max(width, height)
    if longest <= 160:
        return 16
    if longest <= 400:
        return 8
    return 4


def pass_scales(target_scale: int) -> list[int]:
    """Output scale of each engine pass (the engine model itself is always 4x)."""
    if target_scale == 2:
        return [2]
    if target_scale == 3:
        return [3]
    if target_scale == 4:
        return [4]
    if target_scale == 8:
        return [4, 2]
    if target_scale == 16:
        return [4, 4]
    raise ValueError(f"Unsupported target scale: {target_scale}")


def build_command(
    engine: Path,
    input_png: Path,
    output_png: Path,
    models_dir: Path,
    model: str,
    out_scale: int,
    tile: int,
) -> list[str]:
    return [
        str(engine),
        "-i", str(input_png),
        "-o", str(output_png),
        "-m", str(models_dir),
        "-n", model,
        "-z", "4",
        "-s", str(out_scale),
        "-t", str(tile),
        "-j", "1:1:1",
    ]


def parse_adapter(text: str) -> str | None:
    match = _ADAPTER_RE.search(text or "")
    return match.group(2).strip() if match else None


def run_passes(
    engine: Path,
    input_png: Path,
    work_dir: Path,
    models_dir: Path,
    model: str,
    target_scale: int,
    tile: int = 128,
    log=None,
    timeout: int | None = None,
) -> tuple[Path, list[dict], str | None]:
    """Run one or more engine passes and return (final_png, timings, adapter)."""
    log = log or (lambda _msg: None)
    scales = pass_scales(target_scale)
    current = input_png
    timings: list[dict] = []
    adapter: str | None = None
    for index, out_scale in enumerate(scales, start=1):
        output = work_dir / (f"pass{index}.png" if index < len(scales) else "upscaled.png")
        if output.exists():
            output.unlink()
        command = build_command(engine, current, output, models_dir, model, out_scale, tile)
        log(f"Upscaling pass {index}/{len(scales)} ({out_scale}x on the GPU via ncnn-Vulkan)...")
        started = time.perf_counter()
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            raise UpscaleError(f"ncnn-Vulkan timed out after {timeout} s in pass {index}.") from exc
        elapsed = time.perf_counter() - started
        combined = (completed.stderr or "") + "\n" + (completed.stdout or "")
        adapter = parse_adapter(combined) or adapter
        if completed.returncode != 0 or not output.is_file():
            tail = "\n".join(line for line in combined.strip().splitlines()[-6:])
            raise UpscaleError(
                f"ncnn-Vulkan failed in pass {index} (exit code {completed.returncode}).\n{tail}"
            )
        timings.append({"pass": index, "out_scale": out_scale, "seconds": round(elapsed, 1)})
        log(f"  pass {index} finished in {elapsed:.1f} s")
        current = output
    return current, timings, adapter
