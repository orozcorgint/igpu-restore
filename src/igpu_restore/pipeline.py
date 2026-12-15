"""End-to-end restoration pipeline: plan, upscale on the GPU, restore faces, export."""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

from . import __version__
from . import assets as asset_store
from . import manifest
from .chroma import clean_chroma, estimate_chroma_noise, resolve_chroma_sigma
from .compare import make_comparisons
from .face import detect_faces, restore_faces
from .upscale import pass_scales, plan_scale, run_passes

SCHEMA_VERSION = 1

# Recipe presets. Individual flags override any value a preset would pick.
PRESETS: dict[str, dict] = {
    "auto": {
        "help": "Balanced defaults: scale by source size, clean chroma only when it is noisy, conservative face restoration.",
        "scale": "auto",
        "chroma_clean": "auto",
        "face": True,
        "face_model": "codeformer",
        "face_weight": None,
        "face_strength": None,
    },
    "rescue": {
        "help": "Maximum reconstruction for tiny, heavily compressed sources (restyles faces more; use with care).",
        "scale": "auto",
        "chroma_clean": "1.6",
        "face": True,
        "face_model": "codeformer",
        "face_weight": 0.6,
        "face_strength": 1.0,
    },
    "none": {
        "help": "Pure upscaling: no face model touches the image.",
        "scale": "auto",
        "chroma_clean": "auto",
        "face": False,
        "face_model": "none",
        "face_weight": None,
        "face_strength": None,
    },
}

# Auto face settings: small faces get a faithful blend, larger faces a natural one.
SMALL_FACE_WIDTH = 160
AUTO_FACE_CONSERVATIVE = (1.0, 0.5)
AUTO_FACE_NATURAL = (0.9, 0.8)

MODEL_SHORT = {
    "realesrgan-x4plus": "Real-ESRGAN",
    "high-fidelity-4x": "High Fidelity",
}
FACE_SHORT = {
    "codeformer": "CodeFormer",
    "gfpgan": "GFPGAN",
}


@dataclass
class RestoreOptions:
    out_dir: Path
    preset: str = "auto"
    scale: str | int | None = None
    chroma_clean: str | float | None = None
    model: str = manifest.DEFAULT_UPSCALER
    face_model: str | None = None
    face_weight: float | None = None
    face_strength: float | None = None
    face_enabled: bool | None = None
    tile: int = 128
    provider: str = "auto"
    compare: bool = True
    preview: bool = True
    preview_width: int = 1920
    jpeg_quality: int = 95
    offline: bool = False
    dry_run: bool = False
    keep_work: bool = False
    debug_faces: bool = False


def resolve_settings(options: RestoreOptions) -> dict:
    """Merge preset defaults with explicit options and validate them."""
    if options.preset not in PRESETS:
        raise ValueError(f"Unknown preset: {options.preset}")
    preset = PRESETS[options.preset]
    if options.model not in manifest.UPSCALERS:
        raise ValueError(
            f"Unknown upscaler model: {options.model}. Choose one of: {', '.join(manifest.UPSCALERS)}"
        )
    settings = {
        "scale": preset["scale"] if options.scale is None else options.scale,
        "chroma_clean": preset["chroma_clean"] if options.chroma_clean is None else options.chroma_clean,
        "face": preset["face"] if options.face_enabled is None else bool(options.face_enabled),
        "face_model": preset["face_model"] if options.face_model is None else options.face_model,
        "face_weight": preset["face_weight"] if options.face_weight is None else options.face_weight,
        "face_strength": preset["face_strength"] if options.face_strength is None else options.face_strength,
    }
    if settings["face_model"] == "none":
        settings["face"] = False
    if not settings["face"]:
        settings["face_model"] = "none"
    elif settings["face_model"] not in manifest.FACE_MODELS:
        raise ValueError(
            f"Unknown face model: {settings['face_model']}. Choose one of: {', '.join(manifest.FACE_MODELS)} or none."
        )
    if settings["face_weight"] is not None and not (0.0 <= float(settings["face_weight"]) <= 1.0):
        raise ValueError("face-weight must be between 0 and 1")
    if settings["face_strength"] is not None and not (0.0 <= float(settings["face_strength"]) <= 1.0):
        raise ValueError("face-strength must be between 0 and 1")
    if options.tile < 32:
        raise ValueError("tile must be at least 32 pixels")
    return settings


def _prepare_input(input_path: Path, work_dir: Path) -> tuple[object, dict, list[str]]:
    """Load the source image, normalise it to an RGB PNG and describe it."""
    from PIL import Image, ImageOps

    warnings: list[str] = []
    file_bytes = input_path.stat().st_size
    with Image.open(input_path) as raw:
        source_format = (raw.format or input_path.suffix.lstrip(".")).upper()
        width, height = raw.size
        image = ImageOps.exif_transpose(raw)
        if image.mode in ("RGBA", "LA", "PA"):
            rgba = image.convert("RGBA")
            flattened = Image.new("RGB", rgba.size, (255, 255, 255))
            flattened.paste(rgba, mask=rgba.split()[-1])
            image = flattened
            warnings.append("Transparent areas were flattened onto a white background.")
        else:
            image = image.convert("RGB")
    normalized = work_dir / "input.png"
    image.save(normalized, "PNG")
    info = {
        "path": str(input_path),
        "name": input_path.name,
        "width": width,
        "height": height,
        "format": source_format,
        "bytes": file_bytes,
    }
    return image, info, warnings


def _recipe_label(model: str, scale: int, chroma_sigma: float, face_used: bool, face_model: str,
                  weight: float | None, strength: float | None, face_restored: bool) -> str:
    parts = [f"{MODEL_SHORT.get(model, model)} {scale}x"]
    if chroma_sigma > 0:
        parts.append(f"chroma clean {chroma_sigma:g}")
    if face_used and face_restored and face_model != "none":
        parts.append(
            f"{FACE_SHORT.get(face_model, face_model)} w={weight:g} (blend {strength:g})"
        )
    elif face_used and not face_restored:
        parts.append("no face detected")
    else:
        parts.append("no face model")
    return " + ".join(parts)


def restore(input_path: Path, options: RestoreOptions, log=None) -> dict:
    """Run the full pipeline and return the result manifest that is also written to disk."""
    log = log or (lambda message: print(message, file=sys.stderr))
    input_path = Path(input_path)
    if not input_path.is_file():
        raise FileNotFoundError(f"Input image not found: {input_path}")
    settings = resolve_settings(options)
    out_dir = Path(options.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = input_path.stem
    started = time.perf_counter()
    warnings: list[str] = []

    if options.keep_work:
        work_dir = out_dir / f".{stem}_work"
        work_dir.mkdir(parents=True, exist_ok=True)
        cleanup = None
    else:
        cleanup = tempfile.TemporaryDirectory(prefix="igpu-restore-")
        work_dir = Path(cleanup.name)

    try:
        import cv2

        original_pil, input_info, prep_warnings = _prepare_input(input_path, work_dir)
        warnings.extend(prep_warnings)
        width, height = input_info["width"], input_info["height"]
        source_bgr = cv2.imread(str(work_dir / "input.png"), cv2.IMREAD_COLOR)
        chroma_noise = round(estimate_chroma_noise(source_bgr), 2)
        chroma_sigma = resolve_chroma_sigma(settings["chroma_clean"], chroma_noise)
        scale = plan_scale(width, height, settings["scale"])
        passes = pass_scales(scale)

        result: dict = {
            "schema_version": SCHEMA_VERSION,
            "tool": {"name": "igpu-restore", "version": __version__},
            "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "input": input_info,
            "plan": {
                "preset": options.preset,
                "model": options.model,
                "scale": scale,
                "passes": passes,
                "output_width": width * scale,
                "output_height": height * scale,
                "chroma_noise": chroma_noise,
                "chroma_clean_sigma": chroma_sigma,
                "face_enabled": settings["face"],
                "face_model": settings["face_model"],
                "face_weight": settings["face_weight"],
                "face_strength": settings["face_strength"],
                "tile": options.tile,
                "provider": options.provider,
            },
            "execution": {
                "status": "planned",
                "adapter": None,
                "face_provider": None,
                "faces_detected": 0,
                "faces_restored": 0,
                "timings_s": {},
            },
            "outputs": {},
            "warnings": warnings,
            "notes": [
                "Detail reconstructed by AI models is plausible, not recovered ground truth.",
                "Photos processed locally; nothing is uploaded.",
            ],
        }

        if options.dry_run:
            result["execution"]["status"] = "dry-run"
            result["execution"]["timings_s"]["total"] = round(time.perf_counter() - started, 2)
            log(
                f"Plan: {width}x{height} -> {width * scale}x{height * scale} "
                f"({MODEL_SHORT.get(options.model, options.model)} {scale}x, passes {passes}); "
                f"chroma noise {chroma_noise} -> sigma {chroma_sigma}; "
                f"face: {settings['face_model']}"
                + (" (auto settings)" if settings["face"] and (settings["face_weight"] is None or settings["face_strength"] is None) else "")
            )
            return result

        # --- assets ---------------------------------------------------------------
        home = asset_store.default_home()
        allow_download = not options.offline
        engine = asset_store.ensure(
            manifest.engine_asset(), home, allow_download=allow_download, log=log
        )
        for asset in manifest.UPSCALERS[options.model]["assets"]:
            asset_store.ensure(asset, home, allow_download=allow_download, log=log)
        detector_path = None
        face_model_path = None
        if settings["face"]:
            detector_path = asset_store.ensure(
                manifest.DETECTOR, home, allow_download=allow_download, log=log
            )
            face_model_path = asset_store.ensure(
                manifest.FACE_MODELS[settings["face_model"]]["asset"],
                home,
                allow_download=allow_download,
                log=log,
            )

        # --- optional chroma cleaning --------------------------------------------
        if chroma_sigma > 0:
            log(f"Cleaning chroma noise (sigma {chroma_sigma:g})...")
            cleaned_bgr = clean_chroma(source_bgr, chroma_sigma)
            upscale_source = work_dir / "input_clean.png"
            cv2.imwrite(str(upscale_source), cleaned_bgr)
        else:
            upscale_source = work_dir / "input.png"

        # --- upscaling passes -----------------------------------------------------
        upscaled_path, timings, adapter = run_passes(
            engine,
            upscale_source,
            work_dir,
            home / "models",
            options.model,
            scale,
            tile=options.tile,
            log=log,
        )
        result["execution"]["adapter"] = adapter
        result["execution"]["timings_s"]["upscale"] = round(sum(t["seconds"] for t in timings), 1)
        result["execution"]["upscale_passes"] = timings

        upscaled_pil = Image.open(upscaled_path).convert("RGB")
        final_pil = upscaled_pil
        base_pil_for_sheet = None
        face_box_original = None
        face_label = None
        face_restored = False
        face_used = settings["face"]

        # --- face restoration -----------------------------------------------------
        if settings["face"]:
            weight = settings["face_weight"]
            strength = settings["face_strength"]
            upscaled_bgr = cv2.imread(str(upscaled_path), cv2.IMREAD_COLOR)
            faces = detect_faces(upscaled_bgr, detector_path)
            result["execution"]["faces_detected"] = len(faces)
            if faces:
                box = faces[0]["box"]
                primary_original = (
                    box[0] / scale, box[1] / scale, box[2] / scale, box[3] / scale
                )
                if weight is None or strength is None:
                    conservative = primary_original[2] < SMALL_FACE_WIDTH
                    auto_weight, auto_strength = (
                        AUTO_FACE_CONSERVATIVE if conservative else AUTO_FACE_NATURAL
                    )
                    weight = auto_weight if weight is None else weight
                    strength = auto_strength if strength is None else strength
                    result["plan"]["face_params_source"] = (
                        "auto-conservative" if conservative else "auto-natural"
                    )
                weight = float(weight)
                strength = float(strength)
                result["plan"]["face_weight"] = weight
                result["plan"]["face_strength"] = strength
                log(
                    f"Restoring {len(faces)} face(s) with {FACE_SHORT.get(settings['face_model'])} "
                    f"(fidelity w={weight:g}, blend {strength:g})..."
                )
                restored_bgr, face_info = restore_faces(
                    upscaled_bgr,
                    settings["face_model"],
                    face_model_path,
                    detector_path,
                    provider=options.provider,
                    weight=weight,
                    strength=strength,
                    debug_dir=(work_dir / "face_debug") if options.debug_faces else None,
                )
                warnings.extend(w for w in face_info["warnings"] if w not in warnings)
                result["execution"]["face_provider"] = face_info["provider"]
                result["execution"]["faces_restored"] = face_info["faces_restored"]
                result["execution"]["timings_s"]["face"] = face_info.get("restoration_seconds", 0.0)
                if face_info["faces_restored"] > 0:
                    face_path = work_dir / "final.png"
                    cv2.imwrite(str(face_path), restored_bgr)
                    final_pil = Image.open(face_path).convert("RGB")
                    base_pil_for_sheet = upscaled_pil
                    face_box_original = primary_original
                    face_label = (
                        f"+ {FACE_SHORT.get(settings['face_model'])} w={weight:g} (blend {strength:g})"
                    )
                    face_restored = True

        # --- exports --------------------------------------------------------------
        master_png = out_dir / f"{stem}_restored.png"
        master_jpg = out_dir / f"{stem}_restored.jpg"
        shutil.copyfile(upscaled_path if not face_restored else work_dir / "final.png", master_png)
        final_pil.save(
            master_jpg, "JPEG", quality=options.jpeg_quality, subsampling=0, optimize=True, progressive=True
        )
        outputs = {
            "master_png": str(master_png),
            "master_jpg": str(master_jpg),
        }
        if options.preview:
            preview_pil = final_pil
            if final_pil.size[0] > options.preview_width:
                new_h = max(1, int(round(final_pil.size[1] * options.preview_width / final_pil.size[0])))
                preview_pil = final_pil.resize((options.preview_width, new_h), Image.LANCZOS)
            preview_path = out_dir / f"{stem}_preview.jpg"
            preview_pil.save(preview_path, "JPEG", quality=92, optimize=True, progressive=True)
            outputs["preview_jpg"] = str(preview_path)

        # --- comparison sheets ----------------------------------------------------
        if options.compare:
            source_info = (
                f"{width} x {height} px  ({input_info['format']}, {manifest.human_size(input_info['bytes'])})"
            )
            recipe = _recipe_label(
                options.model, scale, chroma_sigma, face_used, settings["face_model"],
                result["plan"]["face_weight"], result["plan"]["face_strength"],
                face_restored or not face_used,
            )
            if face_used and not face_restored:
                recipe_parts = [f"{MODEL_SHORT.get(options.model, options.model)} {scale}x"]
                if chroma_sigma > 0:
                    recipe_parts.append(f"chroma clean {chroma_sigma:g}")
                recipe_parts.append("no face detected")
                recipe = " + ".join(recipe_parts)
            upscale_label = f"{MODEL_SHORT.get(options.model, options.model)} {scale}x"
            if chroma_sigma > 0:
                upscale_label += f" + chroma clean {chroma_sigma:g}"
            sheets = make_comparisons(
                original_pil,
                final_pil,
                out_dir,
                prefix=stem,
                recipe_label=recipe,
                source_info=source_info,
                base_pil=base_pil_for_sheet if face_restored else None,
                face_box=face_box_original,
                face_label=face_label,
                upscale_label=upscale_label,
            )
            outputs.update(
                {("before_after_jpg" if key == "before_after" else "face_jpg"): value for key, value in sheets.items()}
            )
        result["outputs"] = outputs
        result["execution"]["status"] = "completed"
        result["execution"]["timings_s"]["total"] = round(time.perf_counter() - started, 1)
        result["plan"]["face_weight"] = result["plan"]["face_weight"] if isinstance(result["plan"]["face_weight"], (int, float)) else None

        result_path = out_dir / f"{stem}_result.json"
        result["outputs"]["result_json"] = str(result_path)
        result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        if options.offline:
            pass
        return result
    finally:
        if cleanup is not None:
            cleanup.cleanup()
        elif options.keep_work:
            log(f"Work directory kept at {work_dir}")
