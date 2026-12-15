"""Command line interface for igpu-restore."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__, manifest
from . import assets as asset_store


def _log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _print_json(payload) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="igpu-restore",
        description=(
            "Agent-first local photo restoration for AMD GPUs and integrated graphics: "
            "ncnn-Vulkan upscaling plus DirectML/CPU face restoration, with verified assets."
        ),
    )
    parser.add_argument("--version", action="version", version=f"igpu-restore {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # doctor -----------------------------------------------------------------------
    doctor_parser = subparsers.add_parser(
        "doctor", help="Check Python packages, assets and whether the Vulkan GPU engine runs."
    )
    doctor_parser.add_argument("--json", action="store_true", help="Print a JSON report.")
    doctor_parser.add_argument("--verify", action="store_true", help="Re-hash installed assets.")
    doctor_parser.add_argument("--no-probe", action="store_true", help="Skip the GPU smoke test.")

    # install ----------------------------------------------------------------------
    install_parser = subparsers.add_parser(
        "install", help="Download and verify the pinned engine, models and face models."
    )
    install_parser.add_argument("--faces", action="store_true",
                                help="Also install the face detector and CodeFormer (about 360 MB).")
    install_parser.add_argument("--all", action="store_true",
                                help="Install every supported model (about 780 MB).")
    install_parser.add_argument("--verify", action="store_true",
                                help="Re-hash existing files instead of trusting their size.")
    install_parser.add_argument("--json", action="store_true", help="Print a JSON summary.")

    # manifest ---------------------------------------------------------------------
    manifest_parser = subparsers.add_parser(
        "manifest", help="List pinned assets: URLs, SHA-256 digests, sizes and licences."
    )
    manifest_parser.add_argument("--json", action="store_true", help="Print JSON.")

    # restore ----------------------------------------------------------------------
    restore_parser = subparsers.add_parser(
        "restore", help="Restore one photo: upscale on the GPU, optionally restore faces, export."
    )
    restore_parser.add_argument("input", help="Input image (JPEG, PNG, WebP, BMP, TIFF).")
    restore_parser.add_argument("-o", "--out", default=None,
                                help="Output folder (default: <input folder>/<stem>_restored).")
    restore_parser.add_argument("--preset", choices=("auto", "rescue", "none"), default="auto",
                                help="Recipe preset (default: auto).")
    restore_parser.add_argument("--scale", default=None,
                                help="Output scale: auto, 2, 3, 4, 8 or 16 (default: from preset).")
    restore_parser.add_argument("--chroma-clean", default=None, metavar="MODE",
                                help="Chroma denoise before upscaling: auto, off or a sigma such as 1.6.")
    restore_parser.add_argument("--model", default=manifest.DEFAULT_UPSCALER,
                                choices=tuple(manifest.UPSCALERS),
                                help="Upscaler model (default: realesrgan-x4plus).")
    restore_parser.add_argument("--face-model", default=None, choices=(*manifest.FACE_MODELS, "none"),
                                help="Face restoration model (default: codeformer, or none).")
    restore_parser.add_argument("--face-weight", type=float, default=None, metavar="0..1",
                                help="CodeFormer fidelity weight: 1.0 most faithful, lower restyles more.")
    restore_parser.add_argument("--face-strength", type=float, default=None, metavar="0..1",
                                help="How much of the restored face is blended in (1.0 replaces it inside the mask).")
    restore_parser.add_argument("--no-face", action="store_true", help="Never run a face model.")
    restore_parser.add_argument("--tile", type=int, default=128,
                                help="Tile size for the GPU engine. 128 is safe on 2 GB integrated GPUs.")
    restore_parser.add_argument("--provider", choices=("auto", "dml", "cpu"), default="auto",
                                help="ONNX Runtime provider for face restoration (default: auto).")
    restore_parser.add_argument("--no-compare", action="store_true", help="Do not write comparison sheets.")
    restore_parser.add_argument("--no-preview", action="store_true", help="Do not write the web-sized preview.")
    restore_parser.add_argument("--preview-width", type=int, default=1920, help="Max width of the preview JPEG.")
    restore_parser.add_argument("--jpeg-quality", type=int, default=95, help="Quality of the full-size JPEG.")
    restore_parser.add_argument("--offline", action="store_true", help="Never download assets.")
    restore_parser.add_argument("--dry-run", action="store_true", help="Print the plan without running.")
    restore_parser.add_argument("--keep-work", action="store_true", help="Keep intermediate files.")
    restore_parser.add_argument("--debug-faces", action="store_true",
                                help="Also save aligned 512x512 face crops in the work folder.")
    restore_parser.add_argument("--json", action="store_true", help="Print the full result as JSON.")
    return parser


def _cmd_doctor(args) -> int:
    from . import doctor

    report = doctor.collect(verify=args.verify, probe=not args.no_probe)
    if args.json:
        _print_json(report)
    else:
        print(doctor.render(report))
    return 0 if report["can_restore"] or not report["groups"]["core_ready"] else 1


def _cmd_install(args) -> int:
    home = asset_store.default_home()
    upscalers = list(manifest.UPSCALERS) if args.all else [manifest.DEFAULT_UPSCALER]
    assets = [manifest.engine_asset()]
    for upscaler in upscalers:
        assets.extend(manifest.UPSCALERS[upscaler]["assets"])
    if args.faces or args.all:
        assets.append(manifest.DETECTOR)
        face_names = list(manifest.FACE_MODELS) if args.all else [manifest.DEFAULT_FACE_MODEL]
        for name in face_names:
            assets.append(manifest.FACE_MODELS[name]["asset"])
    installed = []
    try:
        for asset in assets:
            path = asset_store.ensure(asset, home, allow_download=True, verify_existing=True, log=_log)
            installed.append({"key": asset.key, "path": str(path), "bytes": asset.target_size})
    except asset_store.AssetError as exc:
        if args.json:
            _print_json({"ok": False, "error": str(exc), "installed": installed})
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 1
    total = sum(item["bytes"] for item in installed)
    if args.json:
        _print_json({"ok": True, "asset_home": str(home), "installed": installed,
                     "installed_bytes": total})
    else:
        print(f"Installed {len(installed)} assets ({manifest.human_size(total)}) in {home}")
        print("Next: igpu-restore doctor")
    return 0


def _cmd_manifest(args) -> int:
    rows = []
    for asset in manifest.all_assets():
        rows.append(
            {
                "key": asset.key,
                "path": asset.path,
                "kind": asset.kind,
                "url": asset.url,
                "sha256": asset.sha256,
                "size": asset.size,
                "member": asset.member,
                "member_sha256": asset.member_sha256,
                "member_size": asset.member_size,
                "target_sha256": asset.target_sha256,
                "target_size": asset.target_size,
                "license": asset.license,
            }
        )
    payload = {
        "tool": {"name": "igpu-restore", "version": __version__},
        "revisions": {
            "upscayl-ncnn": manifest.UPSCAYL_NCNN_TAG,
            "upscayl-models": manifest.UPSCAYL_REPO_SHA,
            "facefusion-models": manifest.FACEFUSION_REV,
            "opencv-zoo": manifest.OPENCV_ZOO_SHA,
        },
        "upscalers": {name: {"label": spec["label"], "license": spec["license"]}
                      for name, spec in manifest.UPSCALERS.items()},
        "face_models": {name: {"label": spec["label"], "license": spec["license"]}
                        for name, spec in manifest.FACE_MODELS.items()},
        "assets": rows,
    }
    if args.json:
        _print_json(payload)
    else:
        print(f"{'KEY':<34} {'SIZE':>10}  LICENSE")
        for row in rows:
            print(f"{row['key']:<34} {manifest.human_size(row['size']):>10}  {row['license']}")
    return 0


def _cmd_restore(args) -> int:
    from .pipeline import RestoreOptions, restore

    input_path = Path(args.input).expanduser()
    out_dir = Path(args.out).expanduser() if args.out else input_path.parent / f"{input_path.stem}_restored"
    options = RestoreOptions(
        out_dir=out_dir,
        preset=args.preset,
        scale=args.scale,
        chroma_clean=args.chroma_clean,
        model=args.model,
        face_model=args.face_model,
        face_weight=args.face_weight,
        face_strength=args.face_strength,
        face_enabled=False if args.no_face else None,
        tile=args.tile,
        provider=args.provider,
        compare=not args.no_compare,
        preview=not args.no_preview,
        preview_width=args.preview_width,
        jpeg_quality=args.jpeg_quality,
        offline=args.offline,
        dry_run=args.dry_run,
        keep_work=args.keep_work,
        debug_faces=args.debug_faces,
    )
    try:
        result = restore(input_path, options, log=_log)
    except (ValueError, FileNotFoundError, asset_store.AssetError, RuntimeError) as exc:
        if args.json:
            _print_json({"ok": False, "error": str(exc)})
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        _print_json(result)
    else:
        plan = result["plan"]
        execution = result["execution"]
        print(
            f"{'Planned' if execution['status'] == 'dry-run' else 'Restored'} {result['input']['name']}: "
            f"{plan['output_width']}x{plan['output_height']} ({plan['model']} {plan['scale']}x)"
        )
        if execution["status"] != "dry-run":
            for key, value in result["outputs"].items():
                print(f"  {key}: {value}")
            seconds = execution["timings_s"].get("total")
            if seconds is not None:
                print(f"  total time: {seconds} s")
            for warning in result["warnings"]:
                print(f"  warning: {warning}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "doctor":
        return _cmd_doctor(args)
    if args.command == "install":
        return _cmd_install(args)
    if args.command == "manifest":
        return _cmd_manifest(args)
    if args.command == "restore":
        return _cmd_restore(args)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
