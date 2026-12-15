"""Face detection (YuNet) and face restoration (CodeFormer / GFPGAN via ONNX Runtime)."""

from __future__ import annotations

import time
from pathlib import Path

# FFHQ-512 alignment template used by GFPGAN, CodeFormer and FaceFusion.
_TEMPLATE_NORM = (
    (0.37691676, 0.46864664),
    (0.62285697, 0.46912813),
    (0.50123859, 0.61331904),
    (0.39308822, 0.72541100),
    (0.61150205, 0.72490465),
)


class FaceError(RuntimeError):
    """Face detection or restoration failed."""


def _template():
    import numpy as np

    return np.array(_TEMPLATE_NORM, dtype=np.float32) * 512.0


def detect_faces(bgr, yunet_path: Path, score_threshold: float = 0.5) -> list[dict]:
    """Detect faces with YuNet. Boxes and landmarks are in the input's pixels."""
    import cv2

    height, width = bgr.shape[:2]
    detection_scale = 1280.0 / max(width, height) if max(width, height) > 1280 else 1.0
    if detection_scale != 1.0:
        small = cv2.resize(
            bgr,
            (int(round(width * detection_scale)), int(round(height * detection_scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        small = bgr
    small_h, small_w = small.shape[:2]
    create = getattr(cv2, "FaceDetectorYN_create", None) or cv2.FaceDetectorYN.create
    detector = create(str(yunet_path), "", (small_w, small_h), score_threshold, 0.3, 5000)
    detector.setInputSize((small_w, small_h))
    _, faces = detector.detect(small)
    if faces is None:
        return []
    found: list[dict] = []
    for row in faces:
        row = row.copy()
        row[:14] = row[:14] / detection_scale
        found.append(
            {
                "score": float(row[14]),
                "box": (float(row[0]), float(row[1]), float(row[2]), float(row[3])),
                "landmarks": row[4:14].reshape(5, 2).astype("float32"),
            }
        )
    found.sort(key=lambda face: face["box"][2] * face["box"][3], reverse=True)
    return found


def _select_providers(provider: str, ort) -> tuple[list[str], str | None]:
    available = ort.get_available_providers()
    if provider in ("auto", "dml"):
        if "DmlExecutionProvider" in available:
            return ["DmlExecutionProvider", "CPUExecutionProvider"], None
        warning = None
        if provider == "dml":
            warning = "DirectML is not available in this ONNX Runtime build; using the CPU."
        return ["CPUExecutionProvider"], warning
    if provider == "cpu":
        return ["CPUExecutionProvider"], None
    raise ValueError(f"Unknown provider: {provider}")


def restore_faces(
    bgr,
    model: str,
    model_path: Path,
    yunet_path: Path,
    provider: str = "auto",
    weight: float = 0.6,
    strength: float = 0.85,
    max_faces: int = 3,
    debug_dir: Path | None = None,
) -> tuple[object, dict]:
    """Restore detected faces and blend them back with a feathered mask.

    Returns ``(bgr_out, info)`` where ``info`` reports counts, the provider that
    actually ran, warnings and the primary face box in input coordinates.
    """
    import cv2
    import numpy as np
    import onnxruntime as ort

    height, width = bgr.shape[:2]
    faces = detect_faces(bgr, yunet_path)
    info: dict = {
        "faces_detected": len(faces),
        "faces_restored": 0,
        "provider": None,
        "primary_box": None,
        "warnings": [],
    }
    if not faces:
        info["warnings"].append("No face was detected; facial restoration was skipped.")
        return bgr, info

    providers, provider_warning = _select_providers(provider, ort)
    if provider_warning:
        info["warnings"].append(provider_warning)
    session_options = ort.SessionOptions()
    session_options.log_severity_level = 3
    session = ort.InferenceSession(str(model_path), session_options, providers=providers)
    info["provider"] = session.get_providers()[0]
    template = _template()
    rows = [
        (face["score"], (face["box"][0], face["box"][1], face["box"][2], face["box"][3]), face["landmarks"])
        for face in faces
    ]
    out_img = bgr.astype(np.float32)
    processed: list[tuple[float, float, float, float]] = []

    for index, (score, box, landmarks) in enumerate(rows[:max_faces]):
        if index > 0 and score < 0.55:
            continue
        if index > 0:
            cx1, cy1 = box[0] + box[2] / 2, box[1] + box[3] / 2
            duplicate = False
            for prev in processed:
                cx2, cy2 = prev[0] + prev[2] / 2, prev[1] + prev[3] / 2
                if abs(cx1 - cx2) < min(box[2], prev[2]) * 0.5 and abs(cy1 - cy2) < min(box[3], prev[3]) * 0.5:
                    duplicate = True
                    break
            if duplicate:
                continue
        matrix, _ = cv2.estimateAffinePartial2D(landmarks.astype(np.float32), template, method=cv2.LMEDS)
        if matrix is None:
            continue
        crop = cv2.warpAffine(
            bgr, matrix, (512, 512), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        model_input = np.ascontiguousarray(
            ((rgb - 0.5) / 0.5).transpose(2, 0, 1)[None, ...].astype(np.float32)
        )
        feed = {}
        for model_input_spec in session.get_inputs():
            if model_input_spec.name == "input":
                feed[model_input_spec.name] = model_input
            elif model_input_spec.name == "weight":
                feed[model_input_spec.name] = np.array([weight], dtype=np.float64)
        started = time.perf_counter()
        raw = session.run(None, feed)[0][0].transpose(1, 2, 0)
        elapsed = time.perf_counter() - started
        restored = np.clip((np.clip(raw, -1.0, 1.0) + 1.0) / 2.0, 0.0, 1.0)
        restored_bgr = cv2.cvtColor((restored * 255.0).round().astype(np.uint8), cv2.COLOR_RGB2BGR)
        if debug_dir is not None and index == 0:
            debug_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(debug_dir / "face_aligned_input.png"), crop)
            cv2.imwrite(str(debug_dir / "face_aligned_restored.png"), restored_bgr)

        mask = np.zeros((512, 512), np.float32)
        mask[36:-36, 36:-36] = 1.0
        mask = cv2.GaussianBlur(mask, (0, 0), 14)
        inverse = cv2.invertAffineTransform(matrix)
        warped = cv2.warpAffine(
            restored_bgr, inverse, (width, height), flags=cv2.INTER_LANCZOS4,
            borderMode=cv2.BORDER_REPLICATE,
        )
        warped_mask = cv2.warpAffine(
            mask, inverse, (width, height), flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )
        alpha = np.clip(warped_mask * strength, 0.0, 1.0)[..., None]
        out_img = out_img * (1.0 - alpha) + warped.astype(np.float32) * alpha
        processed.append(box)
        info["faces_restored"] += 1
        if index == 0:
            info["primary_box"] = [float(v) for v in box]
            info["restoration_seconds"] = round(elapsed, 2)

    final = np.clip(out_img + 0.5, 0, 255).astype(np.uint8)
    return final, info
