"""Colour (chroma) noise estimation and chroma-only smoothing.

Tiny, heavily compressed JPEGs and BMP thumbnails often carry large coloured
speckles that super-resolution models turn into blotches. Smoothing only the
chroma channels (Cr, Cb) keeps luminance detail intact while removing most of
that noise before upscaling.
"""

from __future__ import annotations

from typing import Any

# Calibrated on real photos: clean photos score ~0.9-1.1, a heavily compressed
# 131x126 thumbnail scored ~7.5 (8-bit units, high-pass std of Cr/Cb).
AUTO_THRESHOLD = 2.5
AUTO_SIGMA = 1.6


def _cv2():
    import cv2  # imported lazily so --help and manifest stay fast

    return cv2


def estimate_chroma_noise(bgr: Any) -> float:
    """Return a scale-free score of high-frequency chroma noise (8-bit units)."""
    import numpy as np

    cv2 = _cv2()
    ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    scores = []
    for index in (1, 2):  # Cr, Cb
        channel = ycc[:, :, index]
        residual = channel - cv2.GaussianBlur(channel, (0, 0), 1.5)
        scores.append(float(np.std(residual)))
    return (scores[0] + scores[1]) / 2.0


def clean_chroma(bgr: Any, sigma: float) -> Any:
    """Gaussian-smooth Cr/Cb only, leaving luminance untouched."""
    if sigma <= 0:
        return bgr
    cv2 = _cv2()
    ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycc)
    cr = cv2.GaussianBlur(cr, (0, 0), float(sigma))
    cb = cv2.GaussianBlur(cb, (0, 0), float(sigma))
    return cv2.cvtColor(cv2.merge([y, cr, cb]), cv2.COLOR_YCrCb2BGR)


def resolve_chroma_sigma(setting: Any, noise_score: float) -> float:
    """Turn a CLI setting (``auto``, ``off`` or a number) into a sigma value."""
    if setting is None:
        return 0.0
    if isinstance(setting, (int, float)):
        return float(setting)
    text = str(setting).strip().lower()
    if text in ("auto", ""):
        return AUTO_SIGMA if noise_score >= AUTO_THRESHOLD else 0.0
    if text in ("off", "none", "no", "false"):
        return 0.0
    try:
        return max(0.0, float(text))
    except ValueError as exc:
        raise ValueError(f"Invalid chroma-clean setting: {setting!r}") from exc
