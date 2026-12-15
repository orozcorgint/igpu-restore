import numpy as np
import pytest

from igpu_restore.chroma import (
    AUTO_SIGMA,
    clean_chroma,
    estimate_chroma_noise,
    resolve_chroma_sigma,
)


def _smooth_photo():
    height, width = 160, 200
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    bgr = np.zeros((height, width, 3), np.float32)
    bgr[:, :, 0] = 120 + 60 * np.sin(xx / 25.0)
    bgr[:, :, 1] = 110 + 50 * np.cos(yy / 30.0)
    bgr[:, :, 2] = 140 + 40 * np.sin((xx + yy) / 40.0)
    return np.clip(bgr, 0, 255).astype(np.uint8)


def test_clean_photo_scores_low_and_noisy_photo_scores_high():
    rng = np.random.default_rng(7)
    clean = _smooth_photo()
    clean_score = estimate_chroma_noise(clean)
    noisy = clean.astype(np.int16) + rng.integers(-35, 36, size=clean.shape, dtype=np.int16)
    noisy = np.clip(noisy, 0, 255).astype(np.uint8)
    noisy_score = estimate_chroma_noise(noisy)
    assert clean_score < 1.5
    assert noisy_score > 4.0
    assert noisy_score > clean_score * 4


def test_clean_chroma_reduces_colour_noise_without_touching_luma():
    rng = np.random.default_rng(11)
    clean = _smooth_photo()
    noisy = clean.astype(np.int16) + rng.integers(-40, 41, size=clean.shape, dtype=np.int16)
    noisy = np.clip(noisy, 0, 255).astype(np.uint8)
    before = estimate_chroma_noise(noisy)
    after_img = clean_chroma(noisy, 1.6)
    after = estimate_chroma_noise(after_img)
    assert after < before * 0.6
    # Luminance must stay essentially untouched (only integer round-trip rounding differs).
    import cv2

    y_before = cv2.cvtColor(noisy, cv2.COLOR_BGR2YCrCb)[:, :, 0].astype(np.int16)
    y_after = cv2.cvtColor(after_img, cv2.COLOR_BGR2YCrCb)[:, :, 0].astype(np.int16)
    assert int(np.abs(y_before - y_after).max()) <= 2
    assert float(np.abs(y_before - y_after).mean()) < 0.2
    assert clean_chroma(noisy, 0) is noisy


def test_resolve_chroma_sigma():
    assert resolve_chroma_sigma("auto", 1.0) == 0.0
    assert resolve_chroma_sigma("auto", 7.5) == AUTO_SIGMA
    assert resolve_chroma_sigma("off", 9.0) == 0.0
    assert resolve_chroma_sigma("none", 9.0) == 0.0
    assert resolve_chroma_sigma(1.2, 9.0) == 1.2
    assert resolve_chroma_sigma("1.6", 9.0) == 1.6
    with pytest.raises(ValueError):
        resolve_chroma_sigma("banana", 1.0)
