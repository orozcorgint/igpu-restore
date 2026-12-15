"""Pinned third-party assets: publisher URLs, SHA-256 digests and licence notes.

Nothing is redistributed in this repository. The CLI downloads each tool and
model straight from its publisher into a user-level cache and verifies every
byte against the digests pinned here. URLs point to immutable revisions
(release tags, commit SHAs or Hugging Face revisions) so a download can never
silently change underneath a pinned hash.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

# --- pinned upstream revisions -------------------------------------------------

UPSCAYL_NCNN_TAG = "20251207-174704"
UPSCAYL_REPO_SHA = "a00d55fee90e0f9435d5eaa86e76700df8199af8"
FACEFUSION_REV = "728b9659bd9691bf32cbf7f61af478d94b7ba81e"
OPENCV_ZOO_SHA = "48b10fa505aeb51fbd127fc60a5c660040e823b7"

_UPSCAYL_RELEASE = (
    f"https://github.com/upscayl/upscayl-ncnn/releases/download/{UPSCAYL_NCNN_TAG}"
)
_UPSCAYL_MODELS = (
    f"https://raw.githubusercontent.com/upscayl/upscayl/{UPSCAYL_REPO_SHA}/resources/models"
)
_FACEFUSION = f"https://huggingface.co/facefusion/models-3.0.0/resolve/{FACEFUSION_REV}"
# OpenCV Zoo stores model weights with Git LFS, so the media endpoint is required.
_OPENCV_ZOO = (
    f"https://media.githubusercontent.com/media/opencv/opencv_zoo/{OPENCV_ZOO_SHA}/models"
)


@dataclass(frozen=True)
class Asset:
    """A single file the tool needs, downloaded from its publisher.

    For plain downloads ``sha256``/``size`` describe the file at ``url``. For
    archive downloads ``url`` is a zip, ``sha256``/``size`` describe the zip and
    ``member*`` describe the file extracted from it.
    """

    key: str
    path: str
    url: str
    sha256: str
    size: int
    kind: str
    license: str
    member: str | None = None
    member_sha256: str | None = None
    member_size: int | None = None
    executable: bool = False

    @property
    def is_archive(self) -> bool:
        return self.member is not None

    @property
    def target_sha256(self) -> str:
        return self.member_sha256 or self.sha256

    @property
    def target_size(self) -> int:
        return self.member_size if self.member is not None else self.size

    @property
    def filename(self) -> str:
        return self.path.rsplit("/", 1)[-1]


# --- engine (ncnn-Vulkan CLI) --------------------------------------------------

_ENGINES = {
    "win32": Asset(
        key="engine:ncnn-vulkan",
        path="bin/upscayl-bin.exe",
        url=f"{_UPSCAYL_RELEASE}/upscayl-bin-{UPSCAYL_NCNN_TAG}-windows.zip",
        sha256="1f0f65c5d2ade866555e2ac467d35952c35a47080a4060fe56a1ab028f67258a",
        size=2421760,
        kind="engine",
        license="AGPL-3.0 (upscayl/upscayl-ncnn)",
        member=f"upscayl-bin-{UPSCAYL_NCNN_TAG}-windows/upscayl-bin.exe",
        member_sha256="294d31be8f29d047c0d91a8dcd5e739616ece56bce3188ac688f9a52d70abe60",
        member_size=7763968,
        executable=True,
    ),
    "linux": Asset(
        key="engine:ncnn-vulkan",
        path="bin/upscayl-bin",
        url=f"{_UPSCAYL_RELEASE}/upscayl-bin-{UPSCAYL_NCNN_TAG}-linux.zip",
        sha256="a9fab3c770b62f2b7a35d8d6d61eb4e8b3aef79128b665c919d080b85a2292f2",
        size=3952825,
        kind="engine",
        license="AGPL-3.0 (upscayl/upscayl-ncnn)",
        member=f"upscayl-bin-{UPSCAYL_NCNN_TAG}-linux/upscayl-bin",
        member_sha256="8b0980197d5bdb6fc4fbc0cc50dae721f3df18d91d0d912ec0a3aeea6495367e",
        member_size=11976752,
        executable=True,
    ),
}


def platform_key(platform: str | None = None) -> str:
    """Return ``win32`` or ``linux`` for the current (or given) platform."""
    value = sys.platform if platform is None else platform
    if value.startswith("win"):
        return "win32"
    if value.startswith("linux"):
        return "linux"
    raise RuntimeError(
        f"Unsupported platform: {value}. igpu-restore supports Windows and Linux."
    )


def engine_asset(platform: str | None = None) -> Asset:
    return _ENGINES[platform_key(platform)]


# --- upscalers (ncnn model pairs) ----------------------------------------------

UPSCALERS: dict[str, dict] = {
    "realesrgan-x4plus": {
        "label": "Real-ESRGAN x4plus",
        "description": "Photorealistic 4x super-resolution (RRDBNet). Clean, sharp and artifact-resistant.",
        "license": "BSD-3-Clause (Real-ESRGAN weights by Xintao Wang et al.)",
        "assets": (
            Asset(
                key="model:realesrgan-x4plus:param",
                path="models/realesrgan-x4plus.param",
                url=f"{_UPSCAYL_MODELS}/upscayl-standard-4x.param",
                sha256="35330ececcea33b6c397a72548e788d5d53becee4734c50b7fada36e89f10a86",
                size=116029,
                kind="upscaler",
                license="BSD-3-Clause (Real-ESRGAN weights; mirrored by Upscayl as upscayl-standard-4x)",
            ),
            Asset(
                key="model:realesrgan-x4plus:bin",
                path="models/realesrgan-x4plus.bin",
                url=f"{_UPSCAYL_MODELS}/upscayl-standard-4x.bin",
                sha256="713ee713b0353afaa27976f0563a64a5043bd70b9bd8936c2e26e25ebcdbcddf",
                size=33424520,
                kind="upscaler",
                license="BSD-3-Clause (Real-ESRGAN weights; mirrored by Upscayl as upscayl-standard-4x)",
            ),
        ),
    },
    "high-fidelity-4x": {
        "label": "High Fidelity 4x",
        "description": "Upscayl community model that keeps more photographic grain. Can amplify colour noise on tiny JPEGs.",
        "license": "Distributed by the Upscayl project (see upscayl/upscayl resources/models)",
        "assets": (
            Asset(
                key="model:high-fidelity-4x:param",
                path="models/high-fidelity-4x.param",
                url=f"{_UPSCAYL_MODELS}/high-fidelity-4x.param",
                sha256="4576ed5c2fc5fa250d3c3d585ef02248f26abdfc1867088078f501fe71e5d61e",
                size=108039,
                kind="upscaler",
                license="Distributed by the Upscayl project (see upscayl/upscayl resources/models)",
            ),
            Asset(
                key="model:high-fidelity-4x:bin",
                path="models/high-fidelity-4x.bin",
                url=f"{_UPSCAYL_MODELS}/high-fidelity-4x.bin",
                sha256="8a135402b4f39286121b76abb47601a6b7b7e8d4f3e999a5aaa45ed277824fb4",
                size=33424520,
                kind="upscaler",
                license="Distributed by the Upscayl project (see upscayl/upscayl resources/models)",
            ),
        ),
    },
}

DEFAULT_UPSCALER = "realesrgan-x4plus"


# --- face restoration (ONNX) ---------------------------------------------------

DETECTOR = Asset(
    key="detector:yunet",
    path="models/face_detection_yunet_2023mar.onnx",
    url=f"{_OPENCV_ZOO}/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    sha256="8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    size=232589,
    kind="detector",
    license="MIT (YuNet, OpenCV Zoo)",
)

FACE_MODELS: dict[str, dict] = {
    "codeformer": {
        "label": "CodeFormer",
        "description": "Transformer face restoration with a fidelity weight: 1.0 stays close to the input, lower values restyle more.",
        "license": "S-Lab-1.0, non-commercial (CodeFormer by sczhou; ONNX export by FaceFusion)",
        "asset": Asset(
            key="face:codeformer",
            path="models/codeformer.onnx",
            url=f"{_FACEFUSION}/codeformer.onnx",
            sha256="21710e7ab61c82683576c428e9c1b6fe1ed419586b7b39e394c3449c294b550f",
            size=376951650,
            kind="face",
            license="S-Lab-1.0, non-commercial (CodeFormer by sczhou; ONNX export by FaceFusion)",
        ),
    },
    "gfpgan": {
        "label": "GFPGAN 1.4",
        "description": "Classic GAN face restorer. Sharp results, but tends to smooth skin and look filtered.",
        "license": "Apache-2.0 code; weights published without explicit terms (trained on FFHQ, non-commercial)",
        "asset": Asset(
            key="face:gfpgan",
            path="models/gfpgan_1.4.onnx",
            url=f"{_FACEFUSION}/gfpgan_1.4.onnx",
            sha256="accc4757b26bdb89b32b4d3500d4f79c9dff97c1dd7c7104bf9dcb95e3311385",
            size=340299087,
            kind="face",
            license="Apache-2.0 code; weights published without explicit terms (trained on FFHQ, non-commercial)",
        ),
    },
}

DEFAULT_FACE_MODEL = "codeformer"


def engine_assets(upscaler: str = DEFAULT_UPSCALER, platform: str | None = None) -> list[Asset]:
    """Assets needed to run the upscaler (engine binary + one ncnn model)."""
    if upscaler not in UPSCALERS:
        raise KeyError(f"Unknown upscaler: {upscaler}")
    return [engine_asset(platform), *UPSCALERS[upscaler]["assets"]]


def face_assets(model: str = DEFAULT_FACE_MODEL) -> list[Asset]:
    """Assets needed for face restoration (detector + one restoration model)."""
    if model not in FACE_MODELS:
        raise KeyError(f"Unknown face model: {model}")
    return [DETECTOR, FACE_MODELS[model]["asset"]]


def all_assets(platform: str | None = None) -> list[Asset]:
    assets: list[Asset] = [engine_asset(platform)]
    for spec in UPSCALERS.values():
        assets.extend(spec["assets"])
    assets.append(DETECTOR)
    for spec in FACE_MODELS.values():
        assets.append(spec["asset"])
    return assets


def human_size(num: float) -> str:
    """Format a byte count in binary units."""
    value = float(num)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            if unit == "B":
                return f"{int(value)} B"
            return f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{value:.1f} GB"
