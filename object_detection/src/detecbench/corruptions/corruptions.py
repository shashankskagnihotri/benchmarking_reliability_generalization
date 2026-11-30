from dataclasses import dataclass
from typing import Literal


CORRUPTIONS_2D = (
    "gaussian_noise",
    "shot_noise",
    "impulse_noise",
    "defocus_blur",
    "glass_blur",
    "motion_blur",
    "zoom_blur",
    "snow",
    "frost",
    "fog",
    "brightness",
    "contrast",
    "elastic_transform",
    "pixelate",
    "jpeg_compression",
)

CORRUPTIONS_3D = (
    "color_quant",
    "far_focus",
    "fog_3d",
    "iso_noise",
    "low_light",
    "near_focus",
    "xy_motion_blur",
    "z_motion_blur",
)


@dataclass
class CommonCorruption:
    """"""

    name: Literal[
        "gaussian_noise",
        "shot_noise",
        "impulse_noise",
        "defocus_blur",
        "glass_blur",
        "motion_blur",
        "zoom_blur",
        "snow",
        "frost",
        "fog",
        "brightness",
        "contrast",
        "elastic_transform",
        "pixelate",
        "jpeg_compression",
        "all",
    ]
    severity: int = 3
    generate_missing: bool = False


@dataclass
class CommonCorruption3d:
    """"""

    name: Literal[
        "color_quant",
        "far_focus",
        "fog_3d",
        "iso_noise",
        "low_light",
        "near_focus",
        "xy_motion_blur",
        "z_motion_blur",
        "all",
    ]
    severity: int = 3
    generate_missing: bool = False
