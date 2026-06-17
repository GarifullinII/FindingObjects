from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


MODEL_WEIGHTS_URL = (
    "https://github.com/AlexeyAB/darknet/releases/download/yolov4/yolov4-tiny.weights"
)
MODEL_CONFIG_URL = (
    "https://raw.githubusercontent.com/AlexeyAB/darknet/master/cfg/yolov4-tiny.cfg"
)
CLASS_NAMES_URL = "https://raw.githubusercontent.com/pjreddie/darknet/master/data/coco.names"

SUPPORTED_CLASS_ALIASES = {
    "cell phone",
    "cellphone",
    "mobile phone",
    "phone",
    "telephone",
}


@dataclass(frozen=True)
class AppConfig:
    image_path: Path
    weights_path: Path
    config_path: Path
    classes_path: Path
    output_dir: Path
    confidence: float
    target_class: str
