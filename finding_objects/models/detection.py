from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class BoundingBox:
    left: int
    top: int
    right: int
    bottom: int


@dataclass(frozen=True)
class Detection:
    class_id: int
    class_name: str
    confidence: float
    bounding_box: BoundingBox


@dataclass(frozen=True)
class ObjectArtifact:
    object_id: int
    class_name: str
    confidence: float
    crop_path: Path
    rotated_path: Path
    orientation_degrees: float


@dataclass(frozen=True)
class ProcessingResult:
    input_image: Path
    output_dir: Path
    annotated_image: Path
    objects: list[ObjectArtifact]
    target_class: str
    confidence_threshold: float
