from __future__ import annotations

from finding_objects.config import AppConfig
from finding_objects.errors import ValidationError
from finding_objects.models.detection import ProcessingResult
from finding_objects.services.detector import YoloV4TinyDetector, validate_model_files
from finding_objects.services.image_service import (
    draw_detections,
    ensure_directory,
    load_image,
    save_detected_objects,
    save_image,
)
from finding_objects.services.rotation_service import RotationService


def validate_config(config: AppConfig) -> None:
    if not config.image_path.exists():
        raise FileNotFoundError(f"Файл изображения не найден: {config.image_path}")

    if not config.image_path.is_file():
        raise ValidationError(
            f"Ожидался файл изображения, но получен другой путь: {config.image_path}"
        )

    if not 0 <= config.confidence <= 1:
        raise ValidationError("Порог уверенности должен быть в диапазоне от 0 до 1.")

    validate_model_files(
        weights_path=config.weights_path,
        config_path=config.config_path,
        classes_path=config.classes_path,
    )


def process_image(config: AppConfig) -> ProcessingResult:
    validate_config(config)
    ensure_directory(config.output_dir)

    image = load_image(config.image_path)
    annotated = image.copy()

    detector = YoloV4TinyDetector(
        weights_path=config.weights_path,
        config_path=config.config_path,
        classes_path=config.classes_path,
    )
    detections = detector.detect(
        image=image,
        confidence=config.confidence,
        target_class=config.target_class,
    )

    draw_detections(annotated, detections)
    objects = save_detected_objects(
        image=image,
        detections=detections,
        output_dir=config.output_dir,
        rotation_service=RotationService(),
    )

    annotated_path = config.output_dir / "detected.jpg"
    save_image(annotated, annotated_path)

    return ProcessingResult(
        input_image=config.image_path,
        output_dir=config.output_dir,
        annotated_image=annotated_path,
        objects=objects,
        target_class=config.target_class,
        confidence_threshold=config.confidence,
    )
