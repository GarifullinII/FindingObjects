from __future__ import annotations

from pathlib import Path

from finding_objects.config import (
    CLASS_NAMES_URL,
    MODEL_CONFIG_URL,
    MODEL_WEIGHTS_URL,
    SUPPORTED_CLASS_ALIASES,
)
from finding_objects.errors import InferenceError, ValidationError
from finding_objects.models.detection import BoundingBox, Detection
from finding_objects.services.image_service import import_cv2, read_class_names


def normalize_class_name(value: str) -> str:
    return value.strip().lower().replace("-", " ")


def validate_model_files(weights_path: Path, config_path: Path, classes_path: Path) -> None:
    if not weights_path.exists():
        raise FileNotFoundError(
            "Файл весов модели не найден: "
            f"{weights_path}\nСкачайте веса YOLOv4-tiny и положите их по этому пути.\n"
            f"Ссылка на скачивание: {MODEL_WEIGHTS_URL}"
        )

    if not config_path.exists():
        raise FileNotFoundError(
            "Файл конфигурации модели не найден: "
            f"{config_path}\nСкачайте конфигурацию YOLOv4-tiny и положите её по этому пути.\n"
            f"Ссылка на скачивание: {MODEL_CONFIG_URL}"
        )

    if not classes_path.exists():
        raise FileNotFoundError(
            "Файл со списком классов не найден: "
            f"{classes_path}\nСкачайте файл coco.names и положите его по этому пути.\n"
            f"Ссылка на скачивание: {CLASS_NAMES_URL}"
        )


class YoloV4TinyDetector:
    def __init__(self, weights_path: Path, config_path: Path, classes_path: Path) -> None:
        self.cv2 = import_cv2()
        self.weights_path = weights_path
        self.config_path = config_path
        self.classes_path = classes_path
        self.class_names = read_class_names(classes_path)
        self.model = self._load_model()

    def _load_model(self):
        try:
            model = self.cv2.dnn_DetectionModel(str(self.weights_path), str(self.config_path))
            model.setInputParams(size=(416, 416), scale=1 / 255.0, swapRB=True)
            return model
        except Exception as error:
            raise InferenceError(f"Не удалось загрузить модель YOLOv4-tiny: {error}") from error

    def resolve_target_class_id(self, requested_class: str) -> int:
        normalized_requested = normalize_class_name(requested_class)
        requested_matches = {normalized_requested}

        if normalized_requested in SUPPORTED_CLASS_ALIASES:
            requested_matches |= SUPPORTED_CLASS_ALIASES

        for class_id, class_name in enumerate(self.class_names):
            if normalize_class_name(class_name) in requested_matches:
                return class_id

        available = ", ".join(self.class_names)
        raise ValidationError(
            f"Класс '{requested_class}' отсутствует в модели. Доступные классы: {available}"
        )

    def detect(self, image, confidence: float, target_class: str) -> list[Detection]:
        target_class_id = self.resolve_target_class_id(target_class)

        try:
            class_ids, scores, boxes = self.model.detect(
                image,
                confThreshold=confidence,
                nmsThreshold=0.4,
            )
        except Exception as error:
            raise InferenceError(f"Ошибка во время распознавания объектов: {error}") from error

        class_ids = class_ids.flatten() if len(class_ids) else []
        scores = scores.flatten() if len(scores) else []
        height, width = image.shape[:2]
        detections: list[Detection] = []

        for class_id_raw, score_raw, box in zip(class_ids, scores, boxes):
            class_id = int(class_id_raw)
            if class_id != target_class_id:
                continue

            x, y, w, h = [int(value) for value in box]
            left = max(0, x)
            top = max(0, y)
            right = min(width, x + w)
            bottom = min(height, y + h)

            if right <= left or bottom <= top:
                continue

            detections.append(
                Detection(
                    class_id=class_id,
                    class_name=self.class_names[class_id],
                    confidence=float(score_raw),
                    bounding_box=BoundingBox(
                        left=left,
                        top=top,
                        right=right,
                        bottom=bottom,
                    ),
                )
            )

        return detections
