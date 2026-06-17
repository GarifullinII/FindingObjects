from __future__ import annotations

from pathlib import Path

from finding_objects.errors import DependencyError, ValidationError
from finding_objects.models.detection import ObjectArtifact


def import_cv2():
    try:
        import cv2
    except ImportError as error:
        raise DependencyError(
            "Не удалось импортировать OpenCV. Установите зависимости командой: "
            "python3 -m pip install -r requirements.txt"
        ) from error

    return cv2


def ensure_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_image(image_path: Path):
    cv2 = import_cv2()
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValidationError(f"Не удалось открыть изображение: {image_path}")
    return image


def save_image(image, output_path: Path) -> None:
    cv2 = import_cv2()
    ensure_directory(output_path.parent)
    if not cv2.imwrite(str(output_path), image):
        raise RuntimeError(f"Не удалось сохранить изображение: {output_path}")


def read_class_names(classes_path: Path) -> list[str]:
    class_names = [line.strip() for line in classes_path.read_text().splitlines() if line.strip()]
    if not class_names:
        raise ValidationError(f"Файл классов пуст: {classes_path}")
    return class_names


def draw_detections(image, detections) -> None:
    cv2 = import_cv2()
    for detection in detections:
        box = detection.bounding_box
        cv2.rectangle(
            image,
            (box.left, box.top),
            (box.right, box.bottom),
            (0, 0, 255),
            3,
        )
        cv2.putText(
            image,
            f"{detection.class_name} {detection.confidence:.2f}",
            (box.left, max(18, box.top - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )


def save_detected_objects(image, detections, output_dir: Path, rotation_service) -> list[ObjectArtifact]:
    objects: list[ObjectArtifact] = []

    for object_id, detection in enumerate(detections, start=1):
        box = detection.bounding_box
        crop = image[box.top : box.bottom, box.left : box.right]
        crop_path = output_dir / f"object_{object_id}.jpg"
        rotated_path = output_dir / f"object_{object_id}_rotated.jpg"

        save_image(crop, crop_path)
        rotated, orientation = rotation_service.rotate_to_vertical(crop)
        save_image(rotated, rotated_path)

        objects.append(
            ObjectArtifact(
                object_id=object_id,
                class_name=detection.class_name,
                confidence=detection.confidence,
                crop_path=crop_path,
                rotated_path=rotated_path,
                orientation_degrees=orientation,
            )
        )

    return objects
