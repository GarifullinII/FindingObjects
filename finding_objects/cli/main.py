from __future__ import annotations

import argparse
import sys
from pathlib import Path

from finding_objects.config import AppConfig
from finding_objects.errors import DependencyError, InferenceError, ObjectDetectorError, ValidationError
from finding_objects.pipeline.detection_pipeline import process_image


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Поиск телефонов на изображении с помощью готовой YOLO-модели."
    )
    parser.add_argument("image", help="Путь к входному изображению.")
    parser.add_argument(
        "--model",
        default="models/yolov4-tiny.weights",
        help="Путь к файлу весов YOLO. По умолчанию: models/yolov4-tiny.weights",
    )
    parser.add_argument(
        "--config",
        default="models/yolov4-tiny.cfg",
        help="Путь к конфигурации YOLO. По умолчанию: models/yolov4-tiny.cfg",
    )
    parser.add_argument(
        "--classes",
        default="models/coco.names",
        help="Путь к файлу со списком классов COCO. По умолчанию: models/coco.names",
    )
    parser.add_argument(
        "--output-dir",
        default="output",
        help="Папка для сохранения результата. По умолчанию: output",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.4,
        help="Минимальный порог уверенности детекции от 0 до 1. По умолчанию: 0.4",
    )
    parser.add_argument(
        "--target-class",
        default="cell phone",
        help="Название класса для поиска в модели. По умолчанию: cell phone",
    )
    return parser


def format_processing_summary(result) -> str:
    lines = [
        "[OK] Обработка завершена.",
        f"Входное изображение: {result.input_image}",
        f"Класс для поиска: {result.target_class}",
        f"Порог уверенности: {result.confidence_threshold:.2f}",
        f"Найдено объектов: {len(result.objects)}",
        f"Итоговое изображение: {result.annotated_image}",
    ]

    if result.objects:
        lines.append("Сохранённые объекты:")
        for artifact in result.objects:
            lines.append(
                "  - "
                f"object_{artifact.object_id}: "
                f"crop={artifact.crop_path}, "
                f"rotated={artifact.rotated_path}, "
                f"orientation={artifact.orientation_degrees:.2f} deg"
            )
    else:
        lines.append(
            "Фрагменты объектов не сохранены, потому что подходящих объектов не найдено."
        )

    return "\n".join(lines)


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    config = AppConfig(
        image_path=Path(args.image),
        weights_path=Path(args.model),
        config_path=Path(args.config),
        classes_path=Path(args.classes),
        output_dir=Path(args.output_dir),
        confidence=args.confidence,
        target_class=args.target_class,
    )

    try:
        result = process_image(config)
    except (ValidationError, DependencyError, InferenceError) as error:
        print(f"[ERROR] {error}", file=sys.stderr)
        return 1
    except FileNotFoundError as error:
        print(f"[ERROR] {error}", file=sys.stderr)
        return 1
    except ObjectDetectorError as error:
        print(f"[ERROR] {error}", file=sys.stderr)
        return 1
    except Exception as error:  # pragma: no cover
        print(f"[ERROR] Непредвиденная ошибка: {error}", file=sys.stderr)
        return 1

    print(format_processing_summary(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
