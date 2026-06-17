from __future__ import annotations

from pathlib import Path
from urllib.request import urlretrieve


ASSETS = {
    "models/yolov4-tiny.weights": "https://github.com/AlexeyAB/darknet/releases/download/yolov4/yolov4-tiny.weights",
    "models/yolov4-tiny.cfg": "https://raw.githubusercontent.com/AlexeyAB/darknet/master/cfg/yolov4-tiny.cfg",
    "models/coco.names": "https://raw.githubusercontent.com/pjreddie/darknet/master/data/coco.names",
    "input/test.jpg": "https://commons.wikimedia.org/wiki/Special:Redirect/file/Man_looks_at_his_smartphone_during_a_gathering.jpg",
    "test_images/with_phone.jpg": "https://commons.wikimedia.org/wiki/Special:Redirect/file/Man_looks_at_his_smartphone_during_a_gathering.jpg",
    "test_images/without_phone.jpg": "https://commons.wikimedia.org/wiki/Special:Redirect/file/Mountain_Landscape_at_Sunset_(50299037338).jpg",
}


def main() -> int:
    root_dir = Path(__file__).resolve().parents[1]

    for relative_path, url in ASSETS.items():
        destination = root_dir / relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        print(f"[INFO] Скачивание {url}")
        urlretrieve(url, destination)
        print(f"[OK] Сохранено: {destination}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
