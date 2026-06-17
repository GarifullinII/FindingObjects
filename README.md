# Finding Objects

Консольное приложение на Python для поиска телефонов на изображении с помощью готовой CNN-модели YOLOv4-tiny и OpenCV.

## Что умеет

- находит все объекты класса `cell phone` на изображении;
- рисует контуры найденных объектов на исходной картинке;
- сохраняет итоговое изображение в `output/detected.jpg`;
- сохраняет каждый найденный телефон отдельным файлом `output/object_N.jpg`;
- определяет ориентацию каждого найденного объекта средствами OpenCV;
- поворачивает каждый найденный объект в вертикальное положение;
- сохраняет повернутые объекты как `output/object_N_rotated.jpg`;
- печатает понятные сообщения об успехе и ошибках в консоль.

## Архитектура

Проект разбит на модули, чтобы его было проще расширять и готовить к продакшену:

- `run.py` — явная точка запуска приложения;
- `main.py` — совместимая тонкая точка входа;
- `finding_objects/cli/main.py` — CLI и форматирование результата;
- `finding_objects/pipeline/detection_pipeline.py` — orchestration полного пайплайна;
- `finding_objects/services/detector.py` — загрузка YOLOv4-tiny и поиск объектов;
- `finding_objects/services/image_service.py` — загрузка/сохранение изображений, отрисовка и сохранение объектов;
- `finding_objects/services/rotation_service.py` — определение ориентации и поворот в вертикаль;
- `finding_objects/models/detection.py` — dataclass-модели детекции и результата;
- `finding_objects/config.py` — настройки, константы и runtime-конфиг;
- `finding_objects/errors.py` — кастомные ошибки;
- `scripts/download_assets.py` — скачивание модели и тестовых изображений;
- `tests/` — автотесты ключевых сценариев.

## Структура проекта

- `run.py` — основной запуск приложения;
- `main.py` — совместимый запуск через старую точку входа;
- `finding_objects/` — основной пакет приложения;
- `input/` — входные изображения для ручного запуска;
- `requirements.txt` — Python-зависимости;
- `models/` — папка для файлов готовой модели;
- `test_images/` — тестовые изображения для проверки;
- `output/` — папка с результатами запуска.
- `run_logs/` — сохранённый консольный вывод примеров запуска.
- `scripts/download_assets.py` — скачивание модели и тестовых изображений.

## Установка

1. Установить зависимости:

```bash
python3 -m pip install -r requirements.txt
```

2. Скачать готовую YOLO-модель и тестовые изображения:

```bash
python3 scripts/download_assets.py
```

Либо скачать вручную и положить в папки проекта:

- веса: <https://github.com/AlexeyAB/darknet/releases/download/yolov4/yolov4-tiny.weights>
- конфиг: <https://raw.githubusercontent.com/AlexeyAB/darknet/master/cfg/yolov4-tiny.cfg>
- классы COCO: <https://raw.githubusercontent.com/pjreddie/darknet/master/data/coco.names>
- тест с телефоном: <https://commons.wikimedia.org/wiki/File:Man_looks_at_his_smartphone_during_a_gathering.jpg>
- тест без телефона: <https://commons.wikimedia.org/wiki/File:Mountain_Landscape_at_Sunset_(50299037338).jpg>

## Запуск

```bash
python3 run.py input/test.jpg
```

Дополнительные параметры:

```bash
python3 run.py input/test.jpg \
  --model models/yolov4-tiny.weights \
  --config models/yolov4-tiny.cfg \
  --classes models/coco.names \
  --output-dir output \
  --confidence 0.25 \
  --target-class "cell phone"
```

## Что ожидается после запуска

- итоговая картинка: `output/detected.jpg`;
- вырезанные объекты:
  - `output/object_1.jpg`
  - `output/object_2.jpg`
  - `output/object_3.jpg`
- повернутые объекты:
  - `output/object_1_rotated.jpg`
  - `output/object_2_rotated.jpg`
  - `output/object_3_rotated.jpg`

Для отдельной проверки кейса без телефонов:

```bash
python3 run.py test_images/without_phone.jpg --output-dir output/without_phone_case
```

## Автотест

```bash
.venv/bin/python -m unittest discover -s tests
```

## Обработка ошибок

Приложение выводит понятные ошибки, если:

- входное изображение не найдено;
- файл весов, конфигурации или списка классов не найден;
- не установлены зависимости;
- изображение повреждено или не читается;
- указанный класс отсутствует в модели.
