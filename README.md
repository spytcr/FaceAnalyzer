# Face Analyzer

Система видеоаналитики: в реальном времени распознаёт эмоции людей в кадре,
идентифицирует самих людей по лицу и копит статистику по камерам, людям и времени.

Подключается к RTSP/USB-камере, размечает поток и отдаёт его в браузер по WebSocket.
Параллельно каждая детекция уходит в Postgres — на этом строятся live-график
(последняя минута по секундам) и историческая аналитика за час/сутки/неделю/месяц.

**Стек:** Python, FastAPI, PyTorch, InsightFace, OpenCV, PostgreSQL + pgvector,
SQLAlchemy, React, TypeScript, Vite, Chart.js.

---

## Как это работает

Конвейер выполняется на каждый кадр в отдельном потоке-воркере (по одному на камеру):

| # | Шаг | Чем |
|---|-----|-----|
| 1 | Чтение кадра из RTSP/USB | OpenCV `VideoCapture` |
| 2 | Детекция лиц, 5 ключевых точек, 512-мерный ArcFace-эмбеддинг | InsightFace `buffalo_l` |
| 3 | Выравнивание лица в канонические 112×112 | `norm_crop` по ключевым точкам |
| 4 | Классификация эмоции (6 классов) | своя CNN на PyTorch |
| 5 | Оценка качества кадра | OpenCV + метрики детектора |
| 6 | Поиск ближайшего лица в галерее | pgvector, косинусное расстояние |
| 7 | Запись детекции в БД | SQLAlchemy, сэмплирование раз в 2 с |
| 8 | Аннотированный кадр → JPEG → браузер | WebSocket, до 25 FPS |

**Эмоции:** злость, страх, радость, нейтрально, грусть, удивление.

**Модель эмоций** — `EmotionCNN v3`, обучена с нуля (не предобученная): четыре
residual-блока `Conv-BN-Conv-BN + shortcut` (64 → 128 → 256 → 512) с нарастающим
dropout, global average pooling и MLP-голова. На вход идёт выровненный кроп:
grayscale → CLAHE → 75×75 → нормализация. Чекпоинт — `backend/emotion_cnn_v3.pth` (57 МБ).

Весь процесс обучения — в [`training/emotion_cnn_v3.ipynb`](training/emotion_cnn_v3.ipynb). Датасет — Balanced AffectNet, приведён с 8 к
6 классам. **Итог на тесте (3059
изображений): accuracy 84.5%**, F1 по классам от 0.77 (surprise) до 0.95 (happy).

**Идентификация людей** — эмбеддинги хранятся в колонке `vector(512)` и ищутся
одним SQL-запросом (`<=>`, порог 0.45) по фотографиям, помеченным как эталонные.
У человека может быть несколько эталонов; какие из них идут в матчинг, выбирается в UI.

---

## Структура

```
backend/
  app/
    main.py               точка входа, lifespan: создание схемы, прогрев моделей, автостарт камер
    config.py             настройки через переменные окружения (pydantic-settings)
    database.py           async- и sync-движки, регистрация pgvector
    lazy.py               потокобезопасная ленивая инициализация
    quality.py            метрики качества лица
    storage.py            файлы фотографий галереи
    emotions.py           классы эмоций и цвета
    models/
      db_models.py        схема БД: камеры, люди, фото, детекции
      emotion_cnn.py      архитектура CNN, препроцессинг, инференс, отрисовка
    routers/              cameras, stream (WebSocket), statistics, persons
    services/
      stream_manager.py   воркеры обработки видео — ядро системы
      face_recognizer.py  обёртка над InsightFace
      camera_discovery.py поиск USB-камер и ONVIF-устройств в LAN
frontend/
  src/
    pages/
      Statistics.tsx      live-график и историческая аналитика
      Stream.tsx          просмотр размеченного потока
      Training.tsx        галерея людей, эталонные фото, слияние кластеров
      Settings.tsx        источники видео
```

---

## Запуск

Нужны Python ≥ 3.10, Node ≥ 18 и PostgreSQL с расширением `pgvector`.

```bash
# 1. База
docker run -d --name face-pg -p 5432:5432 \
    -e POSTGRES_PASSWORD=postgres -e POSTGRES_DB=emotion_db \
    pgvector/pgvector:pg16

# 2. Бэкенд
cd backend
python3 -m venv .venv && source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
pip install -r requirements.txt
uvicorn app.main:app --port 8000

# 3. Фронтенд
cd frontend && npm install && npm run dev
```

Открыть http://localhost:5173. Схема БД и расширение `vector` создаются при старте
бэкенда, конфигурация — через `.env` (см. `backend/.env.example`, все значения
имеют дефолты). При первом запуске InsightFace догрузит `buffalo_l` (~250 МБ) в
`~/.insightface/`.

Дальше: **Настройки** → добавить камеру (RTSP-адрес или индекс USB-устройства, либо
автопоиск по сети), **Трансляция** → смотреть разметку, **Люди** → загрузить фото,
чтобы под лицами появлялись имена.
