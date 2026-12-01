# FaceAnalyzer — что изменено

Проект ускорен и адаптирован для работы с реальной веб-камерой.

## Было → стало

- InsightFace загружал пять моделей → оставлены только детекция и распознавание лиц.
- Чтение и обработка кадров шли в одном потоке → добавлен отдельный reader-поток и latest-frame буфер без очереди старых кадров.
- Использовался тесный кроп и CLAHE → добавлен расширенный кроп лица, CLAHE удалён, preprocessing унифицирован.
- EmotionCNN v3 ошибалась на веб-камере → production переведён на EmotiEffNet AffectNet/VGAF; ResNet-18 обучена на FER-2013 и оставлена как резерв.
- Эмоции скакали между кадрами → добавлено EMA-сглаживание по IoU-трекам и калибровка класса «удивление».
- Не было замеров потока → UI показывает FPS, median/p95 latency и число отброшенных кадров.
- Добавлены Docker Compose для PostgreSQL/pgvector, backend-тесты и frontend lint/build.

## Результат

- Скорость анализа: с 3 FPS до 12–15 FPS.
- Задержка p95: около 100 мс, без накопления.
- Backend: 7/7 тестов; frontend: lint и production build проходят.

## Запуск

```bash
docker compose up -d db
cd backend && source .venv/bin/activate && uvicorn app.main:app --reload --port 8000
```

Во втором терминале:

```bash
cd frontend && npm run dev
```

Интерфейс: http://localhost:5173
