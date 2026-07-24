from datetime import datetime, timedelta
from typing import Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.emotions import CLASS_NAMES as EMOTIONS
from app.models.db_models import EmotionDetection, Person

router = APIRouter(prefix="/api/stats", tags=["statistics"])

# Единый диапазон: окно (delta) + гранулярность бакета (trunc) + формат подписи (fmt).
# 1m — только для live-графика; 1h/24h/7d/30d — историческая аналитика.
_RANGES = {
    "1m":  {"delta": timedelta(minutes=1), "trunc": "second", "fmt": "%H:%M:%S"},
    "1h":  {"delta": timedelta(hours=1),   "trunc": "minute", "fmt": "%H:%M"},
    "24h": {"delta": timedelta(hours=24),  "trunc": "hour",   "fmt": "%H:00"},
    "7d":  {"delta": timedelta(days=7),    "trunc": "day",    "fmt": "%d.%m"},
    "30d": {"delta": timedelta(days=30),   "trunc": "day",    "fmt": "%d.%m"},
}

_HISTORY_RANGE = "^(1h|24h|7d|30d)$"
_TIMELINE_RANGE = "^(1m|1h|24h|7d|30d)$"

# Шаг сетки для каждой гранулярности — чтобы построить полный ряд бакетов на окно
# (пустые бакеты заполняем нулями, иначе линия графика «зависает» на последнем
# значении при отсутствии новых детекций, например, когда человек ушёл из кадра).
_STEP = {
    "second": timedelta(seconds=1),
    "minute": timedelta(minutes=1),
    "hour":   timedelta(hours=1),
    "day":    timedelta(days=1),
}


def _truncate(dt: datetime, kind: str) -> datetime:
    """Срез datetime до границы — соответствует postgres date_trunc."""
    if kind == "second":
        return dt.replace(microsecond=0)
    if kind == "minute":
        return dt.replace(second=0, microsecond=0)
    if kind == "hour":
        return dt.replace(minute=0, second=0, microsecond=0)
    return dt.replace(hour=0, minute=0, second=0, microsecond=0)  # day


def _bucket_grid(cfg) -> list[datetime]:
    """Полная сетка бакетов от начала окна до floor(now), шаг — гранулярность."""
    step = _STEP[cfg["trunc"]]
    n = int(cfg["delta"] / step)
    end = _truncate(datetime.utcnow(), cfg["trunc"])
    return [end - i * step for i in range(n - 1, -1, -1)]


@router.get("/overview")
async def overview(
    camera_id: Optional[int] = None,
    range: str = Query("24h", pattern=_HISTORY_RANGE),
    db: AsyncSession = Depends(get_db),
):
    """Распределение эмоций в % за выбранный диапазон."""
    since = datetime.utcnow() - _RANGES[range]["delta"]

    q = (
        select(EmotionDetection.emotion, func.count().label("cnt"))
        .where(EmotionDetection.detected_at >= since)
    )
    if camera_id:
        q = q.where(EmotionDetection.camera_id == camera_id)
    q = q.group_by(EmotionDetection.emotion)

    rows = (await db.execute(q)).all()
    counts = {r.emotion: r.cnt for r in rows}
    total = sum(counts.values()) or 1

    labels = list(counts.keys())
    data = [round(counts[e] / total * 100, 1) for e in labels]

    return {
        "labels": labels,
        "data": data,
        "raw_counts": counts,
        "total": sum(counts.values()),
    }


@router.get("/timeline")
async def timeline(
    camera_id: Optional[int] = None,
    person_id: Optional[int] = None,
    range: str = Query("24h", pattern=_TIMELINE_RANGE),
    db: AsyncSession = Depends(get_db),
):
    cfg = _RANGES[range]
    fmt = cfg["fmt"]
    grid = _bucket_grid(cfg)
    labels = [b.strftime(fmt) for b in grid]
    since = grid[0]  # окно запроса выравнено с сеткой

    bucket_col = func.date_trunc(cfg["trunc"], EmotionDetection.detected_at).label("bucket")
    q = (
        select(bucket_col, EmotionDetection.emotion, func.count().label("cnt"))
        .where(EmotionDetection.detected_at >= since)
    )
    if camera_id:
        q = q.where(EmotionDetection.camera_id == camera_id)
    if person_id:
        q = q.where(EmotionDetection.person_id == person_id)
    q = q.group_by("bucket", EmotionDetection.emotion).order_by("bucket")

    rows = (await db.execute(q)).all()

    bucket_totals: dict[str, int] = {label: 0 for label in labels}
    emotion_bucket: dict[str, dict[str, int]] = {}
    for r in rows:
        b = r.bucket.strftime(fmt)
        if b not in bucket_totals:
            continue  # граничный бакет вне сетки — игнорируем
        bucket_totals[b] += r.cnt
        emotion_bucket.setdefault(r.emotion, {})[b] = r.cnt

    # Пустой бакет в live (1m) — это не «0% эмоции», а «в эту секунду не было
    # сэмпла» (пишем раз в 2 с, бакет секундный): отдаём null, фронт сшивает дырку
    # (spanGaps). В истории бакеты агрегируют много детекций, и пустой период —
    # это реальное отсутствие людей в кадре, поэтому там оставляем 0.
    empty = None if range == "1m" else 0

    datasets = []
    for emotion, counts in emotion_bucket.items():
        datasets.append({
            "label": emotion,
            "data": [
                round(counts.get(b, 0) / bucket_totals[b] * 100, 1)
                if bucket_totals[b] > 0 else empty
                for b in labels
            ],
        })

    return {"labels": labels, "datasets": datasets}


@router.get("/persons")
async def person_stats(
    camera_id: Optional[int] = None,
    range: str = Query("24h", pattern=_HISTORY_RANGE),
    db: AsyncSession = Depends(get_db),
):
    """Распределение эмоций по каждому идентифицированному человеку."""
    since = datetime.utcnow() - _RANGES[range]["delta"]

    q = (
        select(
            Person.id,
            Person.name,
            EmotionDetection.emotion,
            func.count().label("cnt"),
        )
        .join(EmotionDetection, EmotionDetection.person_id == Person.id)
        .where(EmotionDetection.detected_at >= since, Person.name.isnot(None))
    )
    if camera_id:
        q = q.where(EmotionDetection.camera_id == camera_id)
    q = q.group_by(Person.id, Person.name, EmotionDetection.emotion)

    rows = (await db.execute(q)).all()

    persons: dict[int, dict] = {}
    for r in rows:
        if r.id not in persons:
            persons[r.id] = {"id": r.id, "name": r.name, "emotions": {}}
        persons[r.id]["emotions"][r.emotion] = r.cnt

    result = []
    for p in persons.values():
        total = sum(p["emotions"].values()) or 1
        stat: dict = {"id": p["id"], "name": p["name"]}
        for emotion in EMOTIONS:
            stat[emotion] = round(p["emotions"].get(emotion, 0) / total * 100, 1)
        result.append(stat)

    return result
