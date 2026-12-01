import asyncio
from pathlib import Path

import aiofiles
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.database import get_db
from app.models.db_models import EmotionDetection, Person, PersonPhoto
from app.quality import face_quality
from app.services import face_recognizer as fr
from app.storage import remove_file

router = APIRouter(prefix="/api/persons", tags=["persons"])


# helpers

def _analyze_upload(path: str):
    """Sync: лицо + эмбеддинг + метрики качества для загруженного файла."""
    res = fr.extract_face(path)
    if res is None:
        return None
    face, crop, emb = res
    return emb, face_quality(face, crop)


async def _add_uploaded_photo(
    db: AsyncSession, person_id: int, photo: UploadFile, idx: int,
) -> str:
    """Загруженные вручную фото активны сразу — пользователь сам отобрал их как
    эталоны. У авто-захвата политика строже, см. stream_manager._add_captured_photo."""
    uploads_dir = Path(settings.UPLOADS_DIR) / str(person_id)
    uploads_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(photo.filename).name if photo.filename else "photo.jpg"
    img_path = uploads_dir / f"{idx}_{safe_name}"
    total = 0
    try:
        async with aiofiles.open(img_path, "wb") as f:
            while chunk := await photo.read(1024 * 1024):
                total += len(chunk)
                if total > settings.MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="Photo is too large")
                await f.write(chunk)

        if total == 0:
            raise HTTPException(status_code=422, detail="Photo is empty")

        loop = asyncio.get_running_loop()
        analyzed = await loop.run_in_executor(None, _analyze_upload, str(img_path))
        if analyzed is None:
            raise HTTPException(status_code=422, detail="No face found in photo")

        emb, q = analyzed
        photo_row = PersonPhoto(
            person_id=person_id, image_path=str(img_path), source="uploaded", is_active=True,
        )
        photo_row.face_embedding = emb.tolist()
        photo_row.quality, photo_row.det_score = q.quality, q.det_score
        photo_row.sharpness, photo_row.frontality, photo_row.face_px = q.sharpness, q.frontality, q.face_px
        db.add(photo_row)
        return str(img_path)
    except Exception:
        remove_file(str(img_path))
        raise


def _photo_dict(p: PersonPhoto) -> dict:
    return {
        "id": p.id,
        "image_url": f"/api/persons/photo/{p.id}/image",
        "source": p.source,
        "is_active": p.is_active,
        "quality": p.quality,
        "det_score": p.det_score,
        "sharpness": p.sharpness,
        "frontality": p.frontality,
        "face_px": p.face_px,
        "created_at": p.created_at.isoformat() if p.created_at else None,
    }


# список людей

@router.get("/")
async def list_persons(
    group: str = Query("all", pattern="^(all|named|unknown)$"),
    db: AsyncSession = Depends(get_db),
):
    q = select(Person)
    if group == "named":
        q = q.where(Person.name.isnot(None))
    elif group == "unknown":
        q = q.where(Person.name.is_(None))
    q = q.order_by(Person.created_at.desc())
    persons = (await db.execute(q)).scalars().all()

    result = []
    for person in persons:
        photos = (await db.execute(
            select(PersonPhoto).where(PersonPhoto.person_id == person.id)
        )).scalars().all()
        best = max(photos, key=lambda p: p.quality or 0.0, default=None)
        result.append({
            "id": person.id,
            "name": person.name,
            "is_named": person.name is not None,
            "photo_count": len(photos),
            "active_count": sum(1 for p in photos if p.is_active),
            "preview_url": f"/api/persons/photo/{best.id}/image" if best else None,
        })
    return result


@router.post("/", status_code=201)
async def create_person(
    username: str = Form(...),
    photos: list[UploadFile] = File(default=[]),
    db: AsyncSession = Depends(get_db),
):
    username = username.strip()
    if not username:
        raise HTTPException(status_code=422, detail="Name must not be empty")
    person = Person(name=username)
    db.add(person)
    await db.flush()
    saved_paths: list[str] = []
    try:
        for idx, photo in enumerate(photos):
            saved_paths.append(await _add_uploaded_photo(db, person.id, photo, idx))
        await db.commit()
    except Exception:
        await db.rollback()
        for path in saved_paths:
            remove_file(path)
        raise
    return {"id": person.id, "name": person.name}


# один человек

class PersonUpdate(BaseModel):
    name: str


@router.patch("/{person_id}")
async def rename_person(person_id: int, data: PersonUpdate, db: AsyncSession = Depends(get_db)):
    person = await db.get(Person, person_id)
    if not person:
        raise HTTPException(status_code=404, detail="Person not found")
    person.name = data.name
    await db.commit()
    return {"id": person.id, "name": person.name}


@router.delete("/{person_id}")
async def delete_person(person_id: int, db: AsyncSession = Depends(get_db)):
    person = await db.get(Person, person_id)
    if not person:
        raise HTTPException(status_code=404, detail="Person not found")
    photos = (await db.execute(
        select(PersonPhoto).where(PersonPhoto.person_id == person_id)
    )).scalars().all()
    for p in photos:
        remove_file(p.image_path)
    await db.delete(person)
    await db.commit()
    return {"status": "deleted"}


@router.post("/{person_id}/merge")
async def merge_person(person_id: int, into: int = Query(...), db: AsyncSession = Depends(get_db)):
    """Сливает person_id в into: переносит фото и детекции, применяет кап, удаляет исходного."""
    if person_id == into:
        raise HTTPException(status_code=400, detail="Cannot merge into self")
    source = await db.get(Person, person_id)
    target = await db.get(Person, into)
    if not source or not target:
        raise HTTPException(status_code=404, detail="Person not found")

    for p in (await db.execute(
        select(PersonPhoto).where(PersonPhoto.person_id == person_id)
    )).scalars().all():
        p.person_id = into
    for d in (await db.execute(
        select(EmotionDetection).where(EmotionDetection.person_id == person_id)
    )).scalars().all():
        d.person_id = into

    await db.flush()
    await _trim_captured(db, into)
    await db.delete(source)
    await db.commit()
    return {"status": "merged", "into": into}


# фото человека

@router.get("/{person_id}/photos")
async def list_photos(person_id: int, db: AsyncSession = Depends(get_db)):
    person = await db.get(Person, person_id)
    if not person:
        raise HTTPException(status_code=404, detail="Person not found")
    photos = (await db.execute(
        select(PersonPhoto)
        .where(PersonPhoto.person_id == person_id)
        .order_by(PersonPhoto.quality.desc().nullslast())
    )).scalars().all()
    return [_photo_dict(p) for p in photos]


@router.post("/{person_id}/photos", status_code=201)
async def upload_photos(
    person_id: int,
    photos: list[UploadFile] = File(...),
    db: AsyncSession = Depends(get_db),
):
    person = await db.get(Person, person_id)
    if not person:
        raise HTTPException(status_code=404, detail="Person not found")
    for idx, photo in enumerate(photos):
        await _add_uploaded_photo(db, person_id, photo, idx)
    await db.commit()
    return {"status": "ok", "added": len(photos)}


@router.get("/photo/{photo_id}/image")
async def get_photo_image(photo_id: int, db: AsyncSession = Depends(get_db)):
    photo = await db.get(PersonPhoto, photo_id)
    if not photo or not Path(photo.image_path).exists():
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(photo.image_path, media_type="image/jpeg")


@router.delete("/{person_id}/photos/{photo_id}")
async def delete_photo(person_id: int, photo_id: int, db: AsyncSession = Depends(get_db)):
    photo = await db.get(PersonPhoto, photo_id)
    if not photo or photo.person_id != person_id:
        raise HTTPException(status_code=404, detail="Photo not found")
    remove_file(photo.image_path)
    await db.delete(photo)
    await db.commit()
    return {"status": "deleted"}


class ActiveSet(BaseModel):
    active_ids: list[int]


@router.put("/{person_id}/photos/active")
async def set_active(person_id: int, data: ActiveSet, db: AsyncSession = Depends(get_db)):
    """Задаёт, какие фото человека идут в эмбеддинг (поиск ближайшего соседа)."""
    photos = (await db.execute(
        select(PersonPhoto).where(PersonPhoto.person_id == person_id)
    )).scalars().all()
    if not photos:
        raise HTTPException(status_code=404, detail="Person has no photos")
    active = set(data.active_ids)
    for p in photos:
        p.is_active = p.id in active
    await db.commit()
    return {"status": "ok", "active_count": len(active)}


# утилиты

async def _trim_captured(db: AsyncSession, person_id: int) -> None:
    """Оставляет CAPTURED_PHOTO_CAP лучших captured-фото; uploaded не трогает."""
    captured = (await db.execute(
        select(PersonPhoto)
        .where(PersonPhoto.person_id == person_id, PersonPhoto.source == "captured")
        .order_by(PersonPhoto.quality.desc().nullslast())
    )).scalars().all()
    for p in captured[settings.CAPTURED_PHOTO_CAP:]:
        remove_file(p.image_path)
        await db.delete(p)
