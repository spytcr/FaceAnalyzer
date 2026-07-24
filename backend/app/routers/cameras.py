from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from typing import Optional

from app.database import get_db
from app.models.db_models import Camera
from app.services.camera_discovery import discover_all_cameras
from app.services.stream_manager import stream_manager

router = APIRouter(prefix="/api/cameras", tags=["cameras"])


def build_stream_url(camera: Camera) -> str:
    url = camera.url
    if camera.type == "rtsp" and camera.username and camera.password:
        url = url.replace("rtsp://", f"rtsp://{camera.username}:{camera.password}@", 1)
    return url


class CameraCreate(BaseModel):
    name: str
    url: str
    type: str
    username: Optional[str] = None
    password: Optional[str] = None


class CameraUpdate(BaseModel):
    name: Optional[str] = None
    username: Optional[str] = None
    password: Optional[str] = None


class CameraOut(BaseModel):
    id: int
    name: str
    url: str
    type: str
    username: Optional[str] = None
    is_active: bool

    model_config = {"from_attributes": True}


@router.get("/", response_model=list[CameraOut])
async def list_cameras(db: AsyncSession = Depends(get_db)):
    result = await db.execute(
        select(Camera).where(Camera.is_active.is_(True)).order_by(Camera.created_at)
    )
    return result.scalars().all()


@router.post("/discover")
async def discover_cameras():
    """Сканирует USB и локальную сеть; возвращает найденные камеры (не сохраняет)."""
    return await discover_all_cameras()


@router.post("/", response_model=CameraOut, status_code=201)
async def create_camera(data: CameraCreate, db: AsyncSession = Depends(get_db)):
    camera = Camera(**data.model_dump())
    db.add(camera)
    await db.commit()
    await db.refresh(camera)
    stream_manager.start_stream(camera.id, build_stream_url(camera), camera.type)
    return camera


@router.put("/{camera_id}", response_model=CameraOut)
async def update_camera(
    camera_id: int, data: CameraUpdate, db: AsyncSession = Depends(get_db)
):
    camera = await db.get(Camera, camera_id)
    if not camera:
        raise HTTPException(status_code=404, detail="Camera not found")
    for key, value in data.model_dump(exclude_none=True).items():
        setattr(camera, key, value)
    await db.commit()
    await db.refresh(camera)
    return camera


@router.delete("/{camera_id}")
async def delete_camera(camera_id: int, db: AsyncSession = Depends(get_db)):
    camera = await db.get(Camera, camera_id)
    if not camera:
        raise HTTPException(status_code=404, detail="Camera not found")
    camera.is_active = False
    await db.commit()
    stream_manager.stop_stream(camera_id)
    return {"status": "deleted"}
