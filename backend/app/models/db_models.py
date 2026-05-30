from datetime import datetime
from typing import Optional

from pgvector.sqlalchemy import Vector
from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


class Camera(Base):
    __tablename__ = "cameras"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(255))
    url: Mapped[str] = mapped_column(String(500))
    type: Mapped[str] = mapped_column(String(50))  # usb | rtsp | file
    username: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    password: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    detections: Mapped[list["EmotionDetection"]] = relationship(
        back_populates="camera", cascade="all, delete-orphan"
    )


class Person(Base):
    __tablename__ = "persons"

    id: Mapped[int] = mapped_column(primary_key=True)
    # NULL = неизвестный кластер (безымянная личность, собранная автоматически)
    name: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    photos: Mapped[list["PersonPhoto"]] = relationship(
        back_populates="person", cascade="all, delete-orphan"
    )
    detections: Mapped[list["EmotionDetection"]] = relationship(back_populates="person")


class PersonPhoto(Base):
    __tablename__ = "person_photos"

    id: Mapped[int] = mapped_column(primary_key=True)
    person_id: Mapped[int] = mapped_column(ForeignKey("persons.id", ondelete="CASCADE"))
    image_path: Mapped[str] = mapped_column(String(500))
    # 512-мерный ArcFace эмбеддинг (L2-нормализованный)
    face_embedding: Mapped[Optional[list]] = mapped_column(Vector(512), nullable=True)

    # captured — собрано из потока; uploaded — загружено пользователем (не лимитируется капом)
    source: Mapped[str] = mapped_column(String(20), default="uploaded")
    # участвует ли фото в эмбеддинге человека (поиск ближайшего соседа)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)

    # Метрики качества (для ранжирования и показа в UI)
    quality: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    det_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    sharpness: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    frontality: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    face_px: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    camera_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    person: Mapped["Person"] = relationship(back_populates="photos")


class EmotionDetection(Base):
    __tablename__ = "emotion_detections"

    id: Mapped[int] = mapped_column(primary_key=True)
    camera_id: Mapped[int] = mapped_column(ForeignKey("cameras.id", ondelete="CASCADE"))
    person_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("persons.id", ondelete="SET NULL"), nullable=True
    )
    emotion: Mapped[str] = mapped_column(String(50))
    confidence: Mapped[float] = mapped_column(Float)
    face_x1: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    face_y1: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    face_x2: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    face_y2: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    detected_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, index=True)

    camera: Mapped["Camera"] = relationship(back_populates="detections")
    person: Mapped[Optional["Person"]] = relationship(back_populates="detections")
