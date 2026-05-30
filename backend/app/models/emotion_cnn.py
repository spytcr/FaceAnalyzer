"""
EmotionCNN v3 — модель, препроцессинг и инференс.

Детекция лиц и выравнивание вынесены в InsightFace (face_recognizer.py).
Этот модуль отвечает только за:
  - архитектуру сети
  - препроцессинг aligned-кропа (112×112 RGB → 75×75 grayscale + CLAHE)
  - предсказание эмоции
  - отрисовку результата на кадре
"""
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torchvision import transforms
from PIL import ImageFont, ImageDraw, Image

from app.emotions import CLASS_NAMES, EMOTION_COLORS
from app.lazy import Lazy


# ─── Архитектура ──────────────────────────────────────────────────────────────

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, dropout=0.25):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1   = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2   = nn.BatchNorm2d(out_channels)
        self.pool  = nn.MaxPool2d(kernel_size=2, stride=2)
        self.drop  = nn.Dropout2d(p=dropout)
        self.shortcut = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x):
        residual = self.shortcut(x)
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        x = F.relu(x + residual)
        return self.drop(self.pool(x))


class EmotionCNN(nn.Module):
    def __init__(self, num_classes=6):
        super().__init__()
        self.block1 = ConvBlock(1,   64,  dropout=0.10)
        self.block2 = ConvBlock(64,  128, dropout=0.15)
        self.block3 = ConvBlock(128, 256, dropout=0.20)
        self.block4 = ConvBlock(256, 512, dropout=0.25)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.4),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.gap(x)
        return self.classifier(x)


# ─── Препроцессинг ────────────────────────────────────────────────────────────

class _CLAHETransform:
    """CLAHE на одноканальном PIL-изображении (mode='L')."""
    def __init__(self, clip_limit: float = 2.0, tile_size: tuple = (4, 4)):
        self._clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_size)

    def __call__(self, img: Image.Image) -> Image.Image:
        arr = np.array(img, dtype=np.uint8)
        return Image.fromarray(self._clahe.apply(arr))


def _build_transform(mean: float, std: float) -> transforms.Compose:
    """
    Принимает PIL RGB-изображение (aligned crop 112×112 из InsightFace).
    Возвращает нормализованный тензор [1, 75, 75].
    """
    return transforms.Compose([
        transforms.Grayscale(1),          # RGB → L (одноканальный)
        _CLAHETransform(clip_limit=2.0),  # выравнивание контраста
        transforms.Resize((75, 75)),
        transforms.ToTensor(),            # [1, 75, 75] float в [0, 1]
        transforms.Normalize([mean], [std]),
    ])


# ─── Инференс ─────────────────────────────────────────────────────────────────

def predict_emotion(
    aligned_rgb: np.ndarray,          # 112×112 uint8 RGB (от InsightFace norm_crop)
    model: "EmotionCNN",
    transform: transforms.Compose,
    device: torch.device,
) -> np.ndarray:
    """Возвращает вектор вероятностей shape (num_classes,)."""
    pil = Image.fromarray(aligned_rgb)
    tensor = transform(pil).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = F.softmax(model(tensor), dim=1)[0].cpu().numpy()
    return probs


# ─── Отрисовка ────────────────────────────────────────────────────────────────

def _load_font(size: int = 22) -> ImageFont.FreeTypeFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


_FONT = _load_font(22)


def draw_result(
    draw: "ImageDraw.ImageDraw",
    x1: int, y1: int, x2: int, y2: int,
    emotion: str,
    confidence: float,
) -> None:
    """
    Рисует bbox и подпись на PIL ImageDraw.
    Конвертацию кадра (BGR↔RGB) делает вызывающий код — один раз на кадр,
    а не по разу на каждое лицо.
    """
    color_bgr = EMOTION_COLORS.get(emotion, (255, 255, 255))
    color_rgb = tuple(reversed(color_bgr))

    draw.rectangle((x1, y1, x2, y2), outline=color_rgb, width=2)

    label = f"{emotion}  {confidence:.0%}"
    bbox = draw.textbbox((0, 0), label, font=_FONT)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    tx, ty = x1, max(y1 - th - 8, 0)

    draw.rectangle((tx, ty, tx + tw + 6, ty + th + 4), fill=color_rgb)
    draw.text((tx + 3, ty + 2), label, font=_FONT, fill=(0, 0, 0))


# ─── Ленивая загрузка ─────────────────────────────────────────────────────────

def _load_model() -> tuple["EmotionCNN", transforms.Compose, torch.device]:
    from app.config import settings
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(settings.MODEL_CHECKPOINT, map_location=device, weights_only=False)
    model = EmotionCNN(num_classes=len(CLASS_NAMES)).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    transform = _build_transform(float(ckpt["mean"]), float(ckpt["std"]))
    return model, transform, device


_emotion_model = Lazy(_load_model)


def get_emotion_model() -> tuple["EmotionCNN", transforms.Compose, torch.device]:
    return _emotion_model.get()
