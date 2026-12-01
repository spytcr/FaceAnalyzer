"""
EmotionCNN v3 — модель, препроцессинг и инференс.

Детекция лиц вынесена в InsightFace (face_recognizer.py).
Этот модуль отвечает за:
  - архитектуру сети
  - единый препроцессинг для training/inference (grayscale, без CLAHE)
  - предсказание эмоции
  - отрисовку результата на кадре
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torchvision import transforms
from PIL import ImageFont, ImageDraw, Image

from app.emotions import CLASS_NAMES, EMOTION_COLORS
from app.lazy import Lazy


# Архитектура

class RealWorldEmotionModel:
    """AffectNet/VGAF classifier adapted to the six product classes."""

    def __init__(self, model_name: str, surprise_gain: float = 1.0):
        from emotiefflib.facial_analysis import EmotiEffLibRecognizer

        self.recognizer = EmotiEffLibRecognizer(engine="onnx", model_name=model_name)
        self.surprise_gain = surprise_gain

    def predict_proba(self, face_rgb: np.ndarray) -> np.ndarray:
        _, scores = self.recognizer.predict_emotions(face_rgb, logits=False)
        raw = np.asarray(scores[0], dtype=np.float32)
        if raw.shape != (8,):
            raise RuntimeError(f"Expected 8 emotion scores, got {raw.shape}")
        # AffectNet order: anger, contempt, disgust, fear, happiness, neutral,
        # sadness, surprise. There is no contempt class in the product; it is
        # discarded. Disgust is merged into the closest available class, anger.
        result = np.array(
            [raw[0] + raw[2], raw[3], raw[4], raw[5], raw[6], raw[7]],
            dtype=np.float32,
        )
        result[5] *= self.surprise_gain
        total = float(result.sum())
        return result / total if total > 0 else np.full(6, 1 / 6, dtype=np.float32)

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


def build_emotion_model(
    architecture: str = "emotion_cnn_v3", num_classes: int = 6, pretrained: bool = False,
) -> nn.Module:
    """Build the legacy CNN or a transfer-learning ResNet-18.

    ResNet's RGB stem is converted to grayscale by averaging its pretrained
    weights, preserving useful low-level filters while keeping one canonical
    input representation for both old and new models.
    """
    if architecture == "emotion_cnn_v3":
        return EmotionCNN(num_classes=num_classes)
    if architecture == "resnet18":
        from torchvision.models import ResNet18_Weights, resnet18
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        model = resnet18(weights=weights)
        old_conv = model.conv1
        model.conv1 = nn.Conv2d(
            1, old_conv.out_channels, old_conv.kernel_size, old_conv.stride,
            old_conv.padding, bias=False,
        )
        if pretrained:
            with torch.no_grad():
                model.conv1.weight.copy_(old_conv.weight.mean(dim=1, keepdim=True))
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    raise ValueError(f"Unsupported emotion model architecture: {architecture}")


# Препроцессинг

def build_transform(
    mean: float, std: float, input_size: int = 75, augment: bool = False,
) -> transforms.Compose:
    """
    Принимает PIL RGB-кроп и возвращает [1, input_size, input_size].
    """
    augmentation = [
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(8),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
    ] if augment else []
    return transforms.Compose([
        transforms.Grayscale(1),
        *augmentation,
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),            # [1, 75, 75] float в [0, 1]
        transforms.Normalize([mean], [std]),
    ])


# Инференс

def predict_emotion(
    aligned_rgb: np.ndarray,          # uint8 RGB face crop
    model: nn.Module,
    transform: transforms.Compose,
    device: torch.device,
) -> np.ndarray:
    """Возвращает вектор вероятностей shape (num_classes,)."""
    if isinstance(model, RealWorldEmotionModel):
        return model.predict_proba(aligned_rgb)
    pil = Image.fromarray(aligned_rgb)
    tensor = transform(pil).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = F.softmax(model(tensor), dim=1)[0].cpu().numpy()
    return probs


# Отрисовка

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


# Ленивая загрузка

def _load_model() -> tuple[nn.Module, transforms.Compose, torch.device]:
    from app.config import settings
    if settings.EMOTION_BACKEND == "emotiefflib":
        return (
            RealWorldEmotionModel(settings.EMOTION_MODEL, settings.EMOTION_SURPRISE_GAIN),
            None,
            torch.device("cpu"),
        )
    if settings.EMOTION_BACKEND != "checkpoint":
        raise ValueError(f"Unsupported EMOTION_BACKEND: {settings.EMOTION_BACKEND}")
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    ckpt = torch.load(settings.MODEL_CHECKPOINT, map_location=device, weights_only=False)
    architecture = ckpt.get("architecture", "emotion_cnn_v3")
    model = build_emotion_model(architecture, num_classes=len(CLASS_NAMES)).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    transform = build_transform(
        float(ckpt["mean"]), float(ckpt["std"]), int(ckpt.get("input_size", 75))
    )
    return model, transform, device


_emotion_model = Lazy(_load_model)


def get_emotion_model() -> tuple[nn.Module, transforms.Compose, torch.device]:
    return _emotion_model.get()
