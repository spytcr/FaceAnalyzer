#!/usr/bin/env python3
"""Train a pretrained emotion classifier and evaluate it on a held-out dataset.

Expected RAF-DB layout (official archive):
  <root>/EmoLabel/list_patition_label.txt
  <root>/Image/aligned/<name>_aligned.jpg

Expected FER-2013 layout (for example, Kaggle msambare/fer2013):
  <root>/train/{angry,disgust,fear,happy,neutral,sad,surprise}/*.jpg
  <root>/test/{angry,disgust,fear,happy,neutral,sad,surprise}/*.jpg

An optional source dataset uses CSV rows: path,label,split. Labels may be the
English names below, Russian production names, or integer class indices 0..5.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.models.emotion_cnn import build_emotion_model, build_transform  # noqa: E402

CLASS_NAMES = ["anger", "fear", "happy", "neutral", "sad", "surprise"]
PRODUCTION_NAMES = ["злость", "страх", "радость", "нейтрально", "грусть", "удивление"]
LABEL_LOOKUP = {name: index for index, name in enumerate(CLASS_NAMES)}
LABEL_LOOKUP.update({name: index for index, name in enumerate(PRODUCTION_NAMES)})
# RAF-DB: 1 surprise, 2 fear, 3 disgust, 4 happiness, 5 sadness, 6 anger, 7 neutral.
RAF_TO_CLASS = {1: 5, 2: 1, 4: 2, 5: 4, 6: 0, 7: 3}
FER_TO_CLASS = {"angry": 0, "fear": 1, "happy": 2, "neutral": 3, "sad": 4, "surprise": 5}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ImageRecords(Dataset):
    def __init__(self, records: list[tuple[Path, int]], transform):
        self.records = records
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        path, label = self.records[index]
        with Image.open(path) as image:
            image = image.convert("RGB")
            return self.transform(image), label


def parse_label(value: str) -> int:
    value = value.strip().lower()
    if value in LABEL_LOOKUP:
        return LABEL_LOOKUP[value]
    label = int(value)
    if not 0 <= label < len(CLASS_NAMES):
        raise ValueError(f"Unsupported six-class label: {value}")
    return label


def load_csv_records(csv_path: Path, split: str) -> list[tuple[Path, int]]:
    records: list[tuple[Path, int]] = []
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"path", "label"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"{csv_path} must contain columns: path,label[,split]")
        has_split = "split" in (reader.fieldnames or [])
        for row in reader:
            if has_split and row.get("split", "").strip().lower() != split:
                continue
            if not has_split and split != "train":
                continue
            path = Path(row["path"])
            if not path.is_absolute():
                path = csv_path.parent / path
            records.append((path, parse_label(row["label"])))
    return records


def load_raf_records(root: Path, split: str) -> list[tuple[Path, int]]:
    labels_path = root / "EmoLabel" / "list_patition_label.txt"
    if not labels_path.exists():
        raise FileNotFoundError(f"RAF-DB labels not found: {labels_path}")
    prefix = "train_" if split == "train" else "test_"
    records: list[tuple[Path, int]] = []
    for line in labels_path.read_text(encoding="utf-8").splitlines():
        filename, raw_label = line.split()
        if not filename.startswith(prefix):
            continue
        mapped = RAF_TO_CLASS.get(int(raw_label))
        if mapped is None:  # six-class production model intentionally excludes disgust
            continue
        aligned_name = f"{Path(filename).stem}_aligned.jpg"
        path = root / "Image" / "aligned" / aligned_name
        records.append((path, mapped))
    return records


def load_fer2013_records(root: Path, split: str) -> list[tuple[Path, int]]:
    """Load six production classes; FER's `disgust` is intentionally excluded."""
    split_root = root / split
    records: list[tuple[Path, int]] = []
    for folder, label in FER_TO_CLASS.items():
        class_root = split_root / folder
        for pattern in ("*.jpg", "*.jpeg", "*.png"):
            records.extend((path, label) for path in sorted(class_root.glob(pattern)))
    return records


def verify_records(name: str, records: list[tuple[Path, int]]) -> None:
    if not records:
        raise ValueError(f"Dataset split '{name}' is empty")
    missing = [str(path) for path, _ in records if not path.exists()]
    if missing:
        sample = "\n".join(missing[:5])
        raise FileNotFoundError(f"{len(missing)} images missing in {name}; first paths:\n{sample}")


def metrics(targets: list[int], predictions: list[int]) -> dict:
    size = len(CLASS_NAMES)
    confusion = np.zeros((size, size), dtype=np.int64)
    for target, prediction in zip(targets, predictions):
        confusion[target, prediction] += 1
    per_class = {}
    f1_values = []
    for index, name in enumerate(CLASS_NAMES):
        tp = int(confusion[index, index])
        fp = int(confusion[:, index].sum() - tp)
        fn = int(confusion[index, :].sum() - tp)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        f1_values.append(f1)
        per_class[name] = {"precision": precision, "recall": recall, "f1": f1, "support": int(confusion[index].sum())}
    return {
        "accuracy": float(np.trace(confusion) / max(confusion.sum(), 1)),
        "macro_f1": float(np.mean(f1_values)),
        "per_class": per_class,
        "confusion_matrix": confusion.tolist(),
    }


def run_epoch(model, loader, device, optimizer=None, class_weights=None) -> tuple[float, dict]:
    training = optimizer is not None
    model.train(training)
    loss_sum = 0.0
    targets: list[int] = []
    predictions: list[int] = []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = F.cross_entropy(
                logits, labels, weight=class_weights if training else None,
                label_smoothing=0.05 if training else 0.0,
            )
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        loss_sum += float(loss.detach()) * len(labels)
        targets.extend(labels.cpu().tolist())
        predictions.extend(logits.argmax(dim=1).cpu().tolist())
    result = metrics(targets, predictions)
    return loss_sum / max(len(targets), 1), result


def make_loader(records, transform, batch_size: int, workers: int, shuffle: bool):
    return DataLoader(
        ImageRecords(records, transform), batch_size=batch_size, shuffle=shuffle,
        num_workers=workers, pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-csv", type=Path, help="CSV source dataset with train/val splits")
    parser.add_argument("--raf-root", type=Path, help="optional official RAF-DB root")
    parser.add_argument("--fer2013-root", type=Path, help="optional FER-2013 train/test folder root")
    parser.add_argument("--include-raf-train", action="store_true", help="add RAF train split to training; test remains independent")
    parser.add_argument("--architecture", choices=["resnet18", "emotion_cnn_v3"], default="resnet18")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--input-size", type=int, default=112)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "backend" / "emotion_resnet18.pth")
    args = parser.parse_args()
    seed_everything(args.seed)

    if not args.source_csv and not args.raf_root and not args.fer2013_root:
        parser.error("provide --source-csv, --raf-root, or --fer2013-root")

    train_records = load_csv_records(args.source_csv, "train") if args.source_csv else []
    val_records = load_csv_records(args.source_csv, "val") if args.source_csv else []
    raf_train = load_raf_records(args.raf_root, "train") if args.raf_root else []
    raf_test = load_raf_records(args.raf_root, "test") if args.raf_root else []
    fer_train = load_fer2013_records(args.fer2013_root, "train") if args.fer2013_root else []
    fer_test = load_fer2013_records(args.fer2013_root, "test") if args.fer2013_root else []
    if args.include_raf_train and raf_train:
        train_records += raf_train
    if not train_records and raf_train:
        train_records = raf_train
    if fer_train:
        train_records += fer_train
    test_records = raf_test if raf_test else fer_test
    test_name = "RAF-DB" if raf_test else "FER-2013"
    if not val_records:
        random.Random(args.seed).shuffle(train_records)
        cut = max(1, int(len(train_records) * 0.15))
        val_records, train_records = train_records[:cut], train_records[cut:]

    for name, records in (("train", train_records), ("val", val_records), ("test", test_records)):
        verify_records(name, records)

    mean, std = 0.5, 0.25
    train_loader = make_loader(train_records, build_transform(mean, std, args.input_size, augment=True), args.batch_size, args.workers, True)
    val_loader = make_loader(val_records, build_transform(mean, std, args.input_size), args.batch_size, args.workers, False)
    test_loader = make_loader(test_records, build_transform(mean, std, args.input_size), args.batch_size, args.workers, False)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    model = build_emotion_model(args.architecture, len(CLASS_NAMES), pretrained=args.architecture == "resnet18").to(device)
    class_counts = np.bincount([label for _, label in train_records], minlength=len(CLASS_NAMES))
    class_weights = torch.tensor(
        len(train_records) / (len(CLASS_NAMES) * class_counts), dtype=torch.float32, device=device,
    )
    print(f"device={device} train={len(train_records)} val={len(val_records)} test={len(test_records)} classes={class_counts.tolist()}", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=2, factor=0.3)
    best_f1, stale = -1.0, 0
    args.output.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        train_loss, train_metrics = run_epoch(model, train_loader, device, optimizer, class_weights)
        val_loss, val_metrics = run_epoch(model, val_loader, device)
        scheduler.step(val_metrics["macro_f1"])
        print(f"epoch={epoch:02d} train_loss={train_loss:.4f} train_acc={train_metrics['accuracy']:.3f} val_loss={val_loss:.4f} val_acc={val_metrics['accuracy']:.3f} val_f1={val_metrics['macro_f1']:.3f}", flush=True)
        if val_metrics["macro_f1"] > best_f1:
            best_f1, stale = val_metrics["macro_f1"], 0
            torch.save({
                "model_state_dict": model.state_dict(), "architecture": args.architecture,
                "input_size": args.input_size, "mean": mean, "std": std,
                "class_names": PRODUCTION_NAMES, "preprocessing": "grayscale_resize_no_clahe",
                "validation": val_metrics,
            }, args.output)
        else:
            stale += 1
            if stale >= args.patience:
                break

    checkpoint = torch.load(args.output, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_loss, test_metrics = run_epoch(model, test_loader, device)
    report = {
        "checkpoint": str(args.output), "architecture": args.architecture,
        "device": str(device), "test_dataset": test_name,
        "test_images": len(test_records), "test_loss": test_loss, **test_metrics,
    }
    report_path = args.output.with_suffix(".metrics.json")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Saved {test_name} report: {report_path}")


if __name__ == "__main__":
    main()
