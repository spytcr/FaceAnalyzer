#!/usr/bin/env python3
"""Measure the real-time inference path and write JSON/CSV/SVG evidence."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.config import settings  # noqa: E402
from app.models.emotion_cnn import get_emotion_model, predict_emotion  # noqa: E402
from app.services import face_recognizer as fr  # noqa: E402
from app.services.latest_frame import LatestFrameReader  # noqa: E402


def percentile(values: list[float], value: float) -> float:
    return float(np.percentile(values, value)) if values else 0.0


def svg_chart(latencies: list[float], target_ms: float) -> str:
    width, height, pad = 900, 320, 45
    ceiling = max(target_ms * 1.25, percentile(latencies, 99), 1.0)
    points = []
    for index, latency in enumerate(latencies):
        x = pad + index * (width - 2 * pad) / max(len(latencies) - 1, 1)
        y = height - pad - min(latency, ceiling) * (height - 2 * pad) / ceiling
        points.append(f"{x:.1f},{y:.1f}")
    target_y = height - pad - target_ms * (height - 2 * pad) / ceiling
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
<rect width="100%" height="100%" fill="white"/><text x="{pad}" y="24" font-family="sans-serif" font-size="16">End-to-end latency, ms</text>
<line x1="{pad}" y1="{height-pad}" x2="{width-pad}" y2="{height-pad}" stroke="#444"/><line x1="{pad}" y1="{pad}" x2="{pad}" y2="{height-pad}" stroke="#444"/>
<line x1="{pad}" y1="{target_y:.1f}" x2="{width-pad}" y2="{target_y:.1f}" stroke="#d33" stroke-dasharray="6 4"/><text x="{width-pad-120}" y="{target_y-6:.1f}" fill="#d33" font-family="sans-serif" font-size="12">target {target_ms:.0f} ms</text>
<polyline fill="none" stroke="#2878b5" stroke-width="2" points="{' '.join(points)}"/><text x="5" y="{pad+5}" font-family="sans-serif" font-size="11">{ceiling:.0f}</text><text x="15" y="{height-pad+4}" font-family="sans-serif" font-size="11">0</text>
</svg>'''


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="camera index, RTSP URL or video path")
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "latest")
    parser.add_argument("--target-ms", type=float, default=300.0)
    args = parser.parse_args()
    source = int(args.source) if args.source.isdigit() else args.source
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise SystemExit(f"Cannot open source: {args.source}")
    capture.set(cv2.CAP_PROP_BUFFERSIZE, settings.CAPTURE_BUFFER_SIZE)

    model, transform, device = get_emotion_model()
    stop = threading.Event()
    is_file = isinstance(source, str) and Path(source).is_file()
    source_fps = capture.get(cv2.CAP_PROP_FPS) if is_file else None
    reader = LatestFrameReader(
        capture, stop, target_fps=source_fps, max_failures=1 if is_file else 100,
        eof_is_error=not is_file,
    )
    reader.start()
    started = time.monotonic()
    sequence = 0
    processed = dropped = face_count = 0
    rows: list[dict] = []
    try:
        while time.monotonic() - started < args.duration:
            item = reader.get_after(sequence)
            if item is None:
                if reader.error:
                    break
                if reader.finished:
                    break
                continue
            skipped = max(item.sequence - sequence - 1, 0)
            dropped += skipped
            sequence = item.sequence
            faces = fr.get_faces(item.image)
            for face in faces:
                x1, y1, x2, y2 = (int(value) for value in face.bbox)
                h, w = item.image.shape[:2]
                margin_x, margin_y = int((x2 - x1) * settings.EMOTION_FACE_MARGIN), int((y2 - y1) * settings.EMOTION_FACE_MARGIN)
                crop = item.image[max(0, y1-margin_y):min(h, y2+margin_y), max(0, x1-margin_x):min(w, x2+margin_x)]
                if crop.size:
                    predict_emotion(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), model, transform, device)
            finished = time.monotonic()
            processed += 1
            face_count += len(faces)
            rows.append({"frame": processed, "latency_ms": (finished - item.captured_at) * 1000, "faces": len(faces), "skipped_before": skipped})
    finally:
        stop.set()
        reader.join()

    latencies = [row["latency_ms"] for row in rows]
    elapsed = max(time.monotonic() - started, 1e-6)
    result = {
        "source": args.source, "duration_seconds": elapsed,
        "input_fps": reader.input_fps, "processing_fps": processed / elapsed,
        "processed_frames": processed, "dropped_frames": dropped, "faces": face_count,
        "latency_median_ms": statistics.median(latencies) if latencies else 0.0,
        "latency_p95_ms": percentile(latencies, 95), "target_ms": args.target_ms,
        "target_met": percentile(latencies, 95) <= args.target_ms,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    with (args.output_dir / "frames.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["frame", "latency_ms", "faces", "skipped_before"])
        writer.writeheader()
        writer.writerows(rows)
    (args.output_dir / "latency.svg").write_text(svg_chart(latencies, args.target_ms), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
