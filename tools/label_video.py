#!/usr/bin/env python3
"""Interactive frame sampler for a small camera-domain emotion test set."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2

LABELS = {ord("1"): "anger", ord("2"): "fear", ord("3"): "happy", ord("4"): "neutral", ord("5"): "sad", ord("6"): "surprise"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--every", type=int, default=15, help="show every Nth frame")
    parser.add_argument("--output", type=Path, default=Path("test_dataset"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    csv_path = args.output / "labels.csv"
    capture = cv2.VideoCapture(str(args.video))
    frame_index = 0
    print("1 anger | 2 fear | 3 happy | 4 neutral | 5 sad | 6 surprise | s skip | q quit")
    with csv_path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        if handle.tell() == 0:
            writer.writerow(["path", "label", "video", "frame"])
        while capture.isOpened():
            ok, frame = capture.read()
            if not ok:
                break
            frame_index += 1
            if frame_index % args.every:
                continue
            cv2.imshow("Emotion labeling", frame)
            key = cv2.waitKey(0) & 0xFF
            if key == ord("q"):
                break
            if key not in LABELS:
                continue
            filename = f"{args.video.stem}_{frame_index:07d}.jpg"
            cv2.imwrite(str(args.output / filename), frame)
            writer.writerow([filename, LABELS[key], args.video.name, frame_index])
            handle.flush()
    capture.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
