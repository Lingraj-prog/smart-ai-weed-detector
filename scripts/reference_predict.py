"""Run Ultralytics (Python) reference predictions for sample images.

Usage:
  python scripts/reference_predict.py

Writes sample-images/python-reference.json.
"""
from ultralytics import YOLO
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
MODEL = YOLO(str(ROOT / "model" / "best.pt"))
IMG_DIR = ROOT / "sample-images"
results = {}

for img in sorted(IMG_DIR.glob("*.jpg")):
    res = MODEL.predict(source=str(img), conf=0.25, iou=0.45, imgsz=640, verbose=False)[0]
    boxes = []
    names = res.names
    for b in res.boxes:
        xyxy = b.xyxy[0].tolist()
        boxes.append({
            "x1": float(xyxy[0]), "y1": float(xyxy[1]),
            "x2": float(xyxy[2]), "y2": float(xyxy[3]),
            "conf": float(b.conf[0]), "cls": int(b.cls[0]),
            "label": names[int(b.cls[0])]
        })
    results[img.name] = {"width": res.orig_shape[1], "height": res.orig_shape[0], "boxes": boxes}
    print(img.name, len(boxes))

out = IMG_DIR / "python-reference.json"
out.write_text(json.dumps(results, indent=2))
print("saved", out)
