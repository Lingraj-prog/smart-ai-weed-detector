"""
Verify browser-style ONNX inference against Ultralytics Python reference.

This script:
1. Runs Ultralytics (PyTorch) on sample images -> reference boxes
2. Runs ONNX Runtime (same as browser uses) with the same preprocessing/NMS
3. Compares the results and prints a report

Run on a machine with Python + ultralytics + onnxruntime:
  python scripts/export_onnx.py
  python scripts/reference_predict.py
  python scripts/verify_onnx.py

Exit code 0 means all detections match within tolerance.
"""
from pathlib import Path
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL_ONNX = ROOT / "model" / "best.onnx"
SAMPLES = ROOT / "sample-images"
REF_JSON = SAMPLES / "python-reference.json"
OUT_JSON = SAMPLES / "onnx-verification.json"

INPUT_SIZE = 640
CONF = 0.25
IOU_NMS = 0.45
CLASSES = ["Crop", "Weed"]


def letterbox(im, new_size=640, color=(114, 114, 114)):
    # im is RGB HWC uint8
    import cv2
    h, w = im.shape[:2]
    scale = min(new_size / w, new_size / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((new_size, new_size, 3), color, dtype=np.uint8)
    pad_x = (new_size - nw) // 2
    pad_y = (new_size - nh) // 2
    canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized
    blob = canvas.astype(np.float32) / 255.0
    blob = np.transpose(blob, (2, 0, 1))[None, ...]  # 1x3xHxW
    return blob, scale, pad_x, pad_y, w, h


def nms(boxes, iou_thr):
    if not boxes:
        return []
    boxes = sorted(boxes, key=lambda b: b["conf"], reverse=True)
    keep = []
    for b in boxes:
        ok = True
        for k in keep:
            if b["cls"] == k["cls"] and iou(b, k) > iou_thr:
                ok = False
                break
        if ok:
            keep.append(b)
    return keep


def iou(a, b):
    x1 = max(a["x1"], b["x1"]); y1 = max(a["y1"], b["y1"])
    x2 = min(a["x2"], b["x2"]); y2 = min(a["y2"], b["y2"])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    aa = max(0, a["x2"] - a["x1"]) * max(0, a["y2"] - a["y1"])
    ab = max(0, b["x2"] - b["x1"]) * max(0, b["y2"] - b["y1"])
    union = aa + ab - inter
    return inter / union if union > 0 else 0


def decode(output, scale, pad_x, pad_y, iw, ih, conf_thr):
    # output shape [1, 4+nc, 8400]
    pred = np.squeeze(output)
    if pred.shape[0] < pred.shape[1]:
        # [channels, anchors]
        pass
    else:
        pred = pred.T
    channels, anchors = pred.shape
    num_classes = channels - 4
    boxes = []
    for i in range(anchors):
        x, y, w, h = pred[0, i], pred[1, i], pred[2, i], pred[3, i]
        scores = pred[4:, i]
        cls = int(np.argmax(scores))
        conf = float(scores[cls])
        if conf < conf_thr:
            continue
        x1 = (x - w / 2 - pad_x) / scale
        y1 = (y - h / 2 - pad_y) / scale
        x2 = (x + w / 2 - pad_x) / scale
        y2 = (y + h / 2 - pad_y) / scale
        x1 = max(0, min(iw, x1)); y1 = max(0, min(ih, y1))
        x2 = max(0, min(iw, x2)); y2 = max(0, min(ih, y2))
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        boxes.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2, "conf": conf, "cls": cls, "label": CLASSES[cls] if cls < len(CLASSES) else str(cls)})
    return nms(boxes, IOU_NMS)


def run_onnx():
    import onnxruntime as ort
    import cv2

    sess = ort.InferenceSession(str(MODEL_ONNX), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    results = {}
    for img_path in sorted(SAMPLES.glob("*.jpg")):
        im_bgr = cv2.imread(str(img_path))
        if im_bgr is None:
            continue
        im_rgb = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB)
        blob, scale, pad_x, pad_y, iw, ih = letterbox(im_rgb, INPUT_SIZE)
        out = sess.run(None, {input_name: blob})[0]
        boxes = decode(out, scale, pad_x, pad_y, iw, ih, CONF)
        results[img_path.name] = {
            "width": iw, "height": ih,
            "boxes": boxes
        }
        print(f"{img_path.name}: {len(boxes)} detections")
    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"Saved: {OUT_JSON}")
    return results


def load_reference():
    if not REF_JSON.exists():
        print("Reference file not found. Run: python scripts/reference_predict.py")
        return None
    return json.loads(REF_JSON.read_text())


def compare(ref, onnx_res):
    ok = True
    lines = []
    for name, r in ref.items():
        o = onnx_res.get(name)
        if o is None:
            lines.append(f"[MISS] {name}: missing from ONNX results")
            ok = False
            continue
        rb = r["boxes"]
        ob = o["boxes"]
        if len(rb) != len(ob):
            lines.append(f"[DIFF] {name}: count python={len(rb)} onnx={len(ob)}")
            ok = False
        # greedy match
        used = set()
        for i, rb_box in enumerate(rb):
            best_j = -1
            best_iou = 0
            for j, ob_box in enumerate(ob):
                if j in used:
                    continue
                iou_v = iou(rb_box, ob_box)
                if iou_v > best_iou:
                    best_iou = iou_v
                    best_j = j
            if best_j >= 0 and best_iou >= 0.5:
                used.add(best_j)
                ob_box = ob[best_j]
                conf_diff = abs(rb_box["conf"] - ob_box["conf"])
                label_match = rb_box["label"] == ob_box["label"]
                if conf_diff > 0.05 or not label_match:
                    lines.append(f"[DIFF] {name} box{i}: iou={best_iou:.3f} conf_diff={conf_diff:.3f} py={rb_box['label']} onnx={ob_box['label']}")
                    ok = False
                else:
                    lines.append(f"[OK]   {name} box{i}: iou={best_iou:.3f} conf_diff={conf_diff:.3f} {rb_box['label']}")
            else:
                lines.append(f"[MISS] {name} box{i}: no matching ONNX box (best_iou={best_iou:.3f}) {rb_box['label']} {rb_box['conf']:.3f}")
                ok = False
    return ok, lines


def main():
    if not MODEL_ONNX.exists():
        print(f"Missing {MODEL_ONNX}. Run: python scripts/export_onnx.py")
        sys.exit(2)
    onnx_res = run_onnx()
    ref = load_reference()
    if ref is None:
        print("No reference to compare against. ONNX inference completed (see onnx-verification.json).")
        print("Generate reference on a machine with PyTorch: python scripts/reference_predict.py")
        sys.exit(0)
    ok, lines = compare(ref, onnx_res)
    print("\n=== Comparison (Python/Ultralytics vs ONNX Runtime) ===")
    for line in lines:
        print(line)
    print(f"\nRESULT: {'PASS' if ok else 'DIFFERS'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
