"""
Export Skriller0208/Crop-Weed-Classifier (YOLOv8n) to ONNX for browser inference.

Usage:
  python scripts/export_onnx.py

This will:
- download best.pt from Hugging Face if model/best.pt is missing
- export to model/best.onnx (opset 12, static 640x640, simplified)
- verify the output shape is [1, 6, 8400] for 2 classes (Crop, Weed)

The exported ONNX is what the browser app loads (onnxruntime-web).
"""
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "model"
PT_PATH = MODEL_DIR / "best.pt"
ONNX_PATH = MODEL_DIR / "best.onnx"
REPO_ID = "Skriller0208/Crop-Weed-Classifier"
PT_FILENAME = "best.pt"


def ensure_pt() -> Path:
    if PT_PATH.exists():
        print(f"Found existing weights: {PT_PATH}")
        return PT_PATH
    print(f"Downloading {REPO_ID}/{PT_FILENAME} from Hugging Face...")
    from huggingface_hub import hf_hub_download
    downloaded = hf_hub_download(REPO_ID, PT_FILENAME)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy(downloaded, PT_PATH)
    print(f"Saved: {PT_PATH}")
    return PT_PATH


def export_onnx() -> Path:
    from ultralytics import YOLO
    import onnx

    pt = ensure_pt()
    model = YOLO(str(pt))
    print("Exporting to ONNX (imgsz=640, opset=12, simplify=True, dynamic=False)...")
    exported = model.export(format="onnx", imgsz=640, simplify=True, opset=12, dynamic=False)
    exported = Path(exported)
    if exported.resolve() != ONNX_PATH.resolve():
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy(exported, ONNX_PATH)
    print(f"ONNX written: {ONNX_PATH} ({ONNX_PATH.stat().st_size / 1024 / 1024:.2f} MB)")

    # Validate shape
    m = onnx.load(str(ONNX_PATH))
    out = m.graph.output[0]
    dims = [d.dim_value for d in out.type.tensor_type.shape.dim]
    print(f"Output name: {out.name}")
    print(f"Output shape: {dims}")
    expected_channels = 4 + 2  # 4 box coords + 2 classes
    if len(dims) == 3 and dims[0] == 1 and dims[1] == expected_channels:
        print(f"OK: shape matches YOLOv8 detect output for 2 classes ({expected_channels} x {dims[2]} anchors).")
    else:
        print(f"WARNING: unexpected output shape {dims}. Expected [1, {expected_channels}, N].")
        print("The web app post-processing assumes [1, 6, 8400] (YOLOv8).")
    return ONNX_PATH


if __name__ == "__main__":
    try:
        export_onnx()
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
