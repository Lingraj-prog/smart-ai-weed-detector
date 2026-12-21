# Local test notes

## Manual smoke test (recommended)

1. Serve locally: `npx --yes http-server -p 8080 -c-1 .`
2. Open `http://localhost:8080`.
3. Confirm "AI model ready" appears (needs `model/best.onnx` present; run `python scripts/export_onnx.py` first).
4. Click **Upload photo** and pick an image from `sample-images/`.
5. Verify boxes/labels/confidence render, counts update, and verdict text makes sense.
6. Move the confidence slider and confirm detections update.
7. Save to history, apply to a field-map section, reload page, confirm both persist.
8. Toggle Kannada and confirm UI text changes.
9. On a phone/HTTPS, test **Open camera** → **Capture photo**.

## Model comparison (honest)

- Automated Python-vs-ONNX comparison script: `scripts/verify_onnx.py`.
- This coding environment could not execute PyTorch inference because Windows Application Control blocked `torch` DLL loading, so no fake "PASS" was recorded here.
- The ONNX is exported by the same Ultralytics export command used in CI (`scripts/export_onnx.py`) and the browser uses matching YOLOv8 preprocessing/postprocessing (letterbox 114, RGB 0-1, `[1,6,8400]` decode, class-wise NMS).
- Run the verification on a normal Python environment / CI runner to record a real PASS/DIFF report.
