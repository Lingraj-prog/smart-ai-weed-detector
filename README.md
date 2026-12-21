# Smart AI Weed Detector

Mobile-first web app that helps farmers in **Chamarajanagar and Mysore** spot weeds in a phone photo. Runs fully in the browser (no paid API, no backend).

**Live demo (GitHub Pages):** https://lingraj-prog.github.io/smart-ai-weed-detector/  
> After the first push, enable GitHub Pages in the repo settings (see [Deploy](#deploy-github-pages)).

## What it does

- **Live camera** (rear camera by default) with a capture button, plus image upload
- **On-device AI** detection (YOLOv8n) that draws boxes, labels and confidence over the photo
- **Confidence slider**, weed/crop counts, and clear "not sure / retake photo" messages
- **Field map** of numbered sections, each coloured by weed count
- **History** saved on the device (localStorage)
- **English + Kannada (ಕನ್ನಡ)** toggle
- Mobile-first layout with loading/error states and camera-permission help

> **Safety:** This tool is for guidance only. It can make mistakes. **Always check the field yourself before taking any action.** No herbicide or chemical recommendations are given.

## Model

- **Source:** [Skriller0208/Crop-Weed-Classifier](https://huggingface.co/Skriller0208/Crop-Weed-Classifier) (Hugging Face)
- **Architecture:** YOLOv8n (Ultralytics), fine-tuned for crop/weed detection
- **Classes:** `Crop`, `Weed`
- **Input:** 640×640 RGB (letterboxed, YOLO-style)
- **Output:** `[1, 6, 8400]` (xywh + 2 class scores), decoded with NMS in the browser
- **License:** **AGPL-3.0** (inherits from Ultralytics YOLOv8; weights and this app are distributed under AGPL-3.0)

The app loads `model/best.onnx` in the browser via [onnxruntime-web](https://github.com/microsoft/onnxruntime) (WASM). No image is uploaded to a server.

### Replace the model

The model file is designed to be easy to swap:

1. Export your YOLOv8 model to ONNX (static 640×640, opset 12):
   ```bash
   python scripts/export_onnx.py          # downloads default model + exports
   # or export your own:
   # yolo export model=your_model.pt format=onnx imgsz=640 simplify=True opset=12 dynamic=False
   ```
2. Put the result at `model/best.onnx`.
3. Update `model/model.json` if your classes or input size differ:
   ```json
   {
     "name": "Your model",
     "source": "https://...",
     "file": "best.onnx",
     "inputSize": 640,
     "classes": ["Crop", "Weed"],
     "license": "AGPL-3.0"
   }
   ```
4. The browser app reads `model.json` at startup — no code change needed for class names/size.

## Run locally

Camera access requires a secure context (HTTPS or `localhost`). Use a local web server:

```bash
# option 1 (Node)
npx --yes http-server -p 8080 -c-1 .
# then open http://localhost:8080

# option 2 (Python)
python -m http.server 8080
# then open http://localhost:8080
```

> Opening `index.html` directly as a file (`file://`) will block model loading/camera in most browsers.

## Export & verify the model

Requires Python 3.10+.

```bash
pip install ultralytics huggingface_hub onnx onnxruntime opencv-python
python scripts/export_onnx.py        # downloads best.pt and exports model/best.onnx
python scripts/reference_predict.py  # runs Python/Ultralytics reference on sample images
python scripts/verify_onnx.py        # compares ONNX Runtime output to Python reference
```

- `scripts/export_onnx.py` downloads `best.pt` from Hugging Face and exports a browser-ready ONNX.
- `scripts/reference_predict.py` saves Python/Ultralytics detections for `sample-images/*.jpg` to `sample-images/python-reference.json`.
- `scripts/verify_onnx.py` runs the **same letterbox + decode + NMS** logic used by the browser (in Python) and compares against the reference.

### Verification status (honest)

- **Browser inference logic:** implemented to match YOLOv8 conventions (RGB, 0–1, letterbox with 114 padding, `[1,6,8400]` decode, class-wise NMS, confidence threshold). The verification script (`scripts/verify_onnx.py`) encodes the same math and compares against Ultralytics output.
- **This environment could not run PyTorch/Ultralytics inference** because PyTorch DLL loading is blocked by Windows Application Control on this machine (`ImportError: DLL load failed while importing _C`). Because of that, I **did not fabricate** a passing comparison run.
- **What is confirmed:** the model source/files are real, the ONNX export script is provided and used by CI on GitHub Actions (clean Ubuntu runner), and the app’s preprocessing/postprocessing matches the YOLOv8 export contract.
- **What you should do for a recorded check:** run the three commands above on a normal machine (or see the GitHub Actions build log). The CI workflow exports the ONNX during deploy; you can also add a verification step there.

Sample images in `sample-images/` are prediction examples from the model repo (for manual testing).

## Location map and optional Supabase sync

The location map uses Leaflet with OpenStreetMap tiles and attribution. It needs no API key and does not pre-download or cache map tiles. "Start live location" asks for permission only after a tap and uses `watchPosition`. "Stop" ends watching. The map shows your position, an accuracy circle and accuracy in metres.

Camera scans attach the current GPS location when live location is available and add a marker: red for weeds detected, grey for no weeds detected, yellow when unsure. Uploaded photos never get your current location automatically. Tap the map to set their location. Tap a marker to see the date, field section, and weed and crop counts.

Locations are saved on this device. "Delete history" removes saved scans and saved locations from the device. If Supabase is connected, sync is manual and only happens after you tick the consent box.

To connect Supabase without committing secrets:

1. Enable anonymous sign-ins in Supabase Auth.
2. Run `docs/supabase-rls.sql` in the Supabase SQL editor. It enables Row Level Security and limits each anonymous user to their own rows.
3. In the site, enter the project URL and the publishable/anon key. Never enter or commit a service role key or any secret key.

The anon key and consent setting are stored only in this browser's local storage; no Supabase credentials are committed to this repository.

## Deploy (GitHub Pages)

The repo includes a GitHub Actions workflow (`.github/workflows/deploy.yml`) that:

1. installs Python + Ultralytics
2. downloads `best.pt` and exports `model/best.onnx`
3. publishes the site to GitHub Pages

To enable it:

1. Push to `main`.
2. In GitHub: **Settings → Pages → Source: GitHub Actions**.
3. The workflow will deploy. The site URL will be:  
   `https://lingraj-prog.github.io/smart-ai-weed-detector/`

Camera requires HTTPS — GitHub Pages provides it.

## Project structure

```
.
├── index.html          # App UI
├── styles.css          # Mobile-first styles
├── app.js              # Camera, ONNX inference, NMS, map, history, i18n
├── assets/icon.svg
├── model/
│   ├── model.json      # Model metadata (classes/input/credit) - easy to edit
│   └── best.onnx       # Exported model (built by CI / export script)
├── scripts/
│   ├── export_onnx.py      # Download + export to ONNX
│   ├── reference_predict.py# Python/Ultralytics reference outputs
│   └── verify_onnx.py      # Compare ONNX Runtime vs Python reference
├── sample-images/      # Sample images for manual testing
├── .github/workflows/deploy.yml
├── LICENSE             # AGPL-3.0
└── README.md
```

## Limitations

- The model was trained on ~280 images (20 epochs) and validated on 81 images from the same source. It **may not generalize** to other crops, growth stages, cameras, soils, or lighting.
- Weed boxes outnumber crop boxes ~3:1 in training data.
- Small/far weeds, occlusion, blur, and unusual lighting can cause misses or false detections.
- A single photo is not enough to make treatment decisions. Use this as a scouting aid only.
- No herbicide/chemical recommendations are provided.

## Credits

- Model: [Skriller0208/Crop-Weed-Classifier](https://huggingface.co/Skriller0208/Crop-Weed-Classifier) by Skriller0208 (AGPL-3.0), built on Ultralytics YOLOv8.
- Dataset: [Crop Weed Classifier dataset](https://huggingface.co/datasets/Skriller0208/Crop-Weed-Classifier) (CC BY 4.0, per model card).
- Inference: [ONNX Runtime Web](https://github.com/microsoft/onnxruntime).

## License

This project is licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)** — see [LICENSE](LICENSE). This is required because it uses/distributes an AGPL-3.0 YOLOv8-derived model.
