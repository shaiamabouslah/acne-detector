# Skin Detector

Skin Detector is a facial skin-analysis project with:

- A two-stage ONNX pipeline for detecting and classifying skin concerns.
- A FastAPI backend with authentication, saved scans, profile data, and chat history.
- An Expo/React Native mobile and web client.
- A retrieval-augmented assistant ("Sasha") that explains skin concerns in French, grounded in a hand-written knowledge base plus any source documents you add, and generated with the Groq API.

> This project is for educational and demonstration purposes only. It is not a medical diagnostic tool.

## Features

- Upload or capture a face photo.
- Detect acne, blackheads, whiteheads, dark spots, wrinkles, eye bags, dark circles, dilated pores, and redness/sensitivity.
- Return confidence, near-miss score, status, source, and bounding boxes for detected concerns.
- Register and sign in with a persistent SQLite account.
- Review previous scans and continue conversations with the assistant.
- Store optional age, weight, and skin-type profile information.
- Right after a scan, Sasha proactively asks 1-2 follow-up questions (skin type, and any near-threshold concern) to make up for what the photo alone can't tell.
- Fall back to deterministic template answers, built straight from the knowledge base, when no Groq API key is configured or a call fails.

## Project structure

```text
app/
  backend/       FastAPI API, SQLite database, ONNX inference, and RAG assistant
  mobile/        Expo / React Native application
training/
  build_notebook.py
  build_twostage.py
  convert_to_yolo.py
  fetch_commons.py
  run_local.py
  skin_detector.ipynb
  skin_twostage.ipynb
data_yolo/       Prepared YOLO dataset (when available)
release/         Exported detector metadata and ONNX model
results_run1/    One-stage training results
results_run2/    Two-stage training results
```

## Requirements

- Python 3.10 or later
- Node.js and npm
- A supported browser or Expo Go / Android / iOS client
- Internet access is optional at runtime; model weights are already exported for the app

## Run the backend

From the project root:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
py -m pip install --upgrade pip
py -m pip install -r app\backend\requirements.txt

cd app\backend
py -m uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at `http://localhost:8000`. Interactive API documentation is available at `http://localhost:8000/docs`.

SQLite and uploaded images are stored automatically in `app/backend/app.db` and `app/backend/uploads/`.

The backend loads its ONNX models from `app/backend/models/`.

Copy `app/backend/.env.example` to `app/backend/.env` and fill in a `GROQ_API_KEY` (free key at [console.groq.com/keys](https://console.groq.com/keys)) and a `SKINAPP_SECRET`. Both are optional for local testing - the app falls back to a dev secret and to template answers if left unset - but `SKINAPP_SECRET` must be set before the backend is reachable by anyone else.

Run the tests with:

```powershell
cd app\backend
py -m pytest tests/ -q
```

## Run the mobile application

In a second terminal:

```powershell
cd app\mobile
npm install
npm start
```

Then:

- Press `w` to open the web version.
- Scan the Expo QR code with Expo Go to test on a phone.
- Press `a` or `i` for Android or iOS if the corresponding emulator is configured.

Before testing on a physical phone, copy `app/mobile/.env.example` to `app/mobile/.env` and set `EXPO_PUBLIC_API_HOST` to your computer's current LAN IP (find it with `ipconfig` on Windows, under the Wi-Fi adapter's "IPv4 Address"):

```
EXPO_PUBLIC_API_HOST=192.168.0.136
```

The phone and computer must be on the same Wi-Fi network, and the computer's firewall must allow inbound connections on ports 8000 (API) and 8081 (Expo). On Windows, run as administrator:

```powershell
New-NetFirewallRule -DisplayName "Skin Detector API" -Direction Inbound -Protocol TCP -LocalPort 8000 -Action Allow
New-NetFirewallRule -DisplayName "Skin Detector Expo" -Direction Inbound -Protocol TCP -LocalPort 8081 -Action Allow
```

The web client continues to use `http://localhost:8000` and doesn't need any of this.

## API overview

| Area | Endpoints |
|---|---|
| Authentication | `POST /auth/register`, `POST /auth/login`, `GET /me`, `PATCH /me` |
| Scans | `POST /scan`, `GET /scan/{scan_id}`, `GET /scans` |
| Assistant | `POST /chat`, `GET /chat/history`, `GET /conversations`, `POST /scan/{scan_id}/open-chat` |
| Metadata | `GET /assistant-info`, `GET /concerns-scope` |

The backend exposes authenticated resources with bearer tokens. Open `/docs` to view request and response schemas.

## ONNX inference

Before either model runs, `models.py` crops the uploaded photo to the detected face (MediaPipe face detection, with a margin) and runs both models on that crop instead of the raw photo. Uncontrolled framing - different zoom, distance, and background across user photos - is a major reason detection accuracy drops on real-world photos versus the training set, so normalizing scale/position this way closes part of that gap without retraining. It needs `app/backend/models/blaze_face_short_range.tflite` (Google's official MediaPipe face-detector model, ~224 KB, tracked in git alongside the other model weights; re-download it from `storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite` if it's ever missing). If no face is found or the model file is absent, it falls back to the full photo unchanged, so the feature degrades gracefully rather than breaking the pipeline. Detection boxes are computed in the crop and mapped back to normalized coordinates on the original photo before being returned, since the client overlays them on the original image.

The backend then uses:

- `skin_stage1.onnx` for primary lesion and concern detection.
- `skin_stage2.onnx` for lesion subtype classification.
- `skin_model.onnx` for image-level concern classification.
- JSON metadata files for class names, thresholds, and model scope.

The detector and classifier results are combined for one concern report. Bounding boxes are returned as normalized coordinates on the original photo.

## Training and notebooks

Two Kaggle-ready notebook builders are included:

- [training/build_notebook.py](training/build_notebook.py) builds `skin_detector.ipynb` for the one-stage detector.
- [training/build_twostage.py](training/build_twostage.py) builds `skin_twostage.ipynb` for the detector-plus-crop-classifier pipeline.
- [training/convert_to_yolo.py](training/convert_to_yolo.py) converts the source COCO exports into the grouped YOLO dataset layout.
- [training/run_local.py](training/run_local.py) executes notebook code cells locally in one Python namespace for basic validation.

Example notebook generation (from the project root):

```powershell
py training\build_notebook.py
py training\build_twostage.py
```

The notebook scripts support `SKIN_PRESET=demo` or `SKIN_PRESET=fast` and use `SKIN_WORK` to select an output directory.

Training data is not included in the normal application runtime. Put the prepared YOLO folder in `data_yolo/`, or configure the notebook input as described in the generated notebook.

## MLOps

Data/model versioning (DVC), experiment tracking and a model registry
(MLflow), orchestration (Prefect), CI/CD/CT (GitHub Actions), and monitoring
(Prometheus + drift detection) live in [mlops/](mlops/), [orchestration/](orchestration/),
[dvc.yaml](dvc.yaml), and [.github/workflows/](.github/workflows/). See
[docs/MLOPS.md](docs/MLOPS.md) for what each point demonstrates and what was
actually run versus only written.

## Assistant configuration

Sasha answers in three steps:

1. **Retrieval against the hand-written knowledge base** - [app/knowledge_base.json](app/knowledge_base.json) holds 11 skin-concern entries (symptoms, causes, consequences, budget-aware tips, medication cautions) and 5 skin-type profiles, matched by keyword and by whichever concerns the scan itself detected.
2. **Retrieval against source documents** (optional) - drop PDF/.txt/.md files into `app/backend/kb_sources/`, then run:

   ```powershell
   cd app\backend
   py ingest_kb.py
   ```

   This chunks the documents, embeds each chunk with a multilingual sentence-transformer, and writes the index to `app/backend/kb_index/`. Once an index exists, `answer()` retrieves the most relevant chunks by cosine similarity and tells the model to prefer them over the hand-written entries if the two disagree. Source documents and the built index are not committed (see `.gitignore`) since they may be copyrighted.
3. **Generation with the Groq API** - the retrieved facts and chunks are handed to `GROQ_MODEL` (default `openai/gpt-oss-120b` - Groq's free-tier model lineup changes over time, so check `client.models.list()` if generation starts failing) to produce the final answer. If `GROQ_API_KEY` is not set, the call fails, or the model returns something that looks like a refusal, the API falls back to a deterministic template answer built straight from the knowledge base - the chat still works end to end without a Groq key, just without free-form generation.

Right after a scan, `POST /scan/{scan_id}/open-chat` seeds a conversation with Sasha's own opening questions instead of waiting for the user to ask something: it always asks whether the skin tends dry or oily (invisible to a photo), and if any undetected concern came back with a meaningfully high "near miss" score, it names that one concern and asks the user to confirm it.

The answer is guidance, not a diagnosis.

## Known limitations

- The CV detector only reliably recognizes a photo subset of 7 of its trained classes; "pores dilatés" and "rougeurs/sensibilité" are wired in but tagged `experimental` and noticeably weaker, since the model itself reports lower confidence on them.
- Detector precision was validated at AUROC 0.86-0.96 on its own training distribution. The commonly-cited "0.69-0.80 external" figure is from the training pipeline's own robustness test (`training/build_twostage.py`, section 9): the *same* labeled test photos, re-scored after synthetic degradation (darkened, blurred, JPEG-compressed, downscaled) - it measures robustness to image quality, not accuracy on genuinely different real-world framing/backgrounds, which was never actually measured against ground truth.
- To close that different, previously-unmeasured gap, `models.py` now crops to the detected face (MediaPipe) before running the CV models, normalizing scale/framing across photos. `eval_face_crop_impact.py` confirms this doesn't regress the one existing benchmark (overall recall 0.317 -> 0.320, a wash - expected, since that test set is already pre-cropped). `eval_framing_robustness.py` then directly tests the variable the fix targets, by pasting each labeled test photo onto a bigger padded canvas at a random offset (ground-truth boxes transformed by the same math) to simulate standing further back/off-center, at increasing severity:

  | face occupies | recall, crop off | recall, crop on |
  |---|---|---|
  | 100% (original framing) | 0.317 | 0.320 |
  | 70% | 0.313 | 0.312 |
  | 50% | 0.273 | 0.313 |
  | 35% | 0.153 | 0.307 |

  Without the fix, recall collapses as the photo zooms out (0.317 -> 0.153). With it, recall stays essentially flat (~0.31) at every zoom level, because the crop re-normalizes the face to the same effective scale regardless of how the photo was framed - this is real, reproducible evidence the fix works on the exact failure mode it targets, not just a plausible story. It's still a synthetic simulation (padded gray background, not a real room), not a substitute for genuine real-world photos, but the geometric effect being tested - and fixed - is real.
- On photos with several concerns at once, the detector found only about 29% of the concerns a human would flag - the chat's proactive follow-up questions exist specifically to compensate for this low recall, not just to explain what was found.
- The hand-written knowledge base is not a clinical/medical source; it's written for a course project and should not be used as health guidance. Source documents added to `kb_sources/` are only as reliable as whatever the user supplies.
- Semantic retrieval over `kb_sources/` (the embedding-similarity layer in `retrieval.py`) uses a small multilingual model and its raw ranking is only approximate - for some queries the correct section doesn't even make the top results. In practice this matters less than it sounds: the keyword-based matching against `knowledge_base.json` (which drives most of `answer()`'s grounding) reliably finds the right concern regardless, and Groq itself tends to ignore irrelevant retrieved chunks rather than blend them in. Still, treat the document-grounded layer as a nice-to-have, not as reliable as the hand-written KB.
- `skin_subtype.onnx`, referenced by `release/detector_metadata.json` for finer acne subtyping, is not included in the deployed `app/backend/models/` folder.
